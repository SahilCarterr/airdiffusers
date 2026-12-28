import os
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from airdiffusers import AirPipeline, GGUFPipeline, engine
from airdiffusers.gguf import FILES, MODEL


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, XDG_CACHE_HOME=tmp.name, HF_HUB_OFFLINE="0")
        env.start()
        self.addCleanup(env.stop)

    def test_platform_selection(self):
        with (
            patch("platform.system", return_value="Linux"),
            patch("platform.machine", return_value="x86_64"),
            patch("shutil.which", return_value="nvidia-smi"),
            patch("subprocess.run") as run,
        ):
            run.return_value.stdout = b"GPU 0: Tesla T4"
            self.assertTrue(engine._build().endswith("cuda12"))
            run.return_value.stdout = b"No devices found"
            self.assertEqual(engine._build(), "Linux-Ubuntu-24.04-x86_64")

    @patch("airdiffusers.engine._build", return_value="test")
    def test_cache_and_offline(self, _):
        def bundle(build, archive):
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("bin/sd-cli", "test")
                z.writestr("bin/lib.so.1", "library")
                link = zipfile.ZipInfo("bin/lib.so")
                link.external_attr = stat.S_IFLNK << 16
                z.writestr(link, "lib.so.1")

        with (
            patch.object(engine, "_download", side_effect=bundle) as download,
            patch("subprocess.run") as run,
        ):
            with self.assertRaises(FileNotFoundError):
                engine.resolve_engine(local_files_only=True)
            download.assert_not_called()
            binary = engine.resolve_engine()
            self.assertTrue(os.access(binary, os.X_OK))
            self.assertEqual((binary.parent / "lib.so").read_text(), "library")
            self.assertEqual(binary, engine.resolve_engine(local_files_only=True))
            self.assertEqual(binary, engine.resolve_engine())
            download.assert_called_once()
            run.assert_called_once()

    @patch("airdiffusers.engine._build", return_value=next(iter(engine.BUILDS)))
    def test_checksum_failure(self, _):
        with patch("requests.get") as get, patch("subprocess.run") as run:
            get.return_value.__enter__.return_value.iter_content.return_value = [b"bad"]
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                engine.resolve_engine()
            run.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                engine.resolve_engine(local_files_only=True)

    def test_unsafe_archive(self):
        archive = self.root / "example.zip"
        for name, target in [("../escape", None), ("link", "../escape")]:
            with zipfile.ZipFile(archive, "w") as z:
                entry = zipfile.ZipInfo(name)
                if target:
                    entry.external_attr = stat.S_IFLNK << 16
                z.writestr(entry, target or "data")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                engine._extract(archive, self.root / "out")

    def test_public_api(self):
        with (
            patch(
                "airdiffusers.gguf.resolve_engine", return_value=self.root / "sd-cli"
            ) as resolver,
            patch(
                "huggingface_hub.hf_hub_download",
                side_effect=lambda repo, filename, **kw: self.root / filename,
            ) as hub,
        ):
            pipe = AirPipeline.from_pretrained(
                MODEL, quantization="Q8_0", low_memory=True, local_files_only=True
            )
            self.assertIsInstance(pipe, GGUFPipeline)
            resolver.assert_called_once_with(None, True)
            self.assertIn("--segmented-compute", pipe.command)
            self.assertCountEqual(
                [
                    (c.args[0], c.kwargs["filename"], c.kwargs["revision"])
                    for c in hub.call_args_list
                ],
                FILES,
            )
            self.assertTrue(
                all(c.kwargs["local_files_only"] for c in hub.call_args_list)
            )
            self.assertIsInstance(AirPipeline.from_pretrained(MODEL), GGUFPipeline)
            with self.assertRaises(ValueError):
                AirPipeline.from_pretrained(MODEL, quantization="Q4")

    def test_diffusers_dispatch(self):
        with patch("airdiffusers.h3.AirPipeline.from_pretrained") as load:
            AirPipeline.from_pretrained("MiniMaxAI/MiniMax-H3-Image", prefetch=True)
            load.assert_called_once_with("MiniMaxAI/MiniMax-H3-Image", prefetch=True)
