import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from airdiffusers import AirPipeline, GGUFPipeline
from airdiffusers.gguf import FILES


class GGUFTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for _, name, _ in FILES:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.touch()

    def test_q4_local_files_and_budgets(self):
        q4 = self.root / "minimax_h3_image_pruned-UD-Q4_K_XL.gguf"
        with self.assertRaises(FileNotFoundError):
            AirPipeline.from_pretrained(
                self.root, quantization="UD-Q4_K_XL", sd_cli=sys.executable
            )
        q4.touch()
        (self.root / FILES[0][1]).unlink()
        pipe = AirPipeline.from_pretrained(
            self.root,
            quantization="UD-Q4_K_XL",
            sd_cli=sys.executable,
            low_memory=True,
            max_ram=0.25,
            max_vram=1.5,
        )
        cmd = pipe.command
        self.assertFalse(
            AirPipeline.from_pretrained(
                self.root,
                quantization="UD-Q4_K_XL",
                sd_cli=sys.executable,
                low_memory=True,
                reuse_cache=False,
            ).reuse_cache
        )
        self.assertEqual(cmd[cmd.index("--diffusion-model") + 1], str(q4))
        for flag, value in (
            ("--params-backend", "disk"),
            ("--segmented-compute", "on"),
            ("--max-vram", "1.5"),
            ("--max-ram", "0.25"),
        ):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_q4_downloads_only_selected_transformer(self):
        with patch(
            "huggingface_hub.hf_hub_download",
            side_effect=lambda repo, filename, **kw: self.root / filename,
        ) as hub:
            pipe = AirPipeline.from_pretrained(
                quantization="UD-Q4_K_XL",
                sd_cli=sys.executable,
                local_files_only=True,
                low_memory=True,
            )
        self.assertEqual(pipe.quantization, "UD-Q4_K_XL")
        self.assertTrue(pipe.reuse_cache)
        self.assertEqual(pipe.command[-4:], ["--max-vram", "1.5", "--max-ram", "0.25"])
        self.assertCountEqual(
            [c.kwargs["filename"] for c in hub.call_args_list],
            ["minimax_h3_image_pruned-UD-Q4_K_XL.gguf", FILES[1][1], FILES[2][1]],
        )
        self.assertTrue(all(c.kwargs["local_files_only"] for c in hub.call_args_list))

    def test_q8_page_reuse_is_limited_to_streaming(self):
        def pipeline(**options):
            return AirPipeline.from_pretrained(
                self.root, quantization="Q8_0", sd_cli=sys.executable, **options
            )

        self.assertFalse(pipeline().reuse_cache)
        enabled = pipeline(low_memory=True)
        disabled = pipeline(low_memory=True, reuse_cache=False)
        self.assertTrue(enabled.reuse_cache)
        self.assertFalse(disabled.reuse_cache)
        self.assertEqual(enabled.command, disabled.command)
        self.assertEqual(enabled.transformer_path, self.root / FILES[0][1])
        with (
            patch("airdiffusers.gguf.reuse_pages") as reuse,
            patch(
                "airdiffusers.gguf.subprocess.run",
                return_value=SimpleNamespace(returncode=1),
            ),
            self.assertRaises(RuntimeError),
        ):
            enabled("fox", log_path=self.root / "run.log")
        reuse.assert_called_once_with(
            enabled.transformer_path, self.root / "run.log", True
        )

    def test_low_memory_profile(self):
        def command(**kwargs):
            return GGUFPipeline.from_pretrained(
                self.root, sd_cli=sys.executable, **kwargs
            ).command

        default = command()
        self.assertIn("--mmap", default)
        self.assertNotIn("--segmented-compute", default)
        self.assertNotIn("--max-ram", default)
        low = command(low_memory=True)
        self.assertNotIn("--mmap", low)
        for flag, value in (
            ("--max-vram", "2.5"),
            ("--max-ram", "0.5"),
            ("--params-backend", "disk"),
            ("--segmented-compute", "on"),
            ("--model-args", "minimax_h3_attn_chunk_budget=0.03125"),
        ):
            self.assertEqual(low[low.index(flag) + 1], value)
        self.assertNotIn("--vae-tiling", low)
        custom = command(low_memory=True, max_vram=4, max_ram=1)
        self.assertEqual(custom[custom.index("--max-vram") + 1], "4")
        self.assertEqual(custom[custom.index("--max-ram") + 1], "1")
        with self.assertRaises(ValueError):
            command(low_memory=True, max_ram=0)

    def test_gguf_cli_does_not_import_torch(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from airdiffusers import GGUFPipeline, __main__; "
                    "assert 'torch' not in sys.modules"
                ),
            ],
            check=True,
        )

    def test_command(self):
        prompt = "fox's forest; $(test)"

        def fake(args, **kw):
            self.assertFalse(kw.get("shell", False))
            for flag, value in [
                ("-p", prompt),
                ("--seed", "42"),
                ("--steps", "6"),
                ("--sigmas", "minimax-h3-image"),
                ("--cfg-scale", "1.0"),
                ("--rng", "cpu"),
                ("-W", "2048"),
                ("-H", "2048"),
                ("--max-vram", "12"),
                ("--max-ram", "6"),
            ]:
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertTrue(
                args[args.index("--diffusion-model") + 1].endswith("Q8_0.gguf")
            )
            self.assertTrue(Path(args[args.index("-r") + 1]).is_file())
            im = Image.new("RGB", (2048, 2048))
            im.putpixel((0, 0), (0, 128, 255))
            im.save(args[args.index("-o") + 1])
            kw["stdout"].write(b"ok")
            return SimpleNamespace(returncode=0)

        log = self.root / "example.log"
        with (
            patch("airdiffusers.gguf.subprocess.run", side_effect=fake),
            GGUFPipeline.from_pretrained(
                self.root, sd_cli=sys.executable, max_ram=6, max_vram=12
            ) as pipe,
        ):
            result = pipe(
                prompt, seed=42, log_path=log, image=Image.new("RGB", (32, 32))
            )
        self.assertEqual(result.images[0].getpixel((0, 0)), (0, 128, 255))
        self.assertEqual(log.read_text(), "ok")

    def test_missing_components(self):
        (self.root / FILES[1][1]).unlink()
        with self.assertRaises(FileNotFoundError):
            GGUFPipeline.from_pretrained(self.root, sd_cli=sys.executable)

    def test_failed_process(self):
        pipe = GGUFPipeline.from_pretrained(self.root, sd_cli=sys.executable)
        with (
            patch(
                "airdiffusers.gguf.subprocess.run",
                return_value=SimpleNamespace(returncode=9),
            ),
            self.assertRaisesRegex(RuntimeError, "exit 9"),
        ):
            pipe("test")
