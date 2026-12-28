import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from airdiffusers import AirPipeline
from airdiffusers.gguf import FILES, TRANSFORMERS


class PromptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / TRANSFORMERS["UD-Q4_K_XL"]).touch()
        for _, name, _ in FILES[1:]:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.pipe = AirPipeline.from_pretrained(
            self.root,
            quantization="UD-Q4_K_XL",
            sd_cli=sys.executable,
            cache_prompt=True,
            low_memory=True,
            reuse_cache=False,
        )

    @staticmethod
    def engine(cmd, **kwargs):
        if kwargs["cwd"]:
            folder = Path(kwargs["cwd"])
            script = (folder / "h3.dgl").read_text()
            if "encode_prompt" in script:
                (folder / "cross.npy").write_bytes(b"cross")
                (folder / "tags.npy").write_bytes(b"tokens")
            else:
                if (folder / "cross.npy").read_bytes() != b"cross" or (
                    folder / "tags.npy"
                ).read_bytes() != b"tokens":
                    raise RuntimeError("Bad prompt tensors")
            width, height = (
                int(next(s for s in cmd if s.startswith(k + "=")).split("=")[1])
                for k in ("width", "height")
            )
            output = folder / "image.png"
        else:
            width = height = 32
            output = cmd[cmd.index("-o") + 1]
        image = Image.new("RGB", (width, height))
        image.putpixel((0, 0), (1, 2, 3))
        image.save(output)
        return SimpleNamespace(returncode=0)

    def test_seed_reuse_and_invalidation(self):
        prompt = 'fox "}; literal = true'
        with patch("airdiffusers.gguf.subprocess.run", side_effect=self.engine) as run:

            def call(text=prompt, width=32, **kwargs):
                return self.pipe(
                    text, width=width, height=32, **kwargs
                ).prompt_cache_hit

            self.assertFalse(call())
            self.assertIn("prompt=" + prompt, run.call_args.args[0])
            self.assertTrue(call(seed=99))
            self.assertIn("seed=99", run.call_args.args[0])
            self.assertNotIn("prompt=" + prompt, run.call_args.args[0])
            self.assertFalse(call("other"))
            self.assertFalse(call())
            self.assertFalse(call(width=64))
            self.assertFalse(call(image=Image.new("RGB", (32, 32))))
            self.assertIn("-r", run.call_args.args[0])
            self.pipe.clear_prompt_cache()
            self.assertFalse(call(width=64))
            with self.pipe:
                self.assertTrue(call(width=64))
            self.assertIsNone(self.pipe.prompt_cache.entry)

    def test_failed_call_does_not_cache(self):
        with (
            patch(
                "airdiffusers.gguf.subprocess.run",
                return_value=SimpleNamespace(returncode=1),
            ),
            self.assertRaises(RuntimeError),
        ):
            self.pipe("bad")
        self.assertIsNone(self.pipe.prompt_cache.entry)

    def test_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "low_memory"):
            AirPipeline.from_pretrained(quantization="UD-Q4_K_XL", cache_prompt=True)
