import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from airdiffusers.stream import Shards, Stream


class StreamTests(unittest.TestCase):
    def test_split_block_and_exception_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Linear(5, 1))
            x = torch.randn(4, 3)
            expected = model(x).detach()
            files = {}
            for name, value in model.state_dict().items():
                files[name] = f"{name}.safetensors"
                save_file({name: value}, root / files[name])
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": files})
            )
            model.to("meta")
            stream = Stream(model, ["0", "1"], Shards(root), "cpu", prefetch=True)
            self.addCleanup(stream.close)
            with self.assertRaises(RuntimeError):
                model(torch.randn(4, 4))
            stream.drain()
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            with torch.no_grad():
                for _ in range(2):
                    torch.testing.assert_close(model(x), expected)
                    self.assertTrue(all(p.is_meta for p in model.parameters()))

    def test_rejects_external_shard_path(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "../outside.safetensors"}})
            )
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                Shards(folder)
