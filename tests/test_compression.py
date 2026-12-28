import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from airdiffusers.compression import Compressed
from airdiffusers.stream import Shards, Stream


class CompressionTests(unittest.TestCase):
    @torch.no_grad()
    def test_roundtrip(self):
        target = os.environ.get("AIRDIFFUSERS_DEVICE", "cpu")
        torch.manual_seed(8)
        for bits in (4, 8):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                model = torch.nn.Sequential(
                    torch.nn.Linear(128, 128), torch.nn.Linear(128, 128)
                )
                model[0].weight[0].zero_()
                x = torch.randn(4, 128)
                expected = model(x)
                save_file(model.state_dict(), root / "model.safetensors")
                source = Shards(root)
                cache = Compressed(source, root / "cache", bits)
                stream = Stream(model.to("meta"), ["0", "1"], cache, target, True)
                self.addCleanup(stream.close)
                y = model(x.to(target)).cpu()
                self.assertLess(
                    (y - expected).norm() / expected.norm(), 0.21 if bits == 4 else 0.02
                )
                self.assertLess(stream.bytes, 2 * 128**2 * 2)
                with patch.object(source, "read", side_effect=AssertionError):
                    torch.testing.assert_close(y, model(x.to(target)).cpu())
                self.assertTrue(all(p.is_meta for p in model.parameters()))
