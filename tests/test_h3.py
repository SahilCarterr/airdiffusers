import os
import tempfile
import unittest
from pathlib import Path

import torch
from diffusers import MiniMaxH3ImageTransformer2DModel
from safetensors.torch import save_file

from airdiffusers import DiskBlock


class StreamingTests(unittest.TestCase):
    @torch.inference_mode()
    def test_six_heads(self):
        torch.manual_seed(7)
        model = MiniMaxH3ImageTransformer2DModel(
            num_attention_heads=2, attention_head_dim=32, hidden_size=64,
            num_layers=3, num_refiner_layers=1, ffn_dim=128, in_channels=4,
            text_dim=32, freq_dim=32, time_embed_hidden_dim=64,
            time_embed_dim=32, rope_freq_dim=4,
        ).eval()
        inputs = dict(
            hidden_states=torch.randn(1, 4, 16),
            encoder_hidden_states=torch.randn(1, 2, 32),
            timestep_indices=torch.tensor([0, 0, 1, 1, 1, 1]),
            token_tags=torch.tensor([1, 1, 0, 0, 0, 0]),
            position_ids=torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                                       [2, 0, 1], [2, 1, 0], [2, 1, 1]]),
            image_indices=torch.arange(2, 6),
            text_indices=torch.arange(2),
        )

        def predict(step):
            return model(**inputs, timestep=torch.tensor([0., 1 - step / 6], device=device),
                         pdd_step_index=step).sample

        device = os.environ.get("AIRDIFFUSERS_DEVICE", "cpu")
        model.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        expected = [predict(i) for i in range(6)]
        with tempfile.TemporaryDirectory() as folder:
            for i, block in enumerate(model.transformer_blocks):
                path = Path(folder) / f"{i}.safetensors"
                save_file(block.state_dict(), str(path))
                model.transformer_blocks[i] = DiskBlock(block.to("meta"), path, device)

            for i, reference in enumerate(expected):
                torch.testing.assert_close(predict(i), reference, atol=0, rtol=0)
                self.assertTrue(all(p.is_meta for p in model.transformer_blocks.parameters()))

    def test_rejects_resident_weights(self):
        with self.assertRaises(ValueError):
            DiskBlock(torch.nn.Linear(2, 2), Path("unused"))
