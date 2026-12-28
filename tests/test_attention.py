import os
import unittest

import torch
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageAttention,
    MiniMaxH3ImageRotaryPosEmbed,
)

from airdiffusers.attention import SlicedAttention


class AttentionTests(unittest.TestCase):
    @torch.no_grad()
    def test_partial_final_chunk(self):
        device = os.environ.get("AIRDIFFUSERS_DEVICE", "cpu")
        torch.manual_seed(43)
        attn = MiniMaxH3ImageAttention(64, 2, 32).eval().to(device)
        x = torch.randn(1, 29, 64, device=device)
        rope = MiniMaxH3ImageRotaryPosEmbed(4).to(device)(
            torch.randn(29, 3, device=device)
        )
        expected = attn(x, rope)
        attn.set_processor(SlicedAttention(8))
        torch.testing.assert_close(attn(x, rope), expected, atol=1e-5, rtol=1e-5)
