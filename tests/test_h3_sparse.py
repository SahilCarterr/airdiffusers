"""Numerical checks for the optional H3 block-sparse kernel."""

import importlib.util
import unittest

import torch

from airdiffusers.h3_video import H3VideoPipeline


class SparseVideoTests(unittest.TestCase):
    def test_requires_full_model(self):
        with self.assertRaisesRegex(ValueError, "full BF16"):
            H3VideoPipeline(None).generate("tiger", sparse_attention=True)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and importlib.util.find_spec("triton"),
        "requires CUDA BF16 and Triton",
    )
    def test_kernel_against_masked_attention(self):
        from airdiffusers._h3_sparse import selected_attention

        generator = torch.Generator(device="cuda").manual_seed(42)
        for n in (2048, 2115):
            q, k, v = (
                torch.randn(
                    1,
                    n,
                    3,
                    3,
                    128,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            out = selected_attention(q, k, v, 175)

            def pool(t):
                return torch.stack(
                    [x.mean(dim=1) for x in t[0].split(128, dim=1)], dim=1
                )

            scores = torch.bmm(pool(q), pool(k).transpose(1, 2))
            scores[:, :, :2] = torch.inf
            scores.diagonal(dim1=1, dim2=2).fill_(torch.inf)
            ids = scores.topk(4, dim=-1, sorted=False).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
            mask[:, :2] = True
            mask = mask.repeat_interleave(128, dim=-1).repeat_interleave(128, dim=-2)[
                :, :n, :n
            ]
            ref = (
                torch.nn.functional.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=mask[None]
                )
                .transpose(1, 2)
                .reshape_as(out)
            )
            self.assertLess(float((out - ref).norm() / ref.norm()), 0.01)
