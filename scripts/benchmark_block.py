"""Measure CUDA allocation for H3 block 0 with synthetic activations and real weights."""

import argparse
import json

import torch

from airdiffusers import AirPipeline
from airdiffusers.attention import SlicedAttention


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", help="Local MiniMax H3 Image snapshot")
    parser.add_argument("--tokens", type=int, default=4128)
    parser.add_argument("--rows", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(42)
    with AirPipeline.from_pretrained(args.snapshot, local_files_only=True) as pipe:
        dit = pipe.transformer
        block = dit.transformer_blocks[0]
        x = torch.randn(
            1, args.tokens, dit.config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        temb = torch.randn(1, dit.config.time_embed_dim, device="cuda")
        indices = torch.zeros(args.tokens, device="cuda", dtype=torch.long)
        rope = dit.rope(torch.randn(args.tokens, 3, device="cuda"))

        def measure():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            out = block(x, temb, indices, rope).cpu()
            if not torch.isfinite(out).all():
                raise RuntimeError("Non-finite block output")
            return out, torch.cuda.max_memory_allocated()

        baseline, native_peak = measure()
        block.attn.set_processor(SlicedAttention(args.rows))
        sliced, sliced_peak = measure()
        delta = (sliced.float() - baseline.float()).norm() / baseline.float().norm()
        print(
            json.dumps(
                {
                    "tokens": args.tokens,
                    "query_chunk_size": args.rows,
                    "native_peak_bytes": native_peak,
                    "sliced_peak_bytes": sliced_peak,
                    "relative_l2_error": delta.item(),
                },
                indent=2,
            )
        )
        if delta > 0.01:
            raise RuntimeError("Relative error exceeds 1%")


if __name__ == "__main__":
    main()
