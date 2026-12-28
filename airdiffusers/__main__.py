"""Generate one image and report peak memory."""

import argparse
import json
import sys
import time

import torch
from PIL import Image

from .h3 import MODEL, AirPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument(
        "--model", default=MODEL, help="Hub id or local snapshot directory"
    )
    parser.add_argument("--revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16"
    )
    parser.add_argument("--query-chunk-size", type=int)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--max-prefetch-bytes", type=int)
    parser.add_argument("--compression", choices=["int4", "int8"])
    parser.add_argument("--compression-dir")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--min-generation-area", type=int, default=2048**2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image", action="append", help="Reference image, repeat for multiple inputs"
    )
    parser.add_argument("--output", default="output.png")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    images = [Image.open(p).convert("RGB") for p in args.image] if args.image else None
    with AirPipeline.from_pretrained(
        args.model,
        device=device,
        prefetch=args.prefetch,
        query_chunk_size=args.query_chunk_size,
        compression=args.compression,
        compression_dir=args.compression_dir,
        max_prefetch_bytes=args.max_prefetch_bytes,
        dtype=getattr(torch, args.dtype),
        cache_dir=args.cache_dir,
        revision=args.revision,
        local_files_only=args.offline,
    ) as pipe:
        start = time.monotonic()
        result = pipe(
            args.prompt,
            image=images,
            width=args.width,
            height=args.height,
            generator=torch.Generator().manual_seed(args.seed),
            min_generation_area=args.min_generation_area,
            output_type="pt",
        ).images
        if not torch.isfinite(result).all() or result.std() == 0:
            raise RuntimeError("The pipeline returned a non-finite or constant image")
        pixels = pipe.image_processor.pt_to_numpy(result)
        pipe.image_processor.numpy_to_pil(pixels)[0].save(args.output)
        peak = None
        if sys.platform in ("linux", "darwin"):
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "linux":
                peak *= 1024
        print(
            json.dumps(
                {
                    "seconds_after_load": round(time.monotonic() - start, 2),
                    "peak_process_rss_bytes": peak,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    "streamed_weight_bytes_excluding_vae": sum(
                        s.bytes for s in pipe.streams
                    ),
                    "streamed_module_calls": sum(s.loads for s in pipe.streams),
                    "output": args.output,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
