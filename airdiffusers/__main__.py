"""Generate one image and report peak memory."""

import argparse
import json
import sys
import time

from PIL import Image

from . import gguf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--backend", choices=["diffusers", "gguf"], default="diffusers")
    parser.add_argument("--quantization", choices=gguf.TRANSFORMERS)
    parser.add_argument("--model", help="Hub id or local checkpoint directory")
    parser.add_argument("--sd-cli", help="stable-diffusion.cpp executable for GGUF")
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="GGUF segmented execution with smaller weight and attention budgets",
    )
    parser.add_argument(
        "--no-reuse-cache",
        action="store_true",
        help="Disable Linux GGUF file cache reuse",
    )
    parser.add_argument("--max-vram", type=float, help="GGUF GPU memory budget in GiB")
    parser.add_argument("--max-ram", type=float, help="GGUF host weight budget in GiB")
    parser.add_argument("--log-path", help="Save the sd-cli output log")
    parser.add_argument("--revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", help="Diffusers execution device")
    parser.add_argument("--dtype", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--query-chunk-size", type=int)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--max-prefetch-bytes", type=int)
    parser.add_argument("--compression", choices=["int4", "int8"])
    parser.add_argument("--compression-dir")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--min-generation-area", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image", action="append", help="Reference image, repeat for multiple inputs"
    )
    parser.add_argument("--output", default="output.png")
    args = parser.parse_args()
    images = [Image.open(p).convert("RGB") for p in args.image] if args.image else None
    if args.backend == "gguf":
        if (
            any(
                value is not None
                for value in (
                    args.query_chunk_size,
                    args.dtype,
                    args.device,
                    args.max_prefetch_bytes,
                    args.compression,
                    args.compression_dir,
                    args.revision,
                    args.min_generation_area,
                )
            )
            or args.prefetch
        ):
            parser.error(
                "Diffusers-specific flags cannot be combined with --backend gguf"
            )
        with gguf.GGUFPipeline.from_pretrained(
            args.model or gguf.MODEL,
            sd_cli=args.sd_cli,
            quantization=args.quantization or "Q8_0",
            max_vram=args.max_vram,
            max_ram=args.max_ram,
            reuse_cache=not args.no_reuse_cache,
            low_memory=args.low_memory,
            cache_dir=args.cache_dir,
            local_files_only=args.offline,
        ) as pipe:
            result = pipe(
                args.prompt,
                image=images,
                width=args.width,
                height=args.height,
                seed=args.seed,
                log_path=args.log_path,
            )
            result.images[0].save(args.output)
            print(
                json.dumps(
                    {
                        "backend": "gguf",
                        "quantization": pipe.quantization,
                        "seconds_including_model_load": result.seconds,
                        "output": args.output,
                    },
                    indent=2,
                )
            )
        return
    if (
        args.low_memory
        or args.no_reuse_cache
        or args.quantization
        or any(
            v is not None
            for v in (args.max_ram, args.max_vram, args.sd_cli, args.log_path)
        )
    ):
        parser.error("GGUF flags require --backend gguf")
    import torch

    from .h3 import MODEL, AirPipeline

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with AirPipeline.from_pretrained(
        args.model or MODEL,
        device=device,
        prefetch=args.prefetch,
        query_chunk_size=args.query_chunk_size,
        compression=args.compression,
        compression_dir=args.compression_dir,
        max_prefetch_bytes=args.max_prefetch_bytes,
        dtype=getattr(torch, args.dtype or "bfloat16"),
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
            min_generation_area=2048**2
            if args.min_generation_area is None
            else args.min_generation_area,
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
