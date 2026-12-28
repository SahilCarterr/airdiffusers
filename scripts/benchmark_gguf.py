"""Measure one GGUF call on Linux with pynvml and psutil. Use a single visible GPU."""

import argparse
import csv
import json
import resource
import threading
import time
from pathlib import Path

import psutil
import pynvml as nv

from airdiffusers import AirPipeline
from airdiffusers.gguf import MODEL, TRANSFORMERS


def storage_read_bytes():
    # Linux reports ru_inblock in 512-byte units. Include the cache worker
    # (parent process) and reaped engine, excluding earlier setup and priming.
    return 512 * sum(
        resource.getrusage(who).ru_inblock
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--folder", default=MODEL)
    parser.add_argument("--sd-cli")
    parser.add_argument("--quantization", choices=TRANSFORMERS, default="Q8_0")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument(
        "--no-reuse-cache",
        action="store_true",
        help="Disable Linux GGUF file cache reuse",
    )
    parser.add_argument(
        "--cache-prompt",
        action="store_true",
        help="Prime the Q4 text cache, then measure a second generation",
    )
    parser.add_argument("--max-vram", type=float)
    parser.add_argument("--max-ram", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=2048)
    args = parser.parse_args()
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    pipe = AirPipeline.from_pretrained(
        args.folder,
        quantization=args.quantization,
        sd_cli=args.sd_cli,
        reuse_cache=not args.no_reuse_cache,
        cache_prompt=args.cache_prompt,
        low_memory=args.low_memory,
        max_vram=args.max_vram,
        max_ram=args.max_ram,
    )
    if args.cache_prompt:
        first = pipe(
            args.prompt,
            width=args.size,
            height=args.size,
            seed=args.seed,
            log_path=out / "first.log",
        )
        first.images[0].save(out / "first.png")
        first_seconds = first.seconds
        del first
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    host = psutil.Process()
    done = threading.Event()
    start = time.monotonic()
    peaks = {
        "device_vram_bytes": 0,
        "engine_vram_bytes": 0,
        "engine_rss_bytes": 0,
        "combined_rss_bytes": 0,
    }

    def monitor():
        with (out / "usage.csv").open("w") as log:
            writer = csv.writer(log)
            writer.writerow(["seconds", *peaks, "gpu_utilization_percent"])
            while True:
                children = host.children()
                pids = {p.pid for p in children}
                rss = 0
                for child in children:
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                used = sum(
                    p.usedGpuMemory or 0
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                    if p.pid in pids
                )
                values = [
                    nv.nvmlDeviceGetMemoryInfo(gpu).used,
                    used,
                    rss,
                    rss + host.memory_info().rss,
                ]
                writer.writerow(
                    [
                        round(time.monotonic() - start, 3),
                        *values,
                        nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
                    ]
                )
                log.flush()
                for key, value in zip(peaks, values):
                    peaks[key] = max(peaks[key], value)
                if done.wait(0.25):
                    break

    settings = {
        **vars(args),
        "gpu": nv.nvmlDeviceGetName(gpu),
        "engine_args": pipe.command,
    }
    if args.cache_prompt:
        settings["base_engine_args"] = settings.pop("engine_args")
        settings["execution"] = "DGL text-to-image with one priming call"
    (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
    thread = threading.Thread(target=monitor)
    before_reads = storage_read_bytes()
    thread.start()
    try:
        result = pipe(
            args.prompt,
            width=args.size,
            height=args.size,
            seed=args.seed,
            log_path=out / "sd.log",
        )
    finally:
        done.set()
        thread.join()
        nv.nvmlShutdown()
    read_bytes = storage_read_bytes() - before_reads
    filename = "fox-q8.png" if args.quantization == "Q8_0" else "fox-ud-q4_k_xl.png"
    result.images[0].save(out / filename)
    metrics = {
        "storage_read_bytes": read_bytes,
        "seconds_including_model_load": result.seconds,
        "engine_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        * 1024,
        "sampled_peaks": peaks,
    }
    if args.cache_prompt:
        # RUSAGE_CHILDREN includes the priming call. Use samples for the repeat.
        metrics["both_calls_peak_rss_bytes"] = metrics.pop("engine_peak_rss_bytes")
        metrics["first_seconds"] = first_seconds
        metrics["prompt_cache_hit"] = result.prompt_cache_hit
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
