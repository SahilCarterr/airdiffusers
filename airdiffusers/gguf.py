"""MiniMax H3 Image GGUF inference via stable-diffusion.cpp."""

import math
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from .conditioning import PromptCache
from .engine import engine_env, resolve_engine
from .page_cache import reuse_pages

MODEL = "unsloth/MiniMax-H3-Image-GGUF"
TRANSFORMERS = {
    "Q8_0": "minimax_h3_image_pruned-Q8_0.gguf",
    "UD-Q4_K_XL": "minimax_h3_image_pruned-UD-Q4_K_XL.gguf",
}
# Distinct repositories. In particular the VAE is the original release VAE.
FILES = (
    (
        MODEL,
        TRANSFORMERS["Q8_0"],
        "0d25c7349e007529691bbc0f4426b579fce7de01",
    ),
    (
        "unsloth/MiniMax-H3-GGUF",
        "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "babc040eff0084465460ead58fdb8ec44296f8dd",
    ),
    (
        "MiniMaxAI/MiniMax-H3-Image",
        "vae/diffusion_pytorch_model.safetensors",
        "8ced60068623def5b74b4d10558117cb61d6482d",
    ),
)


class GGUFPipeline:
    """One sd-cli process per request. Models stay in the local file cache."""

    @classmethod
    def from_pretrained(
        cls,
        model=MODEL,
        *,
        quantization="Q8_0",
        sd_cli=None,
        cache_dir=None,
        local_files_only=False,
        low_memory=False,
        reuse_cache=True,
        cache_prompt=False,
        max_vram=None,
        max_ram=None,
    ):
        if quantization not in TRANSFORMERS:
            raise ValueError(f"Choose a GGUF quantization from {tuple(TRANSFORMERS)}")
        if cache_prompt and (not low_memory or quantization != "UD-Q4_K_XL"):
            raise ValueError("cache_prompt requires UD-Q4_K_XL and low_memory=True")
        files = ((MODEL, TRANSFORMERS[quantization], FILES[0][2]), *FILES[1:])
        if low_memory:
            gpu, host = (1.5, 0.25) if quantization == "UD-Q4_K_XL" else (2.5, 0.5)
            max_vram = gpu if max_vram is None else max_vram
            max_ram = host if max_ram is None else max_ram
        for value in (max_ram, max_vram):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("RAM and VRAM budgets must be positive GiB values")
        remote = str(model) == MODEL
        if not remote:
            paths = [Path(model) / name for _, name, _ in files]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)

        binary = resolve_engine(sd_cli, local_files_only)
        if remote:
            from huggingface_hub import hf_hub_download

            def download(component):
                repo, name, revision = component
                return Path(
                    hf_hub_download(
                        repo,
                        filename=name,
                        revision=revision,
                        local_files_only=local_files_only,
                        cache_dir=cache_dir,
                    )
                )

            with ThreadPoolExecutor(max_workers=len(files)) as pool:
                paths = list(pool.map(download, files))
        pipe = cls()
        pipe.quantization = quantization
        pipe.prompt_cache = PromptCache() if cache_prompt else None
        pipe.transformer_path = paths[0].absolute()
        pipe.reuse_cache = reuse_cache and low_memory and quantization == "UD-Q4_K_XL"
        pipe.command = [
            str(Path(binary).absolute()),
            "--diffusion-model",
            str(pipe.transformer_path),
            "--llm",
            str(paths[1].absolute()),
            "--vae",
            str(paths[2].absolute()),
            *(["--params-backend", "disk"] if low_memory else ["--mmap"]),
            "--steps",
            "6",
            "--cfg-scale",
            "1.0",
            "--sampling-method",
            "euler",
            "--sigmas",
            "minimax-h3-image",
            "--rng",
            "cpu",
        ]
        if low_memory:
            # H3 groups heads by the size of one FP32 Q/K tensor, in GiB.
            pipe.command.extend(
                [
                    "--segmented-compute",
                    "on",
                    "--model-args",
                    "minimax_h3_attn_chunk_budget=0.03125",
                ]
            )
        for flag, limit in (("--max-vram", max_vram), ("--max-ram", max_ram)):
            if limit is not None:
                pipe.command.extend([flag, str(limit)])
        return pipe

    def __call__(
        self, prompt, *, width=2048, height=2048, seed=42, image=None, log_path=None
    ):
        if (
            not prompt.strip()
            or seed < 0
            or any(v <= 0 or v % 32 for v in (width, height))
        ):
            raise ValueError(
                "Provide a prompt, nonnegative seed and dimensions divisible by 32"
            )
        with tempfile.TemporaryDirectory(prefix="air-h3-") as folder:
            output = Path(folder) / "image.png"
            cmd = self.command + [
                "-W",
                str(width),
                "-H",
                str(height),
                "--seed",
                str(seed),
                "-p",
                prompt,
                "-o",
                str(output),
            ]
            if image is not None:
                refs = image if isinstance(image, (list, tuple)) else [image]
                for i, ref in enumerate(refs):
                    path = Path(folder) / f"reference-{i}.png"
                    ref.convert("RGB").save(path)
                    cmd.extend(["-r", str(path)])
            cache = self.prompt_cache if image is None else None
            hit = False
            if cache is not None:
                cmd, key, hit = cache.prepare(
                    self.command, Path(folder), prompt, width, height, seed
                )
            log = Path(log_path) if log_path else Path(folder) / "sd.log"
            with (
                log.open("wb") as stream,
                reuse_pages(self.transformer_path, log, self.reuse_cache),
            ):
                start = time.monotonic()
                result = subprocess.run(
                    cmd,
                    env=engine_env(cmd[0]),
                    cwd=folder if cache is not None else None,
                    check=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                elapsed = time.monotonic() - start
            if result.returncode or not output.is_file():
                tail = log.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"sd-cli failed (exit {result.returncode})\n{tail}")
            with Image.open(output) as im:
                if im.size != (width, height):
                    raise RuntimeError(f"Unexpected image size {im.size}")
                rgb = im.convert("RGB")
                if all(lo == hi for lo, hi in rgb.getextrema()):
                    raise RuntimeError("sd-cli produced a constant image")
            if cache is not None and not hit:
                cache.remember(Path(folder), key)
            return SimpleNamespace(images=[rgb], seconds=elapsed, prompt_cache_hit=hit)

    def clear_prompt_cache(self):
        if self.prompt_cache is not None:
            self.prompt_cache.entry = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.clear_prompt_cache()
