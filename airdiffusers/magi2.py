"""Text-to-video with the standalone MAGI-2-ComfyUI runner."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

QUANTIZATIONS = ("qtip2", "ternary", "lf-ternary")
TERNARY_MODEL = "lf_progressive/magi2_lf_non_moe_w6a8.safetensors"
MODELS = ("sand-ai/MAGI-2", "Alissonerdx/MAGI-2-ComfyUI")
BACKEND = "https://github.com/alisson-anjos/MAGI-2-ComfyUI.git"
COMMIT = "933c6e907f3ecfbf4e5faac0ecc0f362f9d53115"
GIB = 1024**3
ENCODER = "qwen3.5_27b_w4a8_int.safetensors"
AUDIO_SHA = "0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5"


DMD2_FILE = "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
DMD2_REVISION = "0600584bbf791d5372c2e45b8014d14acc8c8541"
DMD2_SHA = "585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091"


def _adapter(root, lora, offline):
    if lora != "dmd2":
        path = Path(lora).expanduser().resolve()
        if path.suffix != ".safetensors":
            raise ValueError("Use lora='dmd2' or a local MAGI-2 .safetensors file")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    path = root / DMD2_FILE
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        from huggingface_hub import hf_hub_download

        hf_hub_download(MODELS[1], DMD2_FILE, revision=DMD2_REVISION, local_dir=root)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DMD2_SHA:
            raise ValueError(f"Invalid DMD2 checksum. Remove {path} and retry.")
    return path


def _lora_runner(runner):
    """Expose the native LoRA loader without changing the cached base CLI."""
    source = runner.read_text()
    parser = '    ap.add_argument("--output", required=True)'
    sample = "    samples = pipeline.sample_latents("
    if source.count(parser) != 1 or source.count(sample) != 1:
        raise RuntimeError("Unexpected MAGI-2 LoRA runner source")
    source = source.replace(
        parser,
        parser
        + """
    ap.add_argument("--lora", required=True)
    ap.add_argument("--lora-strength", type=float, required=True)""",
    ).replace(
        sample,
        '    model_bundle["loras"] = [{"path": args.lora, "strength": args.lora_strength}]\n'
        + sample,
    )
    return _write_runner(runner, source, "lora")


def _ternary_runner(runner):
    """Select the compressed base plane and the W6A8 non-expert backbone."""
    source = runner.read_text()
    marker = "    samples = pipeline.sample_latents("
    if source.count(marker) != 1:
        raise RuntimeError("Unexpected MAGI-2 ternary runner source")
    source = source.replace(
        marker,
        """    model_bundle["progressive_experts_dir"] = unet_path.parent
    model_bundle["progressive_bpw"] = "1.60 bpw (Ternary 94GB, Fast)"
    print("[AirDiffusers] Ternary 1.60 bpw + W6A8", flush=True)
"""
        + marker,
    )
    return _write_runner(runner, source, "ternary")


def _write_runner(runner, source, label):
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    target = runner.with_name(f"cli_{label}_{digest}.py")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            script = Path(tmp) / target.name
            script.write_text(source)
            script.replace(target)
    return target


def _ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _align_qwen_hidden_state(target):
    # Transformers 5.27 counts the embedding as a hidden state. Request exactly
    # the index consumed by encode(), without retaining the other 64 states.
    path = target / "backend/qwen_w4a8.py"
    source = path.read_text()
    old = "output_hidden_states=[self.feature_layer],"
    new = "output_hidden_states=[-3],"
    if new in source and old not in source:
        return
    if source.count(old) != 1 or "result.hidden_states[-3]" not in source:
        raise RuntimeError(f"Unexpected MAGI-2 text encoder in {path}")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(source.replace(old, new))
    Path(f.name).replace(path)


def _backend(root, offline):
    target = root / ("magi2_" + COMMIT)
    if not target.exists():
        if offline:
            raise FileNotFoundError(target)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            git = ["git", "-C", tmp]
            subprocess.run([*git, "fetch", "--depth=1", BACKEND, COMMIT], check=True)
            subprocess.run([*git, "checkout", "--detach", COMMIT], check=True)
            Path(tmp).rename(target)
    runner = target / "cli_test.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)
    _align_qwen_hidden_state(target)
    return runner


def _manifest(ternary=False):
    manifest = json.loads(Path(__file__).with_name("magi2_files.json").read_text())
    if ternary:
        base = manifest[0]
        base["files"] = {
            name: size
            for name, size in base["files"].items()
            if not name.startswith("qtip_2bit_sharded/")
        }
        manifest.append(
            json.loads(Path(__file__).with_name("magi2_ternary.json").read_text())
        )
    return manifest


def _weights(root, offline, *, ternary=False):
    manifest = _manifest(ternary)
    missing = []
    for group in manifest:
        folder = root / group["folder"]
        for name, size in group["files"].items():
            path = folder / name
            if not path.is_file() or path.stat().st_size != size:
                if offline:
                    raise FileNotFoundError(
                        f"Missing or incomplete MAGI-2 asset: {path}"
                    )
                missing.append((group, folder, name, size))
    if missing:
        required = sum(item[-1] for item in missing) + 5 * GIB
        if shutil.disk_usage(root).free < required:
            raise OSError(
                f"MAGI-2 needs {required / GIB:.1f} GiB free in {root} including scratch space"
            )
        from huggingface_hub import hf_hub_download

        def fetch(item):
            group, folder, name, size = item
            path = folder / name
            hf_hub_download(
                group["repo"],
                name,
                revision=group["revision"],
                local_dir=folder,
                force_download=path.exists(),
            )
            if path.stat().st_size != size:
                raise OSError(f"Incomplete download: {path}")

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(fetch, missing))
    # The upstream audio decoder loads a pickled state dict.
    with (root / "ear_vae/pretrained_weight/ear_vae_44k.pyt").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != AUDIO_SHA:
            raise ValueError("Invalid EAR_VAE checkpoint checksum")


class MAGI2Pipeline:
    """Stream compressed QTIP or ternary experts. Cache sizes exclude working memory."""

    @classmethod
    def from_pretrained(
        cls,
        model=None,
        *,
        quantization="qtip2",
        lora=None,
        lora_strength=1.0,
        cache_dir=None,
        ram_cache_gb=0,
        vram_cache_gb=0,
        direct_io=False,
        low_memory=True,
        optimize_t4=False,
        local_files_only=False,
    ):
        if (
            model is not None and str(model) not in MODELS
        ) or quantization not in QUANTIZATIONS:
            raise ValueError("Use MAGI-2 with quantization='qtip2' or 'ternary'")
        ternary = quantization != "qtip2"
        if not math.isfinite(lora_strength) or lora_strength == 0:
            raise ValueError("lora_strength must be finite and nonzero")
        if lora is None and lora_strength != 1:
            raise ValueError("lora_strength requires lora")
        for value in (ram_cache_gb, vram_cache_gb):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Cache sizes must be finite and nonnegative")
        if optimize_t4 and direct_io:
            raise ValueError("T4 page reuse requires buffered reads")
        root = (
            Path(
                cache_dir
                or (
                    "~/.cache/airdiffusers/magi2-ternary"
                    if ternary
                    else "~/.cache/airdiffusers/magi2-qtip2"
                )
            )
            .expanduser()
            .resolve()
        )
        root.mkdir(parents=True, exist_ok=True)
        if (
            not local_files_only
            and not shutil.which("git")
            and not (root / ("magi2_" + COMMIT)).exists()
        ):
            raise RuntimeError("Install Git for the first MAGI-2 backend download")
        try:
            _ffmpeg()
        except ImportError as exc:
            raise RuntimeError("Install the airdiffusers[magi2] extra") from exc
        with FileLock(str(root / ".prepare.lock")):
            runner = _backend(root, local_files_only)
            if optimize_t4:
                import torch

                from .magi2_t4 import tuned_runner

                if (
                    not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (7, 5)
                ):
                    raise RuntimeError("optimize_t4 requires a CUDA SM75 device")
                runner = tuned_runner(runner, ternary=ternary)
            if ternary:
                runner = _ternary_runner(runner)
            adapter = None
            if lora is not None:
                adapter = _adapter(root, lora, local_files_only)
                runner = _lora_runner(runner)
            subprocess.run(
                [sys.executable, str(runner), "--help"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("MAGI-2 requires CUDA")
            _weights(root, local_files_only, ternary=ternary)
        return cls(
            root,
            runner,
            ram_cache_gb,
            vram_cache_gb,
            direct_io,
            low_memory,
            optimize_t4,
            adapter,
            lora_strength,
            lora == "dmd2",
            ternary=ternary,
        )

    def __init__(
        self,
        root,
        runner,
        ram,
        vram,
        direct_io,
        low_memory=True,
        optimize_t4=False,
        lora=None,
        lora_strength=1.0,
        dmd2=False,
        *,
        ternary=False,
    ):
        self.quantization = "ternary" if ternary else "qtip2"
        self.lora, self.lora_strength, self.dmd2 = lora, lora_strength, dmd2
        self.optimize_t4 = optimize_t4
        self.low_memory = low_memory
        self.root, self.runner = root, runner
        self.ram, self.vram, self.direct_io = ram, vram, direct_io

    def generate(
        self,
        prompt,
        *,
        output="video.mp4",
        width=640,
        height=352,
        duration=5,
        fps=12.5,
        steps=None,
        seed=42,
        reuse_experts=False,
        cache_prompt=False,
    ):
        """Generate one MP4 with sound and return its absolute path."""
        if steps is None:
            steps = (6 if width * height <= 640 * 352 else 8) if self.dmd2 else 16
        if (reuse_experts or cache_prompt) and not self.optimize_t4:
            raise ValueError("Expert or prompt reuse requires optimize_t4=True")
        if not prompt.strip():
            raise ValueError("A prompt is required")
        if any(
            type(n) is not int or n % 16 or not 64 <= n <= 2048 for n in (width, height)
        ):
            raise ValueError("Dimensions must be multiples of 16 between 64 and 2048")
        if (
            not 0 < duration <= 30
            or fps not in (12.5, 25)
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError(
                "Use 0 < duration <= 30, 12.5 or 25 fps and positive integer steps"
            )
        dst = Path(output).expanduser().resolve()
        if dst.suffix.lower() != ".mp4":
            raise ValueError("Use an .mp4 output path")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            tmp = Path(tmp)
            env = os.environ.copy()
            (tmp / "ffmpeg").symlink_to(_ffmpeg())
            env["PATH"] = str(tmp) + os.pathsep + env.get("PATH", "")
            cmd = [
                sys.executable,
                "-u",
                str(self.runner),
                "--unet",
                str(
                    self.root
                    / (
                        TERNARY_MODEL
                        if self.quantization == "ternary"
                        else "qtip_2bit_sharded"
                    )
                ),
                "--qwen-w4a8",
                str(self.root / ENCODER),
                "--video-decoder",
                str(self.root / "turbo_vae"),
                "--audio-decoder",
                str(self.root / "ear_vae"),
                "--prompt=" + prompt,
                "--width",
                str(width),
                "--height",
                str(height),
                "--seconds",
                str(duration),
                "--fps",
                str(fps),
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--ram-cache-gb",
                str(self.ram),
                "--vram-cache-gb",
                str(self.vram),
                "--output",
                str(tmp / "clip.mp4"),
            ]
            if self.lora is not None:
                cmd.extend(
                    [
                        "--lora",
                        str(self.lora),
                        "--lora-strength",
                        str(self.lora_strength),
                    ]
                )
            if self.low_memory:
                cmd.extend(
                    [
                        "--experts-per-batch",
                        "16",
                        "--token-chunk",
                        "512",
                        "--tile-size",
                        "256",
                    ]
                )
            if self.optimize_t4:
                # Limit allocator fragmentation in large T4 renders. Respect
                # explicit settings under both PyTorch allocator variable names.
                if (
                    width * height >= 1280 * 720
                    and "PYTORCH_CUDA_ALLOC_CONF" not in env
                ):
                    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
                # The OS can reclaim these pages. No pinned allocation is required.
                env["AIR_MAGI_CACHE_PROMPT"] = "1" if cache_prompt else "0"
                env["AIR_MAGI_TAIL_LAYERS"] = (
                    "0"
                    if self.quantization == "ternary"
                    else ("10" if reuse_experts else "11")
                )
                if reuse_experts:
                    from .magi2_t4 import REUSE

                    cmd.extend(["--cache-mode", REUSE])
            if not self.direct_io:
                cmd.append("--no-direct-io")
            if (
                self.quantization == "qtip2"
                and self.optimize_t4
                and self.ram == 0
                and sys.platform == "linux"
            ):
                from .magi2_t4 import run_with_page_reuse

                run_with_page_reuse(cmd, env, self.root / "qtip_2bit_sharded")
            else:
                subprocess.run(cmd, check=True, env=env)
            (tmp / "clip.mp4").replace(dst)
        return dst

    __call__ = generate
