"""MiniMax-H3 text to video, using a private ComfyUI checkout without a web server."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = "MiniMaxAI/MiniMax-H3"
VAE = "indhic-ai/MiniMax-H3-CrispVAE"
COMFY = "b1236404b5548be324833da7504bf4152eface82"
CRISP = "d5081eaeb163af01731e9fee29011d79420e901a"
WEIGHTS = {
    "diffusion_models": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "loras": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
    "vae": "minimax_h3_audio_vae_fp32.safetensors",
}
DECODER = "minimax_h3_crispvae_int8_convrot.safetensors"


FULL_WEIGHTS = {
    "diffusion_models": "minimax_h3_fl2va_bf16.safetensors",
    "text_encoders": "qwen3vl_32b_minimax_h3_bf16.safetensors",
    "vae": "minimax_h3_audio_vae_fp32.safetensors",
}
FULL_DECODER = "minimax_h3_video_vae_fp16.safetensors"


def _checkout(root, repo, revision):
    target = root / revision
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for args in (
                ["init", "-q"],
                ["fetch", "--depth=1", f"https://github.com/{repo}.git", revision],
                ["checkout", "-q", "--detach", revision],
            ):
                subprocess.run(["git", *args], cwd=tmp, check=True)
            Path(tmp).rename(target)
    return target


def prepare(root, *, full=False):
    from filelock import FileLock
    from huggingface_hub import hf_hub_download

    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(root / "prepare.lock")):
        comfy = _checkout(root, "Comfy-Org/ComfyUI", COMFY)
        if not full:
            _checkout(root, "dheeai/ComfyUI-H3-CrispVAE", CRISP)
        weights, decoder = (FULL_WEIGHTS, FULL_DECODER) if full else (WEIGHTS, DECODER)
        for folder, name in [*weights.items(), ("vae", decoder)]:
            if name == DECODER:
                repo, revision, filename = (
                    VAE,
                    "db47798e1662d5641d5e710ea6ddc5c0a911e111",
                    name,
                )
            else:
                repo, revision, filename = (
                    "Comfy-Org/MiniMax-H3",
                    "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
                    folder + "/" + name,
                )
            print("Preparing", name, flush=True)
            hf_hub_download(
                repo,
                filename,
                revision=revision,
                local_dir=comfy / "models" / ("vae" if name == DECODER else ""),
            )
    return comfy


class H3VideoPipeline:
    @classmethod
    def from_pretrained(cls, model=MODEL, *, quantization=None, cache_dir=None):
        if model not in (MODEL, VAE) or quantization not in (
            None,
            "int8",
            "int8_convrot",
            "bf16",
        ):
            raise ValueError("MiniMax-H3 video supports int8_convrot or bf16")
        full = quantization == "bf16"
        if full and model == VAE:
            raise ValueError("Use MiniMaxAI/MiniMax-H3 for BF16 with the stock decoder")
        root = (
            Path(cache_dir or "~/.cache/airdiffusers/h3-video").expanduser().resolve()
        )
        return cls(prepare(root, full=full), full=full)

    def __init__(self, backend, *, full=False):
        self.full = full
        self.backend = backend

    def generate(
        self,
        prompt,
        *,
        width=640,
        height=352,
        duration=15,
        seed=42,
        output="video.mp4",
        context_frames=None,
        save_latents=None,
        checkpoint_dir=None,
        sparse_attention=False,
    ):
        if sparse_attention and not self.full:
            raise ValueError("Sparse attention requires the full BF16 model")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A text prompt is required")
        if any(type(n) is not int or n % 32 or n < 32 for n in (width, height)):
            raise ValueError("Use positive multiples of 32 for width and height")
        if type(duration) is not int or not 1 <= duration <= 15:
            raise ValueError("Use 1 to 15 whole seconds")
        if context_frames is not None and (
            type(context_frames) is not int
            or context_frames < 56
            or context_frames % 17 != 5
        ):
            raise ValueError("Use context_frames=17*k+5, at least 56")
        output = Path(output).expanduser().resolve()
        if output.suffix.lower() != ".mp4":
            raise ValueError("Use an MP4 output path")
        output.parent.mkdir(parents=True, exist_ok=True)
        config = {
            "checkpoint_dir": str(Path(checkpoint_dir).expanduser().resolve())
            if checkpoint_dir
            else None,
            "backend": COMFY,
            "prompt": prompt,
            "width": width,
            "height": height,
            "frames": duration * 24,
            "seed": seed,
            "context": context_frames,
            "weights": FULL_WEIGHTS if self.full else WEIGHTS,
            "decoder": FULL_DECODER if self.full else DECODER,
            "crisp": None if self.full else CRISP,
            "latents": str(Path(save_latents).resolve()) if save_latents else None,
        }
        if sparse_attention:
            config["attention"] = "bf16_sparse_v1"
        if self.full:
            config["steps"] = 20
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            config["output"] = str(Path(tmp) / "video.mp4")
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).with_name("_h3_runner.py"))],
                cwd=self.backend,
                input=json.dumps(config),
                text=True,
                check=True,
            )
            os.replace(config["output"], output)
        return output
