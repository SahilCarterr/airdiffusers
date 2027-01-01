"""Replay saved predictions through the pinned deterministic RES multistep sampler."""

import hashlib
import json
import os
import tempfile
from functools import wraps
from pathlib import Path


def fingerprint(config, sigmas):
    settings = {
        k: v
        for k, v in config.items()
        if k not in {"output", "latents", "checkpoint_dir"}
    }
    settings.update(version=1, sampler="res_multistep", sigmas=sigmas.tolist())
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def digest(tensor):
    import torch

    return hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()


def save(path, tensor, metadata):
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        save_file({"prediction": tensor}, pending, metadata=metadata)
        os.replace(pending, path)


def load(path, expected):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(
                f"Incompatible H3 checkpoint {path}. Use a fresh checkpoint_dir."
            )
        tensor = f.get_tensor("prediction")
        if digest(tensor) != meta.get("sha256") or not tensor.isfinite().all():
            raise ValueError(f"Damaged H3 checkpoint {path}")
        return tensor, meta["sha256"]


class Predictions:
    def __init__(self, model, directory, signature):
        self.inner_model = model.inner_model
        self.model = model
        self.directory = directory
        self.signature = signature
        self.previous = signature
        self.step = 0

    def __call__(self, x, sigma, **kwargs):
        self.step += 1
        path = self.directory / f"step-{self.step}.safetensors"
        meta = {
            "run": self.signature,
            "step": str(self.step),
            "previous": self.previous,
        }
        if path.exists():
            prediction, self.previous = load(path, meta)
            if prediction.shape != x.shape:
                raise ValueError("Incompatible checkpoint shape")
            print("Replaying", path.name, flush=True)
            return prediction.to(x.device)
        result = self.model(x, sigma, **kwargs)
        cpu = result.detach().cpu().contiguous()
        if not cpu.isfinite().all():
            raise ValueError("Non-finite H3 prediction")
        self.previous = digest(cpu)
        save(path, cpu, {**meta, "sha256": self.previous})
        print(f"Checkpoint {path.name} {self.previous}", flush=True)
        return result


def checkpointed(sample, config):
    """Keep the original schedule and rebuild solver history without rerunning the DiT."""

    @wraps(sample)
    def run(model, x, sigmas, **kwargs):
        from filelock import FileLock

        directory = Path(config["checkpoint_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / "run.lock"), timeout=0):
            files = list(directory.glob("step-*.safetensors"))
            if len(files) >= len(sigmas) or any(
                not (directory / f"step-{i}.safetensors").is_file()
                for i in range(1, len(files) + 1)
            ):
                raise ValueError("Restore consecutive checkpoints starting with step 1")
            proxy = Predictions(model, directory, fingerprint(config, sigmas))
            return sample(proxy, x, sigmas, **kwargs)

    return run
