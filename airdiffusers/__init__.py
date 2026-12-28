"""Inference-only streaming primitives."""

from pathlib import Path

import torch
from safetensors.torch import load_file


class DiskBlock(torch.nn.Module):
    """Run a stateless meta block with one local Safetensors file per call.

    The caller must serialize calls and place inputs on the target device.
    """

    def __init__(self, block: torch.nn.Module, path: Path, device="cpu"):
        super().__init__()
        if any(t.device.type != "meta" for t in block.state_dict().values()):
            raise ValueError("Construct the block on the meta device")
        self.block = block
        self.path = Path(path)
        self.device = str(device)
        self.eval()

    @torch.inference_mode()
    def forward(self, *args, **kwargs):
        weights = load_file(str(self.path), device=self.device)
        return torch.func.functional_call(
            self.block, weights, args, kwargs, strict=True
        )


def __getattr__(name):
    if name == "AirPipeline":
        from .h3 import AirPipeline

        return AirPipeline
    if name == "GGUFPipeline":
        from .gguf import GGUFPipeline

        return GGUFPipeline
    raise AttributeError(name)
