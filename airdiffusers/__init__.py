"""Lazy imports keep the external GGUF backend independent of the torch runtime."""


def __getattr__(name):
    if name == "DiskBlock":
        from .disk_block import DiskBlock

        return DiskBlock
    if name == "AirPipeline":
        from .h3 import AirPipeline

        return AirPipeline
    if name == "GGUFPipeline":
        from .gguf import GGUFPipeline

        return GGUFPipeline
    raise AttributeError(name)
