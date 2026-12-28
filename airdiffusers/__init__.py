"""Lazy imports keep the external GGUF backend independent of the torch runtime."""


def __getattr__(name):
    if name == "DiskBlock":
        from .disk_block import DiskBlock

        return DiskBlock
    if name == "GGUFPipeline":
        from .gguf import GGUFPipeline

        return GGUFPipeline
    raise AttributeError(name)


class AirPipeline:
    """Choose the H3 pipeline without importing torch for GGUF users."""

    @staticmethod
    def from_pretrained(model=None, *, quantization=None, **options):
        from .gguf import MODEL, GGUFPipeline

        if quantization is not None and quantization != "Q8_0":
            raise ValueError("The supported GGUF quantization is Q8_0")
        if str(model) == MODEL or quantization == "Q8_0":
            return GGUFPipeline.from_pretrained(
                MODEL if model is None else model, **options
            )

        from .h3 import AirPipeline as DiffusersPipeline

        if model is None:
            return DiffusersPipeline.from_pretrained(**options)
        return DiffusersPipeline.from_pretrained(model, **options)
