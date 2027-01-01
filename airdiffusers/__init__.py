"""Lazy imports keep the external GGUF backend independent of the torch runtime."""


def __getattr__(name):
    if name == "MAGI2Pipeline":
        from .magi2 import MAGI2Pipeline

        return MAGI2Pipeline
    if name == "DiskBlock":
        from .disk_block import DiskBlock

        return DiskBlock
    if name == "GGUFPipeline":
        from .gguf import GGUFPipeline

        return GGUFPipeline
    raise AttributeError(name)


class AirPipeline:
    """Select a pipeline without eagerly importing torch."""

    @staticmethod
    def from_pretrained(model=None, *, quantization=None, **options):
        from .h3_video import MODEL as VIDEO_MODEL
        from .h3_video import VAE, H3VideoPipeline

        if str(model) in (VIDEO_MODEL, VAE):
            return H3VideoPipeline.from_pretrained(
                model, quantization=quantization, **options
            )

        from .magi2 import MODELS, QUANTIZATIONS, MAGI2Pipeline

        if str(model) in MODELS or (model is None and quantization in QUANTIZATIONS):
            return MAGI2Pipeline.from_pretrained(
                model,
                quantization="qtip2" if quantization is None else quantization,
                **options,
            )

        from .gguf import MODEL, GGUFPipeline

        if str(model) == MODEL or quantization is not None:
            return GGUFPipeline.from_pretrained(
                MODEL if model is None else model,
                quantization="Q8_0" if quantization is None else quantization,
                **options,
            )

        from .h3 import AirPipeline as DiffusersPipeline

        if model is None:
            return DiffusersPipeline.from_pretrained(**options)
        return DiffusersPipeline.from_pretrained(model, **options)
