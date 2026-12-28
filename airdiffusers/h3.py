"""Low-memory MiniMax H3 Image using the upstream Diffusers modular pipeline."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import (
    MiniMaxH3ImageModularPipeline,
)
from huggingface_hub import snapshot_download
from transformers import Qwen3VLConfig, Qwen3VLModel

from .attention import SlicedAttention
from .compression import Compressed
from .stream import MmapEmbedding, Shards, Stream

MODEL = "MiniMaxAI/MiniMax-H3-Image"
FILES = [
    "modular_model_index.json",
    "processor/*",
    "tokenizer/*",
    "scheduler/*",
    "text_encoder/*",
    "transformer_diffusers/*",
    "vae_diffusers/*",
]


class Conditioner(Qwen3VLModel):
    """Only produce the pre-normalization hidden state used by H3."""

    def forward(self, *args, **kwargs):
        kwargs["output_hidden_states"] = False
        result = super().forward(*args, **kwargs)
        depth = len(self.language_model.layers)
        return SimpleNamespace(
            hidden_states=(None,) * depth + (result.last_hidden_state,)
        )


class TextEncoder(torch.nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        if config.text_config.num_hidden_layers <= depth:
            raise ValueError("Checkpoint does not contain the H3 conditioning layer")
        self.config = config
        self.model = Conditioner(config)
        lm = self.model.language_model
        lm.layers = lm.layers[:depth]
        lm.norm = torch.nn.Identity()

    @property
    def dtype(self):
        return self.model.language_model.embed_tokens.weight.dtype


class TiledVAE(AutoencoderKLMiniMaxH3Image):
    """Keep weights across overlapping tiles, release at the end of the phase."""

    @contextmanager
    def _phase(self, names):
        keys = [k for k, _ in self.named_parameters() if k.startswith(names)]
        originals = {}
        try:
            for key, tensor in self.source.read(keys).items():
                parent, _, attr = key.rpartition(".")
                module = self.get_submodule(parent)
                original = getattr(module, attr)
                if original.shape != tensor.shape:
                    raise ValueError(f"VAE shape mismatch for {key}")
                originals[key] = (module, attr, original)
                value = tensor.to(self.target, original.dtype)
                setattr(module, attr, torch.nn.Parameter(value, False))
            yield
        finally:
            for module, attr, param in originals.values():
                setattr(module, attr, param)

    def decode(self, *args, **kwargs):
        with self._phase(("decoder.", "post_quant_conv.")):
            return super().decode(*args, **kwargs)

    def encode(self, *args, **kwargs):
        with self._phase(("encoder.", "quant_conv.")):
            return super().encode(*args, **kwargs)


def _prepare(model, device):
    model.eval().requires_grad_(False)
    for module in model.modules():
        for key, buf in module.named_buffers(recurse=False):
            setattr(module, key, buf.to(device))


class AirPipeline(MiniMaxH3ImageModularPipeline):
    """Single-request inference. Use as a context manager to close workers."""

    @property
    def _execution_device(self):
        return self.target

    @classmethod
    def from_pretrained(
        cls,
        model=MODEL,
        *,
        device="cuda",
        prefetch=False,
        cache_dir=None,
        query_chunk_size=None,
        compression=None,
        compression_dir=None,
        max_prefetch_bytes=None,
        revision=None,
        local_files_only=False,
        dtype=torch.bfloat16,
    ):
        if compression not in (None, "int4", "int8"):
            raise ValueError("compression must be None, int4 or int8")
        if compression and not compression_dir:
            raise ValueError("Choose a compression_dir for the compressed DiT cache")
        root = Path(model)
        if not root.is_dir():
            root = Path(
                snapshot_download(
                    str(model),
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=local_files_only,
                    allow_patterns=FILES,
                    max_workers=2,
                )
            )
        pipe = super().from_pretrained(str(root), local_files_only=True)
        pipe.target = torch.device(device)
        pipe.load_components(
            names=["scheduler", "tokenizer", "processor"], local_files_only=True
        )
        pipe._setup(
            root, dtype, prefetch, compression, compression_dir, max_prefetch_bytes
        )
        if query_chunk_size is not None:
            for block in pipe.transformer.transformer_blocks:
                block.attn.set_processor(SlicedAttention(query_chunk_size))
        return pipe

    def _setup(
        self,
        root,
        dtype,
        prefetch,
        compression=None,
        compression_dir=None,
        max_prefetch_bytes=None,
    ):
        text = root / "text_encoder"
        dit = root / "transformer_diffusers"
        vae = root / "vae_diffusers"
        with init_empty_weights(include_buffers=False):
            encoder = TextEncoder(
                Qwen3VLConfig.from_pretrained(text), self.text_encoder_layer
            )
            transformer = MiniMaxH3ImageTransformer2DModel.from_config(
                MiniMaxH3ImageTransformer2DModel.load_config(dit)
            )
            autoencoder = TiledVAE.from_config(TiledVAE.load_config(vae))
        for model in (encoder, transformer, autoencoder):
            _prepare(model, self.target)
        for param in encoder.parameters():
            param.data = param.data.to(dtype)
        for name, param in transformer.named_parameters():
            if name.split(".")[0] not in transformer._keep_in_fp32_modules:
                param.data = param.data.to(dtype)
        autoencoder.source = Shards(vae)
        autoencoder.target = self.target
        self.streams = []
        text_source, dit_source = Shards(text), Shards(dit)
        lm = "model.language_model."
        language_model = encoder.model.language_model
        language_model.embed_tokens = MmapEmbedding(
            text_source, lm + "embed_tokens.weight", language_model.embed_tokens.weight
        )
        self.streams.append(Stream(encoder, ["model.visual"], text_source, self.target))
        self.streams.append(
            Stream(
                encoder,
                [lm + f"layers.{i}" for i in range(self.text_encoder_layer)],
                text_source,
                self.target,
                prefetch,
                max_prefetch_bytes,
            )
        )
        blocks = [
            f"token_refiner.refiner_blocks.{i}"
            for i in range(len(transformer.token_refiner.refiner_blocks))
        ]
        blocks += ["token_refiner.final_norm", "time_embedder"]
        blocks += [
            f"transformer_blocks.{i}"
            for i in range(len(transformer.transformer_blocks))
        ]
        block_source = (
            Compressed(dit_source, compression_dir, int(compression[-1]))
            if compression
            else dit_source
        )
        self.streams.append(
            Stream(
                transformer,
                blocks,
                block_source,
                self.target,
                prefetch,
                max_prefetch_bytes,
            )
        )
        self.streams.append(
            Stream(
                transformer,
                ["proj_in", "context_embedder", "norm_out"]
                + [f"pdd_proj_out.{i}" for i in range(len(transformer.pdd_proj_out))],
                dit_source,
                self.target,
            )
        )
        self.update_components(
            text_encoder=encoder, transformer=transformer, vae=autoencoder
        )

    @torch.no_grad()
    def __call__(
        self,
        prompt,
        *,
        height=2048,
        width=2048,
        image=None,
        generator=None,
        output_type="pil",
        **kwargs,
    ):
        if not self.streams:
            raise RuntimeError("Pipeline is closed")
        if image is not None:
            kwargs["image"] = image
        try:
            images = super().__call__(
                prompt=prompt,
                height=height,
                width=width,
                generator=generator,
                output_type=output_type,
                output="images",
                **kwargs,
            )
            return SimpleNamespace(images=images)
        finally:
            for stream in self.streams:
                stream.drain()

    def close(self):
        for stream in self.streams:
            stream.close()
        self.streams.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
