import os
import tempfile
import unittest
from pathlib import Path

import torch
from diffusers import MiniMaxH3Scheduler
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen3VLForConditionalGeneration

from airdiffusers.h3 import (
    AirPipeline,
    AutoencoderKLMiniMaxH3Image,
    MiniMaxH3ImageTransformer2DModel,
    Qwen3VLConfig,
)


class TinyPipeline(AirPipeline):
    text_encoder_layer = 2


class Vision:
    merge_size = 2

    def __call__(self, images, **kwargs):
        return {
            "image_grid_thw": torch.tensor([[1, 4, 4]] * len(images)),
            "pixel_values": torch.zeros(16 * len(images), 3 * 2 * 16 * 16),
        }


class Tokens:
    image_processor = Vision()

    def convert_tokens_to_ids(self, name):
        return {"<|vision_start|>": 5, "<|image_pad|>": 6, "<|vision_end|>": 7}[name]

    def __call__(self, prompt, **kwargs):
        return {"input_ids": [1, 2, 3]}

    def create_mm_token_type_ids(self, ids):
        return [[int(item == 6) for item in ids[0]]]


def fixture(root):
    config = Qwen3VLConfig(
        image_token_id=6,
        vision_start_token_id=5,
        vision_end_token_id=7,
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 32,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "mrope_section": [2, 3, 3],
            },
        },
        vision_config={
            "depth": 1,
            "patch_size": 16,
            "hidden_size": 32,
            "num_heads": 2,
            "intermediate_size": 64,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    )
    encoder = Qwen3VLForConditionalGeneration(config).eval()
    config.save_pretrained(root / "text_encoder")
    save_file(encoder.state_dict(), root / "text_encoder/model.safetensors")
    transformer = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=32,
        hidden_size=64,
        num_layers=3,
        num_refiner_layers=1,
        ffn_dim=128,
        in_channels=4,
        text_dim=32,
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
        rope_freq_dim=4,
    ).eval()
    transformer.save_pretrained(root / "transformer_diffusers", max_shard_size="140KB")
    vae = AutoencoderKLMiniMaxH3Image(
        block_out_channels=(8, 8, 8, 8, 8, 8),
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=32,
        latent_channels=4,
        latents_mean=(0.0,) * 4,
        latents_std=(1.0,) * 4,
    ).eval()
    vae.save_pretrained(root / "vae_diffusers")
    return {"text_encoder": encoder, "transformer": transformer, "vae": vae}


class PipelineTests(unittest.TestCase):
    def test_end_to_end(self):
        self.compare(None)

    def test_edit(self):
        self.compare(Image.new("RGB", (64, 64), "green"))

    def compare(self, image):
        torch.manual_seed(19)
        device = torch.device(os.environ.get("AIRDIFFUSERS_DEVICE", "cpu"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            resident = fixture(root)

            def build():
                pipe = TinyPipeline()
                pipe.target = device
                pipe.register_to_config(
                    reference_min_short_edge=64,
                    reference_max_short_edge=64,
                    vision_min_short_edge=64,
                    vision_max_short_edge=64,
                )
                pipe.update_components(
                    tokenizer=Tokens(),
                    processor=Tokens(),
                    scheduler=MiniMaxH3Scheduler(shift_provided_sigmas=False),
                )
                pipe.set_progress_bar_config(disable=True)
                return pipe

            def inputs():
                return {
                    **({"image": image} if image else {}),
                    "prompt": "test",
                    "height": 64,
                    "width": 64,
                    "min_generation_area": 4096,
                    "generator": torch.Generator().manual_seed(7),
                    "output_type": "pt",
                }

            native = build()
            native.update_components(**{k: v.to(device) for k, v in resident.items()})
            with torch.no_grad():
                expected = super(AirPipeline, native).__call__(
                    **inputs(), output="images"
                )
            for prefetch in (False, True):
                with build() as pipe:
                    pipe._setup(root, torch.float32, prefetch)
                    result = pipe(**inputs()).images
                    self.assertEqual(tuple(result.shape), (1, 3, 64, 64))
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertEqual(pipe.streams[1].loads, 2)
                    self.assertEqual(pipe.streams[2].loads, 36)
                    for model in (pipe.transformer, pipe.text_encoder, pipe.vae):
                        self.assertTrue(all(p.is_meta for p in model.parameters()))
