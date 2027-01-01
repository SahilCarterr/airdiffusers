import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from airdiffusers import AirPipeline, h3_video


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pipe = h3_video.H3VideoPipeline(self.root)

    def test_video_dispatch(self):
        with patch.object(h3_video, "prepare", return_value=self.root):
            for name in (h3_video.MODEL, h3_video.VAE):
                self.assertIsInstance(
                    AirPipeline.from_pretrained(name), type(self.pipe)
                )
            with self.assertRaises(ValueError):
                AirPipeline.from_pretrained(h3_video.MODEL, quantization="Q8_0")

    def test_full_base(self):
        with patch.object(h3_video, "prepare", return_value=self.root):
            pipe = AirPipeline.from_pretrained(h3_video.MODEL, quantization="bf16")
            with self.assertRaises(ValueError):
                AirPipeline.from_pretrained(h3_video.VAE, quantization="bf16")

        def fake(cmd, **kwargs):
            cfg = json.loads(kwargs["input"])
            self.assertEqual(cfg["steps"], 20)
            self.assertNotIn("loras", cfg["weights"])
            self.assertIsNone(cfg["crisp"])
            self.assertEqual(cfg["decoder"], "minimax_h3_video_vae_fp16.safetensors")
            self.assertEqual(
                cfg["weights"]["diffusion_models"], "minimax_h3_fl2va_bf16.safetensors"
            )
            self.assertTrue(
                cfg["weights"]["text_encoders"].endswith("_bf16.safetensors")
            )
            Path(cfg["output"]).write_bytes(b"mp4")

        with patch.object(h3_video.subprocess, "run", side_effect=fake):
            pipe.generate("kayak", output=self.root / "kayak.mp4")

    def test_invalid_args(self):
        for args in (
            {"width": 641},
            {"height": 0},
            {"duration": 16},
            {"context_frames": 20},
            {"output": "test.gif"},
        ):
            with self.assertRaises(ValueError):
                self.pipe.generate("action", **args)

    def test_request(self):
        def fake(cmd, **kwargs):
            cfg = json.loads(kwargs["input"])
            self.assertEqual(cfg["frames"], 360)
            self.assertEqual(cfg["context"], 124)
            self.assertEqual(cfg["decoder"], h3_video.DECODER)
            self.assertEqual(cfg["prompt"], "a sword")
            Path(cfg["output"]).write_bytes(b"mp4")

        with patch.object(h3_video.subprocess, "run", side_effect=fake):
            output = self.pipe.generate(
                "a sword", context_frames=124, output=self.root / "out.mp4"
            )
            self.assertEqual(output.read_bytes(), b"mp4")

    def test_failure_preserves_previous_output(self):
        output = self.root / "out.mp4"
        output.write_bytes(b"previous")
        with (
            patch.object(h3_video.subprocess, "run", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            self.pipe.generate("action", output=output)
        self.assertEqual(output.read_bytes(), b"previous")
