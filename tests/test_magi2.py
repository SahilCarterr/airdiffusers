import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from airdiffusers import AirPipeline, MAGI2Pipeline, magi2


@patch("airdiffusers.magi2._ffmpeg", new=lambda: "/usr/bin/ffmpeg")
class MAGI2Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.pipe = MAGI2Pipeline(self.root, self.root / "cli_test.py", 8, 2, False)

    def test_dispatch_and_cache_options(self):
        with (
            patch.object(magi2, "_backend", return_value=self.pipe.runner),
            patch.object(magi2, "_weights") as prepare,
            patch("torch.cuda.is_available", return_value=True),
            patch("subprocess.run"),
        ):
            pipe = AirPipeline.from_pretrained(
                "sand-ai/MAGI-2",
                quantization="qtip2",
                cache_dir=self.root,
                local_files_only=True,
                ram_cache_gb=8,
                vram_cache_gb=2,
            )
            prepare.assert_called_once_with(self.root, True, ternary=False)
            self.assertIsInstance(pipe, MAGI2Pipeline)
            self.assertEqual((pipe.ram, pipe.vram), (8, 2))

    def test_magi_model_ids_default_to_qtip2(self):
        with patch.object(MAGI2Pipeline, "from_pretrained") as load:
            for model in ("sand-ai/MAGI-2", "Alissonerdx/MAGI-2-ComfyUI"):
                with self.subTest(model=model):
                    pipe = AirPipeline.from_pretrained(model, low_memory=True)
                    self.assertIs(pipe, load.return_value)
                    load.assert_called_with(
                        model, quantization="qtip2", low_memory=True
                    )

    def test_invalid_args_before_download(self):
        with self.assertRaises(ValueError):
            AirPipeline.from_pretrained("sand-ai/MAGI-2", quantization="Q8_0")
        with self.assertRaises(ValueError):
            MAGI2Pipeline.from_pretrained(vram_cache_gb=float("nan"))
        for kwargs in ({"width": 641}, {"fps": 24}, {"duration": 0}, {"steps": 0}):
            with self.assertRaises(ValueError):
                self.pipe("waves", **kwargs)

    def test_download_plan(self):
        manifest = json.loads(
            Path(magi2.__file__).with_name("magi2_files.json").read_text()
        )
        files = manifest[0]["files"]
        shards = [n for n in files if n.startswith("qtip_2bit_sharded/model-")]
        self.assertEqual(len(shards), 38)
        self.assertIn(magi2.ENCODER, files)
        self.assertIn("qtip_2bit_sharded/model.safetensors.index.json", files)
        self.assertFalse(
            any("ternary" in n or "magi2_qtip_2bit.safetensors" in n for n in files)
        )
        self.assertLess(
            sum(sum(g["files"].values()) for g in manifest), 146 * magi2.GIB
        )

    def test_offline_and_disk_guard(self):
        with (
            patch("huggingface_hub.hf_hub_download") as download,
            patch("shutil.disk_usage") as usage,
        ):
            usage.return_value.free = 120 * magi2.GIB
            with self.assertRaises(FileNotFoundError):
                magi2._weights(self.root, True)
            with self.assertRaisesRegex(OSError, "GiB free"):
                magi2._weights(self.root, False)
            download.assert_not_called()

    def test_dmd2_is_optional_pinned_and_checked_offline(self):
        import hashlib

        target = self.root / magi2.DMD2_FILE
        target.parent.mkdir()
        with (
            patch("huggingface_hub.hf_hub_download") as download,
            patch.object(magi2, "DMD2_SHA", hashlib.sha256(b"adapter").hexdigest()),
        ):
            with self.assertRaises(FileNotFoundError):
                magi2._adapter(self.root, "dmd2", True)
            download.assert_not_called()
            download.side_effect = lambda *a, **k: target.write_bytes(b"adapter")
            self.assertEqual(magi2._adapter(self.root, "dmd2", False), target)
            download.assert_called_once_with(
                magi2.MODELS[1],
                magi2.DMD2_FILE,
                revision=magi2.DMD2_REVISION,
                local_dir=self.root,
            )
            self.assertEqual(magi2._adapter(self.root, "dmd2", True), target)
            target.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                magi2._adapter(self.root, "dmd2", True)

    def test_adapter_runner_forwards_to_native_loader(self):
        import runpy
        from types import SimpleNamespace
        from unittest.mock import Mock

        src = """def main(ap, args, pipeline):
    ap.add_argument("--output", required=True)
    model_bundle = {}
    samples = pipeline.sample_latents(model_bundle)
"""
        self.pipe.runner.write_text(src)
        script = magi2._lora_runner(self.pipe.runner)
        self.assertEqual(self.pipe.runner.read_text(), src)
        self.assertEqual(magi2._lora_runner(self.pipe.runner), script)

        ns = runpy.run_path(str(script))
        args = SimpleNamespace(lora="adapter.safetensors", lora_strength=0.75)
        pipeline = Mock()
        ns["main"](Mock(), args, pipeline)
        pipeline.sample_latents.assert_called_once_with(
            {"loras": [{"path": args.lora, "strength": 0.75}]}
        )

    def test_adapter_steps_and_arguments(self):
        path = self.root / "example.safetensors"
        path.touch()
        self.assertEqual(magi2._adapter(self.root, path, True), path)
        with self.assertRaises(ValueError):
            MAGI2Pipeline.from_pretrained(lora_strength=0.75)
        with self.assertRaises(ValueError):
            MAGI2Pipeline.from_pretrained(lora="dmd2", lora_strength=float("inf"))
        with self.assertRaises(ValueError):
            magi2._adapter(self.root, "adapter.pt", True)
        with self.assertRaises(FileNotFoundError):
            magi2._adapter(self.root, "bad.safetensors", True)

        def run(args, **kw):
            if "--output" in args:
                Path(args[args.index("--output") + 1]).write_bytes(b"clip")

        with (
            patch.object(magi2, "_backend", return_value=self.pipe.runner),
            patch.object(magi2, "_weights"),
            patch.object(magi2, "_adapter", return_value=path),
            patch.object(magi2, "_lora_runner", return_value=self.root / "lora.py"),
            patch("torch.cuda.is_available", return_value=True),
            patch("subprocess.run", side_effect=run) as invoke,
        ):
            for lora, w, h, steps, expected in [
                ("dmd2", 640, 352, None, 6),
                ("dmd2", 896, 512, None, 8),
                ("dmd2", 1280, 720, None, 8),
                ("dmd2", 640, 352, 8, 8),
                (path, 640, 352, None, 16),
                (None, 640, 352, None, 16),
            ]:
                pipe = AirPipeline.from_pretrained(
                    "sand-ai/MAGI-2",
                    cache_dir=self.root,
                    lora=lora,
                    lora_strength=0.75 if lora else 1.0,
                )
                pipe.generate(
                    "fight",
                    width=w,
                    height=h,
                    steps=steps,
                    output=self.root / "fight.mp4",
                )
                cmd = invoke.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--steps") + 1], str(expected))
                if lora:
                    self.assertEqual(cmd[cmd.index("--lora") + 1], str(path))
                    self.assertEqual(cmd[cmd.index("--lora-strength") + 1], "0.75")
                else:
                    self.assertNotIn("--lora", cmd)

    def test_ternary_manifest_selects_only_base_experts_and_w6a8(self):
        manifest = magi2._manifest(ternary=True)
        files = {n: s for group in manifest for n, s in group["files"].items()}
        self.assertIn(magi2.ENCODER, files)
        self.assertIn(magi2.TERNARY_MODEL, files)
        self.assertTrue(
            all("qtip" not in name and "2bit" not in name for name in files)
        )
        experts = "lf_progressive/lf_experts_ternary_sharded/"
        self.assertIn(experts + "model.safetensors.index.json", files)
        self.assertEqual(
            {name for name in files if name.startswith(experts + "layer_")},
            {experts + f"layer_{layer:02d}.safetensors" for layer in range(2, 38)},
        )
        self.assertAlmostEqual(
            sum(manifest[-1]["files"].values()) / magi2.GIB, 114.83, places=2
        )
        self.assertLess(
            sum(sum(group["files"].values()) for group in manifest), 133 * magi2.GIB
        )
        self.assertNotIn(magi2.TERNARY_MODEL, magi2._manifest()[0]["files"])

    def test_ternary_dispatch_and_lora(self):
        import runpy
        from types import SimpleNamespace
        from unittest.mock import Mock

        self.pipe.runner.write_text("""def main(ap, args, pipeline, unet_path):
    ap.add_argument("--output", required=True)
    model_bundle = {}
    samples = pipeline.sample_latents(model_bundle)
""")
        with (
            patch.object(magi2, "_backend", return_value=self.pipe.runner),
            patch.object(
                magi2, "_adapter", return_value=self.root / "dmd2.safetensors"
            ),
            patch.object(magi2, "_weights") as prepare,
            patch("torch.cuda.is_available", return_value=True),
            patch("subprocess.run") as invoke,
        ):
            pipe = AirPipeline.from_pretrained(
                quantization="ternary",
                lora="dmd2",
                cache_dir=self.root,
                local_files_only=True,
            )
            self.assertEqual(pipe.quantization, "ternary")
            prepare.assert_called_once_with(self.root, True, ternary=True)

            def run(args, **kw):
                Path(args[args.index("--output") + 1]).write_bytes(b"mp4")

            invoke.side_effect = run
            pipe.generate("rally", output=self.root / "rally.mp4")
            cmd = invoke.call_args.args[0]
            model = Path(cmd[cmd.index("--unet") + 1])
            self.assertEqual(model, self.root / magi2.TERNARY_MODEL)
            self.assertEqual(cmd[cmd.index("--steps") + 1], "6")
            api = Mock()
            runpy.run_path(str(pipe.runner))["main"](
                Mock(),
                SimpleNamespace(lora=str(pipe.lora), lora_strength=1.0),
                api,
                model,
            )
            bundle = api.sample_latents.call_args.args[0]
            self.assertEqual(bundle["progressive_experts_dir"], model.parent)
            self.assertEqual(bundle["progressive_bpw"], "1.60 bpw (Ternary 94GB, Fast)")
            self.assertEqual(bundle["loras"][0]["path"], str(pipe.lora))

    def test_generate(self):
        def run(args, **kw):
            self.assertIn("--prompt=--waves", args)
            self.assertIn("--no-direct-io", args)
            for key, value in (
                ("--experts-per-batch", "16"),
                ("--token-chunk", "512"),
                ("--tile-size", "256"),
                ("--ram-cache-gb", "8"),
                ("--vram-cache-gb", "2"),
                ("--unet", str(self.root / "qtip_2bit_sharded")),
                ("--qwen-w4a8", str(self.root / magi2.ENCODER)),
            ):
                self.assertEqual(args[args.index(key) + 1], value)
            Path(args[args.index("--output") + 1]).write_bytes(b"test")

        dst = self.root / "clips" / "example.mp4"
        with patch("subprocess.run", side_effect=run):
            self.assertEqual(self.pipe("--waves", output=dst), dst)
        with (
            patch(
                "subprocess.run", side_effect=subprocess.CalledProcessError(1, "runner")
            ),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            self.pipe("waves", output=dst)
        self.assertEqual(dst.read_bytes(), b"test")

    def test_pinned_download_resume_and_audio_integrity(self):
        import hashlib

        payload = b"audio"
        audio = "ear_vae/pretrained_weight/ear_vae_44k.pyt"
        manifest = [
            {
                "repo": "test/model",
                "revision": "abc",
                "folder": ".",
                "files": {"cached": 3, audio: len(payload)},
            }
        ]
        (self.root / "cached").write_bytes(b"old")
        checkpoint = self.root / audio
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"part")

        def fetch(repo, filename, revision, local_dir, force_download):
            self.assertEqual((repo, filename, revision), ("test/model", audio, "abc"))
            self.assertTrue(force_download)
            (local_dir / filename).write_bytes(payload)

        with (
            patch("airdiffusers.magi2.json.loads", return_value=manifest),
            patch.object(magi2, "AUDIO_SHA", hashlib.sha256(payload).hexdigest()),
            patch("huggingface_hub.hf_hub_download", side_effect=fetch) as download,
            patch("shutil.disk_usage") as usage,
        ):
            usage.return_value.free = 6 * magi2.GIB
            magi2._weights(self.root, False)
            magi2._weights(self.root, True)
            self.assertEqual(download.call_count, 1)
            checkpoint.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                magi2._weights(self.root, True)

    def test_select_only_consumed_qwen_state(self):
        path = self.root / "backend/qwen_w4a8.py"
        path.parent.mkdir()
        path.write_text(
            "model(output_hidden_states=[self.feature_layer],)\nresult.hidden_states[-3]"
        )
        for _ in range(2):
            magi2._align_qwen_hidden_state(self.root)
        self.assertIn("output_hidden_states=[-3]", path.read_text())
        path.write_text("unknown version")
        with self.assertRaises(RuntimeError):
            magi2._align_qwen_hidden_state(self.root)

    def test_t4_mode_is_opt_in(self):
        with self.assertRaisesRegex(ValueError, "optimize_t4"):
            self.pipe("waves", reuse_experts=True)
        with self.assertRaisesRegex(ValueError, "buffered"):
            MAGI2Pipeline.from_pretrained(optimize_t4=True, direct_io=True)

        def run(args, **kw):
            self.assertEqual(
                args[args.index("--cache-mode") + 1], "Expert Reuse (1.5x, Live Attn)"
            )
            self.assertEqual(kw["env"]["AIR_MAGI_TAIL_LAYERS"], "10")
            Path(args[args.index("--output") + 1]).write_bytes(b"test")

        self.pipe.optimize_t4 = True
        with patch("subprocess.run", side_effect=run):
            self.pipe("waves", output=self.root / "test.mp4", reuse_experts=True)

    def test_unrecognized_backend_is_not_patched(self):
        from airdiffusers.magi2_t4 import tune_source

        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            tune_source("unrecognized backend")

    def test_text_cache_does_not_reuse_other_prompts(self):
        from unittest.mock import Mock

        import torch

        from airdiffusers.magi2_t4 import encode_condition

        path = self.root / "encoder"
        path.write_bytes(b"test")
        pipeline = Mock()
        pipeline.encode_text.side_effect = lambda p, prompt, d: {
            "prompt": prompt,
            "text": torch.tensor([len(prompt)]),
        }
        with patch.dict("os.environ", {"AIR_MAGI_CACHE_PROMPT": "1"}):
            for prompt in ("sea", "sea", "storm"):
                cond = encode_condition(pipeline, path, prompt, self.root, self.root)
                self.assertEqual(cond["text"].item(), len(prompt))
        self.assertEqual(pipeline.encode_text.call_count, 2)

    def test_release_pages_respects_shard_boundaries(self):
        import mmap
        from unittest.mock import MagicMock, Mock

        from airdiffusers.magi2_t4 import release_expert_pages

        reader = MagicMock()
        reader.__contains__.side_effect = lambda key: key.endswith(".weight")
        shard = Mock(data_start=137, _fd=5)
        reader._get_shard.return_value = shard
        page = mmap.PAGESIZE
        reader.tensor_info.return_value = {"data_offsets": (1, page * 4 + 77)}
        with (
            patch("os.posix_fadvise", create=True) as drop,
            patch("os.POSIX_FADV_DONTNEED", 4, create=True),
        ):
            release_expert_pages(reader, 3)
            self.assertEqual(drop.call_count, 2)
            drop.assert_called_with(5, page, 3 * page, 4)

    def test_attention_groups_keep_kv_heads_sinks_and_padding(self):
        import torch

        from airdiffusers.magi2_t4 import _split_attention

        # Six query heads per KV head forces a short final slice in each group.
        q = torch.arange(5 * 12 * 2).reshape(5, 12, 2).float()
        k = torch.arange(5 * 2 * 2).reshape(5, 2, 2).float()
        v = k + 1
        sinks = torch.arange(12).float()
        calls = []

        def attention(q, k, v, sinks, valid, chunk_q):
            calls.append((q.shape[1], k.shape[1], valid, chunk_q))
            out = q + k + v + sinks[:, None]
            out[valid:] = 0
            return out

        result = _split_attention(attention, q, k, v, sinks, 4)
        expected = (
            q
            + k.repeat_interleave(6, dim=1)
            + v.repeat_interleave(6, dim=1)
            + sinks[:, None]
        )
        expected[4:] = 0
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(calls, [(4, 1, 4, 128), (2, 1, 4, 128)] * 2)

    def test_expert_accumulation_combines_repeated_tokens_across_chunks(self):
        import torch

        from airdiffusers.magi2_t4 import _accumulate_experts

        n = 2 * 16384 + 7
        tokens = torch.arange(n) % 17
        rows = (torch.arange(n * 3).reshape(n, 3) % 11).bfloat16()
        weights = (tokens % 4).float() / 4
        out = torch.ones(17, 2, 3)
        expected = out[:, 1].clone()
        expected.index_add_(0, tokens, rows.float() * weights[:, None])
        _accumulate_experts(out[:, 1], tokens, rows, weights)
        self.assertTrue(torch.equal(out[:, 1], expected))
        self.assertTrue(torch.all(out[:, 0] == 1))

    def test_720p_allocator_is_scoped_to_t4_subprocess(self):
        import os

        def run(args, **kw):
            Path(args[args.index("--output") + 1]).write_bytes(b"test")

        for enabled, width, height, overrides, expected in [
            (True, 1280, 720, {}, "expandable_segments:True"),
            (True, 720, 1280, {}, "expandable_segments:True"),
            (
                True,
                1280,
                720,
                {"PYTORCH_ALLOC_CONF": "backend:native"},
                "backend:native",
            ),
            (True, 1280, 720, {"PYTORCH_CUDA_ALLOC_CONF": "backend:native"}, None),
            (False, 1280, 720, {}, None),
            (True, 640, 352, {}, None),
        ]:
            self.pipe.optimize_t4 = enabled
            with (
                patch.dict(os.environ, overrides, clear=True),
                patch("subprocess.run", side_effect=run) as invoke,
            ):
                self.pipe(
                    "waves", width=width, height=height, output=self.root / "video.mp4"
                )
                self.assertEqual(
                    invoke.call_args.kwargs["env"].get("PYTORCH_ALLOC_CONF"), expected
                )
                self.assertEqual(
                    os.environ.get("PYTORCH_ALLOC_CONF"),
                    overrides.get("PYTORCH_ALLOC_CONF"),
                )

    def test_t4_mm_preserves_routed_rows_including_empty_experts(self):
        import torch

        from airdiffusers.magi2_t4 import _t4_mm

        counts = [3, 0, 1, 7]
        rows = torch.arange(44, dtype=torch.bfloat16).reshape(11, 4)
        weights = torch.arange(48, dtype=torch.bfloat16).reshape(4, 3, 4) % 3
        expected = torch.cat(
            [
                group.float() @ matrix.float().T
                for group, matrix in zip(rows.split(counts), weights)
            ]
        ).bfloat16()
        self.assertTrue(torch.equal(_t4_mm(rows, weights, counts), expected))
