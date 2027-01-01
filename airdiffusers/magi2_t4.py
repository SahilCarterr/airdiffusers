"""Opt-in grouped MAGI-2 inference for SM75 on the pinned MAGI-2 runner."""

import hashlib
import shutil
import tempfile
from pathlib import Path

REUSE = "Expert Reuse (1.5x, Live Attn)"


def tuned_runner(runner, *, ternary=False):
    """Build a separate, content-addressed runner while holding the prepare lock."""
    src = runner.parent
    ops = Path("backend/w4a8_ops.py")
    kernel = tune_source((src / ops).read_text())
    cli = runner.read_text()
    choices = 'choices=["Off (Exact)",'
    if cli.count(choices) != 1:
        raise RuntimeError("Unexpected MAGI-2 runner")
    cli = cli.replace(choices, f'choices=["{REUSE}", "Off (Exact)",')
    encode = "cond = pipeline.encode_text(te_path, prompt, code_dir)"
    if cli.count(encode) != 1:
        raise RuntimeError("Unexpected MAGI-2 prompt handling")
    cli = cli.replace(
        encode,
        """from airdiffusers.magi2_t4 import encode_condition
    cond = encode_condition(pipeline, te_path, prompt, code_dir, _HERE)""",
    )
    cli = cli.replace(
        "first_frame=first_frame, cache_mode=args.cache_mode,",
        """first_frame=first_frame, cache_mode=args.cache_mode,
        save_resume_checkpoint=bool(__import__('os').getenv('AIR_MAGI_RESUME')),
        checkpoint_dir=_HERE / 'checkpoints',""",
    )
    progressive = Path("backend/progressive_experts.py")
    extra = _tune_ternary((src / progressive).read_text()) if ternary else ""
    version = hashlib.sha256((src.name + kernel + cli + extra).encode()).hexdigest()[
        :16
    ]
    target = src.parent / f"magi2_t4_{version}"
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
            package = Path(tmp) / "tuned"
            shutil.copytree(
                src, package, ignore=shutil.ignore_patterns(".git", "__pycache__")
            )
            if ternary:
                (package / progressive).write_text(extra)
            (package / ops).write_text(kernel)
            (package / runner.name).write_text(cli)
            package.rename(target)
    return target / runner.name


def _tune_ternary(source):
    """Use FP32 scales for Turing Triton and cuBLAS on the active expert rows."""
    edits = [
        (
            "pk, sr_f8, sc_f32, out, n_rows, K_FIVE=",
            "pk, sr_f8.float(), sc_f32, out, n_rows, K_FIVE=",
        ),
        (
            "hot_limit = max(32768, self.token_chunk * 32)",
            "hot_limit = max(2048, self.token_chunk * 8)",
        ),
        (
            "tile_table, bm = _build_tile_table_indexed(s_pairs, dev)",
            """from airdiffusers.magi2_t4 import _t4_mm
                            first, stop = s_pairs[0][0], s_pairs[-1][0] + 1
                            tile_table = [count for _, count in s_pairs]""",
        ),
        (
            "_grouped_mm_triton(rr, w_gu, tile_table, bm)",
            "_t4_mm(rr, w_gu[first:stop], tile_table)",
        ),
        (
            "_grouped_mm_triton(rotate_groups(hh, 256).contiguous(), w_dn, tile_table, bm)",
            "_t4_mm(rotate_groups(hh, 256).contiguous(), w_dn[first:stop], tile_table)",
        ),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("Unexpected MAGI-2 ternary kernel source")
        source = source.replace(before, after)
    return source


def tune_source(source):
    # Turing tensor cores support FP16 inputs and FP32 accumulation. Keep
    # compressed weights, BF16 activations and the backend's BF16 output.
    edits = [
        (
            "    rep = H // G\n    qv = q[:valid]",
            """    rep = H // G
    if H > 4 and valid > 30000:
        return _split_attention(attention_with_sinks_sdpa, q, k, v, sinks, valid)
    qv = q[:valid]""",
        ),
        # Tasks for a head are consecutive, including VRAM-cached sub-batches.
        # Rotate only when starting the head and release the previous rotation.
        (
            "                head_routing: dict[int, tuple[Tensor, Tensor, Tensor, Tensor | None, list[int]]] = {}",
            "                head_routing = {}",
        ),
        (
            """                    head_x = x[:, h]
                    head_x_rot = rotate_groups(head_x, gu_rot).contiguous() if use_triton_now else None
                    head_routing[h] = (tokens, weights, head_x, head_x_rot, counts)""",
            "                    head_routing[h] = (tokens, weights, counts)",
        ),
        (
            "                    tokens, weights, head_x, head_x_rot, all_counts = head_routing[h]",
            """                    tokens, weights, all_counts = head_routing[h]
                    if local_e0 == 0:
                        head_x = x[:, h]
                        head_x_rot = None
                        if use_triton_now:
                            head_x_rot = rotate_groups(head_x, gu_rot).contiguous()""",
        ),
        (
            "                    out[:, h].index_add_(0, sub_toks, sub_outputs.float() * sub_wts[:, None])",
            "                    _accumulate_experts(out[:, h], sub_toks, sub_outputs, sub_wts)",
        ),
        # The worker may recycle pinned inference tensors allocated while
        # reading cached experts. Inference mode is thread-local.
        (
            "    def _load_moe_batch_cpu(",
            "    @torch.inference_mode()\n    def _load_moe_batch_cpu(",
        ),
        # The T4 lacks native BF16 FlashAttention. Use CUTLASS via PyTorch,
        # trimming the padded log-sum-exp before applying the learned sinks.
        (
            """out_fa, lse_fa, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                qh, kh, vh, 0.0, False, False, scale=scale
            )""",
            """out_fa, lse_fa, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
                qh.half(), kh.half(), vh.half(), None, True, 0.0, False, scale=scale
            )
            lse_fa = lse_fa[..., :valid]""",
        ),
        (
            "sinks: Tensor, valid: int, chunk_q: int = 1024",
            "sinks: Tensor, valid: int, chunk_q: int = 128",
        ),
        (
            "                    if not self._first_step_done and ((idx + 1) % 10 == 0 or idx + 1 == total_layers):",
            """                    if idx == total_layers - 1:
                        print(f"[AirDiffusers] Step {self._step_idx} finished at {time.time():.3f}", flush=True)
                    if not self._first_step_done and ((idx + 1) % 10 == 0 or idx + 1 == total_layers):""",
        ),
        (
            "    def _unload_layer(self, layer_idx: int) -> None:",
            """    def _unload_layer(self, layer_idx: int) -> None:
        # Keep the trailing expert shards warm across sweeps. Earlier shards
        # are read once per sweep or already cached on the GPU. Release their
        # clean mmap pages so a sequential sweep cannot evict the entire tail.
        tail = int(os.environ.get("AIR_MAGI_TAIL_LAYERS", "0"))
        if tail and 2 <= layer_idx < 38 - tail and hasattr(os, "posix_fadvise"):
            from airdiffusers.magi2_t4 import release_expert_pages
            release_expert_pages(self.reader, layer_idx)""",
        ),
        (
            "return torch.cuda.get_device_capability(device)[0] >= 8",
            "return torch.cuda.get_device_capability(device) >= (7, 5)",
        ),
        (
            "                                    tile_table, bm = _build_tile_table(s_counts, dev)",
            "                                    tile_table = None",
        ),
        (
            "gu_out = _grouped_mm_triton(rows_rot, w_gu_rot, tile_table, bm)\n                                    del rows_rot",
            "gu_out = _t4_mm(rows_rot, w_gu_rot, s_counts)\n                                    del rows_rot",
        ),
        (
            "sub_outputs[rel_tok + s_off : rel_tok + s_end] = _grouped_mm_triton(hidden_rot, w_dn_rot, tile_table, bm)",
            "sub_outputs[rel_tok + s_off : rel_tok + s_end] = _t4_mm(hidden_rot, w_dn_rot, s_counts)",
        ),
        (
            "return _unpack_qtip_rotated_triton(q, sr, sc, cb, group_size=gs)",
            "return _unpack_qtip_rotated_triton(q, sr.float(), sc, cb, group_size=gs)",
        ),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("Unexpected MAGI-2 kernel source")
        source = source.replace(before, after)
    return (
        source
        + "\nfrom airdiffusers.magi2_t4 import _accumulate_experts, _split_attention, _t4_mm\n"
    )


def _split_attention(attention, q, k, v, sinks, valid):
    """Bound attention memory without splitting the sequence or mixing KV groups."""
    import torch

    group_size = q.shape[1] // k.shape[1]
    result = torch.empty_like(q)
    for group in range(k.shape[1]):
        kv = slice(group, group + 1)
        end = (group + 1) * group_size
        for start in range(group * group_size, end, 4):
            heads = slice(start, min(start + 4, end))
            result[:, heads] = attention(
                q[:, heads], k[:, kv], v[:, kv], sinks[heads], valid, chunk_q=128
            )
    return result


def _accumulate_experts(out, tokens, outputs, weights):
    """Avoid full-head FP32 temporaries for top-k routed rows."""
    for start in range(0, outputs.shape[0], 16384):
        span = slice(start, start + 16384)
        out.index_add_(0, tokens[span], outputs[span].float() * weights[span, None])


def encode_condition(pipeline, path, prompt, code_dir, package):
    """Optionally keep one text-only conditioning entry per tuned backend."""
    import os

    if os.getenv("AIR_MAGI_CACHE_PROMPT") != "1":
        return pipeline.encode_text(path, prompt, code_dir)
    from safetensors import safe_open
    from safetensors.torch import save_file

    encoder = path.stat()
    key = hashlib.sha256(
        f"{encoder.st_mtime_ns}:{encoder.st_size}:{prompt}".encode()
    ).hexdigest()
    entry = package / "last_prompt.safetensors"
    if entry.is_file():
        with safe_open(str(entry), framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("key") == key:
                print("[AirDiffusers] Using cached prompt embedding", flush=True)
                return {"text": f.get_tensor("text"), "prompt": prompt}
    cond = pipeline.encode_text(path, prompt, code_dir)
    if cond["prompt"] == prompt:
        with tempfile.TemporaryDirectory(dir=package) as tmp:
            out = Path(tmp) / entry.name
            save_file(
                {"text": cond["text"].contiguous()}, str(out), metadata={"key": key}
            )
            out.replace(entry)
    return cond


def release_expert_pages(reader, layer):
    """Drop only full pages belonging to finished tensors in shared shards."""
    import mmap
    import os

    page = mmap.PAGESIZE
    base = f"block.layers.{layer}.mlp.moe_mlp."
    for projection in ("W_gate_up", "W_down"):
        for suffix in ("weight", "weight_s_rel", "weight_s_channel"):
            name = base + projection + "." + suffix
            if name not in reader:
                continue
            shard = reader._get_shard(name)
            lo, hi = reader.tensor_info(name)["data_offsets"]
            start = ((shard.data_start + lo + page - 1) // page) * page
            end = ((shard.data_start + hi) // page) * page
            if end <= start:
                continue
            try:
                if shard._mm is not None:
                    shard._mm.madvise(mmap.MADV_DONTNEED, start, end - start)
                os.posix_fadvise(shard._fd, start, end - start, os.POSIX_FADV_DONTNEED)
            except (OSError, AttributeError):
                pass


def _refresh_tail(folder, stop):
    """Refresh only resident blocks, avoiding read-ahead on cold shards."""
    import ctypes
    import json
    import mmap
    import os

    from .page_cache import _BLOCK

    try:
        index = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        shards = dict.fromkeys(
            index[f"block.layers.{i}.mlp.moe_mlp.W_gate_up.weight"]
            for i in range(37, 26, -1)
        )
        mincore = ctypes.CDLL(None).mincore
        mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        vector = (ctypes.c_ubyte * (_BLOCK // mmap.PAGESIZE))()
        with open(os.devnull, "wb") as sink:
            while not stop.is_set():
                for name in shards:
                    if Path(name).name != name:
                        return
                    with (folder / name).open("rb") as f:
                        fd = f.fileno()
                        if os.fstat(fd).st_uid != os.geteuid():
                            continue
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                        with mmap.mmap(fd, 0, access=mmap.ACCESS_COPY) as mapping:
                            base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
                            for offset in range(0, len(mapping) - _BLOCK + 1, _BLOCK):
                                if stop.is_set() or mincore(
                                    base + offset, _BLOCK, vector
                                ):
                                    return
                                if 0 not in bytes(vector):
                                    os.sendfile(sink.fileno(), fd, offset, _BLOCK)
                stop.wait(6)
    except (AttributeError, OSError, OverflowError, ValueError, KeyError):
        return


def run_with_page_reuse(cmd, env, folder):
    import subprocess
    import threading

    stop = threading.Event()
    thread = threading.Thread(target=_refresh_tail, args=(folder, stop), daemon=True)
    thread.start()
    try:
        subprocess.run(cmd, check=True, env=env)
    finally:
        stop.set()
        thread.join()


def _t4_mm(x, weights, counts):
    # cuBLAS FP16 on Turing, one contiguous row interval per active expert.
    # No zero padding or duplication of large expert matrices.
    import torch

    rows = x.half()
    matrices = weights.half().unbind(0)
    output = rows.new_empty((rows.shape[0], weights.shape[1]))
    start = 0
    for matrix, count in zip(matrices, counts):
        if count:
            end = start + count
            torch.mm(rows[start:end], matrix.t(), out=output[start:end])
            start = end
    return output.bfloat16()
