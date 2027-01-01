"""Experimental BF16 block selection for the pinned H3 A100 runner."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selected_attention(
    Q,
    K,
    V,
    Out,
    Index,
    N: tl.constexpr,
    H: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    PREFIX: tl.constexpr,
    KEEP: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # One program handles one block of 128 queries and reuses the selected keys.
    i = tl.program_id(0)
    h = tl.program_id(1)
    r = (i * 128 + tl.arange(0, 128)).to(tl.int64)
    d = tl.arange(0, 128)
    q = tl.load(Q + r[:, None] * QS + h * 128 + d[None, :], r[:, None] < N, 0.0)
    acc = tl.full([128, 128], 0.0, tl.float32)
    denom = tl.full([128], 0.0, tl.float32)
    peak = tl.full([128], -float("inf"), tl.float32)
    base = Index + ((h * BLOCKS + i) * KEEP)
    dense = i < PREFIX
    count = tl.where(dense, BLOCKS, KEEP)
    for j in range(count):
        idx = tl.load(base + j, mask=~dense, other=0)
        block = tl.where(dense, j, idx)
        for sub in tl.static_range(2):
            c = (block * 128 + sub * 64 + tl.arange(0, 64)).to(tl.int64)
            k = tl.load(K + c[:, None] * KS + h * 128 + d[None, :], c[:, None] < N, 0.0)
            v = tl.load(V + c[:, None] * VS + h * 128 + d[None, :], c[:, None] < N, 0.0)
            logits = tl.dot(q, tl.trans(k)) * 0.12751743082459868
            logits = tl.where(c[None, :] < N, logits, -float("inf"))
            new_peak = tl.maximum(peak, tl.max(logits, 1))
            p = tl.exp2(logits - new_peak[:, None])
            adjust = tl.exp2(peak - new_peak)
            acc = tl.dot(p.to(tl.bfloat16), v, acc * adjust[:, None])
            denom = denom * adjust + tl.sum(p, 1)
            peak = new_peak
    tl.store(
        Out + r[:, None] * H * 128 + h * 128 + d[None, :],
        acc / denom[:, None],
        r[:, None] < N,
    )


def selected_attention(q, k, v, video_start, ratio=0.20):
    """Inputs [1,H,S,128] with contiguous head vectors. Return [1,S,H*128]."""
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or q.shape[3] != 128
        or q.shape[2] < 128
        or not q.is_cuda
        or not 0 <= video_start <= q.shape[2]
        or not 0 < ratio <= 1
        or any(
            t.device != q.device
            or t.shape != q.shape
            or t.dtype != torch.bfloat16
            or t.stride(1) != 128
            or t.stride(3) != 1
            for t in (q, k, v)
        )
    ):
        raise ValueError(
            "Expected CUDA BF16 [1,H,S,128] tensors with contiguous head vectors"
        )
    _, heads, n, _ = q.shape
    blocks = triton.cdiv(n, 128)
    prefix = triton.cdiv(video_start, 128)
    keep = min(blocks, max(prefix + 2, triton.cdiv(blocks * int(ratio * 100), 100)))

    def pool(x):
        # Reduce before padding so the strided QKV views need no full-size copy.
        end = n // 128 * 128
        means = x[0, :, :end].unflatten(1, (-1, 128)).mean(dim=2)
        if end < n:
            means = torch.cat([means, x[0, :, end:].mean(dim=1, keepdim=True)], dim=1)
        return means

    scores = torch.bmm(pool(q), pool(k).transpose(1, 2))
    scores[:, :, :prefix] = torch.inf
    scores.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    ids = scores.topk(keep, dim=-1, sorted=False).indices.int().sort(dim=-1).values
    out = q.new_empty((1, n, heads * 128))
    _selected_attention[(triton.cdiv(n, 128), heads)](
        q,
        k,
        v,
        out,
        ids,
        n,
        heads,
        q.stride(2),
        k.stride(2),
        v.stride(2),
        prefix,
        keep,
        blocks,
        num_warps=8,
        num_stages=2,
    )
    return out


class SparseH3:
    def __init__(self):
        self.calls = 0

    def __call__(self, dense, q, k, v, heads, **kwargs):
        options = kwargs.get("transformer_options", {})
        layout = options.get("minimax_h3_layout")
        if (
            layout is None
            or q.ndim != 4
            or not q.is_cuda
            or options.get("block_index", -1) < 2
            or not kwargs.get("skip_reshape")
            or kwargs.get("mask") is not None
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[0] != 1
            or q.shape[-1] != 128
            or q.shape[2] < 8192
            or any(
                t.dtype != torch.bfloat16 or t.stride(1) != 128 or t.stride(3) != 1
                for t in (q, k, v)
            )
        ):
            return dense(q, k, v, heads, **kwargs)
        start, end, kind = layout.segments[-1]
        if kind != "video" or end != q.shape[2]:
            return dense(q, k, v, heads, **kwargs)
        if not self.calls:
            print(
                "BF16 sparse attention",
                q.shape,
                "conditioning tokens",
                start,
                flush=True,
            )
        self.calls += 1
        return selected_attention(q, k, v, start)
