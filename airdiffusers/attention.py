"""Bound the temporary attention matrix on devices without fused BF16 attention."""

import torch
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageAttnProcessor,
    _apply_rotary_emb,
)


class SlicedAttention(MiniMaxH3ImageAttnProcessor):
    """Split only queries. Every row still attends to the entire sequence."""

    def __init__(self, rows):
        if not isinstance(rows, int) or rows <= 0:
            raise ValueError("query_chunk_size must be a positive integer")
        self.rows = rows

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if hidden_states.shape[1] <= self.rows or attn.fused_projections:
            return super().__call__(attn, hidden_states, rotary_emb, attention_mask)

        def project(layer):
            return layer(hidden_states).unflatten(-1, (attn.heads, attn.head_dim))

        q = attn.norm_q(project(attn.to_q))
        k = attn.norm_k(project(attn.to_k))
        v = project(attn.to_v).transpose(1, 2)
        if rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)
        k = k.transpose(1, 2)
        out = torch.empty_like(q)
        for start in range(0, q.shape[1], self.rows):
            sl = slice(start, start + self.rows)
            mask = attention_mask
            if mask is not None and mask.size(-2) != 1:
                mask = mask[..., sl, :]
            part = torch.nn.functional.scaled_dot_product_attention(
                q[:, sl].transpose(1, 2), k, v, attn_mask=mask
            )
            out[:, sl] = part.transpose(1, 2)
        return attn.to_out[1](attn.to_out[0](out.flatten(2)))
