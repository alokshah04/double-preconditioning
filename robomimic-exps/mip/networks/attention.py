"""Attention helpers implemented with explicit Linear projections + SDPA."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAMultiheadAttention(nn.Module):
    """Multi-head attention implemented with standard Linear projections."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}"
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _to_batch_first(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.batch_first else x.transpose(0, 1)

    def _from_batch_first(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.batch_first else x.transpose(0, 1)

    def _project(self, proj: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        x = proj(x)
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_bf = self._to_batch_first(query)
        key_bf = self._to_batch_first(key)
        value_bf = self._to_batch_first(value)

        q = self._project(self.q_proj, query_bf)
        k = self._project(self.k_proj, key_bf)
        v = self._project(self.v_proj, value_bf)

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).contiguous()
        batch_size, seq_len = query_bf.shape[:2]
        attn = attn.view(batch_size, seq_len, self.embed_dim)
        out = self.out_proj(attn)
        return self._from_batch_first(out)
