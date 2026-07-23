"""
models/stage2_smr/spatial_ops/spatial_attention.py
Spatial operator: Spatial multi-head attention (paper §3.3).

Inductive bias: long-range non-local spatial relations.
Suitable for: spatially scattered functional clusters, air quality monitoring.

Input:  (B, N, T, C)
Output: (B, N, T, H)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SpatialMHA(nn.Module):
    """Spatial multi-head attention: each node attends to all other nodes at each time step."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d) → (B, N, d) — nodes attend to each other"""
        res = x
        x   = self.norm(x)
        B, N, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, hd)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        # Use FlashAttention-backed SDPA — O(N) memory vs O(N²) for explicit attn matrix
        dropout_p = self.dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = out.transpose(1, 2).reshape(B, N, D)
        return res + self.out(out)


class SpatialAttention(nn.Module):
    """
    Spatial operator: spatial multi-head attention.
    Applied at each time step independently; preserves the T dimension.
    """

    OP_ID = "spatial_attention"

    def __init__(
        self,
        in_channels:  int,
        hidden_dim:   int = 64,
        num_heads:    int = 4,
        num_layers:   int = 3,
        dropout:      float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.attn_layers = nn.ModuleList([
            SpatialMHA(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            ) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, T, C) → (B, N, T, H)"""
        B, N, T, C = x.shape
        h = self.input_proj(x)   # (B, N, T, H)

        for l in range(self.num_layers):
            # Flatten T into batch for spatial attention
            h_t = h.permute(0, 2, 1, 3).reshape(B * T, N, self.hidden_dim)
            h_t = self.attn_layers[l](h_t)
            h_t = h_t + self.ff_layers[l](h_t)
            h   = h_t.reshape(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)

        return h   # (B, N, T, H)
