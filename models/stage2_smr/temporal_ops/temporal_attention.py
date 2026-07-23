"""
models/stage2_smr/temporal_ops/temporal_attention.py
Temporal operator: Temporal self-attention (paper §3.3).

Inductive bias: long-range temporal dependencies and complex temporal patterns.

Input:  Z^S (B, N, T, H)
Output: Ŷ   (B, N, T_out, C_out)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class TemporalMHA(nn.Module):
    """Temporal multi-head attention: each time step attends to all others per node."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.qkv  = nn.Linear(d_model, 3 * d_model)
        self.out  = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*N, T, d) — time-step attention"""
        res = x
        x   = self.norm(x)
        BN, T, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(BN, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(BN, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(BN, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = self.drop(F.softmax(attn, dim=-1))
        out  = (attn @ v).transpose(1, 2).reshape(BN, T, D)
        return res + self.out(out)


class TemporalAttentionOp(nn.Module):
    """
    Temporal operator: temporal self-attention on Z^S.
    Each node's temporal sequence attends to itself.
    """

    OP_ID = "temporal_attention"

    def __init__(
        self,
        in_steps:     int,
        out_steps:    int,
        hidden_dim:   int,
        out_channels: int,
        num_heads:    int = 4,
        num_layers:   int = 3,
        dropout:      float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.out_steps    = out_steps
        self.out_channels = out_channels
        self.num_layers   = num_layers

        self.attn_layers = nn.ModuleList([
            TemporalMHA(hidden_dim, num_heads, dropout)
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
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_steps * out_channels),
        )

    def forward(
        self,
        z_s: torch.Tensor,
        gammas: Optional[List[torch.Tensor]] = None,
        betas:  Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """z_s: (B, N, T, H) → (B, N, T_out, C)"""
        B, N, T, H = z_s.shape
        h = z_s.reshape(B * N, T, H)   # merge batch and nodes

        for l in range(self.num_layers):
            h = self.attn_layers[l](h)
            h = h + self.ff_layers[l](h)

            if gammas is not None and betas is not None:
                g = gammas[l].view(1, 1, -1)
                b = betas[l].view(1, 1, -1)
                h = g * h + b

        # Use last time step for prediction
        out = self.out_proj(h[:, -1, :])              # (B*N, T_out*C)
        out = out.reshape(B, N, self.out_steps, self.out_channels)
        return out
