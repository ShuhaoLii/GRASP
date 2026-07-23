"""
models/stage2_smr/spatial_ops/diffusion.py
Spatial operator: Bidirectional diffusion convolution (paper §3.3).

Inductive bias: directed propagation, upstream ↔ downstream flow.
Suitable for: highway corridors, pollution propagation, power grid transmission.

Input:  (B, N, T, C)  +  adj_f, adj_b (N, N) transition matrices
Output: (B, N, T, H)  — spatial representation, time dim preserved
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class DiffusionConv(nn.Module):
    """K-step bidirectional diffusion convolution."""

    def __init__(self, in_dim: int, out_dim: int, K: int = 2):
        super().__init__()
        self.K = K
        self.n_supports = 2 * (K + 1)
        self.linear = nn.Linear(in_dim * self.n_supports, out_dim, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def _diffuse(self, x: torch.Tensor, adj: torch.Tensor) -> List[torch.Tensor]:
        outs = [x]
        h = x
        for _ in range(self.K):
            h = torch.einsum('nm,bmd->bnd', adj, h)
            outs.append(h)
        return outs

    def forward(self, x: torch.Tensor, adj_f: torch.Tensor, adj_b: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d_in) → (B, N, d_out)"""
        fwd = self._diffuse(x, adj_f)
        bwd = self._diffuse(x, adj_b)
        return self.linear(torch.cat(fwd + bwd, dim=-1))


class SpatialDiffusion(nn.Module):
    """
    Spatial operator: bidirectional diffusion convolution.
    Applied at each time step independently; preserves the T dimension.
    """

    OP_ID = "spatial_diffusion"

    def __init__(
        self,
        in_channels:     int,
        hidden_dim:      int = 64,
        num_layers:      int = 3,
        dropout:         float = 0.1,
        diffusion_steps: int = 2,
        adj_norm:        Optional[List] = None,
        max_nodes:       int = 10000,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        fwd = torch.FloatTensor(adj_norm[0]) if adj_norm else torch.zeros(max_nodes, max_nodes)
        bwd = torch.FloatTensor(adj_norm[1]) if (adj_norm and len(adj_norm) > 1) else torch.zeros(max_nodes, max_nodes)
        self.register_buffer('adj_f', fwd)
        self.register_buffer('adj_b', bwd)

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.diff_layers = nn.ModuleList([
            DiffusionConv(hidden_dim, hidden_dim, K=diffusion_steps)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, T, C) → (B, N, T, H)"""
        B, N, T, C = x.shape
        adj_f = self.adj_f[:N, :N]
        adj_b = self.adj_b[:N, :N]

        h = self.input_proj(x)   # (B, N, T, H)

        for l in range(self.num_layers):
            h_bt = h.permute(0, 2, 1, 3).reshape(B * T, N, self.hidden_dim)
            h_diff = self.diff_layers[l](h_bt, adj_f, adj_b)          # (B*T, N, H)
            h_diff = h_diff.reshape(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)
            h = self.norms[l](h + self.dropout(h_diff))

        return h   # (B, N, T, H)
