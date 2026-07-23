"""
models/stage2_smr/spatial_ops/hypergraph.py
Spatial operator: Hypergraph convolution (paper §3.3).

Inductive bias: high-order many-to-many spatial dependencies.
Suitable for: transit hubs, meteorological multi-source superposition.

Input:  (B, N, T, C)
Output: (B, N, T, H)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class HypergraphConv(nn.Module):
    """Soft hypergraph convolution with dynamically inferred incidence matrix."""

    def __init__(self, in_dim: int, out_dim: int, num_hyperedges: int = 32, dropout: float = 0.1):
        super().__init__()
        self.assign  = nn.Linear(in_dim, num_hyperedges, bias=False)
        self.he_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.skip    = nn.Linear(in_dim, out_dim)
        self.norm    = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d_in) → (B, N, d_out)"""
        H = F.softmax(self.assign(x), dim=1)          # (B, N, E)
        e = torch.bmm(H.transpose(1, 2), x)           # (B, E, d_in)
        e = self.he_proj(e)                            # (B, E, d_out)
        node_upd = torch.bmm(H, e)                    # (B, N, d_out)
        D_v = H.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        node_upd = node_upd / D_v
        return self.norm(self.skip(x) + self.dropout(node_upd))


class SpatialHypergraph(nn.Module):
    """
    Spatial operator: soft hypergraph convolution.
    Applied at each time step independently; preserves the T dimension.
    """

    OP_ID = "spatial_hypergraph"

    def __init__(
        self,
        in_channels:      int,
        hidden_dim:       int = 64,
        num_layers:       int = 3,
        dropout:          float = 0.1,
        num_hyperedges:   int = 32,
        **kwargs,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.hg_layers = nn.ModuleList([
            HypergraphConv(hidden_dim, hidden_dim, num_hyperedges=num_hyperedges, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, T, C) → (B, N, T, H)"""
        B, N, T, C = x.shape
        h = self.input_proj(x)   # (B, N, T, H)

        for l in range(self.num_layers):
            h_bt = h.permute(0, 2, 1, 3).reshape(B * T, N, self.hidden_dim)
            h_hg = self.hg_layers[l](h_bt)                                    # (B*T, N, H)
            h_hg = h_hg.reshape(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)
            h = self.norms[l](h + h_hg)

        return h   # (B, N, T, H)
