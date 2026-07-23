"""
models/stage2_smr/spatial_ops/adaptive_graph.py
Spatial operator: Adaptive learnable graph (paper §3.3).

Inductive bias: unknown or mixed spatial dependencies.
Suitable for: mixed-use zones, novel topology patterns.

Input:  (B, N, T, C)
Output: (B, N, T, H)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class AdaptiveGCN(nn.Module):
    """Graph convolution with learnable adaptive adjacency A_adpt = softmax(ReLU(E1 @ E2^T)).

    NOTE: a MAGE-style ReLU-free signed variant (Eq.19) was A/B-tested on UrbanEV
    and gave only ~1% gain (router shifted away from this op); reverted to keep the
    operator library consistent across datasets. See memory `grasp-urbanev-saga`.
    """

    def __init__(self, in_dim: int, out_dim: int, max_nodes: int, emb_dim: int = 8):
        super().__init__()
        self.node_e1 = nn.Embedding(max_nodes, emb_dim)
        self.node_e2 = nn.Embedding(max_nodes, emb_dim)
        self.linear  = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d_in), node_ids: (N,) → (B, N, d_out)"""
        e1 = self.node_e1(node_ids)
        e2 = self.node_e2(node_ids)
        A  = F.softmax(F.relu(e1 @ e2.T), dim=-1)
        h  = torch.einsum('nm,bmd->bnd', A, x)
        return self.linear(h)


class SpatialAdaptiveGraph(nn.Module):
    """
    Spatial operator: adaptive graph convolution with learnable adjacency.
    Applied at each time step independently; preserves the T dimension.
    """

    OP_ID = "spatial_adaptive_graph"

    def __init__(
        self,
        in_channels:  int,
        hidden_dim:   int = 64,
        num_layers:   int = 3,
        dropout:      float = 0.1,
        max_nodes:    int = 10000,
        emb_dim:      int = 8,
        **kwargs,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.gcn_layers = nn.ModuleList([
            AdaptiveGCN(hidden_dim, hidden_dim, max_nodes=max_nodes, emb_dim=emb_dim)
            for _ in range(num_layers)
        ])
        self.norms   = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self._max_nodes = max_nodes

    def forward(self, x: torch.Tensor, node_ids: torch.Tensor = None) -> torch.Tensor:
        """x: (B, N, T, C) → (B, N, T, H)"""
        B, N, T, C = x.shape
        device = x.device
        if node_ids is None:
            node_ids = torch.arange(N, device=device)

        h = self.input_proj(x)   # (B, N, T, H)

        for l in range(self.num_layers):
            h_bt  = h.permute(0, 2, 1, 3).reshape(B * T, N, self.hidden_dim)
            h_gcn = self.gcn_layers[l](h_bt, node_ids)                       # (B*T, N, H)
            h_gcn = h_gcn.reshape(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)
            h = self.norms[l](h + self.dropout(h_gcn))

        return h   # (B, N, T, H)
