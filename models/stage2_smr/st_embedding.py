"""
Spatio-temporal identity embedding (STID / STAEformer style).

Injects periodic temporal identity (time-of-day, day-of-week) and node identity
into the hidden representation. This is the single highest-impact component for
traffic forecasting: it lets the model condition on "when" (rush hour vs night,
weekday vs weekend) and "which sensor", which raw flow/occupancy/speed channels
do not encode.

Reference:
  - STID  (Shao et al., CIKM'22): simple MLP + ToD/DoW/node embeddings ≈ SOTA.
  - STAEformer (Liu et al., CIKM'23): spatio-temporal adaptive embeddings.
"""

import torch
import torch.nn as nn


class STEmbedding(nn.Module):
    """
    Produces an additive embedding (B, N, T, hidden_dim) from per-timestep
    time-of-day / day-of-week indices and per-node identity.

    The embedding is added to the spatial representation Z^S_k (Eq. 21 output)
    before the temporal operators, so the temporal predictor sees the periodic
    context without changing any operator's input channel count.
    """

    def __init__(
        self,
        num_nodes:     int,
        hidden_dim:    int,
        steps_per_day: int = 288,
        emb_dim:       int = 32,
    ):
        super().__init__()
        self.steps_per_day = steps_per_day
        self.tod_emb  = nn.Embedding(steps_per_day, emb_dim)
        self.dow_emb  = nn.Embedding(7,             emb_dim)
        self.node_emb = nn.Embedding(num_nodes,     emb_dim)
        self.proj     = nn.Linear(3 * emb_dim, hidden_dim)
        for emb in (self.tod_emb, self.dow_emb, self.node_emb):
            nn.init.trunc_normal_(emb.weight, std=0.02)

    def forward(self, x_time: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_time:   (B, N, T, 2) normalised [time-of-day, day-of-week] in [0, 1)
            node_ids: (N,) global node indices for this subgraph
        Returns:
            (B, N, T, hidden_dim) additive embedding
        """
        B, N, T, _ = x_time.shape
        spd = self.steps_per_day

        tod_idx = (x_time[..., 0] * spd).round().long().clamp(0, spd - 1)   # (B,N,T)
        dow_idx = (x_time[..., 1] * 7).round().long().clamp(0, 6)           # (B,N,T)

        e_tod  = self.tod_emb(tod_idx)                                      # (B,N,T,d)
        e_dow  = self.dow_emb(dow_idx)                                      # (B,N,T,d)
        e_node = self.node_emb(node_ids).view(1, N, 1, -1).expand(B, N, T, -1)

        e = torch.cat([e_tod, e_dow, e_node], dim=-1)                      # (B,N,T,3d)
        return self.proj(e)                                                # (B,N,T,hidden)
