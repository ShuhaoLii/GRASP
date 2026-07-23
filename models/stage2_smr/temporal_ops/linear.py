"""
models/stage2_smr/temporal_ops/linear.py
Temporal operator: Linear decomposition (paper §3.3).

Inductive bias: stable periodicity, low-noise seasonal patterns.
Suitable for: suburban residential traffic, industrial energy load.

Input:  Z^S (B, N, T, H)
Output: Ŷ   (B, N, T_out, C_out)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class MovingAvg(nn.Module):
    """Causal moving average for trend extraction."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (*, T) → trend (*, T)  [last dim = T]"""
        orig = x.shape
        x_flat = x.reshape(-1, orig[-1])         # (*, T)
        pad    = self.kernel_size - 1
        x_pad  = F.pad(x_flat, (pad, 0))
        trend  = self.avg(x_pad.unsqueeze(1)).squeeze(1)
        return trend.reshape(orig)


class TemporalLinear(nn.Module):
    """
    Temporal operator: linear decomposition on Z^S (B, N, T, H).

    Decomposes along the T dimension via moving-average (trend + seasonal),
    applies weight-shared Linear(T → T_out) across all H channels at once,
    then projects H → C_out.
    """

    OP_ID = "temporal_linear"

    def __init__(
        self,
        in_steps:     int,
        out_steps:    int,
        hidden_dim:   int,
        out_channels: int,
        dropout:      float = 0.1,
        kernel_size:  int = 7,
        **kwargs,
    ):
        super().__init__()
        self.out_steps    = out_steps
        self.out_channels = out_channels
        self.decomp       = MovingAvg(kernel_size)

        # Single weight-shared Linear for T→T_out (applied to last=T dim after permute)
        self.trend_proj    = nn.Linear(in_steps, out_steps)
        self.seasonal_proj = nn.Linear(in_steps, out_steps)

        # Project hidden_dim → out_channels
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_channels),
        )

    def forward(
        self,
        z_s:    torch.Tensor,
        gammas: Optional[List[torch.Tensor]] = None,
        betas:  Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """z_s: (B, N, T, H) → (B, N, T_out, C)"""
        B, N, T, H = z_s.shape

        # Permute to (B, N, H, T) for Linear on T dimension
        x = z_s.permute(0, 1, 3, 2)           # (B, N, H, T)
        trend    = self.decomp(x)              # (B, N, H, T)
        seasonal = x - trend

        # Linear T → T_out (weight-shared across B, N, H)
        out = (self.trend_proj(trend) +
               self.seasonal_proj(seasonal))   # (B, N, H, T_out)

        # Back to (B, N, T_out, H)
        out = out.permute(0, 1, 3, 2)          # (B, N, T_out, H)

        # Apply SCOS FiLM over the H dimension if provided
        if gammas is not None and betas is not None:
            for g, b in zip(gammas, betas):
                out = g.view(1, 1, 1, -1) * out + b.view(1, 1, 1, -1)

        return self.out_proj(out)              # (B, N, T_out, C)
