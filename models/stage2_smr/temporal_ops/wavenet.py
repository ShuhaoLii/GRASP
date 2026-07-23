"""
models/stage2_smr/temporal_ops/wavenet.py
Temporal operator: WaveNet-style dilated causal TCN (paper §3.3).

Inductive bias: multi-scale local temporal dynamics.
Suitable for: traffic with rush-hour peaks, cascading events.

Input:  Z^S (B, N, T, H)
Output: Ŷ   (B, N, T_out, C_out)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class GatedTCNBlock(nn.Module):
    """Dilated causal gated temporal convolution."""

    def __init__(self, d: int, kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.pad         = pad
        self.filter_conv = nn.Conv1d(d, d, kernel_size, dilation=dilation)
        self.gate_conv   = nn.Conv1d(d, d, kernel_size, dilation=dilation)
        self.residual    = nn.Conv1d(d, d, 1)
        self.norm        = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (*, d, T) → (*, d, T)"""
        x_pad = F.pad(x, (self.pad, 0))
        f = torch.tanh(self.filter_conv(x_pad))
        g = torch.sigmoid(self.gate_conv(x_pad))
        out = f * g + self.residual(x)
        # LayerNorm over last dim after permute
        out = self.norm(out.transpose(-1, -2)).transpose(-1, -2)
        return out


class TemporalWaveNet(nn.Module):
    """
    Temporal operator: WaveNet-style dilated causal TCN on Z^S.
    Dilation doubles each layer for exponentially growing receptive field.
    """

    OP_ID = "temporal_wavenet"

    def __init__(
        self,
        in_steps:     int,
        out_steps:    int,
        hidden_dim:   int,
        out_channels: int,
        num_layers:   int = 3,
        dropout:      float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.out_steps    = out_steps
        self.out_channels = out_channels
        self.num_layers   = num_layers
        self.hidden_dim   = hidden_dim

        self.tcn_layers = nn.ModuleList()
        dilation = 1
        for _ in range(num_layers):
            self.tcn_layers.append(GatedTCNBlock(hidden_dim, kernel_size=2, dilation=dilation))
            dilation *= 2

        self.dropout  = nn.Dropout(dropout)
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
        # Merge B*N and operate on T dim
        h = z_s.reshape(B * N, T, H).permute(0, 2, 1)   # (B*N, H, T)

        for l in range(self.num_layers):
            h = self.tcn_layers[l](h)
            if gammas is not None and betas is not None:
                g = gammas[l].view(1, -1, 1)
                b = betas[l].view(1, -1, 1)
                h = g * h + b

        # Use last time step
        h_last = h[:, :, -1]                              # (B*N, H)
        out = self.out_proj(self.dropout(h_last))          # (B*N, T_out*C)
        out = out.reshape(B, N, self.out_steps, self.out_channels)
        return out
