"""
models/stage2_smr/temporal_ops/
Temporal operator library F^T = {f^{T,(n)}} (3 operators, paper §3.3).

Each operator:
  Input:  Z^S (B, N, T, H)  — spatially-processed representation from spatial op
  Output: Ŷ   (B, N, T_out, C)  — temporal prediction

Operators:
  0: TemporalLinear       — linear decomposition for stable periodicity
  1: TemporalAttentionOp  — temporal attention for long-range dependencies
  2: TemporalWaveNet      — WaveNet-style dilated TCN for multi-scale dynamics
"""

from .linear import TemporalLinear
from .temporal_attention import TemporalAttentionOp
from .wavenet import TemporalWaveNet

TEMPORAL_OPS = [TemporalLinear, TemporalAttentionOp, TemporalWaveNet]
NUM_TEMPORAL_OPS = 3

__all__ = [
    "TemporalLinear",
    "TemporalAttentionOp",
    "TemporalWaveNet",
    "TEMPORAL_OPS",
    "NUM_TEMPORAL_OPS",
]
