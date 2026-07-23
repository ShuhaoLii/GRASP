"""
models/stage2_smr/spatial_ops/
Spatial operator library F^S = {f^{S,(m)}} (4 operators, paper §3.3).

Each operator:
  Input:  x (B, N, T, C) + optional graph structure
  Output: Z^S (B, N, T, H)  — spatially-processed representation, time dim preserved

Operators:
  0: SpatialDiffusion      — directed diffusion convolution
  1: SpatialHypergraph     — high-order hypergraph convolution
  2: SpatialAdaptiveGraph  — adaptive learnable adjacency
  3: SpatialAttention      — spatial multi-head attention
"""

from .diffusion import SpatialDiffusion
from .hypergraph import SpatialHypergraph
from .adaptive_graph import SpatialAdaptiveGraph
from .spatial_attention import SpatialAttention

SPATIAL_OPS = [SpatialDiffusion, SpatialHypergraph, SpatialAdaptiveGraph, SpatialAttention]
NUM_SPATIAL_OPS = 4

__all__ = [
    "SpatialDiffusion",
    "SpatialHypergraph",
    "SpatialAdaptiveGraph",
    "SpatialAttention",
    "SPATIAL_OPS",
    "NUM_SPATIAL_OPS",
]
