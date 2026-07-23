"""
models/stage3_bpa/bfn.py
Stage III: Boundary-Aware Prediction Aggregation

Boundary Fusion Network (BFN):
  For boundary nodes vᵢ ∈ Ω (appearing in multiple subgraphs),
  fuse predictions from all contributing subgraphs via semantic-aware attention:

    ŷᵢᶠⁱⁿᵃˡ = Σₖ αᵢₖ · ŷᵢ⁽ᵏ⁾
    αᵢₖ = softmax(qᵢ · Kᵢₖᵀ / √d)

  Query qᵢ: from node's historical features
  Key Kᵢₖ:  fused from subgraph semantic context h̄ₖˢᵉᵐ + local GNN feature
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class BoundaryFusionNetwork(nn.Module):
    """
    Fuses multi-subgraph predictions at boundary nodes.
    
    Args:
        attn_dim:    attention key/query dimension d
        hidden_dim:  feature projection dimension
        num_experts: M (max subgraphs a boundary node can appear in)
        context_dim: d' (semantic embedding dimension)
    """

    def __init__(
        self,
        attn_dim:    int = 64,
        hidden_dim:  int = 64,
        num_experts: int = 5,
        context_dim: int = 128,
        in_steps:    int = 12,
        in_channels: int = 1,
    ):
        super().__init__()
        self.attn_dim = attn_dim

        # Query: project historical features → query vector
        self.query_proj = nn.Sequential(
            nn.Linear(in_steps * in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, attn_dim),
        )

        # Key: project (semantic context + local GNN feature) → key vector
        self.key_proj = nn.Sequential(
            nn.Linear(context_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, attn_dim),
        )

        # Local feature encoder for each subgraph's boundary prediction
        self.local_enc = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        boundary_preds: Dict[int, torch.Tensor],   # {node_id: [(pred, k)] ...}
        boundary_hist:  torch.Tensor,              # (|Ω|, T_in, C)
        sem_contexts:   torch.Tensor,              # (K, d') subgraph semantic means
        subgraph_assignments: Dict[int, List[int]],# {node_id: [k1, k2, ...]}
    ) -> torch.Tensor:
        """
        Returns fused predictions for all boundary nodes.
        Output: (|Ω|, T_out, C)
        
        NOTE: In practice, boundary_preds is a dict mapping
        global node indices to list of (prediction, subgraph_id) tuples.
        """
        # Simplified implementation: for each boundary node, weighted fusion
        fused = []
        for i, (node_id, pred_list) in enumerate(boundary_preds.items()):
            hist_i = boundary_hist[i].flatten(0)            # (T_in * C,)
            q_i    = self.query_proj(hist_i)                # (attn_dim,)

            keys   = []
            preds  = []
            for pred_k, k in pred_list:
                c_k    = sem_contexts[k]                    # (d',)
                local  = self.local_enc(pred_k.mean(dim=0)) # (hidden_dim,) approx
                k_ik   = self.key_proj(torch.cat([c_k, local], dim=-1))
                keys.append(k_ik)
                preds.append(pred_k)

            K_mat  = torch.stack(keys, dim=0)     # (num_sources, attn_dim)
            scores = (q_i @ K_mat.T) / (self.attn_dim ** 0.5)   # (num_sources,)
            alpha  = F.softmax(scores, dim=-1)    # (num_sources,)

            pred_stack = torch.stack(preds, dim=0)   # (num_sources, T_out, C)
            fused_i    = (alpha.view(-1, 1, 1) * pred_stack).sum(dim=0)   # (T_out, C)
            fused.append(fused_i)

        return torch.stack(fused, dim=0)   # (|Ω|, T_out, C)


class FlowConservationLoss(nn.Module):
    """
    Optional soft flow conservation constraint at junction nodes.
    ℒ_flow = (1/|V_jct|) Σ_{v∈V_jct} ‖Σⱼ ŷᵥⱼⁱⁿ - Σⱼ ŷᵥⱼᵒᵘᵗ‖²

    v3: Activation is domain-conditional, controlled by DSS.flow_conservation_enabled.
      - Traffic:     ON  (intersection flow balance)
      - Energy:      ON  (node-level power balance)
      - Meteorology: OFF (no conservation law)
      - Mobile:      OFF (no physical conservation)

    Usage:
        from models.dss import get_dss
        dss = get_dss(cfg['data']['domain'])
        loss_fn = FlowConservationLoss(enabled=dss.flow_conservation_enabled)
    """

    def __init__(self, enabled: bool = False):
        super().__init__()
        self.enabled = enabled

    def forward(
        self,
        pred:          torch.Tensor,      # (B, N, T_out, C)
        in_edge_idx:   torch.Tensor,
        out_edge_idx:  torch.Tensor,
        junction_mask: torch.Tensor,      # (N,) boolean
    ) -> torch.Tensor:
        if not self.enabled or junction_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=False)

        junction_pred = pred[:, junction_mask, :, :]    # (B, |V_jct|, T, C)
        # Placeholder: proper implementation needs edge-level flow predictions
        # Full impl: inflow  = sum of preds of incoming neighbour nodes
        #            outflow = sum of preds of outgoing neighbour nodes
        inflow  = junction_pred
        outflow = junction_pred
        return ((inflow - outflow) ** 2).mean()


def identify_boundary_nodes(
    partition_masks: List[np.ndarray],
    r_hop_masks: List[np.ndarray],
    adj: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Find boundary nodes using two complementary definitions:
      (a) r_hop > 0: nodes appearing in ≥2 r-hop expanded subgraphs (overlap)
      (b) r_hop = 0: nodes with at least one cross-partition edge (graph interface)

    Returns boolean array (N,) marking boundary nodes Ω.
    """
    N = len(partition_masks[0])

    # Definition (a): r-hop overlap
    count = np.zeros(N, dtype=np.int32)
    for mask in r_hop_masks:
        count += mask.astype(np.int32)
    if count.max() > 1:
        return count > 1

    # Definition (b): graph-topology interface (r_hop=0 case)
    if adj is None:
        return count > 1   # fallback: no adjacency info → no boundary nodes

    node_part = np.full(N, -1, dtype=np.int32)
    for k, mask in enumerate(partition_masks):
        node_part[mask] = k

    adj_binary = (np.asarray(adj) > 0).astype(np.int32)   # (N, N)
    same_part  = (node_part[:, None] == node_part[None, :])  # (N, N)
    return (adj_binary & ~same_part).any(axis=1)              # (N,)
