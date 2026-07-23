"""
models/stage1_sgd/semantic_cluster.py
Stage I: Semantic Graph Decomposition (SGD)

Learns soft partition assignment matrix A ∈ ℝᴺˣᴷ via multi-constraint clustering:
  min_C  ℒ_SGD = ℒ_sem + λ₁·ℒ_bal + λ₂·ℒ_cut
with Gumbel-Softmax annealing for discrete partition decision.

Note: ℒ_conn (connectivity loss) is intentionally disabled — semantically similar
nodes may belong to the same cluster regardless of spatial adjacency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple


class SemanticGraphDecomposer(nn.Module):
    """
    Learnable soft partition assignment for N nodes into K subgraphs.
    
    Args:
        N:         number of nodes
        K:         number of partitions
        embed_dim: d' (semantic embedding dimension, e.g. 128)
        anchor_embeddings: optional (K, d') tensor — LLM anchor hot-start
    """

    def __init__(
        self,
        N: int,
        K: int,
        embed_dim: int = 128,
        anchor_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.N = N
        self.K = K
        self.embed_dim = embed_dim

        # Cluster centers C ∈ ℝᴷˣᵈ'
        self.centers = nn.Parameter(
            anchor_embeddings.clone() if anchor_embeddings is not None
            else torch.randn(K, embed_dim)
        )

    def forward(
        self,
        h_sem: torch.Tensor,     # (N, d')
        tau: float = 1.0,        # Gumbel-Softmax temperature
        hard: bool = False,      # hard one-hot assignment
    ) -> torch.Tensor:
        """
        Returns soft assignment A ∈ ℝᴺˣᴷ (rows sum to 1).
        """
        # Cosine similarity: (N, K)
        h_norm = F.normalize(h_sem, dim=-1)
        c_norm = F.normalize(self.centers, dim=-1)
        logits = h_norm @ c_norm.T / tau          # (N, K)

        if hard:
            # Straight-through Gumbel-Softmax
            return F.gumbel_softmax(logits, tau=tau, hard=True)
        else:
            return F.softmax(logits, dim=-1)

    def get_partition_masks(self, h_sem: torch.Tensor) -> List[np.ndarray]:
        """Hard partition: returns K boolean arrays of shape (N,)."""
        with torch.no_grad():
            A = self.forward(h_sem, tau=0.01, hard=True)   # (N, K)
            assignment = A.argmax(dim=-1).cpu().numpy()    # (N,)
        return [assignment == k for k in range(self.K)]


class SGDLoss(nn.Module):
    """
    Multi-constraint SGD loss:
      ℒ_SGD = ℒ_sem + λ_bal·ℒ_bal + λ_cut·ℒ_cut
    (ℒ_conn disabled: non-adjacent distant nodes may share the same cluster)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.lambda_bal = cfg["sgd"]["lambda_bal"]
        self.lambda_cut = cfg["sgd"]["lambda_cut"]

    def forward(
        self,
        A: torch.Tensor,        # (N, K) soft assignment
        h_sem: torch.Tensor,    # (N, d') semantic embeddings
        adj: torch.Tensor,      # (N, N) adjacency matrix
    ) -> Tuple[torch.Tensor, dict]:
        L_sem = self._semantic_loss(A, h_sem)
        L_bal = self._balance_loss(A)
        L_cut = self._cut_loss(A, adj)

        total = L_sem + self.lambda_bal * L_bal + self.lambda_cut * L_cut
        return total, {
            "L_sem": L_sem.item(), "L_bal": L_bal.item(),
            "L_cut": L_cut.item(),
        }

    def _semantic_loss(self, A: torch.Tensor, h_sem: torch.Tensor) -> torch.Tensor:
        """
        Maximize intra-cluster semantic similarity (Eq. 6).
        ℒ_sem = -(1/K) Σₖ (1/|Vₖ|²) Σᵢ,ⱼ∈Vₖ cos_sim(h̃ᵢ, h̃ⱼ)

        Efficient computation via soft assignment:
          Σᵢ,ⱼ Aᵢₖ·Aⱼₖ·h̃ᵢ·h̃ⱼ = ‖Σᵢ Aᵢₖ·h̃ᵢ‖²
        So: ℒ_sem = -(1/K) Σₖ ‖cluster_sum_k‖² / nₖ²
                  = -(1/K) Σₖ ‖centroid_k‖²
        """
        h_norm = F.normalize(h_sem, dim=-1)          # (N, d')
        cluster_sums = A.T @ h_norm                  # (K, d') = Σᵢ Aᵢₖ·h̃ᵢ
        n_k = A.sum(dim=0) + 1e-8                    # (K,) soft cluster sizes
        centroid_norm_sq = (cluster_sums * cluster_sums).sum(dim=-1) / (n_k ** 2)  # (K,)
        return -centroid_norm_sq.mean()

    def _balance_loss(self, A: torch.Tensor) -> torch.Tensor:
        """
        Penalize imbalanced partition sizes (Eq. 7).
        ℒ_bal = (1/K) Σₖ (|Vₖ|/N - 1/K)²
        """
        N = float(A.shape[0])
        K = float(A.shape[1])
        n_k = A.sum(dim=0)           # (K,) soft cluster sizes
        return ((n_k / N - 1.0 / K) ** 2).mean()

    def _connectivity_loss(self, A: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Encourage nodes in same cluster to be connected.
        ℒ_conn = Σₖ (1 - ratio of internal edges that are connected)
        Approximated via: -Σᵢⱼ Aᵢₖ·Aⱼₖ·adj[i,j] / Σᵢⱼ Aᵢₖ·Aⱼₖ
        """
        # (K,) numerator and denominator
        A_outer = torch.einsum("ik,jk->ijk", A, A)    # (N, N, K)
        connected = (A_outer * adj.unsqueeze(-1)).sum(dim=(0, 1))   # (K,)
        total     = A_outer.sum(dim=(0, 1)) + 1e-8    # (K,)
        return 1.0 - (connected / total).mean()

    def _cut_loss(self, A: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Minimize cross-partition edges.
        ℒ_cut = Σᵢⱼ adj[i,j] · (1 - Σₖ Aᵢₖ·Aⱼₖ)
               = Σᵢⱼ adj[i,j] - Σᵢⱼ Σₖ Aᵢₖ·adj[i,j]·Aⱼₖ
        """
        same_cluster = torch.einsum("ik,jk->ij", A, A)   # (N, N)
        cross_edges  = adj * (1.0 - same_cluster)
        return cross_edges.sum() / (adj.sum() + 1e-8)
