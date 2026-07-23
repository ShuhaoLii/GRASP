"""
models/stage2_smr/router.py
Compositional Operator Allocation (paper §3.3).

Two separate routers for spatial and temporal operators (Eq. 12-14):
  r^{S,0}_k = Softmax(E^S · h̄_k^sem / τ_p)          LLM prior (spatial)
  r^{T,0}_k = Softmax(E^T · h̄_k^sem / τ_p)          LLM prior (temporal)
  r^S_k = Softmax(MLP^S([f_k || r̄^{S,0}_k]))         SpatialRouter
  r^T_k = Softmax(MLP^T([f_k || r̄^{T,0}_k]))         TemporalRouter

Allocation feature vector f_k ∈ ℝ^{138} (Eq. 11):
  f_k = [h̄_k^sem ∈ ℝ^128 | μ_k^stat ∈ ℝ^5 | e_k^topo ∈ ℝ^5]

SCOS (Semantic-Conditioned Operator Specialization, Eq. 15):
  h'_l = γ_l(c_k) ⊙ h_l + β_l(c_k)     where c_k = W_c · h̄_k^sem
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple


# ─── Spatial Router (MLP^S) ───────────────────────────────────────────────────

class SpatialRouter(nn.Module):
    """
    Spatial operator router (MLP^S, Eq. 13).
    r^S_k = Softmax(MLP^S([f_k || r̄^{S,0}_k])) ∈ ℝ^{M_S}
    """

    def __init__(
        self,
        feat_dim:    int = 138,
        hidden_dim:  int = 256,
        num_spatial: int = 4,      # M_S = 4 spatial operators
    ):
        super().__init__()
        self.num_spatial = num_spatial
        in_dim = feat_dim + num_spatial

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_spatial),
        )

    def forward(
        self,
        f_k:   torch.Tensor,              # (B, feat_dim) or (feat_dim,)
        r0_k:  Optional[torch.Tensor],    # (B, M_S) or (M_S,) calibrated prior
        tau:   float = 1.0,               # routing temperature: <1 sharpens (soft→hard)
    ) -> torch.Tensor:
        """Returns r^S_k ∈ ℝ^{M_S} (sums to 1)."""
        if f_k.dim() == 1:
            f_k = f_k.unsqueeze(0)
        if r0_k is None:
            r0_k = torch.ones(f_k.shape[0], self.num_spatial, device=f_k.device) / self.num_spatial
        elif r0_k.dim() == 1:
            r0_k = r0_k.unsqueeze(0)
        x = torch.cat([f_k, r0_k], dim=-1)
        return F.softmax(self.mlp(x) / tau, dim=-1)

    def route_hard(self, f_k: torch.Tensor, r0_k: Optional[torch.Tensor] = None) -> int:
        """Hard routing: returns top-1 spatial operator index (inference)."""
        with torch.no_grad():
            return self.forward(f_k, r0_k).argmax(dim=-1).item()


# ─── Temporal Router (MLP^T) ──────────────────────────────────────────────────

class TemporalRouter(nn.Module):
    """
    Temporal operator router (MLP^T, Eq. 14).
    r^T_k = Softmax(MLP^T([f_k || r̄^{T,0}_k])) ∈ ℝ^{M_T}
    """

    def __init__(
        self,
        feat_dim:     int = 138,
        hidden_dim:   int = 256,
        num_temporal: int = 3,      # M_T = 3 temporal operators
    ):
        super().__init__()
        self.num_temporal = num_temporal
        in_dim = feat_dim + num_temporal

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_temporal),
        )

    def forward(
        self,
        f_k:   torch.Tensor,              # (B, feat_dim) or (feat_dim,)
        r0_k:  Optional[torch.Tensor],    # (B, M_T) or (M_T,) calibrated prior
        tau:   float = 1.0,               # routing temperature: <1 sharpens (soft→hard)
    ) -> torch.Tensor:
        """Returns r^T_k ∈ ℝ^{M_T} (sums to 1)."""
        if f_k.dim() == 1:
            f_k = f_k.unsqueeze(0)
        if r0_k is None:
            r0_k = torch.ones(f_k.shape[0], self.num_temporal, device=f_k.device) / self.num_temporal
        elif r0_k.dim() == 1:
            r0_k = r0_k.unsqueeze(0)
        x = torch.cat([f_k, r0_k], dim=-1)
        return F.softmax(self.mlp(x) / tau, dim=-1)

    def route_hard(self, f_k: torch.Tensor, r0_k: Optional[torch.Tensor] = None) -> int:
        """Hard routing: returns top-1 temporal operator index (inference)."""
        with torch.no_grad():
            return self.forward(f_k, r0_k).argmax(dim=-1).item()


# ─── SCOS: Semantic-Conditioned Operator Specialization ───────────────────────

class SCOS(nn.Module):
    """
    Semantic-Conditioned Operator Specialization (SCOS, Eq. 15).

    For each operator layer ℓ:
      h'_ℓ = γ_ℓ(c_k) ⊙ h_ℓ + β_ℓ(c_k)
    where c_k = W_c · h̄_k^sem ∈ ℝ^{d_c}

    Applied to both spatial and temporal operators (separate instances).
    """

    def __init__(
        self,
        context_dim: int = 128,
        hidden_dim:  int = 256,
        num_layers:  int = 3,
    ):
        super().__init__()
        self.num_layers  = num_layers
        self.context_proj = nn.Linear(context_dim, context_dim)

        self.gamma_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(context_dim, context_dim),
                nn.ReLU(),
                nn.Linear(context_dim, hidden_dim),
            ) for _ in range(num_layers)
        ])
        self.beta_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(context_dim, context_dim),
                nn.ReLU(),
                nn.Linear(context_dim, hidden_dim),
            ) for _ in range(num_layers)
        ])

        for net in self.gamma_nets:
            nn.init.zeros_(net[-1].weight)
            nn.init.ones_(net[-1].bias)
        for net in self.beta_nets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def forward(
        self,
        h_sem_mean: torch.Tensor,    # (context_dim,) or (B, context_dim)
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Returns (gammas, betas) each a list of L tensors of shape (hidden_dim,) or (B, hidden_dim)."""
        c_k    = self.context_proj(h_sem_mean)
        gammas = [g(c_k) for g in self.gamma_nets]
        betas  = [b(c_k) for b in self.beta_nets]
        return gammas, betas

    def modulate(self, h: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Apply FiLM: h' = γ ⊙ h + β (broadcasts over batch/node dims)."""
        while gamma.dim() < h.dim():
            gamma = gamma.unsqueeze(-2)
            beta  = beta.unsqueeze(-2)
        return gamma * h + beta


# ─── LLM Prior Computation ────────────────────────────────────────────────────

def compute_llm_priors(
    E_S:         np.ndarray,   # (M_S, d') spatial operator embeddings
    E_T:         np.ndarray,   # (M_T, d') temporal operator embeddings
    h_sem_means: np.ndarray,   # (K, d') per-subgraph semantic centroids
    tau_p:       float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute LLM-derived priors for spatial and temporal operators (Eq. 12).
      r^{S,0}_k = Softmax(E^S · h̄_k^sem / τ_p)
      r^{T,0}_k = Softmax(E^T · h̄_k^sem / τ_p)

    Returns:
      r_S0: (K, M_S) spatial priors
      r_T0: (K, M_T) temporal priors
    """
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    # Normalize embeddings for cosine similarity
    E_S_norm = E_S / (np.linalg.norm(E_S, axis=1, keepdims=True) + 1e-8)
    E_T_norm = E_T / (np.linalg.norm(E_T, axis=1, keepdims=True) + 1e-8)
    h_norm   = h_sem_means / (np.linalg.norm(h_sem_means, axis=1, keepdims=True) + 1e-8)

    # (K, M_S) and (K, M_T)
    logits_S = (h_norm @ E_S_norm.T) / tau_p
    logits_T = (h_norm @ E_T_norm.T) / tau_p

    return _softmax(logits_S).astype(np.float32), _softmax(logits_T).astype(np.float32)


def calibrate_priors(
    r_S0:     np.ndarray,   # (K, M_S) LLM spatial priors
    r_T0:     np.ndarray,   # (K, M_T) LLM temporal priors
    r_S_emp:  np.ndarray,   # (K, M_S) empirical spatial preferences
    r_T_emp:  np.ndarray,   # (K, M_T) empirical temporal preferences
    alpha:    float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fuse LLM priors with empirical preferences (Eq. 18-19).
      r̄^{S,0}_k = α·r^{S,0}_k + (1-α)·r^{S,emp}_k
      r̄^{T,0}_k = α·r^{T,0}_k + (1-α)·r^{T,emp}_k
    """
    r_S_cal = alpha * r_S0 + (1 - alpha) * r_S_emp
    r_T_cal = alpha * r_T0 + (1 - alpha) * r_T_emp
    # Re-normalize to ensure valid probability distributions
    r_S_cal /= r_S_cal.sum(axis=1, keepdims=True) + 1e-8
    r_T_cal /= r_T_cal.sum(axis=1, keepdims=True) + 1e-8
    return r_S_cal.astype(np.float32), r_T_cal.astype(np.float32)


# ─── Allocation Feature Builder ───────────────────────────────────────────────

def build_subgraph_features(
    h_sem_mean:    np.ndarray,    # (d',) mean semantic embedding
    node_features: np.ndarray,    # (N_sub, T) signal series
    adj_sub:       np.ndarray,    # (N_sub, N_sub) subgraph adjacency
) -> np.ndarray:
    """
    Build f_k ∈ ℝ^{138} = [h̄_k^sem ‖ μ_k^stat ‖ e_k^topo] (Eq. 11).
    """
    speed = node_features if node_features.ndim == 2 else node_features[:, :, 0]
    mean_speed = speed.mean()
    variance   = speed.var()
    peak_ratio = float(speed[:, 84:108].mean() / (speed[:, 204:228].mean() + 1e-8)) if speed.shape[1] > 228 else 1.0
    weekday_rat = 0.71
    density = (adj_sub > 0).sum() / (adj_sub.shape[0] ** 2 + 1e-8)
    mu_stat = np.array([mean_speed, variance, peak_ratio, weekday_rat, density], dtype=np.float32)

    degree = (adj_sub > 0).sum(axis=1).astype(np.float32)
    mean_deg    = degree.mean()
    edge_density = density
    A2 = adj_sub @ adj_sub
    triangles   = np.diag(A2 @ adj_sub).sum() / 6.0
    triples     = (degree * (degree - 1)).sum() / 2.0
    clust_coeff = triangles / (triples + 1e-8)
    bridge_ratio = float((degree == 1).mean())
    e_topo = np.array([mean_deg, 0.0, clust_coeff, edge_density, bridge_ratio], dtype=np.float32)

    return np.concatenate([h_sem_mean, mu_stat, e_topo], axis=0)   # (138,)


# ─── Legacy: SemanticRouter (kept for backward compatibility) ─────────────────

class SemanticRouter(nn.Module):
    """
    [LEGACY] Single router over monolithic experts.
    Use SpatialRouter + TemporalRouter for paper-aligned factorized allocation.
    """

    def __init__(
        self,
        feat_dim:    int = 138,
        hidden_dim:  int = 256,
        num_experts: int = 5,
        prior_dim:   int = 5,
    ):
        super().__init__()
        self.num_experts = num_experts
        in_dim = feat_dim + prior_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_experts),
        )

    def forward(self, f_k: torch.Tensor, r0_k: Optional[torch.Tensor]) -> torch.Tensor:
        if f_k.dim() == 1:
            f_k = f_k.unsqueeze(0)
        if r0_k is None:
            r0_k = torch.ones(f_k.shape[0], self.num_experts, device=f_k.device) / self.num_experts
        elif r0_k.dim() == 1:
            r0_k = r0_k.unsqueeze(0)
        x = torch.cat([f_k, r0_k], dim=-1)
        return F.softmax(self.mlp(x), dim=-1)

    def route_hard(self, f_k: torch.Tensor, r0_k: Optional[torch.Tensor] = None) -> int:
        with torch.no_grad():
            return self.forward(f_k, r0_k).argmax(dim=-1).item()


# ─── Backward-compatibility alias ─────────────────────────────────────────────
SCES = SCOS   # renamed to SCOS in paper; keep alias to avoid import errors
