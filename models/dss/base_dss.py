"""
models/dss/base_dss.py
Domain Semantic Skills (DSS) — Abstract Interface and Registry

DSS is the pluggable domain-adaptation layer of GRASP.
Formally:  DSS_domain = { T_desc, Q_llm, P_expert, K_range }

  T_desc   — node semantic description template (structured NL)
  Q_llm    — LLM partition query protocol (standardised prompt format)
  P_expert — semantic_type → expert prior affinity matrix  (K_sem × M)
  K_range  — recommended partition count range  (min_K, max_K)

Switching domain = swapping DSS.  Core pipeline SGD→SMR→BPA unchanged.

Usage:
    from models.dss import get_dss
    dss = get_dss('traffic')
    text = dss.describe_node(node_attrs)
    prompt = dss.build_partition_prompt(semantic_dist)
    prior = dss.routing_prior(sem_type_idx)   # (M,)
"""

from __future__ import annotations
import abc
import numpy as np
from typing import Dict, List, Optional, Tuple


# ─── Expert index constants (shared across all DSS) ───────────────────────────

EXPERT_D = 0   # Diffusion  — directed propagation / cascade
EXPERT_A = 1   # Attention  — multi-scale temporal peaks
EXPERT_H = 2   # Hypergraph — multi-source high-order coupling
EXPERT_L = 3   # Linear     — strong periodicity / low noise
EXPERT_G = 4   # Adaptive   — unknown / mixed patterns (fallback)

NUM_EXPERTS = 5
EXPERT_NAMES = {
    EXPERT_D: "Expert-D (Diffusion/DCRNN)",
    EXPERT_A: "Expert-A (Attention/STAEformer)",
    EXPERT_H: "Expert-H (Hypergraph)",
    EXPERT_L: "Expert-L (Linear/DLinear)",
    EXPERT_G: "Expert-G (Adaptive/GraphWaveNet)",
}


# ─── Abstract DSS ─────────────────────────────────────────────────────────────

class BaseDSS(abc.ABC):
    """
    Abstract Domain Semantic Skill.

    Subclass this for each new domain.  Only four methods are mandatory:
        describe_node()         → str  (T_desc)
        build_partition_prompt() → str  (Q_llm)
        expert_affinity_matrix() → np.ndarray  (P_expert, K_sem × M)
        k_range                 → (int, int)    (K_range)
    """

    DOMAIN: str = "base"

    # ── T_desc ────────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def describe_node(self, node_attrs: Dict) -> str:
        """
        Build a natural-language descriptor for a single node from its
        domain-specific attribute dict.

        Args:
            node_attrs: dict with domain-specific keys (see subclass docstrings)

        Returns:
            A single-line structured description string fed to the LLM encoder.
        """

    # ── Q_llm ─────────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def build_partition_prompt(self, semantic_distribution: Dict[str, float]) -> str:
        """
        Build the standardised LLM partition query prompt.

        Args:
            semantic_distribution: {semantic_type_label: fraction, ...}
                e.g. {"highway": 0.12, "residential": 0.35, ...}

        Returns:
            Full prompt string (System + User turns) ready for LLM.generate().
            Expected output format: JSON {"K": int, "labels": [str, ...]}
        """

    # ── P_expert ──────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def expert_affinity_matrix(self) -> np.ndarray:
        """
        Prior affinity matrix P_expert ∈ ℝ^{K_sem × M}.
        Rows = semantic type indices, Columns = expert indices (D/A/H/L/G).
        Values are un-normalised affinities (will be softmax'd into r⁰ₖ).

        Each row should reflect domain knowledge about which expert best fits
        that semantic type (e.g., highway → Expert-D).
        """

    # ── K_range ───────────────────────────────────────────────────────────────

    @property
    @abc.abstractmethod
    def k_range(self) -> Tuple[int, int]:
        """Recommended (min_K, max_K) partition count for this domain."""

    # ── Derived helpers (inherited, no need to override) ──────────────────────

    def routing_prior(self, sem_type_idx: int) -> np.ndarray:
        """
        r⁰ₖ = softmax( P_expert[sem_type_idx, :] )
        Hot-start routing probability for a subgraph whose dominant semantic
        type is sem_type_idx.

        Returns: (M,) float32 probability vector
        """
        P = self.expert_affinity_matrix()
        row = P[sem_type_idx % P.shape[0]]
        exp_row = np.exp(row - row.max())
        return (exp_row / exp_row.sum()).astype(np.float32)

    def routing_prior_from_embedding(
        self,
        h_sem_mean: np.ndarray,             # (d',) subgraph mean embedding
        sem_type_centroids: np.ndarray,     # (K_sem, d') type centroid embeddings
    ) -> np.ndarray:
        """
        Full formulation: r⁰ₖ = P_expert · one_hot( argmax_sem_type(h̄ₖˢᵉᵐ) )
        i.e. find closest semantic type centroid, then look up affinity row.

        Returns: (M,) float32 probability vector
        """
        sims = sem_type_centroids @ h_sem_mean / (
            np.linalg.norm(sem_type_centroids, axis=1) * np.linalg.norm(h_sem_mean) + 1e-8
        )
        sem_type_idx = int(np.argmax(sims))
        return self.routing_prior(sem_type_idx)

    # ── Operator capability profiles (E^S_domain, E^T_domain) ───────────────
    # Natural language descriptions encoded by the frozen LLM into E^S ∈ ℝ^{M_S×d}
    # and E^T ∈ ℝ^{M_T×d}. Used to compute LLM prior warm-start (Eq. 12).
    # Subclasses may override with domain-specific descriptions.

    spatial_operator_descriptions: List[str] = [
        "Diffusion convolution for directed graph propagation and upstream-downstream flow modeling along network edges",
        "Hypergraph convolution for high-order many-to-many spatial dependencies and multi-source coupling beyond pairwise edges",
        "Adaptive graph learning for unknown or mixed spatial dependencies with fully learnable adjacency matrix",
        "Spatial attention for capturing long-range non-local spatial relations between geographically dispersed nodes",
    ]

    temporal_operator_descriptions: List[str] = [
        "Linear temporal projection with seasonal decomposition for stable periodic signals and low-noise patterns",
        "Temporal self-attention for long-range temporal dependencies and complex irregular temporal patterns",
        "WaveNet-style dilated causal temporal convolution for multi-scale local temporal dynamics and sharp peaks",
    ]

    @property
    def flow_conservation_enabled(self) -> bool:
        """
        Whether to activate ℒ_flow during Phase 3 BFN fine-tuning.
        Override in domain subclass.  Default: False.
        """
        return False

    @property
    def num_semantic_types(self) -> int:
        return self.expert_affinity_matrix().shape[0]

    @property
    def expert_descriptions(self) -> List[str]:
        """Human-readable expert descriptions for LLM routing query."""
        return [EXPERT_NAMES[i] for i in range(NUM_EXPERTS)]

    def describe_semantic_types(self) -> List[str]:
        """Override to provide domain-specific semantic type labels."""
        return [f"semantic_type_{i}" for i in range(self.num_semantic_types)]

    def __repr__(self) -> str:
        return (f"<DSS domain={self.DOMAIN} "
                f"K_range={self.k_range} "
                f"K_sem={self.num_semantic_types} "
                f"flow_conservation={self.flow_conservation_enabled}>")


# ─── DSS Registry ─────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, type] = {}


def register_dss(domain: str):
    """Class decorator to register a DSS implementation."""
    def decorator(cls):
        _REGISTRY[domain.lower()] = cls
        return cls
    return decorator


def get_dss(domain: str) -> BaseDSS:
    """
    Factory function — returns a DSS instance for the given domain name.

    Args:
        domain: one of 'traffic', 'energy', 'meteorology', 'mobile'
                (case-insensitive)

    Example:
        dss = get_dss('traffic')
    """
    key = domain.lower()
    # Lazy import to trigger registration decorators
    if key not in _REGISTRY:
        _import_all_dss()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown DSS domain '{domain}'. "
            f"Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()


def list_domains() -> List[str]:
    _import_all_dss()
    return sorted(_REGISTRY.keys())


def _import_all_dss():
    """Trigger import of all DSS submodules to populate registry."""
    import importlib, os
    dss_dir = os.path.dirname(__file__)
    for fname in os.listdir(dss_dir):
        if fname.startswith("dss_") and fname.endswith(".py"):
            module_name = fname[:-3]
            importlib.import_module(f".{module_name}", package=__package__)
