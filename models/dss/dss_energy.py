"""
models/dss/dss_energy.py
DSS-2: Energy Domain Semantic Skill

Node type: Power metering nodes / smart meters / charging stations
Semantic attributes:
  - user_type:  industrial / commercial / residential / public
  - grid_level: transmission / distribution / low-voltage
  - peak_valley: peak-valley ratio, avg load factor
  - capacity:   installed capacity, load rate

Semantic types (K_sem = 4):
  0  industrial_steady    — 工业负荷，24 h 平稳
  1  commercial_bimodal   — 商业/居民负荷，工作日双峰
  2  public_event         — 公共负荷，事件驱动
  3  cascade_fault        — 级联停电场景 / 关键节点

Expert affinity:
  industrial  → Expert-L (linear, strong periodicity)
  commercial  → Expert-A (attention, bimodal peaks)
  public      → Expert-G (adaptive, irregular events)
  cascade     → Expert-D (diffusion, fault propagation)

K_range: (4, 8) — energy grids typically fewer semantic groups
"""

import numpy as np
from typing import Dict, List, Tuple

from .base_dss import BaseDSS, register_dss
from .base_dss import EXPERT_D, EXPERT_A, EXPERT_H, EXPERT_L, EXPERT_G


@register_dss("energy")
class EnergyDSS(BaseDSS):

    DOMAIN = "energy"

    SEMANTIC_TYPES = [
        "industrial_steady",
        "commercial_bimodal",
        "public_event_driven",
        "cascade_critical",
    ]

    USER_TYPES = {0: "industrial", 1: "commercial", 2: "residential", 3: "public"}
    GRID_LEVELS = {0: "transmission", 1: "distribution", 2: "low_voltage"}

    # ── T_desc ────────────────────────────────────────────────────────────────

    def describe_node(self, node_attrs: Dict) -> str:
        nid         = node_attrs.get("node_id", "?")
        user_type   = self.USER_TYPES.get(int(node_attrs.get("user_type", 1)), "commercial")
        grid_level  = self.GRID_LEVELS.get(int(node_attrs.get("grid_level", 1)), "distribution")
        peak_valley = node_attrs.get("peak_valley_ratio", 1.5)
        load_factor = node_attrs.get("load_factor", 0.6)
        capacity    = node_attrs.get("capacity_kw", 100.0)
        is_critical = node_attrs.get("is_critical", False)
        return (
            f"Node {nid}: domain=energy, user_type={user_type}, "
            f"grid_level={grid_level}, "
            f"load=[peak_valley_ratio:{peak_valley:.2f}, load_factor:{load_factor:.2f}, "
            f"capacity_kw:{capacity:.0f}], "
            f"critical_node:{is_critical}"
        )

    # ── Q_llm ─────────────────────────────────────────────────────────────────

    def build_partition_prompt(self, semantic_distribution: Dict[str, float]) -> str:
        dist_str  = ", ".join(f"{k}: {v*100:.1f}%" for k, v in semantic_distribution.items())
        min_k, max_k = self.k_range
        return (
            "[System] You are an expert in smart grid analysis and energy demand forecasting.\n"
            "[User] A power grid network has the following node distribution:\n"
            f"  {dist_str}\n"
            f"Identify K natural semantic partitions (recommended range: {min_k}-{max_k}).\n"
            "For each partition provide a semantic label and the best-fit forecasting model.\n"
            "Expert options: linear (industrial steady), attention (commercial bimodal), "
            "adaptive (event-driven), diffusion (fault cascade).\n"
            'Output ONLY valid JSON: {"K": <int>, "labels": ["<label>", ...]}\n'
            "[Assistant]"
        )

    # ── P_expert ──────────────────────────────────────────────────────────────

    def expert_affinity_matrix(self) -> np.ndarray:
        """
        P_expert shape: (4 semantic_types, 5 experts)
        Rows:  industrial / commercial / public / cascade
        Cols:  D / A / H / L / G
        """
        P = np.array([
        #        D     A     H     L     G
            [0.5, 1.0, 0.5, 5.0, 1.0],  # industrial_steady   → L dominant
            [0.5, 5.0, 1.0, 1.5, 1.0],  # commercial_bimodal  → A dominant (also residential)
            [1.0, 1.5, 1.0, 0.5, 5.0],  # public_event        → G dominant
            [5.0, 0.5, 1.0, 0.5, 1.0],  # cascade_critical    → D dominant (fault propagation)
        ], dtype=np.float32)
        return P

    @property
    def k_range(self) -> Tuple[int, int]:
        return (4, 8)

    @property
    def flow_conservation_enabled(self) -> bool:
        return True   # node-level power balance constraint active

    def describe_semantic_types(self) -> List[str]:
        return self.SEMANTIC_TYPES
