"""
models/dss/dss_mobile.py
DSS-4: Mobile / Cellular Network Domain Semantic Skill

Node type: Base stations (BS) — macro / micro / hotspot
Semantic attributes:
  - bs_type:      macro_cell / micro_cell / hotspot
  - coverage_zone: commercial / residential / transit_hub / rural
  - user_density: peak user count, mobility index
  - band_config:  frequency band, capacity tier

Semantic types (K_sem = 4):
  0  commercial_bimodal   — 商业区，工作日早晚高峰
  1  residential_night    — 住宅区，夜晚偏高
  2  hub_event_burst      — 枢纽/场馆，交通事件突变
  3  dynamic_switching    — 高动态切换热点，节假日模式剧烈切换

Expert affinity:
  commercial  → Expert-A (multi-scale attention, bimodal)
  residential → Expert-A (similar but slower rhythm)
  hub_burst   → Expert-H (hypergraph, multi-source handover)
  dynamic     → Expert-G (adaptive, high variance patterns)
  regular     → Expert-L (linear, predictable coverage areas)

K_range: (4, 10) — urban cellular networks
"""

import numpy as np
from typing import Dict, List, Tuple

from .base_dss import BaseDSS, register_dss
from .base_dss import EXPERT_D, EXPERT_A, EXPERT_H, EXPERT_L, EXPERT_G


@register_dss("mobile")
@register_dss("cellular")   # alias
class MobileDSS(BaseDSS):

    DOMAIN = "mobile"

    SEMANTIC_TYPES = [
        "commercial_bimodal",
        "residential_night",
        "hub_event_burst",
        "dynamic_switching",
    ]

    BS_TYPES    = {0: "macro_cell", 1: "micro_cell", 2: "hotspot"}
    ZONE_TYPES  = {0: "commercial", 1: "residential", 2: "transit_hub", 3: "rural"}

    # ── T_desc ────────────────────────────────────────────────────────────────

    def describe_node(self, node_attrs: Dict) -> str:
        nid         = node_attrs.get("node_id", "?")
        bs_type     = self.BS_TYPES.get(int(node_attrs.get("bs_type", 0)), "macro_cell")
        zone        = self.ZONE_TYPES.get(int(node_attrs.get("coverage_zone", 0)), "commercial")
        peak_users  = node_attrs.get("peak_user_count", 500)
        mobility    = node_attrs.get("mobility_index", 0.4)
        band        = node_attrs.get("frequency_band_ghz", 2.6)
        capacity    = node_attrs.get("capacity_tier", "medium")
        holiday_var = node_attrs.get("holiday_variance", 0.3)
        return (
            f"Node {nid}: domain=mobile, bs_type={bs_type}, coverage_zone={zone}, "
            f"users=[peak:{peak_users}, mobility_index:{mobility:.2f}], "
            f"band={band}GHz, capacity={capacity}, "
            f"holiday_pattern_variance:{holiday_var:.2f}"
        )

    # ── Q_llm ─────────────────────────────────────────────────────────────────

    def build_partition_prompt(self, semantic_distribution: Dict[str, float]) -> str:
        dist_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in semantic_distribution.items())
        min_k, max_k = self.k_range
        return (
            "[System] You are an expert in cellular network traffic analysis and mobile demand forecasting.\n"
            "[User] A base station network has the following coverage zone distribution:\n"
            f"  {dist_str}\n"
            f"Identify K natural semantic partitions (recommended range: {min_k}-{max_k}).\n"
            "Consider: commercial areas (bimodal weekday peaks), residential (night-heavy), "
            "transit hubs (event bursts, high user mobility), dynamic hotspots (holiday switching).\n"
            "Expert options: attention (commercial/residential bimodal), hypergraph (hub handover), "
            "adaptive (high-dynamics), linear (regular coverage), diffusion (signal propagation).\n"
            'Output ONLY valid JSON: {"K": <int>, "labels": ["<label>", ...]}\n'
            "[Assistant]"
        )

    # ── P_expert ──────────────────────────────────────────────────────────────

    def expert_affinity_matrix(self) -> np.ndarray:
        """
        P_expert shape: (4 semantic_types, 5 experts)
        Rows:  commercial / residential / hub_burst / dynamic
        Cols:  D / A / H / L / G
        """
        P = np.array([
        #        D     A     H     L     G
            [0.5, 5.0, 1.0, 1.5, 1.0],  # commercial_bimodal → A
            [0.5, 4.0, 0.5, 2.0, 1.0],  # residential_night  → A (slower), L secondary
            [1.0, 1.5, 5.0, 0.5, 1.5],  # hub_event_burst    → H (multi-source handover)
            [0.5, 1.5, 1.5, 1.0, 5.0],  # dynamic_switching  → G (adaptive, holiday variance)
        ], dtype=np.float32)
        return P

    @property
    def k_range(self) -> Tuple[int, int]:
        return (4, 10)

    @property
    def flow_conservation_enabled(self) -> bool:
        return False   # no physical conservation law for mobile traffic

    def describe_semantic_types(self) -> List[str]:
        return self.SEMANTIC_TYPES
