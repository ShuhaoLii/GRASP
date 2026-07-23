"""
models/dss/dss_traffic.py
DSS-1: Traffic Domain Semantic Skill

Node type: Road sensors / detectors
Semantic attributes:
  - road_type:  highway / arterial / collector / local / ramp
  - poi_density: ℝ⁶ — retail / food / hub / education / office / residential
  - zone:       commercial / residential / industrial / transit_hub / mixed
  - traffic_stats: peak_ratio, mean_speed, weekday_ratio, variance

Semantic types (K_sem = 5):
  0  highway_propagation   — 高速/快速路，传播扩散动力学
  1  cbd_tidal             — CBD/商业，潮汐双峰
  2  residential_regular   — 住宅区，早晚规律性强
  3  transit_hub           — 交通枢纽，多模态叠加
  4  mixed_unknown         — 混合功能区，兜底

Expert affinity:
  highway    → Expert-D (diffusion propagation)
  cbd        → Expert-A (multi-scale attention)
  residential→ Expert-L (linear/periodic decomp)
  hub        → Expert-H (hypergraph multi-source)
  mixed      → Expert-G (adaptive graph, fallback)

K_range: (5, 12) for typical urban networks
"""

import numpy as np
from typing import Dict, List, Tuple

from .base_dss import BaseDSS, register_dss
from .base_dss import EXPERT_D, EXPERT_A, EXPERT_H, EXPERT_L, EXPERT_G


@register_dss("traffic")
class TrafficDSS(BaseDSS):

    DOMAIN = "traffic"

    # Semantic type index → human label
    SEMANTIC_TYPES = [
        "highway_propagation",
        "cbd_tidal",
        "residential_regular",
        "transit_hub",
        "mixed_unknown",
    ]

    POI_CATS = ["retail", "food_beverage", "transit_hub", "education", "office", "residential"]

    ROAD_TYPES = {0: "highway", 1: "arterial", 2: "collector", 3: "local", 4: "ramp"}
    ZONE_TYPES = {0: "commercial", 1: "residential", 2: "industrial", 3: "transit_hub", 4: "mixed"}

    # ── T_desc ────────────────────────────────────────────────────────────────

    def describe_node(self, node_attrs: Dict) -> str:
        """
        node_attrs keys (all optional, fall back to defaults):
          node_id, road_type (int), poi (array 6), zone (int),
          peak_ratio, mean_speed, weekday_ratio, variance
        """
        nid       = node_attrs.get("node_id", "?")
        road      = self.ROAD_TYPES.get(int(node_attrs.get("road_type", 1)), "arterial")
        zone      = self.ZONE_TYPES.get(int(node_attrs.get("zone", 4)), "mixed")
        poi       = node_attrs.get("poi", [1/6]*6)
        poi_str   = ", ".join(f"{cat}:{float(v):.2f}" for cat, v in zip(self.POI_CATS, poi))
        pr        = node_attrs.get("peak_ratio",    1.0)
        ms        = node_attrs.get("mean_speed",    0.5)
        wr        = node_attrs.get("weekday_ratio", 0.71)
        va        = node_attrs.get("variance",      0.1)
        return (
            f"Node {nid}: domain=traffic, road_type={road}, zone={zone}, "
            f"POI=[{poi_str}], "
            f"traffic=[peak_ratio:{pr:.2f}, mean_speed:{ms:.2f}, "
            f"weekday_ratio:{wr:.2f}, variance:{va:.2f}]"
        )

    # ── Q_llm ─────────────────────────────────────────────────────────────────

    def build_partition_prompt(self, semantic_distribution: Dict[str, float]) -> str:
        dist_str  = ", ".join(f"{k}: {v*100:.1f}%" for k, v in semantic_distribution.items())
        min_k, max_k = self.k_range
        return (
            "[System] You are an expert in urban road network analysis and traffic modeling.\n"
            "[User] An urban road network has the following semantic node distribution:\n"
            f"  {dist_str}\n"
            f"Identify K natural semantic partitions (recommended range: {min_k}-{max_k}).\n"
            "For each partition provide: a semantic label and the best-fit expert model.\n"
            "Expert options: diffusion (highway), attention (commercial/CBD), "
            "linear (residential), hypergraph (transit hub), adaptive (mixed).\n"
            'Output ONLY valid JSON: {"K": <int>, "labels": ["<label>", ...]}\n'
            "[Assistant]"
        )

    # ── P_expert ──────────────────────────────────────────────────────────────

    def expert_affinity_matrix(self) -> np.ndarray:
        """
        P_expert shape: (5 semantic_types, 5 experts)
        Rows:  highway / CBD / residential / hub / mixed
        Cols:  D / A / H / L / G
        """
        P = np.array([
        #        D     A     H     L     G
            [5.0, 0.5, 0.5, 0.5, 1.0],  # highway_propagation → D dominant
            [0.5, 5.0, 1.0, 0.5, 1.0],  # cbd_tidal           → A dominant
            [0.5, 1.0, 0.5, 5.0, 1.0],  # residential_regular → L dominant
            [0.5, 1.0, 5.0, 0.5, 1.0],  # transit_hub         → H dominant
            [1.0, 1.0, 1.0, 1.0, 5.0],  # mixed_unknown       → G dominant
        ], dtype=np.float32)
        return P

    # ── K_range ───────────────────────────────────────────────────────────────

    @property
    def k_range(self) -> Tuple[int, int]:
        return (5, 12)

    # ── Domain extras ─────────────────────────────────────────────────────────

    @property
    def flow_conservation_enabled(self) -> bool:
        return True   # intersection in/out flow conservation active

    def describe_semantic_types(self) -> List[str]:
        return self.SEMANTIC_TYPES
