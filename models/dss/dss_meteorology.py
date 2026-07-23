"""
models/dss/dss_meteorology.py
DSS-3: Meteorology / Air Quality Domain Semantic Skill

Node type: Weather / air quality monitoring stations
Semantic attributes:
  - station_type: urban / suburban / industrial / mountain
  - terrain:      altitude, coastal_distance
  - climate_zone: tropical / arid / temperate / continental / polar
  - pollution_src: point_source / area_source / none

Semantic types (K_sem = 4):
  0  atmospheric_diffusion  — 大气污染扩散，物理传播为主
  1  convective_vertical     — 对流垂直热力驱动，非线性
  2  seasonal_periodic       — 季节性规律强，低频分量主导
  3  complex_terrain         — 复杂地形自适应，难以归类

Expert affinity:
  diffusion  → Expert-D  (atmospheric transport)
  convective → Expert-H  (multi-source superposition)
  seasonal   → Expert-L  (seasonal decomposition)
  complex    → Expert-G  (adaptive, terrain-aware)

K_range: (3, 8) — meteorological networks are smaller and more regular
"""

import numpy as np
from typing import Dict, List, Tuple

from .base_dss import BaseDSS, register_dss
from .base_dss import EXPERT_D, EXPERT_A, EXPERT_H, EXPERT_L, EXPERT_G


@register_dss("meteorology")
@register_dss("meteor")        # alias
@register_dss("weather")       # alias
class MeteorologyDSS(BaseDSS):

    DOMAIN = "meteorology"

    SEMANTIC_TYPES = [
        "atmospheric_diffusion",
        "convective_vertical",
        "seasonal_periodic",
        "complex_terrain",
    ]

    STATION_TYPES = {0: "urban", 1: "suburban", 2: "industrial", 3: "mountain"}
    CLIMATE_ZONES = {0: "tropical", 1: "arid", 2: "temperate", 3: "continental", 4: "polar"}

    # ── T_desc ────────────────────────────────────────────────────────────────

    def describe_node(self, node_attrs: Dict) -> str:
        nid          = node_attrs.get("node_id", "?")
        stype        = self.STATION_TYPES.get(int(node_attrs.get("station_type", 0)), "urban")
        climate      = self.CLIMATE_ZONES.get(int(node_attrs.get("climate_zone", 2)), "temperate")
        altitude     = node_attrs.get("altitude_m", 50.0)
        coastal_dist = node_attrs.get("coastal_distance_km", 50.0)
        pollution    = node_attrs.get("pollution_source", "none")
        seasonal_str = node_attrs.get("seasonal_strength", 0.5)
        return (
            f"Node {nid}: domain=meteorology, station_type={stype}, climate={climate}, "
            f"terrain=[altitude:{altitude:.0f}m, coastal_dist:{coastal_dist:.0f}km], "
            f"pollution_source={pollution}, seasonal_strength:{seasonal_str:.2f}"
        )

    # ── Q_llm ─────────────────────────────────────────────────────────────────

    def build_partition_prompt(self, semantic_distribution: Dict[str, float]) -> str:
        dist_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in semantic_distribution.items())
        min_k, max_k = self.k_range
        return (
            "[System] You are an expert in atmospheric science and meteorological monitoring.\n"
            "[User] A meteorological station network has the following distribution:\n"
            f"  {dist_str}\n"
            f"Identify K natural semantic partitions (recommended range: {min_k}-{max_k}).\n"
            "Consider atmospheric dynamics: diffusion (pollution transport), "
            "convective (vertical mixing), seasonal (periodic decomposition), "
            "complex terrain (nonlinear interactions).\n"
            'Output ONLY valid JSON: {"K": <int>, "labels": ["<label>", ...]}\n'
            "[Assistant]"
        )

    # ── P_expert ──────────────────────────────────────────────────────────────

    def expert_affinity_matrix(self) -> np.ndarray:
        """
        P_expert shape: (4 semantic_types, 5 experts)
        Rows:  diffusion / convective / seasonal / complex
        Cols:  D / A / H / L / G
        """
        P = np.array([
        #        D     A     H     L     G
            [5.0, 0.5, 1.5, 0.5, 1.0],  # atmospheric_diffusion → D
            [1.0, 1.5, 5.0, 0.5, 1.0],  # convective_vertical   → H (multi-source superposition)
            [0.5, 1.0, 0.5, 5.0, 1.0],  # seasonal_periodic     → L
            [1.0, 1.0, 1.5, 1.0, 5.0],  # complex_terrain       → G
        ], dtype=np.float32)
        return P

    @property
    def k_range(self) -> Tuple[int, int]:
        return (3, 8)

    @property
    def flow_conservation_enabled(self) -> bool:
        return False   # no conservation law in meteorology

    def describe_semantic_types(self) -> List[str]:
        return self.SEMANTIC_TYPES
