"""
preprocessing/semantic_extractor.py
Extract semantic attributes Sᵢ and build node text descriptors.

v3 change: text descriptors are now generated via DSS.describe_node()
(T_desc template), making the extractor domain-agnostic.
The DSS is injected at construction time; switching domain = swapping DSS.

Fallback heuristic extraction (no external metadata) is preserved and
still domain-aware: road-type heuristics for traffic, load-pattern
heuristics for energy, altitude heuristics for meteorology, etc.
"""

import os
import json
import numpy as np
from typing import Dict, List, Optional

from models.dss import BaseDSS, get_dss
from preprocessing.dataloader import get_dataset_info


class SemanticExtractor:
    """
    Extracts Sᵢ = {τᵢ, Pᵢ, Zᵢ, Dᵢ} (or domain equivalent) for all N nodes
    and builds text descriptors via the DSS T_desc template.

    Args:
        cfg:  full GRASP config dict
        dss:  BaseDSS instance; if None, inferred from cfg['data']['domain']
    """

    def __init__(self, cfg: dict, dss: Optional[BaseDSS] = None):
        self.cfg     = cfg
        self.dss     = dss or get_dss(cfg["data"].get("domain", "traffic"))
        self.cache_dir = cfg["data"]["semantic_cache_dir"]
        os.makedirs(self.cache_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(
        self,
        graph: dict,
        metadata_path: Optional[str] = None,
    ) -> Dict:
        """
        Returns dict with keys:
          tau    (N,)     — primary type index  (road_type / user_type / station_type / bs_type)
          poi    (N, F)   — feature vector      (POI densities or domain equivalent)
          zone   (N,)     — functional zone index
          stats  (N, 4)   — traffic/load/weather stats summary
          text   list[str] — NL descriptors from DSS.describe_node()
        """
        dataset = self.cfg["data"]["dataset"]
        cache_npz  = os.path.join(self.cache_dir, f"{dataset}_semantics.npz")
        cache_text = cache_npz.replace(".npz", "_text.json")

        if os.path.exists(cache_npz) and os.path.exists(cache_text):
            print(f"[SemanticExtractor] Cache hit: {cache_npz}")
            return self._load_cache(cache_npz, cache_text)

        N = graph["N"]

        # node_features is not stored in the graph dict; load from his.npz.
        # Use channel 0 (speed / primary signal) with shape (T, N).
        nf = graph.get("node_features") or self._load_node_features(N)

        if metadata_path and os.path.exists(metadata_path):
            sem = self._extract_from_metadata(metadata_path, N)
            # Enrich stats from time series (metadata has no temporal info)
            if nf is not None:
                sem["stats"] = self._compute_stats(nf)
        else:
            print(f"[SemanticExtractor] No metadata — using heuristic extraction "
                  f"for domain={self.dss.DOMAIN}")
            sem = self._extract_heuristic(nf, graph["adj"])

        # Build text descriptors via DSS T_desc template
        sem["text"] = self._build_text_descriptors(sem, N)
        sem["domain"] = self.dss.DOMAIN

        # Cache
        np.savez(cache_npz, **{k: v for k, v in sem.items()
                               if k not in ("text", "domain")})
        with open(cache_text, "w", encoding="utf-8") as f:
            json.dump({"domain": self.dss.DOMAIN, "texts": sem["text"]}, f,
                      ensure_ascii=False, indent=2)
        print(f"[SemanticExtractor] Cached → {cache_npz}")
        return sem

    # ── Metadata-driven ───────────────────────────────────────────────────────

    def _extract_from_metadata(self, path: str, N: int) -> dict:
        """
        Generic CSV loader. Columns depend on domain:
          traffic:     node_id, road_type, poi_*, zone
          energy:      node_id, user_type, grid_level, peak_valley, load_factor
          meteorology: node_id, station_type, climate_zone, altitude, coastal_dist
          mobile:      node_id, bs_type, coverage_zone, peak_users, mobility
        """
        import pandas as pd
        df = pd.read_csv(path).sort_values("node_id").reset_index(drop=True)
        assert len(df) == N, f"Metadata rows {len(df)} ≠ N {N}"

        domain = self.dss.DOMAIN
        if domain == "traffic":
            return self._parse_traffic_meta(df)
        elif domain == "energy":
            return self._parse_energy_meta(df)
        elif domain == "meteorology":
            return self._parse_meteor_meta(df)
        elif domain == "mobile":
            return self._parse_mobile_meta(df)
        else:
            return self._parse_generic_meta(df, N)

    def _parse_traffic_meta(self, df) -> dict:
        poi_cols = ["poi_retail", "poi_food", "poi_hub", "poi_edu", "poi_office", "poi_res"]
        poi = df[poi_cols].values.astype(np.float32) if all(c in df for c in poi_cols) \
              else np.ones((len(df), 6), dtype=np.float32) / 6
        poi = poi / (poi.sum(axis=1, keepdims=True) + 1e-8)
        return {
            "tau":   df["road_type"].values.astype(np.int64),
            "poi":   poi,
            "zone":  df["zone"].values.astype(np.int64),
            "stats": np.zeros((len(df), 4), dtype=np.float32),
        }

    def _parse_energy_meta(self, df) -> dict:
        N = len(df)
        return {
            "tau":   (df["user_type"].values   if "user_type"   in df.columns else np.ones(N, dtype=np.int64)),
            "poi":   np.zeros((N, 4), dtype=np.float32),
            "zone":  (df["grid_level"].values  if "grid_level"  in df.columns else np.ones(N, dtype=np.int64)),
            "stats": np.zeros((N, 4), dtype=np.float32),
        }

    def _parse_meteor_meta(self, df) -> dict:
        N = len(df)
        return {
            "tau":   (df["station_type"].values if "station_type" in df.columns else np.zeros(N, dtype=np.int64)),
            "poi":   np.zeros((N, 3), dtype=np.float32),
            "zone":  (df["climate_zone"].values if "climate_zone" in df.columns else np.full(N, 2, dtype=np.int64)),
            "stats": np.zeros((N, 4), dtype=np.float32),
        }

    def _parse_mobile_meta(self, df) -> dict:
        N = len(df)
        return {
            "tau":   (df["bs_type"].values       if "bs_type"       in df.columns else np.zeros(N, dtype=np.int64)),
            "poi":   np.zeros((N, 4), dtype=np.float32),
            "zone":  (df["coverage_zone"].values if "coverage_zone" in df.columns else np.zeros(N, dtype=np.int64)),
            "stats": np.zeros((N, 4), dtype=np.float32),
        }

    def _parse_generic_meta(self, df, N: int) -> dict:
        return {
            "tau":   np.zeros(N, dtype=np.int64),
            "poi":   np.zeros((N, 4), dtype=np.float32),
            "zone":  np.zeros(N, dtype=np.int64),
            "stats": np.zeros((N, 4), dtype=np.float32),
        }

    # ── Time-series loader ────────────────────────────────────────────────────

    def _load_node_features(self, N: int) -> Optional[np.ndarray]:
        """
        Load channel-0 time series (T, N) from his.npz for heuristic extraction.
        Returns None if the file cannot be found (e.g. running without data).
        """
        try:
            dataset  = self.cfg["data"]["dataset"]
            years    = self.cfg["data"].get("years", "2019")
            base_dir = self.cfg["data"].get("base_dir", "data")
            data_dir, _, _ = get_dataset_info(dataset, base_dir=base_dir)
            npz_path = os.path.join(data_dir, years, "his.npz")
            if not os.path.exists(npz_path):
                print(f"[SemanticExtractor] his.npz not found at {npz_path}; "
                      "falling back to empty semantics.")
                return None
            ptr = np.load(npz_path)
            data = ptr["data"][..., 0].astype(np.float32)   # (T, N)
            # his.npz stores (T, N, C); transpose if needed
            if data.ndim == 2 and data.shape[1] == N:
                return data          # already (T, N)
            if data.ndim == 2 and data.shape[0] == N:
                return data.T        # (N, T) → (T, N)
            print(f"[SemanticExtractor] Unexpected his.npz shape {data.shape}; "
                  "falling back to empty semantics.")
            return None
        except Exception as e:
            print(f"[SemanticExtractor] Could not load node features: {e}")
            return None

    @staticmethod
    def _compute_stats(nf: np.ndarray) -> np.ndarray:
        """
        Compute (N, 4) stats = [peak_ratio, mean_val, weekday_ratio, variance]
        from time series nf of shape (T, N).
        """
        T, N = nf.shape
        mean_val  = nf.mean(axis=0)
        variance  = nf.var(axis=0)

        # Peak-hour indices (5-min intervals: 7–9h → 84–108, 17–19h → 204–228)
        peak_idx = list(range(84, min(108, T))) + list(range(204, min(228, T)))
        off_idx  = [i for i in range(T) if i not in set(peak_idx)]
        if peak_idx and off_idx:
            peak_m = nf[peak_idx].mean(axis=0)
            off_m  = nf[off_idx].mean(axis=0)
            peak_ratio = (peak_m / (off_m + 1e-8)).astype(np.float32)
        else:
            peak_ratio = np.ones(N, dtype=np.float32)

        # Weekday ratio: assume daily period of 288 steps (24h × 12 per hour)
        steps_per_day = 288
        n_days = T // steps_per_day
        if n_days >= 2:
            day_means = np.stack([
                nf[d * steps_per_day:(d + 1) * steps_per_day].mean(axis=0)
                for d in range(n_days)
            ])                                  # (n_days, N)
            weekday_ratio = day_means.std(axis=0) / (day_means.mean(axis=0) + 1e-8)
            weekday_ratio = weekday_ratio.astype(np.float32)
        else:
            weekday_ratio = np.full(N, 0.5, dtype=np.float32)

        def _norm(x):
            r = x.max() - x.min()
            return ((x - x.min()) / (r + 1e-8)).astype(np.float32)

        return np.stack([
            _norm(peak_ratio),
            _norm(mean_val),
            _norm(weekday_ratio),
            _norm(variance),
        ], axis=1)   # (N, 4)

    # ── Heuristic extraction ──────────────────────────────────────────────────

    def _extract_heuristic(self, node_features, adj: np.ndarray) -> dict:
        """
        Data-driven heuristic when external metadata is unavailable.
        Uses speed time series (traffic) or raw signal (other domains) + graph topology.
        node_features: (T, N) float32, or None → falls back to empty semantics.
        """
        N = adj.shape[0]
        if node_features is None:
            return self._empty_semantics(N)

        # Ensure shape is (T, N)
        nf = node_features
        if nf.ndim == 3:
            nf = nf[..., 0]          # (T, N, C) → (T, N)
        if nf.shape[0] == N and nf.shape[1] != N:
            nf = nf.T                # (N, T) → (T, N)

        stats    = self._compute_stats(nf)   # (N, 4): peak_ratio, mean, weekday, var
        mean_val = nf.mean(axis=0)           # (N,)
        degree   = (adj > 0).sum(axis=1).astype(np.float32)

        peak_ratio = stats[:, 0]   # normalised peak ratio from _compute_stats
        variance   = stats[:, 3]   # normalised variance

        # Heuristic τ (road type proxy from mean signal + degree)
        tau = np.ones(N, dtype=np.int64)   # default: arterial / commercial
        tau[mean_val > np.percentile(mean_val, 85)] = 0   # highway / industrial
        tau[degree <= 2] = 3                               # local / low-use
        tau[(degree > np.percentile(degree, 90)) &
            (mean_val < np.percentile(mean_val, 40))] = 3

        # Heuristic zone
        zone = np.ones(N, dtype=np.int64) * 4   # default: mixed
        zone[peak_ratio > np.percentile(peak_ratio, 80)] = 0   # commercial
        zone[variance   < np.percentile(variance,   20)] = 1   # residential
        zone[degree     > np.percentile(degree,     90)] = 3   # hub

        poi = np.ones((N, 6), dtype=np.float32) / 6.0   # uniform placeholder

        return {"tau": tau, "poi": poi, "zone": zone, "stats": stats}

    def _empty_semantics(self, N: int) -> dict:
        return {
            "tau":   np.zeros(N, dtype=np.int64),
            "poi":   np.ones((N, 6), dtype=np.float32) / 6,
            "zone":  np.zeros(N, dtype=np.int64),
            "stats": np.zeros((N, 4), dtype=np.float32),
        }

    # ── DSS T_desc text builder ───────────────────────────────────────────────

    def _build_text_descriptors(self, sem: dict, N: int) -> List[str]:
        """
        Build NL descriptors using DSS.describe_node() (T_desc template).
        This is the v3 key change: domain-agnostic via DSS injection.
        """
        texts = []
        domain = self.dss.DOMAIN
        has_stats = "stats" in sem and sem["stats"].shape[0] == N

        for i in range(N):
            node_attrs = {"node_id": i}

            # Map shared semantic fields
            if "tau" in sem:
                if domain == "traffic":
                    node_attrs["road_type"] = int(sem["tau"][i])
                elif domain == "energy":
                    node_attrs["user_type"]    = int(sem["tau"][i])
                elif domain == "meteorology":
                    node_attrs["station_type"] = int(sem["tau"][i])
                elif domain == "mobile":
                    node_attrs["bs_type"]      = int(sem["tau"][i])

            if "zone" in sem:
                if domain == "traffic":
                    node_attrs["zone"] = int(sem["zone"][i])
                elif domain == "energy":
                    node_attrs["grid_level"]    = int(sem["zone"][i])
                elif domain == "meteorology":
                    node_attrs["climate_zone"]  = int(sem["zone"][i])
                elif domain == "mobile":
                    node_attrs["coverage_zone"] = int(sem["zone"][i])

            if "poi" in sem and domain == "traffic":
                node_attrs["poi"] = sem["poi"][i].tolist()

            if has_stats:
                s = sem["stats"][i]
                if domain == "traffic":
                    node_attrs.update({
                        "peak_ratio":    float(s[0]),
                        "mean_speed":    float(s[1]),
                        "weekday_ratio": float(s[2]),
                        "variance":      float(s[3]),
                    })
                elif domain == "energy":
                    node_attrs.update({
                        "peak_valley_ratio": float(s[0]),
                        "load_factor":       float(s[1]),
                    })
                elif domain == "meteorology":
                    node_attrs.update({
                        "seasonal_strength": float(s[3]),
                    })
                elif domain == "mobile":
                    node_attrs.update({
                        "peak_user_count":  float(s[0]) * 1000,
                        "mobility_index":   float(s[1]),
                        "holiday_variance": float(s[3]),
                    })

            texts.append(self.dss.describe_node(node_attrs))
        return texts

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _load_cache(self, npz_path: str, text_path: str) -> dict:
        npz  = np.load(npz_path)
        data = {k: npz[k] for k in npz.files}
        with open(text_path, encoding="utf-8") as f:
            j = json.load(f)
            data["text"]   = j.get("texts", [])
            data["domain"] = j.get("domain", self.dss.DOMAIN)
        return data

