"""
preprocessing/convert_datasets.py
Convert raw downloaded MAGE benchmark datasets to GRASP's his.npz format.

Usage (run from GRASP repo root):
  # Convert all datasets whose raw files are detected under --raw_dir
  python preprocessing/convert_datasets.py --raw_dir /path/to/Baselines --out_dir data/

  # Convert a specific dataset
  python preprocessing/convert_datasets.py --raw_dir /path/to/Baselines --out_dir data/ \\
      --dataset knowair

  # Available --dataset values:
  #   knowair, cityairq, urbanev, shanghai, electricity
  #   pems03, pems04, pems07, pems08

Expected input files (in --raw_dir):
  KownAir.npy                          → data/knowair/
  ChinaCityAir.zip                     → data/cityairq/
  UrbanEVDataset.zip                   → data/urbanev/
  UrbanEVSupplemental.zip              → data/urbanev/  (merged)
  Shanghai-Telcome-Six-Months-DataSet.zip → data/shanghai/

Output layout per dataset (GRASP / LargeST convention):
  data/<sub>/<year>/his.npz            keys: data (T,N,C), mean, std
  data/<sub>/<year>/idx_train.npy
  data/<sub>/<year>/idx_val.npy
  data/<sub>/<year>/idx_test.npy
  data/<sub>/<sub>_adj.npy             (N, N) float32

NOTE on PeMS03–08 datasets:
  PeMS data is NOT available for direct download from this script (requires
  Caltrans access or the preprocessed files from ASTGNN / STGCN repos).
  Place preprocessed npz files at data/pems0X/<year>/ manually; see NOTES at
  the bottom of this file.
"""

import argparse
import os
import zipfile
import numpy as np
from typing import Tuple, Optional


# ─── Split helpers ────────────────────────────────────────────────────────────

def make_index_splits(
    T: int,
    seq_len: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float   = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sample centre-point indices compatible with GRASP's DataLoader.
    Index t means: x = data[t-seq_len+1 : t+1], y = data[t+1 : t+1+horizon].
    Valid range: [seq_len-1, T-horizon-1].
    """
    valid_start = seq_len - 1
    valid_end   = T - horizon - 1
    indices = np.arange(valid_start, valid_end + 1)

    n = len(indices)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    idx_train = indices[:n_train]
    idx_val   = indices[n_train: n_train + n_val]
    idx_test  = indices[n_train + n_val:]
    return idx_train, idx_val, idx_test


def save_dataset(
    out_dir: str,
    sub: str,
    year: str,
    data: np.ndarray,      # (T, N, C) float32
    adj:  np.ndarray,      # (N, N) float32
    seq_len: int  = 12,
    horizon: int  = 12,
    train_ratio: float = 0.7,
    val_ratio:   float = 0.1,
    norm: str = "channel",  # "channel" = per-channel global; "node" = per-node (ch0)
    zero_is_missing: bool = True,  # node mode: True → 0 excluded (missing); False → 0 kept (idle)
):
    """Save his.npz, idx splits, and adjacency matrix.

    Normalisation modes:
      - "channel": each channel z-scored by its OWN non-zero global statistics
        (good for traffic where all nodes share a magnitude scale).
      - "node": channel-0 (the prediction target) z-scored PER NODE, so datasets
        whose nodes span very different magnitudes (e.g. Electricity: some meters
        ~10⁴, others ~10²) don't get dominated by large-magnitude nodes.

    `zero_is_missing` controls 0-handling for "node" mode:
      - True  (default, e.g. Electricity): 0 = missing reading → stats over non-zero.
      - False (e.g. UrbanEV): 0 = genuine idle value → stats over ALL timesteps.
        (Using non-zero stats when most values are 0 makes the zeros explode after
        z-scoring — observed -2.9e8 outliers on UrbanEV.)
    A relative std floor guards against divide-by-tiny for near-constant nodes.

    The stored `mean`/`std` always describe the channel-0 (target) inverse-transform
    used by evaluate(): a scalar for "channel" mode, a length-N vector for "node" mode.
    """
    T, N, C = data.shape
    data = data.astype(np.float32)
    data_norm = data.copy()

    if norm == "node":
        # Per-node z-score on channel 0 (target); per-channel global for aux channels
        ch0 = data[..., 0]                           # (T, N)
        if zero_is_missing:
            mask = ch0 != 0
            cnt  = mask.sum(axis=0); safe = np.maximum(cnt, 1)
            node_mean = (ch0 * mask).sum(axis=0) / safe
            node_var  = ((ch0 ** 2) * mask).sum(axis=0) / safe - node_mean ** 2
            node_mean = np.where(cnt > 0, node_mean, 0.0)
        else:
            node_mean = ch0.mean(axis=0)             # 0 is a legitimate value
            node_var  = ch0.var(axis=0)
        node_std = np.sqrt(np.maximum(node_var, 0.0))
        # Relative std floor: prevents (near-)constant nodes from exploding zeros
        node_std = np.maximum(node_std, 1e-3 * (np.abs(node_mean) + 1.0)).astype(np.float32)
        node_mean = node_mean.astype(np.float32)
        data_norm[..., 0] = (ch0 - node_mean[None, :]) / node_std[None, :]
        for c in range(1, C):                        # aux channels: per-channel global
            nz = data[..., c] != 0
            mc = float(data[..., c][nz].mean()) if nz.any() else 0.0
            sc = (float(data[..., c][nz].std()) + 1e-8) if nz.any() else 1.0
            data_norm[..., c] = (data[..., c] - mc) / sc
        mean_store, std_store = node_mean, node_std                       # (N,)
        print(f"  Saved his.npz: shape={data_norm.shape}, PER-NODE z-scored ch0 "
              f"(N={N}, mean range=[{node_mean.min():.1f},{node_mean.max():.1f}])")
    else:
        # Per-channel global z-score using each channel's non-zero statistics
        means = np.zeros(C, dtype=np.float32)
        stds  = np.ones(C,  dtype=np.float32)
        for c in range(C):
            nz = data[..., c] != 0
            if nz.any():
                means[c] = float(data[..., c][nz].mean())
                stds[c]  = float(data[..., c][nz].std()) + 1e-8
        data_norm = (data - means) / stds                  # broadcast (T,N,C) - (C,)
        mean_store, std_store = np.float32(means[0]), np.float32(stds[0])
        print(f"  Saved his.npz: shape={data_norm.shape}, ch0 mean={means[0]:.4f} "
              f"std={stds[0]:.4f} (per-channel z-scored; C={C})")

    year_dir = os.path.join(out_dir, sub, year)
    os.makedirs(year_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(year_dir, "his.npz"),
        data=data_norm,
        mean=mean_store,     # channel-0 (target) stats → StandardScaler (scalar or (N,))
        std=std_store,
    )

    idx_train, idx_val, idx_test = make_index_splits(T, seq_len, horizon, train_ratio, val_ratio)
    np.save(os.path.join(year_dir, "idx_train.npy"), idx_train)
    np.save(os.path.join(year_dir, "idx_val.npy"),   idx_val)
    np.save(os.path.join(year_dir, "idx_test.npy"),  idx_test)
    print(f"  Splits: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    adj_path = os.path.join(out_dir, sub, f"{sub}_adj.npy")
    np.save(adj_path, adj.astype(np.float32))
    print(f"  Saved adjacency: {adj.shape} → {adj_path}")


def geo_distance_adj(
    lats: np.ndarray,
    lons: np.ndarray,
    sigma2: float  = 0.1,
    epsilon: float = 0.5,
) -> np.ndarray:
    """
    Build Gaussian-kernel adjacency from (N,) lat/lon arrays.
    Uses equirectangular approximation (fine for city-scale).
    """
    N = len(lats)
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    # Euclidean in radians × R_earth (km)
    R = 6371.0
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    dist = R * np.sqrt(dlat**2 + (np.cos(lat_r[:, None]) * dlon)**2)  # (N, N)
    W = np.exp(-(dist**2) / sigma2)
    W[W < epsilon] = 0.0
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32)


def correlation_adj(
    data: np.ndarray,
    threshold: float = 0.6,
) -> np.ndarray:
    """
    Build adjacency from Pearson correlation of node time series.
    data: (T, N) float32
    """
    # z-score per node
    mu  = data.mean(axis=0, keepdims=True)
    sig = data.std(axis=0, keepdims=True) + 1e-8
    z   = (data - mu) / sig           # (T, N)
    T   = z.shape[0]
    corr = (z.T @ z) / T              # (N, N)
    adj  = np.where(corr >= threshold, corr, 0.0)
    np.fill_diagonal(adj, 0.0)
    return adj.astype(np.float32)


# ─── KnowAir ──────────────────────────────────────────────────────────────────

def convert_knowair(raw_dir: str, out_dir: str):
    """
    KownAir.npy — standard KnowAir dataset.

    Typical formats encountered:
      A) dict-like object with keys 'data' (T, N, F), 'loc' (N, 2) lat/lon
      B) raw (T, N, F) float32 array
      C) (N, T, F) array (node-first)

    Features (F=5 typical): PM2.5 | wind_speed | wind_dir | temperature | pressure
    Adjacency: geographic distance between 184 monitoring stations.
    """
    npy_path = _find_file(raw_dir, ["KownAir.npy", "KnowAir.npy", "knowair.npy"])
    if npy_path is None:
        print("[SKIP] KownAir.npy not found in raw_dir — skipping knowair")
        return

    print(f"\n[KnowAir] Loading {npy_path}")
    raw = np.load(npy_path, allow_pickle=True)

    # Handle dict-like (object array from allow_pickle)
    if raw.ndim == 0:
        raw = raw.item()

    if isinstance(raw, dict):
        data = raw["data"].astype(np.float32)    # (T, N, F) or (N, T, F)
        locs = raw.get("loc", None)              # (N, 2) optional
    else:
        data = raw.astype(np.float32)
        locs = None

    # Normalise to (T, N, C)
    if data.ndim == 2:
        data = data[:, :, np.newaxis]            # (T, N) → (T, N, 1)
    if data.shape[0] < data.shape[1]:
        data = data.transpose(1, 0, 2)           # (N, T, F) → (T, N, F)

    T, N, C = data.shape
    print(f"  Data shape: (T={T}, N={N}, C={C})")

    # Build adjacency
    if locs is not None and locs.shape == (N, 2):
        print("  Building geo-distance adjacency from loc array")
        adj = geo_distance_adj(locs[:, 0], locs[:, 1])
    else:
        print("  No loc data — building correlation adjacency from PM2.5 channel")
        adj = correlation_adj(data[:, :, 0])

    save_dataset(out_dir, "knowair", "2015", data, adj, seq_len=24, horizon=24)
    print("[KnowAir] Done.")


# ─── ChinaCityAir ─────────────────────────────────────────────────────────────

def convert_cityairq(raw_dir: str, out_dir: str):
    """
    ChinaCityAir.zip — PyG-style pre-split air quality dataset.

    Actual zip contents (verified):
      train_y.npy, val_y.npy, test_y.npy  — PM2.5 targets, shape (S, N, T_out)
      train_x.npy, val_x.npy, test_x.npy  — multi-feature inputs, shape (S, N, T_in*C)
      edge_index.npy                        — COO edges (2, E) int32
      edge_w.npy                            — edge weights (E,) float32
      loc_filled.npy                        — node attributes (N, F)

    Strategy: reconstruct raw PM2.5 time series from y splits (first output step
    per window), pad with zeros at boundaries, preserve original train/val/test split.
    """
    zip_path = _find_file(raw_dir, ["ChinaCityAir.zip", "china_city_air.zip"])
    if zip_path is None:
        print("[SKIP] ChinaCityAir.zip not found — skipping cityairq")
        return

    print(f"\n[ChinaCityAir] Extracting {zip_path}")
    extract_dir = os.path.join(raw_dir, "_cityairq_tmp")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    p = lambda f: os.path.join(extract_dir, f)

    # Inspect shapes without loading full arrays into RAM
    y_tr_mm = np.load(p("train_y.npy"), mmap_mode='r')
    y_va_mm = np.load(p("val_y.npy"),   mmap_mode='r')
    y_te_mm = np.load(p("test_y.npy"),  mmap_mode='r')
    print(f"  y shapes — train:{y_tr_mm.shape} val:{y_va_mm.shape} test:{y_te_mm.shape}")

    # Determine (S, N, T_out) layout — the two non-sample dims: larger = N
    def _y_to_series(mm_arr: np.ndarray) -> np.ndarray:
        """Load y array, normalise to (S, N, T_out), return (S, N) first-output slice."""
        arr = np.array(mm_arr, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr.reshape(arr.shape[0], arr.shape[1], -1)  # drop trailing 1
        # Now (S, A, B): larger of A, B is N
        if arr.shape[1] >= arr.shape[2]:   # (S, N, T_out)
            return arr[:, :, 0], arr.shape[1], arr.shape[2]
        else:                               # (S, T_out, N)
            return arr[:, 0, :], arr.shape[2], arr.shape[1]

    y_tr_s, N, T_out = _y_to_series(y_tr_mm)   # (S_tr, N)
    y_va_s, _, _     = _y_to_series(y_va_mm)   # (S_va, N)
    y_te_s, _, _     = _y_to_series(y_te_mm)   # (S_te, N)
    S_tr, S_va, S_te = len(y_tr_s), len(y_va_s), len(y_te_s)
    print(f"  N={N}, T_out={T_out}, S_tr={S_tr}, S_va={S_va}, S_te={S_te}")

    # Reconstruct raw series: [seq_len zeros] + [all y first-step values] + [horizon zeros]
    seq_len = 24    # matches cityairq.yaml
    horizon = 24
    pre_pad  = np.zeros((seq_len,  N), dtype=np.float32)
    post_pad = np.zeros((horizon,  N), dtype=np.float32)
    raw = np.vstack([pre_pad, y_tr_s, y_va_s, y_te_s, post_pad])  # (T, N)
    raw = raw[:, :, np.newaxis].astype(np.float32)                  # (T, N, 1)
    T_total = raw.shape[0]
    print(f"  Reconstructed series: (T={T_total}, N={N}, C=1)")

    # Build adjacency from edge_index (2, E) + edge_w (E,)
    edge_index = np.load(p("edge_index.npy"))
    edge_w     = np.load(p("edge_w.npy")).astype(np.float32)
    adj = _edge_index_to_dense(edge_index, edge_w, N)
    print(f"  Adjacency: {adj.shape}, density={float((adj > 0).mean()):.4f}")

    # Pre-defined idx splits preserving original boundaries
    offset = seq_len   # first valid index (history starts at 0)
    idx_train = np.arange(offset,                        offset + S_tr)
    idx_val   = np.arange(offset + S_tr,                 offset + S_tr + S_va)
    idx_test  = np.arange(offset + S_tr + S_va,          offset + S_tr + S_va + S_te)
    # Clip: idx t requires data up to t + horizon
    max_valid = T_total - horizon - 1
    idx_test  = idx_test[idx_test <= max_valid]

    year_dir = os.path.join(out_dir, "cityairq", "2019")
    os.makedirs(year_dir, exist_ok=True)
    # Per-node z-score: stations span different baseline magnitudes → global
    # scaling lets high-magnitude stations blow up MAE/RMSE. Store (N,) stats.
    ch0  = raw[..., 0]                                       # (T, N)
    mask = ch0 != 0
    cnt  = mask.sum(axis=0); safe = np.maximum(cnt, 1)
    node_mean = (ch0 * mask).sum(axis=0) / safe
    node_var  = ((ch0 ** 2) * mask).sum(axis=0) / safe - node_mean ** 2
    node_std  = (np.sqrt(np.maximum(node_var, 0.0)) + 1e-8).astype(np.float32)
    node_mean = np.where(cnt > 0, node_mean, 0.0).astype(np.float32)
    raw_norm  = raw.copy()
    raw_norm[..., 0] = (ch0 - node_mean[None, :]) / node_std[None, :]
    np.savez_compressed(os.path.join(year_dir, "his.npz"),
                        data=raw_norm.astype(np.float32),
                        mean=node_mean, std=node_std)
    print(f"  PER-NODE z-scored ch0 (N={N}, mean range=[{node_mean.min():.1f},{node_mean.max():.1f}])")
    np.save(os.path.join(year_dir, "idx_train.npy"), idx_train)
    np.save(os.path.join(year_dir, "idx_val.npy"),   idx_val)
    np.save(os.path.join(year_dir, "idx_test.npy"),  idx_test)
    np.save(os.path.join(out_dir, "cityairq", "cityairq_adj.npy"), adj)
    print(f"  Splits: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")
    print("[ChinaCityAir] Done.")


def _edge_index_to_dense(
    edge_index: np.ndarray,   # (2, E) or (E, 2) int
    edge_w:     np.ndarray,   # (E,) float32
    N:          int,
) -> np.ndarray:
    """Convert COO edge_index + weights to dense (N, N) float32 adjacency."""
    if edge_index.ndim == 2 and edge_index.shape[0] == 2:
        src, dst = edge_index[0], edge_index[1]
    elif edge_index.ndim == 2 and edge_index.shape[1] == 2:
        src, dst = edge_index[:, 0], edge_index[:, 1]
    else:
        raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")
    src = src.astype(np.int64)
    dst = dst.astype(np.int64)
    adj = np.zeros((N, N), dtype=np.float32)
    adj[src, dst] = edge_w.astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    return adj


# ─── UrbanEV ──────────────────────────────────────────────────────────────────

def convert_urbanev(raw_dir: str, out_dir: str):
    """
    UrbanEVDataset.zip — per-station EV charging demand.

    Actual zip contents (verified):
      UrbanEVDataset/20220901-20230228_station-raw/charge_5min/{station_id}.csv
        One CSV per station, 5-minute intervals, 2022-09-01 to 2023-02-28.

    Strategy: read all per-station CSVs, aggregate to hourly, pivot to (T, N) matrix.
    Adjacency: Pearson correlation (no geographic coordinates available).
    """
    main_zip = _find_file(raw_dir, ["UrbanEVDataset.zip", "urbanev.zip"])
    if main_zip is None:
        print("[SKIP] UrbanEVDataset.zip not found — skipping urbanev")
        return

    try:
        import pandas as pd
    except ImportError:
        print("[UrbanEV] pandas is required: pip install pandas openpyxl")
        return

    import shutil
    print(f"\n[UrbanEV] Extracting {main_zip}")
    extract_dir = os.path.join(raw_dir, "_urbanev_tmp")
    shutil.rmtree(extract_dir, ignore_errors=True)   # clean stale leftovers first
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(main_zip, "r") as zf:
        zf.extractall(extract_dir)

    # Find charge_5min directory
    import glob
    csv_files = sorted(glob.glob(
        os.path.join(extract_dir, "**", "charge_5min", "*.csv"), recursive=True
    ))
    if not csv_files:
        # fallback: any csv
        csv_files = sorted(glob.glob(
            os.path.join(extract_dir, "**", "*.csv"), recursive=True
        ))
    # Keep only canonical per-station files: basename must be a numeric station ID.
    # Drops resource-fork (._*) and any non-station summary/metadata CSVs so the
    # count matches the canonical 1682 (== MAGE), not 1688.
    def _is_station(f):
        stem = os.path.splitext(os.path.basename(f))[0]
        return "__MACOSX" not in f and stem.isdigit()
    dropped = [os.path.basename(f) for f in csv_files if not _is_station(f)]
    csv_files = [f for f in csv_files if _is_station(f)]
    if dropped:
        print(f"  Dropped {len(dropped)} non-station CSV(s): {dropped[:10]}")
    if not csv_files:
        print("[UrbanEV] No station CSV files found in extracted archive.")
        return

    N = len(csv_files)
    print(f"  Found {N} station CSV files (numeric station IDs)")

    # Inspect first CSV to determine column layout
    sample = pd.read_csv(csv_files[0], nrows=3)
    print(f"  Sample columns: {list(sample.columns)}")

    ts_col  = _detect_col(sample, ["time", "datetime", "date", "timestamp", "ts"],
                           fallback=sample.columns[0])
    val_col = _detect_col(sample, ["power", "charge", "load", "demand", "kwh", "kw",
                                    "energy", "volume", "count", "value"],
                           fallback=sample.columns[-1], exclude=ts_col)
    print(f"  Using ts_col='{ts_col}', val_col='{val_col}'")

    # Read all CSVs and resample to 1-hour intervals
    # Note: do NOT use usecols — some station CSVs may have slightly different column sets
    series_dict = {}
    for f in csv_files:
        sid = os.path.splitext(os.path.basename(f))[0]
        df  = pd.read_csv(f)
        # Per-file column detection: fall back gracefully if val_col missing
        vc = val_col if val_col in df.columns else _detect_col(
            df, ["power", "charge", "load", "demand", "kwh", "kw",
                 "energy", "volume", "count", "value"],
            fallback=df.columns[-1], exclude=ts_col,
        )
        tc = ts_col if ts_col in df.columns else df.columns[0]
        df[tc] = pd.to_datetime(df[tc], errors="coerce")
        df  = df.dropna(subset=[tc]).set_index(tc)[vc]
        df  = df.resample("1h").sum()
        series_dict[sid] = df

    # Common time index (union of all, filled with 0)
    all_idx = sorted(set().union(*[s.index for s in series_dict.values()]))
    print(f"  Time range: {all_idx[0]} → {all_idx[-1]}, T={len(all_idx)}")

    matrix = np.zeros((len(all_idx), N), dtype=np.float32)
    for col_i, (sid, series) in enumerate(sorted(series_dict.items())):
        aligned = series.reindex(all_idx, fill_value=0.0)
        matrix[:, col_i] = aligned.values.astype(np.float32)

    data = matrix[:, :, np.newaxis]   # (T, N, 1)
    T, N_out, _ = data.shape
    adj = correlation_adj(data[:, :, 0], threshold=0.5)
    print(f"  Data shape: (T={T}, N={N_out}, C=1), adj density={float((adj>0).mean()):.4f}")
    # Per-node normalisation: EV stations span huge magnitude ranges (busy vs idle).
    # zero_is_missing=False: 0 = genuine idle (not missing) → stats over all timesteps,
    # otherwise the many zeros explode after z-scoring (observed -2.9e8 outliers).
    # Protocol aligned to MAGE: 6:2:2 split, seq_len=horizon=24 (energy domain).
    save_dataset(out_dir, "urbanev", "2022", data, adj,
                 seq_len=24, horizon=24, train_ratio=0.6, val_ratio=0.2,
                 norm="node", zero_is_missing=False)
    print("[UrbanEV] Done.")


def _detect_col(
    df,
    keywords: list,
    fallback: str,
    exclude: Optional[str] = None,
) -> str:
    """Return first column whose name contains any keyword (case-insensitive)."""
    for col in df.columns:
        if col == exclude:
            continue
        if any(kw in col.lower() for kw in keywords):
            return col
    return fallback if fallback != exclude else df.columns[-1]


# ─── Shanghai Telecom ─────────────────────────────────────────────────────────

def convert_shanghai(raw_dir: str, out_dir: str, top_n: int = 3042):
    """
    Shanghai-Telcome-Six-Months-DataSet.zip — mobile user session traces.

    Actual format (verified):
      columns: month, date, start time, end time, latitude, longitude, user id
      Each row = one user session at a GPS location, ~7M rows, Jun–Nov 2014.

    Strategy (matching MAGE paper: 3042 nodes, 3 features, seq=24):
      1. Identify unique base stations by (latitude, longitude).
      2. Keep top_n most active stations by total session count (default 3042).
      3. For each (hour, station) compute 3 features:
           F0: unique active users
           F1: total sessions
           F2: mean session duration (minutes)
      4. Adjacency: geographic distance between station coordinates.
      5. seq_len=24, horizon=24 (hourly, 24h prediction — matches MAGE).
    """
    zip_path = _find_file(raw_dir, [
        "Shanghai-Telcome-Six-Months-DataSet.zip",
        "shanghai_telecom.zip",
        "Shanghai_Telecom.zip",
        "ShanghaiTelecom.zip",
    ])
    if zip_path is None:
        print("[SKIP] Shanghai Telecom zip not found — skipping shanghai")
        return

    try:
        import pandas as pd
        import openpyxl  # noqa: F401
    except ImportError:
        print("[Shanghai] pandas + openpyxl are required: pip install pandas openpyxl")
        return

    print(f"\n[Shanghai] Extracting {zip_path}")
    extract_dir = os.path.join(raw_dir, "_shanghai_tmp")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    import glob, re
    xlsx_files = sorted(glob.glob(os.path.join(extract_dir, "*.xlsx")))
    if not xlsx_files:
        xlsx_files = sorted(glob.glob(
            os.path.join(extract_dir, "**", "*.xlsx"), recursive=True
        ))
    if not xlsx_files:
        print("[Shanghai] No xlsx files found.")
        return

    def _parse_date_key(path: str) -> tuple:
        m = re.search(r'(\d+)\.(\d+)~', os.path.basename(path))
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    xlsx_files = sorted(xlsx_files, key=_parse_date_key)
    print(f"  Found {len(xlsx_files)} xlsx files")

    chunks = []
    for f in xlsx_files:
        print(f"  Reading {os.path.basename(f)} ...", end=" ", flush=True)
        df = pd.read_excel(f, engine="openpyxl",
                           usecols=["start time", "end time", "latitude", "longitude", "user id"])
        print(f"{len(df)} rows")
        chunks.append(df)

    all_df = pd.concat(chunks, ignore_index=True)
    print(f"  Total rows: {len(all_df):,}")

    # Parse timestamps
    all_df["start time"] = pd.to_datetime(all_df["start time"], errors="coerce")
    all_df["end time"]   = pd.to_datetime(all_df["end time"],   errors="coerce")
    all_df = all_df.dropna(subset=["start time", "latitude", "longitude"])

    # Session duration in minutes (cap at 24h to remove outliers)
    all_df["duration_min"] = (
        (all_df["end time"] - all_df["start time"]).dt.total_seconds() / 60.0
    ).clip(0, 1440).fillna(0.0)

    # ── Identify unique base stations by (lat, lon) ──────────────────────────────
    all_df["lat_r"] = all_df["latitude"].round(6)
    all_df["lon_r"] = all_df["longitude"].round(6)

    station_total = all_df.groupby(["lat_r", "lon_r"]).size().rename("total_sessions")
    print(f"  Unique base stations (all): {len(station_total)}")

    # Keep top_n most active stations
    top_stations = (station_total
                    .sort_values(ascending=False)
                    .head(top_n)
                    .reset_index())
    top_stations.index.name = "station_idx"
    top_stations = top_stations.reset_index()   # station_idx becomes a column
    N = len(top_stations)
    print(f"  Keeping top-{top_n} stations by activity: N={N}")

    # Map (lat_r, lon_r) → station_idx via merge (vectorized, fast for 7M rows)
    all_df = all_df.merge(
        top_stations[["lat_r", "lon_r", "station_idx"]],
        on=["lat_r", "lon_r"], how="inner"
    )

    # ── Hourly aggregation → 3 features ─────────────────────────────────────────
    all_df["hour"] = all_df["start time"].dt.floor("1h")
    print("  Aggregating 3 features per (hour, station) ...")

    grp = all_df.groupby(["hour", "station_idx"])
    f0 = grp["user id"].nunique().rename("unique_users")
    f1 = grp.size().rename("sessions")
    f2 = grp["duration_min"].mean().rename("mean_duration")
    feat = pd.concat([f0, f1, f2], axis=1).reset_index()

    # Build full hourly time index
    t_min = all_df["hour"].min()
    t_max = all_df["hour"].max()
    full_hours = pd.date_range(t_min, t_max, freq="1h")
    T = len(full_hours)
    hour_idx = {h: i for i, h in enumerate(full_hours)}

    matrix = np.zeros((T, N, 3), dtype=np.float32)
    for row in feat.itertuples(index=False):
        ti = hour_idx.get(row.hour)
        if ti is not None:
            matrix[ti, row.station_idx, 0] = row.unique_users
            matrix[ti, row.station_idx, 1] = row.sessions
            matrix[ti, row.station_idx, 2] = row.mean_duration

    print(f"  Time range: {t_min} → {t_max}, T={T}")
    print(f"  Data shape: (T={T}, N={N}, C=3)")

    # ── Adjacency: geo-distance between station coordinates ──────────────────────
    lats = top_stations["lat_r"].values.astype(np.float64)
    lons = top_stations["lon_r"].values.astype(np.float64)
    adj  = geo_distance_adj(lats, lons, sigma2=0.1, epsilon=0.1)
    print(f"  Adjacency density: {float((adj > 0).mean()):.4f}")

    save_dataset(out_dir, "shanghai", "2014", matrix, adj, seq_len=24, horizon=24)
    print("[Shanghai] Done.")


# ─── Electricity (UCI) ────────────────────────────────────────────────────────

def convert_electricity(raw_dir: str, out_dir: str):
    """
    UCI Electricity dataset (LD2011_2014.txt or electricity.npy/csv).

    The original file is LD2011_2014.txt — semicolon-separated, 15-min intervals,
    321 clients (MT_001 … MT_370, with gaps), 4 years.

    Adjacency: correlation-based (no physical topology).
    """
    # Try preprocessed npy first
    npy_path = _find_file(raw_dir, [
        "electricity.npy", "electricity.npz", "Electricity.npy",
    ])
    csv_path = _find_file(raw_dir, [
        "LD2011_2014.txt", "electricity.csv", "Electricity.csv",
    ])

    data = None

    if npy_path is not None:
        print(f"\n[Electricity] Loading {npy_path}")
        raw = np.load(npy_path, allow_pickle=True)
        if raw.ndim == 0:
            raw = raw.item()
        if isinstance(raw, dict):
            data = raw.get("data", raw.get("x"))
        else:
            data = raw
        data = data.astype(np.float32)
        if data.ndim == 2:
            data = data[:, :, np.newaxis] if data.shape[0] >= data.shape[1] \
                   else data.T[:, :, np.newaxis]
        elif data.ndim == 3 and data.shape[0] < data.shape[1]:
            data = data.transpose(1, 0, 2)

    elif csv_path is not None:
        print(f"\n[Electricity] Parsing {csv_path}")
        try:
            import pandas as pd
            sep = ";" if csv_path.endswith(".txt") else ","
            df  = pd.read_csv(csv_path, sep=sep, index_col=0, parse_dates=True)
            df  = df.replace(",", ".", regex=True)
            df  = df.astype(np.float32).fillna(0.0)
            # Resample from 15min to hourly
            if df.index.freq is not None and df.index.freq.n == 15:
                df = df.resample("1h").sum()
            data = df.values.astype(np.float32)   # (T, N)
            data = data[:, :, np.newaxis]           # (T, N, 1)
            print(f"  Parsed CSV → shape={data.shape}")
        except Exception as e:
            print(f"  CSV parse failed: {e}")
            return
    else:
        print("[SKIP] Electricity raw file not found — skipping electricity")
        return

    if data is None:
        print("[Electricity] Parse failed.")
        return

    T, N, C = data.shape
    adj = correlation_adj(data[:, :, 0], threshold=0.5)
    print(f"  Data shape: (T={T}, N={N}, C={C}), adj density={float((adj>0).mean()):.4f}")
    # Per-node normalisation: electricity meters span orders of magnitude →
    # global scaling lets large meters dominate RMSE.
    save_dataset(out_dir, "electricity", "2014", data, adj,
                 seq_len=24, horizon=24, norm="node")
    print("[Electricity] Done.")


# ─── PeMS03 / 04 / 07 / 08 (ASTGNN format) ───────────────────────────────────

def convert_pems(dataset: str, raw_dir: str, out_dir: str):
    """
    PeMS03/04/07/08 — ASTGNN-preprocessed traffic datasets.

    Raw files (https://github.com/guoshnBJTU/ASTGNN/tree/main/data):
      <raw_dir>/PEMSXX/PEMSXX.npz  — 'data' key: (T, N, F) float32, 5-min intervals
      <raw_dir>/PEMSXX/PEMSXX.csv  — edge list with header: from,to,cost (distance)
      <raw_dir>/PEMS03/PEMS03.txt  — sensor-ID → index mapping (PEMS03 only)

    Also accepts flat layout: <raw_dir>/PEMSXX.npz, <raw_dir>/PEMSXX.csv

    Adjacency: Gaussian kernel W_ij = exp(-d²/σ²), σ² = Var(all distances).
    seq_len=12, horizon=12 (12 × 5 min = 1-hour lookahead).
    """
    ds = dataset.upper()     # e.g. "PEMS03"
    ds_lower = dataset.lower()

    META = {
        "PEMS03": {"year": "2018", "N": 358},
        "PEMS04": {"year": "2018", "N": 307},
        "PEMS07": {"year": "2017", "N": 883},
        "PEMS08": {"year": "2016", "N": 170},
    }
    if ds not in META:
        print(f"[SKIP] Unknown PeMS dataset: {dataset}")
        return

    meta = META[ds]
    year = meta["year"]
    N_expected = meta["N"]

    def _find_pems_file(ext):
        for base in [os.path.join(raw_dir, ds), raw_dir]:
            p = os.path.join(base, f"{ds}.{ext}")
            if os.path.exists(p):
                return p
        return None

    npz_path = _find_pems_file("npz")
    csv_path = _find_pems_file("csv")
    txt_path = _find_pems_file("txt")   # only PEMS03

    if npz_path is None:
        print(f"[SKIP] {ds}.npz not found under {raw_dir} — skipping {ds_lower}")
        return
    if csv_path is None:
        print(f"[SKIP] {ds}.csv not found under {raw_dir} — skipping {ds_lower}")
        return

    print(f"\n[{ds}] Loading {npz_path}")
    raw = np.load(npz_path)
    data = raw["data"].astype(np.float32)   # (T, N, F)

    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    if data.shape[0] < data.shape[1]:
        data = data.transpose(1, 0, 2)

    T, N, C = data.shape
    print(f"  Data shape: (T={T}, N={N}, C={C}), expected N={N_expected}")

    print(f"  Building adjacency from {csv_path}")
    adj = _pems_csv_to_adj(csv_path, N, txt_path)
    print(f"  Adjacency: {adj.shape}, density={float((adj > 0).mean()):.4f}")

    save_dataset(out_dir, ds_lower, year, data, adj, seq_len=12, horizon=12)
    print(f"[{ds}] Done.")


def _pems_csv_to_adj(csv_path: str, N: int, id_txt_path: Optional[str] = None) -> np.ndarray:
    """
    Build (N, N) Gaussian-kernel adjacency from ASTGNN edge-list CSV.

    CSV format (with header row): from,to,cost
    id_txt_path: optional sensor-ID → 0-based index file (PEMS03 only).

    W_ij = exp(-d²/σ²) where σ² = Var(distances). Entries < 0.1 → 0.
    """
    import csv as csv_mod

    id_map = None
    if id_txt_path is not None and os.path.exists(id_txt_path):
        with open(id_txt_path, "r") as f:
            ids = [int(x.strip()) for x in f.read().strip().split("\n") if x.strip()]
        id_map = {sensor_id: idx for idx, sensor_id in enumerate(ids)}

    edges = []
    with open(csv_path, "r") as f:
        reader = csv_mod.reader(f)
        next(reader, None)   # skip header
        for row in reader:
            if len(row) < 3:
                continue
            try:
                src, dst, d = int(row[0]), int(row[1]), float(row[2])
                if id_map:
                    src = id_map.get(src, src)
                    dst = id_map.get(dst, dst)
                edges.append((src, dst, d))
            except ValueError:
                continue

    if not edges:
        print("  Warning: no valid edges — returning identity adjacency")
        return np.eye(N, dtype=np.float32)

    distances = np.array([e[2] for e in edges], dtype=np.float64)
    sigma2 = float(np.var(distances)) + 1e-8

    adj = np.zeros((N, N), dtype=np.float32)
    for src, dst, d in edges:
        if 0 <= src < N and 0 <= dst < N:
            w = float(np.exp(-(d ** 2) / sigma2))
            adj[src, dst] = w
            adj[dst, src] = w   # bidirectional

    adj[adj < 0.1] = 0.0
    np.fill_diagonal(adj, 0.0)
    return adj


# ─── Utility ──────────────────────────────────────────────────────────────────

def _find_file(directory: str, candidates: list) -> Optional[str]:
    """Return the first matching filename found (case-insensitive) in directory."""
    if not os.path.isdir(directory):
        return None
    for fname in os.listdir(directory):
        if fname in candidates or fname.lower() in [c.lower() for c in candidates]:
            return os.path.join(directory, fname)
    return None


# ─── Main ─────────────────────────────────────────────────────────────────────

CONVERTERS = {
    # "knowair":     convert_knowair,     # DONE ✓
    "cityairq":    convert_cityairq,    # re-enabled: per-node norm
    "urbanev":     convert_urbanev,     # re-enabled: per-node norm
    "electricity": convert_electricity, # DONE ✓
    "shanghai":    convert_shanghai,
    # ── PeMS (ASTGNN format) ──────────────────────────────────────────────────
    "pems03": lambda raw, out: convert_pems("pems03", raw, out),
    "pems04": lambda raw, out: convert_pems("pems04", raw, out),
    "pems07": lambda raw, out: convert_pems("pems07", raw, out),
    "pems08": lambda raw, out: convert_pems("pems08", raw, out),
}


def main():
    parser = argparse.ArgumentParser(description="Convert MAGE datasets to GRASP format")
    parser.add_argument("--raw_dir", default='/path/to/GRASP/Baselines',
                        help="Directory containing raw downloaded files")
    parser.add_argument("--out_dir", default="/path/to/GRASP/GRASP/data/",
                        help="Output root directory (default: data/)")
    parser.add_argument("--dataset", default="all",
                        choices=list(CONVERTERS) + ["all"],
                        help="Which dataset to convert (default: all)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    targets = list(CONVERTERS) if args.dataset == "all" else [args.dataset]
    for name in targets:
        CONVERTERS[name](args.raw_dir, args.out_dir)

    print("\n=== Conversion complete ===")


if __name__ == "__main__":
    main()