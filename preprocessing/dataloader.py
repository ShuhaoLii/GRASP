"""
preprocessing/dataloader.py
GRASP Data Loading — aligned with LargeST data format.

Expected directory layout (same as AGCRN / LargeST codebase):
  data/
    ca/
      ca_rn_adj.npy              ← (N, N) adjacency matrix
      2019/
        his.npz                  ← keys: 'data' (T, N, C), 'mean', 'std'
        idx_train.npy            ← sample indices for training split
        idx_val.npy
        idx_test.npy

Dataset registry:
  CA  — 8,600 nodes  (California, LargeST primary)
  GLA — 3,834 nodes  (Greater Los Angeles)
  GBA — 2,352 nodes  (Greater Bay Area)
  SD  —   716 nodes  (San Diego)
  METR_LA — 207 nodes
  PEMS_BAY — 325 nodes
  PEMS03  — 358 nodes
  PEMS04  — 307 nodes
  PEMS07  — 883 nodes
  PEMS08  — 170 nodes

Key design choices vs vanilla AGCRN dataloader:
  1. SubgraphDataLoader: node-masked batch construction for GRASP partitions
  2. Multi-threaded write_to_shared_array preserved for large-N efficiency
  3. Scaler is channel-0 only (speed), consistent with LargeST convention
  4. build_partition_loaders() returns K × 3 loaders for GRASP phases 1-3
"""

import os
import pickle
import logging
import threading
import multiprocessing as mp
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ─── Dataset Registry ─────────────────────────────────────────────────────────

def get_dataset_info(dataset: str, base_dir: Optional[str] = None) -> Tuple[str, str, int]:
    """
    Returns (data_dir, adj_path, node_num).
    base_dir defaults to <cwd>/data/.
    """
    if base_dir is None:
        base_dir = os.path.join(os.getcwd(), 'data')

    registry = {
        # ── Traffic: LargeST ──────────────────────────────────────────────────
        'CA':        ('ca',        'ca_rn_adj.npy',          8600),
        'GLA':       ('gla',       'gla_rn_adj.npy',         3834),
        'GBA':       ('gba',       'gba_rn_adj.npy',         2352),
        'SD':        ('sd',        'sd_rn_adj.npy',           716),
        # ── Traffic: Standard benchmarks ─────────────────────────────────────
        'METR_LA':   ('metr_la',   'adj_mx.npy',              207),
        'PEMS_BAY':  ('pems_bay',  'pems_bay_adj.npy',        325),
        'PEMS03':    ('pems03',    'pems03_adj.npy',           358),
        'PEMS04':    ('pems04',    'pems04_adj.npy',           307),
        'PEMS08':    ('pems08',    'pems08_adj.npy',           170),
        # ── Traffic: PeMS extended ───────────────────────────────────────────
        'PEMS07':    ('pems07',    'pems07_adj.npy',           883),
        # ── Traffic: Large-scale stress test ─────────────────────────────────
        'XTRAFFIC':  ('xtraffic',  'xtraffic_adj.npy',      16972),
        # ── Energy: UrbanEV + Electricity (MAGE benchmark) ───────────────────
        'URBANEV':      ('urbanev',      'urbanev_adj.npy',       1682),
        'ELECTRICITY':  ('electricity',  'electricity_adj.npy',    321),
        # ── Meteorology: air quality ─────────────────────────────────────────
        'KNOWAIR':   ('knowair',   'knowair_adj.npy',          184),
        'CITYAIRQ':  ('cityairq',  'cityairq_adj.npy',         209),
        # ── Mobile: cellular traffic ─────────────────────────────────────────
        'MILAN':    ('milan',    'milan_adj.npy',    10000),
        'SHANGHAI': ('shanghai', 'shanghai_adj.npy',  3042),
    }

    key = dataset.upper()
    assert key in registry, (
        f"Unknown dataset '{dataset}'. Available: {list(registry.keys())}"
    )
    sub, adj_file, node_num = registry[key]
    data_dir = os.path.join(base_dir, sub)
    adj_path = os.path.join(data_dir, adj_file)
    return data_dir, adj_path, node_num


def load_adj(adj_path: str) -> np.ndarray:
    """Load adjacency matrix from .npy or .pkl file."""
    if adj_path.endswith('.npy'):
        return np.load(adj_path).astype(np.float32)
    elif adj_path.endswith('.pkl'):
        with open(adj_path, 'rb') as f:
            try:
                return pickle.load(f)
            except UnicodeDecodeError:
                f.seek(0)
                return pickle.load(f, encoding='latin1')
    else:
        raise ValueError(f"Unsupported adj format: {adj_path}")


# ─── Scaler ───────────────────────────────────────────────────────────────────

class StandardScaler:
    """
    Z-score scaler for the channel-0 prediction target.
    `mean`/`std` may be a scalar (per-channel global mode) or a length-N vector
    (per-node mode). For per-node stats, broadcast over the node axis (dim 1 of
    the (B, N, T, 1) tensors used at eval).
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std  = torch.tensor(std,  dtype=torch.float32)

    def _align(self, data: torch.Tensor):
        mean = self.mean.to(data.device)
        std  = self.std.to(data.device)
        # Per-node stats (1-D length N): reshape to broadcast over node axis (dim 1)
        if mean.ndim == 1 and data.ndim == 4 and data.shape[1] == mean.shape[0]:
            shape = [1] * data.ndim
            shape[1] = -1
            mean = mean.view(shape)
            std  = std.view(shape)
        return mean, std

    def transform(self, data: torch.Tensor) -> torch.Tensor:
        mean, std = self._align(data)
        return (data - mean) / std

    def inverse_transform(self, data: torch.Tensor) -> torch.Tensor:
        mean, std = self._align(data)
        return data * std + mean


# ─── Base DataLoader ───────────────────────────────────────────────────────────

class DataLoader:
    """
    High-throughput iterator DataLoader (same design as AGCRN / LargeST).

    Batch construction uses threading + mp.RawArray shared memory:
    each thread fills a slice of the pre-allocated output array,
    avoiding per-sample Python overhead for large N.

    Args:
        data:            (T, N, C) raw traffic array
        idx:             sample centre-point indices (1-D)
        seq_len:         input history steps T_in
        horizon:         forecast steps T_out
        bs:              batch size
        logger:          Python logger
        pad_last_sample: pad final incomplete batch to full size
        node_mask:       optional boolean (N,) — restrict to subgraph nodes
        num_threads:     worker threads per batch; None → bs // 2
    """

    def __init__(
        self,
        data: np.ndarray,
        idx: np.ndarray,
        seq_len: int,
        horizon: int,
        bs: int,
        logger: logging.Logger,
        pad_last_sample: bool = False,
        node_mask: Optional[np.ndarray] = None,
        num_threads: Optional[int] = None,
        add_time: bool = False,
        steps_per_day: int = 288,
    ):
        if pad_last_sample:
            num_padding = (bs - (len(idx) % bs)) % bs
            idx = np.concatenate([idx, np.repeat(idx[-1:], num_padding)], axis=0)

        # Pre-apply node mask once at construction time
        if node_mask is not None:
            self._data = data[:, node_mask, :]           # (T, N_sub, C)
        else:
            self._data = data                             # (T, N, C)

        self.idx         = idx
        self.size        = len(idx)
        self.bs          = bs
        self.num_batch   = int(self.size // self.bs)
        self.current_ind = 0
        self._num_threads = num_threads                   # resolved per batch if None

        self.x_offsets = np.arange(-(seq_len - 1), 1, 1)   # [-11…0]
        self.y_offsets = np.arange(1, horizon + 1, 1)       # [1…12]
        self.seq_len   = seq_len
        self.horizon   = horizon

        # Time-feature augmentation: append (time-of-day, day-of-week) channels
        self.add_time       = add_time
        self.steps_per_day  = steps_per_day
        self._C_data        = self._data.shape[2]
        self._C_out         = self._C_data + (2 if add_time else 0)

        n_sub = self._data.shape[1]
        logger.info(
            f'Nodes={n_sub} | Samples={self.size} | Batches={self.num_batch}'
        )

    # ── Batch writer (runs in each thread) ────────────────────────────────────

    def _write_slice(
        self,
        x: np.ndarray, y: np.ndarray,
        idx_ind: np.ndarray,
        start: int, end: int,
    ):
        C = self._C_data
        for i in range(start, end):
            t = idx_ind[i]
            abs_idx = t + self.x_offsets                       # (T_in,) absolute timesteps
            x[i, :, :, :C] = self._data[abs_idx]               # (T_in, N_sub, C) data channels
            if self.add_time:
                spd = self.steps_per_day
                tod = ((abs_idx % spd) / float(spd)).astype(np.float32)      # (T_in,)
                dow = (((abs_idx // spd) % 7) / 7.0).astype(np.float32)      # (T_in,)
                x[i, :, :, C]     = tod[:, None]               # broadcast over N_sub
                x[i, :, :, C + 1] = dow[:, None]
            y[i] = self._data[t + self.y_offsets, :, :1]       # (T_out, N_sub, 1)

    # ── Public API ─────────────────────────────────────────────────────────────

    def shuffle(self):
        self.idx = self.idx[np.random.permutation(self.size)]

    # Nodes above this threshold use the threaded RawArray path (large-N datasets).
    # Below it, plain numpy is faster because mp.RawArray IPC overhead dominates.
    _LARGE_N_THRESHOLD = 2000

    def get_iterator(self):
        """Returns a generator that yields (x, y) numpy arrays per batch."""
        self.current_ind = 0
        use_threads = self._data.shape[1] >= self._LARGE_N_THRESHOLD

        def _gen():
            while self.current_ind < self.num_batch:
                s = self.bs * self.current_ind
                e = min(self.size, s + self.bs)
                idx_ind = self.idx[s:e]
                B = len(idx_ind)
                N = self._data.shape[1]
                C = self._C_out                       # data channels + optional time channels

                x_shape = (B, self.seq_len, N, C)
                y_shape = (B, self.horizon, N, 1)

                if use_threads:
                    # ── Large N: shared memory + threading (avoids GIL for big arrays)
                    x_buf = mp.RawArray('f', int(np.prod(x_shape)))
                    x     = np.frombuffer(x_buf, dtype=np.float32).reshape(x_shape)
                    y_buf = mp.RawArray('f', int(np.prod(y_shape)))
                    y     = np.frombuffer(y_buf, dtype=np.float32).reshape(y_shape)

                    n_threads = self._num_threads if self._num_threads else max(1, B // 2)
                    n_threads = min(n_threads, B)
                    chunk     = B // n_threads
                    threads   = []
                    for i in range(n_threads):
                        t_start = i * chunk
                        t_end   = B if i == n_threads - 1 else t_start + chunk
                        t = threading.Thread(
                            target=self._write_slice,
                            args=(x, y, idx_ind, t_start, t_end),
                            daemon=True,
                        )
                        t.start()
                        threads.append(t)
                    for t in threads:
                        t.join()
                else:
                    # ── Small N: plain numpy, no IPC overhead
                    x = np.empty(x_shape, dtype=np.float32)
                    y = np.empty(y_shape, dtype=np.float32)
                    self._write_slice(x, y, idx_ind, 0, B)

                yield x, y
                self.current_ind += 1

        return _gen()

    @property
    def node_num(self) -> int:
        return self._data.shape[1]


# ─── Full-graph loader ─────────────────────────────────────────────────────────

def load_dataset(
    data_path: str,
    args,
    logger: logging.Logger,
) -> Tuple[Dict[str, DataLoader], StandardScaler]:
    """
    Load full-graph train/val/test loaders (drop-in replacement for AGCRN).

    Returns:
        dataloader: {'train_loader', 'val_loader', 'test_loader'}
        scaler:     StandardScaler fitted on training data stats
    """
    npz_path = os.path.join(data_path, args.years, 'his.npz')
    ptr = np.load(npz_path)
    logger.info(f'Raw data shape: {ptr["data"].shape}')   # (T, N, C)

    data = ptr['data'][..., :args.input_dim].astype(np.float32)  # (T, N, C)
    scaler = StandardScaler(mean=ptr['mean'], std=ptr['std'])
    logger.info(f'Scaler: mean={ptr["mean"]}, std={ptr["std"]}, data ch0 range=[{data[...,0].min():.2f}, {data[...,0].max():.2f}]')

    add_time      = bool(getattr(args, "add_time", False))
    steps_per_day = int(getattr(args, "steps_per_day", 288))

    loaders = {}
    for split in ('train', 'val', 'test'):
        idx = np.load(os.path.join(data_path, args.years, f'idx_{split}.npy'))
        pad = (split == 'test')   # pad test set so we don't drop last batch
        loaders[f'{split}_loader'] = DataLoader(
            data, idx,
            seq_len=args.seq_len,
            horizon=args.horizon,
            bs=args.bs,
            logger=logger,
            pad_last_sample=pad,
            add_time=add_time,
            steps_per_day=steps_per_day,
        )

    return loaders, scaler


# ─── GRASP partition-aware loaders ────────────────────────────────────────────

def build_partition_loaders(
    data_path: str,
    years: str,
    partition_masks: List[np.ndarray],      # K × boolean (N,)
    seq_len: int,
    horizon: int,
    bs: int,
    input_dim: int,
    logger: logging.Logger,
    num_threads: Optional[int] = None,
    add_time: bool = False,
    steps_per_day: int = 288,
) -> Tuple[
    List[Dict[str, DataLoader]],   # K loaders dicts
    StandardScaler,
]:
    """
    Build per-subgraph train/val/test DataLoaders for GRASP.

    Each subgraph k gets its own set of three loaders. The node dimension
    is masked to the subgraph's r-hop expanded node set, so:
      x: (B, T_in, N_k, C)
      y: (B, T_out, N_k, 1)

    This avoids re-materialising large (T, N, C) arrays per partition;
    the mask is applied once at DataLoader construction via numpy indexing.

    Args:
        data_path:        e.g. 'data/ca'
        years:            e.g. '2019'
        partition_masks:  list of K boolean arrays of shape (N,)
        ...
    
    Returns:
        k_loaders:  list of K dicts {'train_loader', 'val_loader', 'test_loader'}
        scaler:     StandardScaler (full graph, channel 0)
    """
    npz_path = os.path.join(data_path, years, 'his.npz')
    ptr  = np.load(npz_path)
    data = ptr['data'][..., :input_dim].astype(np.float32)   # (T, N, C)
    scaler = StandardScaler(mean=ptr['mean'], std=ptr['std'])

    logger.info(
        f'[build_partition_loaders] Full data: {data.shape} | '
        f'K={len(partition_masks)} partitions'
    )

    idx_splits = {}
    for split in ('train', 'val', 'test'):
        idx_splits[split] = np.load(
            os.path.join(data_path, years, f'idx_{split}.npy')
        )

    k_loaders = []
    for k, mask in enumerate(partition_masks):
        n_k = mask.sum()
        loaders = {}
        for split in ('train', 'val', 'test'):
            pad = (split == 'test')
            dl = DataLoader(
                data,
                idx_splits[split],
                seq_len=seq_len,
                horizon=horizon,
                bs=bs,
                logger=logger,
                pad_last_sample=pad,
                node_mask=mask,
                num_threads=num_threads,
                add_time=add_time,
                steps_per_day=steps_per_day,
            )
            # Annotate for GRASP trainer convenience
            dl.subgraph_id = k
            dl.subgraph_size = int(n_k)
            loaders[f'{split}_loader'] = dl

        k_loaders.append(loaders)
        logger.info(f'  Subgraph {k}: N_k={n_k}')

    return k_loaders, scaler


# ─── Adjacency helpers ────────────────────────────────────────────────────────

def load_adj_for_partition(
    adj: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Extract (N_k, N_k) subgraph adjacency from full (N, N) matrix."""
    return adj[np.ix_(mask, mask)]


def get_r_hop_mask(adj: np.ndarray, core_mask: np.ndarray, r: int = 2) -> np.ndarray:
    """
    Expand core_mask by r hops using BFS over adj.
    Returns boolean (N,) mask for the r-hop neighbourhood G_k^+.
    """
    N = adj.shape[0]
    expanded = core_mask.copy()
    frontier = np.where(core_mask)[0]

    for _ in range(r):
        neighbours = np.where(adj[frontier].sum(axis=0) > 0)[0]
        new_nodes  = neighbours[~expanded[neighbours]]
        if len(new_nodes) == 0:
            break
        expanded[new_nodes] = True
        frontier = new_nodes

    return expanded
