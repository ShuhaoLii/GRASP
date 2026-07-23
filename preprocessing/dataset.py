"""
preprocessing/dataset.py
Sliding-window time-series Dataset for GRASP.

Each sample: (X, Y, subgraph_id)
  X: (N_sub, T_in, C)   — input features for the subgraph
  Y: (N_sub, T_out, C)  — target features
  subgraph_id: int       — which partition this sample belongs to
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple


class TrafficDataset(Dataset):
    """
    Sliding-window dataset over a (sub)graph's time series.
    Supports both full-graph (Stage I eval) and per-subgraph training.
    """

    def __init__(
        self,
        data: np.ndarray,          # (N, T, C) or (N, T)
        in_steps: int,
        out_steps: int,
        node_mask: Optional[np.ndarray] = None,   # boolean (N,) for subgraph
        subgraph_id: int = -1,
        normalize: bool = True,
    ):
        super().__init__()
        if data.ndim == 2:
            data = data[:, :, np.newaxis]   # (N, T, 1)

        if node_mask is not None:
            data = data[node_mask]          # (N_sub, T, C)

        self.data = data.astype(np.float32)
        self.in_steps  = in_steps
        self.out_steps = out_steps
        self.subgraph_id = subgraph_id
        self.N, self.T, self.C = data.shape
        self.num_samples = self.T - in_steps - out_steps + 1

        # Z-score normalization (per channel, per node)
        if normalize:
            self.mean = self.data[:, :, :].mean(axis=1, keepdims=True)   # (N, 1, C)
            self.std  = self.data[:, :, :].std(axis=1, keepdims=True) + 1e-8
        else:
            self.mean = np.zeros((self.N, 1, self.C), dtype=np.float32)
            self.std  = np.ones((self.N, 1, self.C), dtype=np.float32)

        self.norm_data = (self.data - self.mean) / self.std

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        x = self.norm_data[:, idx: idx + self.in_steps, :]          # (N, T_in, C)
        y = self.norm_data[:, idx + self.in_steps: idx + self.in_steps + self.out_steps, :]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            self.subgraph_id,
        )

    def inverse_transform(self, y: torch.Tensor) -> torch.Tensor:
        """Undo normalization for metric computation."""
        mean = torch.tensor(self.mean, dtype=y.dtype, device=y.device)
        std  = torch.tensor(self.std,  dtype=y.dtype, device=y.device)
        return y * std + mean


def build_dataloaders(
    graph: dict,
    cfg: dict,
    partition_masks: Optional[List[np.ndarray]] = None,
) -> Tuple[List[DataLoader], List[DataLoader], List[DataLoader]]:
    """
    Build train/val/test DataLoaders.

    If partition_masks is provided (list of K boolean arrays), returns K × 3 loaders.
    Otherwise returns a single full-graph loader (for baseline eval).

    Returns:
        train_loaders, val_loaders, test_loaders   — each a list of length K (or 1)
    """
    data = graph["node_features"]    # (N, T) or (N, T, C)
    if data.ndim == 2:
        data = data[:, :, np.newaxis]

    T_total = data.shape[1]
    in_s    = cfg["data"]["in_steps"]
    out_s   = cfg["data"]["out_steps"]
    tr      = cfg["data"]["train_ratio"]
    vr      = cfg["data"]["val_ratio"]

    T_train = int(T_total * tr)
    T_val   = int(T_total * vr)
    T_test  = T_total - T_train - T_val

    splits = {
        "train": data[:, :T_train, :],
        "val":   data[:, T_train: T_train + T_val, :],
        "test":  data[:, T_train + T_val:, :],
    }

    bs = cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    masks = partition_masks if partition_masks else [None]
    subgraph_ids = list(range(len(masks)))

    loaders = {split: [] for split in ["train", "val", "test"]}
    for k, mask in zip(subgraph_ids, masks):
        for split in ["train", "val", "test"]:
            ds = TrafficDataset(
                splits[split], in_s, out_s,
                node_mask=mask, subgraph_id=k
            )
            shuffle = (split == "train")
            loaders[split].append(
                DataLoader(ds, batch_size=bs, shuffle=shuffle,
                           num_workers=nw, pin_memory=True, drop_last=False)
            )

    return loaders["train"], loaders["val"], loaders["test"]
