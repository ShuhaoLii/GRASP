"""
preprocessing/graph_builder.py
Build and normalize road network graph for GRASP.

LargeST adjacency files are stored as (N, N) float32 .npy arrays.
This module:
  1. Loads the .npy adjacency (same interface as AGCRN's load_adj_from_numpy)
  2. Applies Gaussian kernel thresholding (DCRNN / LargeST convention)
  3. Builds COO edge_index / edge_weight tensors
  4. Computes subgraph topology stats for the GRASP router (eₖᵗᵒᵖᵒ ∈ ℝ⁵)
  5. Provides r-hop neighbourhood expansion for Stage I overlap buffers
"""

import os
import numpy as np
import torch
import scipy.sparse as sp
from typing import Dict, List, Optional, Tuple


# ─── Dataset Registry ─────────────────────────────────────────────────────────

DATASET_REGISTRY = {
    # ── Traffic: LargeST ──────────────────────────────────────────────────────
    'CA':        {'node_num': 8600,  'adj_file': 'ca_rn_adj.npy',          'sub': 'ca'},
    'GLA':       {'node_num': 3834,  'adj_file': 'gla_rn_adj.npy',         'sub': 'gla'},
    'GBA':       {'node_num': 2352,  'adj_file': 'gba_rn_adj.npy',         'sub': 'gba'},
    'SD':        {'node_num':  716,  'adj_file': 'sd_rn_adj.npy',          'sub': 'sd'},
    # ── Traffic: Standard benchmarks ─────────────────────────────────────────
    'METR_LA':   {'node_num':  207,  'adj_file': 'adj_mx.npy',             'sub': 'metr_la'},
    'PEMS_BAY':  {'node_num':  325,  'adj_file': 'pems_bay_adj.npy',       'sub': 'pems_bay'},
    'PEMS03':    {'node_num':  358,  'adj_file': 'pems03_adj.npy',         'sub': 'pems03'},
    'PEMS04':    {'node_num':  307,  'adj_file': 'pems04_adj.npy',         'sub': 'pems04'},
    'PEMS08':    {'node_num':  170,  'adj_file': 'pems08_adj.npy',         'sub': 'pems08'},
    # ── Traffic: PeMS extended ────────────────────────────────────────────────
    'PEMS07':    {'node_num':  883,  'adj_file': 'pems07_adj.npy',         'sub': 'pems07'},
    # ── Traffic: Large-scale stress test ─────────────────────────────────────
    'XTRAFFIC':  {'node_num': 16972, 'adj_file': 'xtraffic_adj.npy',       'sub': 'xtraffic'},
    # ── Energy ───────────────────────────────────────────────────────────────
    'URBANEV':      {'node_num': 1682, 'adj_file': 'urbanev_adj.npy',      'sub': 'urbanev'},
    'ELECTRICITY':  {'node_num':  321, 'adj_file': 'electricity_adj.npy',  'sub': 'electricity'},
    # ── Meteorology / Air Quality ─────────────────────────────────────────────
    'KNOWAIR':   {'node_num':  184,  'adj_file': 'knowair_adj.npy',        'sub': 'knowair'},
    'CITYAIRQ':  {'node_num':  209,  'adj_file': 'cityairq_adj.npy',       'sub': 'cityairq'},
    # ── Mobile / Cellular ─────────────────────────────────────────────────────
    'MILAN':    {'node_num': 10000, 'adj_file': 'milan_adj.npy',     'sub': 'milan'},
    'SHANGHAI': {'node_num':  1140, 'adj_file': 'shanghai_adj.npy',  'sub': 'shanghai'},
}


# ─── Main Entry Point ─────────────────────────────────────────────────────────

def build_graph(cfg: dict) -> Dict:
    """
    Build graph from config. Reads:
      cfg['data']['dataset']   — e.g. 'CA'
      cfg['data']['base_dir']  — root data directory (default: <cwd>/data)
      cfg['data']['adj_sigma2'] / 'adj_epsilon' / 'adj_norm'  — optional

    Returns dict:
      adj        (N, N) float32 — thresholded, zero diagonal
      adj_raw    (N, N) float32 — raw weights before thresholding
      adj_norm   list[np.ndarray] — normalised adjacency matrices for GNN experts
      edge_index torch.LongTensor (2, E)
      edge_weight torch.FloatTensor (E,)
      N          int
      E          int
      dataset    str
    """
    dataset  = cfg['data']['dataset'].upper()
    base_dir = cfg['data'].get('base_dir', os.path.join(os.getcwd(), 'data'))
    assert dataset in DATASET_REGISTRY, (
        f"Unknown dataset '{dataset}'. Available: {list(DATASET_REGISTRY)}"
    )
    info     = DATASET_REGISTRY[dataset]
    adj_path = os.path.join(base_dir, info['sub'], info['adj_file'])

    return build_graph_from_adj(
        adj_path  = adj_path,
        dataset   = dataset,
        sigma2    = cfg['data'].get('adj_sigma2', 0.1),
        epsilon   = cfg['data'].get('adj_epsilon', 0.5),
        norm_type = cfg['data'].get('adj_norm', 'doubletransition'),
    )


def build_graph_from_adj(
    adj_path:  str,
    dataset:   str   = '',
    sigma2:    float = 0.1,
    epsilon:   float = 0.5,
    norm_type: str   = 'doubletransition',
) -> Dict:
    """
    Load .npy adjacency and build the full graph dict.

    norm_type options (matches graph_algo.py):
      'doubletransition' — [D⁻¹A,  D⁻¹Aᵀ]   (default for DCRNN / AGCRN)
      'symadj'           — D⁻½ A D⁻½
      'normlap'          — I - D⁻½ A D⁻½
      'scalap'           — scaled Laplacian
      'identity'         — I
    """
    if not os.path.exists(adj_path):
        raise FileNotFoundError(
            f"Adjacency file not found: {adj_path}\n"
            f"Download the LargeST dataset and place it at this path."
        )

    adj_raw = np.load(adj_path).astype(np.float32)
    assert adj_raw.ndim == 2 and adj_raw.shape[0] == adj_raw.shape[1], (
        f"Expected square adjacency matrix, got shape {adj_raw.shape}"
    )
    N = adj_raw.shape[0]

    adj            = _threshold_gaussian(adj_raw, sigma2, epsilon)
    adj_norm       = _normalize_adj(adj, norm_type)
    edge_index, edge_weight = _to_edge_index(adj)
    E = edge_index.shape[1]

    print(
        f'[GraphBuilder] {dataset} | N={N} | E={E} | '
        f'density={E / (N*N):.5f} | norm={norm_type}'
    )
    return {
        'adj':         adj,
        'adj_raw':     adj_raw,
        'adj_norm':    adj_norm,
        'edge_index':  edge_index,
        'edge_weight': edge_weight,
        'N':           N,
        'E':           E,
        'dataset':     dataset,
    }


# ─── r-hop Expansion ──────────────────────────────────────────────────────────

def get_r_hop_mask(
    adj:       np.ndarray,
    core_mask: np.ndarray,
    r:         int = 2,
) -> np.ndarray:
    """
    BFS expansion of a boolean node mask by r hops.
    Used for GRASP Stage I overlap buffer G_k^+.

    For large N (e.g. 8600), uses vectorised row-sum to find neighbours
    rather than iterating per-node.

    Returns expanded boolean (N,) mask.
    """
    expanded = core_mask.astype(bool).copy()
    frontier  = np.where(expanded)[0]

    for _ in range(r):
        if len(frontier) == 0:
            break
        # Sum adjacency rows of frontier → all reachable neighbours in 1 step
        reachable  = (adj[frontier] > 0).any(axis=0)   # (N,) bool
        new_nodes  = np.where(reachable & ~expanded)[0]
        expanded[new_nodes] = True
        frontier = new_nodes

    return expanded


def get_subgraph_adj(adj: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract (N_k, N_k) dense adjacency for subgraph defined by boolean mask."""
    idx = np.where(mask)[0]
    return adj[np.ix_(idx, idx)]


# ─── Router Topology Features ─────────────────────────────────────────────────

def compute_topo_features(adj: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute eₖᵗᵒᵖᵒ ∈ ℝ⁵ = [mean_degree, diameter_est, clust_coeff, edge_density, bridge_ratio]
    for a (sub)graph. Used by router.build_subgraph_features().

    Args:
        adj:  (N, N) full adjacency
        mask: optional boolean (N,) — restrict to subgraph
    """
    A = get_subgraph_adj(adj, mask) if mask is not None else adj
    N = A.shape[0]
    B = (A > 0).astype(np.float32)           # binary adjacency
    degree = B.sum(axis=1)                    # (N_k,)

    mean_degree  = float(degree.mean())
    edge_density = float(B.sum()) / max(N * N, 1)
    bridge_ratio = float((degree <= 1).mean())

    # Approximate clustering coefficient
    A2      = B @ B
    tri     = np.diag(A2 @ B)                # 6× triangles per node
    denom   = degree * (degree - 1)
    cc      = np.where(denom > 0, tri / (denom + 1e-8), 0.0)
    clust_coeff = float(cc.mean())

    # Diameter: BFS estimate (skip for very large subgraphs)
    diameter_est = _approx_diameter(B) if N <= 3000 else 0.0

    return np.array(
        [mean_degree, diameter_est, clust_coeff, edge_density, bridge_ratio],
        dtype=np.float32,
    )


# ─── Adjacency Normalisation ──────────────────────────────────────────────────

def normalize_adj(adj: np.ndarray, adj_type: str) -> List[np.ndarray]:
    """Public wrapper — same interface as graph_algo.normalize_adj_mx."""
    return _normalize_adj(adj, adj_type)


def _normalize_adj(adj: np.ndarray, adj_type: str) -> List[np.ndarray]:
    sp_adj = sp.coo_matrix(adj, dtype=np.float32)
    if adj_type == 'doubletransition':
        mats = [_asym_adj(sp_adj), _asym_adj(sp_adj.T.tocoo())]
    elif adj_type == 'symadj':
        mats = [_sym_adj(sp_adj)]
    elif adj_type == 'normlap':
        mats = [_norm_lap(sp_adj)]
    elif adj_type == 'scalap':
        mats = [_scale_lap(sp_adj)]
    elif adj_type == 'identity':
        mats = [sp.eye(adj.shape[0], format='coo', dtype=np.float32)]
    else:
        return [adj.astype(np.float32)]
    return [np.asarray(m.todense(), dtype=np.float32) for m in mats]


def _asym_adj(m: sp.coo_matrix) -> sp.coo_matrix:
    """Row-normalised (transition) matrix D⁻¹A."""
    rowsum = np.array(m.sum(1)).flatten()
    d_inv  = np.where(rowsum > 0, 1.0 / rowsum, 0.0)
    return sp.diags(d_inv).dot(m).tocoo()


def _sym_adj(m: sp.coo_matrix) -> sp.coo_matrix:
    """Symmetrically normalised D⁻½AD⁻½."""
    rowsum   = np.array(m.sum(1)).flatten()
    d_inv_sq = np.where(rowsum > 0, rowsum ** -0.5, 0.0)
    D        = sp.diags(d_inv_sq)
    return D.dot(m).dot(D).tocoo()


def _norm_lap(m: sp.coo_matrix) -> sp.coo_matrix:
    """Normalised Laplacian I - D⁻½AD⁻½."""
    N = m.shape[0]
    return (sp.eye(N, format='coo') - _sym_adj(m)).tocoo()


def _scale_lap(m: sp.coo_matrix) -> sp.coo_matrix:
    """Scaled Laplacian 2/λ_max · L - I."""
    from scipy.sparse import linalg as splinalg
    L = _norm_lap(m)
    try:
        lmax, _ = splinalg.eigsh(L.tocsr(), 1, which='LM')
        lmax = max(float(lmax[0]), 1e-6)
    except Exception:
        lmax = 2.0
    N = m.shape[0]
    return ((2.0 / lmax) * L - sp.eye(N, format='coo')).tocoo()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _threshold_gaussian(
    adj: np.ndarray, sigma2: float, epsilon: float
) -> np.ndarray:
    """
    Gaussian kernel thresholding (DCRNN / LargeST convention).
    If values look like binary 0/1 already (max ≤ 1), skip transformation.
    """
    W = adj.copy()
    if W.max() > 1.0:          # distance-based weights → convert to affinities
        W = np.exp(-(W ** 2) / sigma2)
        W[W < epsilon] = 0.0
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32)


def _to_edge_index(adj: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols  = np.nonzero(adj)
    weights     = adj[rows, cols]
    edge_index  = torch.from_numpy(np.stack([rows, cols])).long()
    edge_weight = torch.from_numpy(weights).float()
    return edge_index, edge_weight


def _approx_diameter(binary_adj: np.ndarray, num_sources: int = 5) -> float:
    """BFS-based diameter approximation from a few random source nodes."""
    N = binary_adj.shape[0]
    if N == 0:
        return 0.0
    max_dist = 0.0
    sources  = np.random.choice(N, min(num_sources, N), replace=False)
    for src in sources:
        visited     = np.zeros(N, dtype=bool)
        visited[src] = True
        frontier    = np.array([src])
        dist        = 0
        while frontier.size > 0:
            reach   = (binary_adj[frontier] > 0).any(axis=0)
            new_nds = np.where(reach & ~visited)[0]
            if new_nds.size == 0:
                break
            visited[new_nds] = True
            frontier = new_nds
            dist    += 1
        max_dist = max(max_dist, dist)
    return float(max_dist)
