"""
evaluation/metrics.py
Metrics + full evaluation loop + A1-A8 ablation study launchers.

v3 additions:
  A7 — DSS prior vs random routing initialisation (hot-start effectiveness)
  A8 — Single-domain vs multi-domain DSS switching (cross-domain generalisation)

Metric convention: null_val=0.0 (mask missing-sensor zeros).
Consistent with LargeST / AGCRN / MAGE evaluation protocol.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)


# ─── Core Metrics ────────────────────────────────────────────────────────────

def masked_mae(preds: torch.Tensor, labels: torch.Tensor,
               null_val: float = 0.0) -> torch.Tensor:
    mask = ~torch.isnan(labels) if np.isnan(null_val) else (labels != null_val)
    mask  = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask  = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss  = (preds - labels).abs() * mask
    return torch.where(torch.isnan(loss), torch.zeros_like(loss), loss).mean()


def masked_rmse(preds: torch.Tensor, labels: torch.Tensor,
                null_val: float = 0.0) -> torch.Tensor:
    mask = ~torch.isnan(labels) if np.isnan(null_val) else (labels != null_val)
    mask  = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask  = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss  = ((preds - labels) ** 2) * mask
    return torch.where(torch.isnan(loss), torch.zeros_like(loss), loss).mean().sqrt()


def masked_mape(preds: torch.Tensor, labels: torch.Tensor,
                null_val: float = 0.0, eps: float = 5.0) -> torch.Tensor:
    """MAPE with absolute-value threshold masking.

    eps: labels with |label| < eps are excluded from MAPE.
    Default eps=5.0 matches LargeST / AGCRN convention (raw speed units).
    Prevents near-zero sensor readings from inflating MAPE to thousands of %.
    """
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.abs() > eps      # exclude near-zero labels
    mask  = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask  = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss  = (preds - labels).abs() / labels.abs().clamp(min=eps) * mask
    return torch.where(torch.isnan(loss), torch.zeros_like(loss), loss).mean() * 100.0


def compute_all_metrics(preds: torch.Tensor, labels: torch.Tensor,
                        null_val: float = 0.0) -> Tuple[float, float, float]:
    """Returns (MAE, MAPE, RMSE) — matches AGCRN engine convention."""
    return (
        masked_mae(preds,  labels, null_val).item(),
        masked_mape(preds, labels, null_val).item(),
        masked_rmse(preds, labels, null_val).item(),
    )


# ─── Partition Quality Metric ─────────────────────────────────────────────────

def intra_inter_correlation_ratio(
    node_features: np.ndarray,          # (N, T) speed time series
    partition_masks: List[np.ndarray],  # K boolean (N,) masks
    sample_size: int = 500,             # cap pairwise sampling for large N
) -> Dict[str, float]:
    """
    Intra/Inter Pearson correlation ratio — key metric for ablations A1 & A2.

    Quantifies partition quality:
      ratio > 1  → intra-cluster nodes are more correlated than inter-cluster
      Larger ratio → better semantic partition

    Args:
        node_features: (N, T) or (N, T, C); if 3D uses channel 0
        partition_masks: K boolean arrays
        sample_size: max pairs to sample per category (for efficiency)

    Returns:
        dict with 'intra_mean', 'inter_mean', 'ratio'
    """
    if node_features.ndim == 3:
        nf = node_features[:, :, 0]
    else:
        nf = node_features

    N = nf.shape[0]
    rng = np.random.default_rng(42)

    def _sample_corr(idx_a: np.ndarray, idx_b: np.ndarray) -> List[float]:
        """Sample pairwise Pearson correlations between two node sets."""
        if len(idx_a) == 0 or len(idx_b) == 0:
            return []
        pairs_a = rng.choice(idx_a, size=min(sample_size, len(idx_a)), replace=False)
        pairs_b = rng.choice(idx_b, size=min(sample_size, len(idx_b)), replace=False)
        corrs = []
        for a, b in zip(pairs_a, pairs_b):
            if a == b:
                continue
            xa, xb = nf[a], nf[b]
            std_a, std_b = xa.std(), xb.std()
            if std_a < 1e-8 or std_b < 1e-8:
                continue
            corrs.append(float(np.corrcoef(xa, xb)[0, 1]))
        return corrs

    intra_corrs, inter_corrs = [], []

    for k, mask_k in enumerate(partition_masks):
        idx_k = np.where(mask_k)[0]
        # Intra: pairs within same partition
        intra_corrs.extend(_sample_corr(idx_k, idx_k))
        # Inter: pairs from different partitions
        for j, mask_j in enumerate(partition_masks):
            if j <= k:
                continue
            idx_j = np.where(mask_j)[0]
            inter_corrs.extend(_sample_corr(idx_k, idx_j))

    intra_mean = float(np.mean(intra_corrs)) if intra_corrs else 0.0
    inter_mean = float(np.mean(inter_corrs)) if inter_corrs else 0.0
    ratio      = intra_mean / (abs(inter_mean) + 1e-8)

    return {
        "intra_mean":   intra_mean,
        "inter_mean":   inter_mean,
        "ratio":        ratio,
        "n_intra_pairs": len(intra_corrs),
        "n_inter_pairs": len(inter_corrs),
    }


# ─── Full Evaluation Loop ────────────────────────────────────────────────────

def evaluate(trainer, test_loader, scaler, cfg: dict,
             quick_batches: int = None) -> Dict[str, float]:
    """
    Run inference over test_loader using trained GRASP model.
    DataLoader yields numpy (x, y); converted to tensors here.
    quick_batches: if set, stop after this many batches (for smoke/fast eval).
    """
    device = trainer.device

    for attr in ("experts", "sces", "router", "bfn",
                 "spatial_ops", "temporal_ops", "spatial_router",
                 "temporal_router", "scos_modules"):
        m = getattr(trainer, attr, None)
        if m is None:
            continue
        items = m if hasattr(m, "__iter__") else [m]
        for mm in items:
            mm.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for i, (x_np, y_np) in enumerate(test_loader.get_iterator()):
            if quick_batches is not None and i >= quick_batches:
                break
            # his.npz stores data already z-scored — feed directly to model.
            x = torch.from_numpy(x_np).float().to(device)  # (B, T, N, C) z-scored
            y = torch.from_numpy(y_np).float().to(device)  # (B, T, N, 1) z-scored

            pred = _grasp_inference(trainer, x, cfg)        # (B, N, T_out, 1) z-scored

            # Inverse-transform both pred and y to original speed units for metrics.
            pred_inv = scaler.inverse_transform(pred.cpu())
            y_inv    = scaler.inverse_transform(y.permute(0, 2, 1, 3).cpu())

            all_preds.append(pred_inv)
            all_labels.append(y_inv)

    if not all_preds:
        logger.warning("evaluate(): no batches ran — returning NaN metrics")
        return {"MAE": float("nan"), "MAPE": float("nan"), "RMSE": float("nan")}
    preds  = torch.cat(all_preds,  dim=0)
    labels = torch.cat(all_labels, dim=0)
    # null_val controls which targets are excluded from metrics:
    #   0.0 (default): mask zeros (traffic/electricity, where 0 = missing sensor)
    #   nan/null:      mask nothing (e.g. UrbanEV, where 0 = genuine idle target)
    nv = cfg["data"].get("eval_null_val", 0.0)
    if nv is None or (isinstance(nv, str) and nv.lower() in ("nan", "none", "null")):
        nv = float("nan")
    mae, mape, rmse = compute_all_metrics(preds, labels, null_val=float(nv))
    logger.info(f"  (metric null_val={nv})")
    return {"MAE": mae, "MAPE": mape, "RMSE": rmse}


def _grasp_inference(trainer, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """
    Hard-routing inference with cross-partition context (Phase 3 consistent).

    If trainer.aug_node_ids_list is set (Phase 3 trained), each expert receives
    its home-partition nodes + 1-hop cross-partition neighbours.  Gradient-safe
    reconstruction uses cat+argsort.

    Falls back to home-partition-only inference for older checkpoints.
    """
    B, T, N, C = x.shape
    T_out   = cfg["data"]["horizon"]
    out_dim = cfg["data"]["output_dim"]
    device  = x.device

    subgraph_experts   = getattr(trainer, "subgraph_experts",   None)
    subgraph_sces      = getattr(trainer, "subgraph_sces",      None)
    active_assignment  = getattr(trainer, "active_assignment",  None)
    aug_node_ids_list  = getattr(trainer, "aug_node_ids_list",  None)
    home_in_aug_list   = getattr(trainer, "home_in_aug_list",   None)

    # ── Cross-partition context path (Phase 3) ────────────────────────────────
    if subgraph_experts is not None and aug_node_ids_list is not None:
        home_preds       = []
        home_global_nids = []
        K = trainer.K

        for k in range(K):
            aug_nids  = aug_node_ids_list[k].to(device)
            home_idx  = home_in_aug_list[k].to(device)
            home_nids = torch.tensor(
                np.where(trainer.partition_masks[k])[0],
                dtype=torch.long, device=device)

            x_k = x[:, :, aug_nids, :].permute(0, 2, 1, 3)   # (B, N_aug, T, C)
            sem_mean = torch.tensor(
                trainer.h_sem[trainer.partition_masks[k]].mean(axis=0),
                dtype=torch.float32, device=device)
            gammas, betas = (
                subgraph_sces[k](sem_mean) if subgraph_sces else (None, None))
            pred_k = subgraph_experts[k](
                x_k, gammas=gammas, betas=betas, node_ids=aug_nids)

            home_preds.append(pred_k[:, home_idx, :, :out_dim])  # (B, N_k, T_out, C)
            home_global_nids.append(home_nids)

        # Gradient-safe reconstruction
        preds_cat = torch.cat(home_preds, dim=1)
        nids_cat  = torch.cat(home_global_nids)
        inv_perm  = torch.argsort(nids_cat)
        return preds_cat[:, inv_perm, :, :]     # (B, N, T_out, out_dim) global order

    # ── Paper-aligned Phase 2 path (SpatialRouter + TemporalRouter) ──────────
    _spatial_router  = getattr(trainer, "spatial_router",    None)
    _temporal_router = getattr(trainer, "temporal_router",   None)
    _spatial_ops     = getattr(trainer, "spatial_ops",       None)
    _temporal_ops    = getattr(trainer, "temporal_ops",      None)
    _scos_modules    = getattr(trainer, "scos_modules",      None)
    _r_S_cal         = getattr(trainer, "r_S_cal",           None)
    _r_T_cal         = getattr(trainer, "r_T_cal",           None)
    _sub_features    = getattr(trainer, "subgraph_features", None)

    if (_spatial_router is not None and _spatial_ops is not None
            and _temporal_router is not None and _sub_features is not None):
        out   = torch.zeros(B, N, T_out, out_dim, device=device)
        count = torch.zeros(N, device=device)
        M_S   = len(_spatial_ops)
        M_T   = len(_temporal_ops)
        in_dim        = cfg["data"]["input_dim"]
        _st_embedding = getattr(trainer, "st_embedding", None)
        tau_end       = cfg["router"].get("routing_tau_end", 1.0) or 1.0

        for k, mask in enumerate(trainer.rhop_masks):
            node_idx = torch.tensor(np.where(mask)[0], dtype=torch.long, device=device)
            x_k = x[:, :, node_idx, :].permute(0, 2, 1, 3)   # (B, N_k, T, C)
            x_feat = x_k[..., :in_dim]                       # data channels only

            f_k  = torch.tensor(_sub_features[k], dtype=torch.float32, device=device)
            r_S0 = (torch.tensor(_r_S_cal[k], dtype=torch.float32, device=device)
                    if _r_S_cal is not None
                    else torch.ones(M_S, device=device) / M_S)
            r_T0 = (torch.tensor(_r_T_cal[k], dtype=torch.float32, device=device)
                    if _r_T_cal is not None
                    else torch.ones(M_T, device=device) / M_T)

            r_S_k = _spatial_router(f_k, r_S0, tau=tau_end).squeeze(0)    # (M_S,)
            r_T_k = _temporal_router(f_k, r_T0, tau=tau_end).squeeze(0)   # (M_T,)

            if _scos_modules is not None:
                sem_mean = torch.tensor(
                    trainer.h_sem[mask].mean(axis=0), dtype=torch.float32, device=device)
                gammas, betas = _scos_modules[k](sem_mean)
            else:
                gammas, betas = None, None

            # Eq. 21: factorized spatial aggregation
            Z_S_k = sum(_spatial_ops[m](x_feat) * r_S_k[m] for m in range(M_S))
            # Inject spatio-temporal identity embedding (consistent with Phase 2)
            if _st_embedding is not None and x_k.shape[-1] >= in_dim + 2:
                Z_S_k = Z_S_k + _st_embedding(x_k[..., in_dim:in_dim + 2], node_idx)
            # Eq. 22: factorized temporal prediction
            pred_k = sum(
                _temporal_ops[n](Z_S_k, gammas=gammas, betas=betas) * r_T_k[n]
                for n in range(M_T)
            )
            out[:, node_idx, :, :]  += pred_k[..., :out_dim]
            count[node_idx]          += 1.0

        return out / count.clamp(min=1.0).view(1, N, 1, 1)

    # ── Legacy / fallback path (no cross-partition context) ───────────────────
    out   = torch.zeros(B, N, T_out, out_dim, device=device)
    count = torch.zeros(N, device=device)

    for k, mask in enumerate(trainer.rhop_masks):
        node_idx = torch.tensor(np.where(mask)[0], dtype=torch.long, device=device)
        x_k      = x[:, :, node_idx, :].permute(0, 2, 1, 3)
        sem_mean = torch.tensor(
            trainer.h_sem[mask].mean(axis=0), dtype=torch.float32, device=device)

        if subgraph_experts is not None:
            expert = subgraph_experts[k]
            gammas, betas = (subgraph_sces[k](sem_mean)
                             if subgraph_sces else (None, None))
        elif active_assignment is not None:
            global_m = active_assignment[k]
            expert   = trainer.experts[global_m]
            gammas, betas = trainer.sces[global_m](sem_mean)
        else:
            f_k     = torch.tensor(trainer.subgraph_features[k], dtype=torch.float32, device=device)
            r0_k    = torch.ones(trainer.K, device=device) / trainer.K
            local_m = trainer.router.route_hard(f_k, r0_k)
            expert  = (subgraph_experts[local_m] if subgraph_experts
                       else trainer.experts[local_m])
            gammas, betas = None, None

        pred_k = expert(x_k, gammas=gammas, betas=betas, node_ids=node_idx)
        out[:, node_idx, :, :]  += pred_k[..., :out_dim]
        count[node_idx]         += 1.0

    return out / count.clamp(min=1.0).view(1, N, 1, 1)


# ─── Ablation Registry ───────────────────────────────────────────────────────

ABLATION_DESCRIPTIONS = {
    "A1": "Semantic vs Random Partitioning — same K, random cut, single model. "
          "Key metric: Intra/Inter Pearson ratio + MAE delta.",
    "A2": "Semantic vs Numerical Partitioning — K-Means on traffic statistics, no LLM. "
          "Isolates LLM semantic understanding vs data-driven clustering.",
    "A3": "Heterogeneous Routing vs Homogeneous — same partition, best single architecture. "
          "Isolates cross-architecture routing value.",
    "A4": "SCES On vs Off — remove FiLM (γ=1, β=0). "
          "Tests semantic-conditioned expert adaptation.",
    "A5": "BFN vs Direct Average — boundary nodes: semantic attn vs simple mean. "
          "Tests boundary fusion necessity.",
    "A6": "Sparse MoE (GRASP) vs Dense Ensemble — all M experts active. "
          "Tests sparse activation vs ensemble. Key: FLOPs + param count.",
    "A7": "DSS Prior vs Random Routing Init — r⁰ₖ from P_expert vs uniform init. "
          "Tests LLM hot-start convergence speed and final accuracy.",   # NEW v3
    "A8": "Single-domain DSS vs Cross-domain DSS Switching — "
          "retrain vs zero-shot DSS swap to new domain. "
          "Tests DSS plug-in generalisability.",                          # NEW v3
}


def run_ablation(ablation_id: str, cfg: dict):
    print(f"\n{'='*68}")
    print(f"Ablation {ablation_id}: {ABLATION_DESCRIPTIONS[ablation_id]}")
    print(f"{'='*68}\n")
    _ABLATION_FNS[ablation_id](cfg)


# ── A1: Random partition ───────────────────────────────────────────────────────

def _abl_random_partition(cfg: dict):
    """
    Replace semantic clustering with random K-way node assignment.
    Metric: MAE + Intra/Inter Pearson ratio.
    """
    K = cfg["sgd"]["K"]
    print(f"A1: Random {K}-way partition baseline")
    print("  Implementation steps:")
    print(f"  1. N = dataset node count, assign each node to np.random.randint(0, {K})")
    print("  2. Build same r-hop expanded masks")
    print("  3. Run Phase 1-3 with identical hyperparameters")
    print("  4. Report: MAE delta vs GRASP, Intra/Inter ratio comparison")
    print()
    print("  Expected result: GRASP semantic partition should show:")
    print("    - Significantly higher Intra/Inter ratio (p < 0.01, paired t-test)")
    print("    - Lower MAE (boundary effects reduced by semantic boundaries)")


# ── A2: Numerical K-Means partition ───────────────────────────────────────────

def _abl_numerical_partition(cfg: dict):
    """
    K-Means on [mean_speed, variance, peak_ratio] — no LLM.
    Isolates contribution of LLM semantic understanding.
    """
    print("A2: K-Means numerical partition baseline")
    print("  from sklearn.cluster import KMeans")
    print("  features = stats_matrix[:, :3]  # (N, 3): mean, var, peak_ratio")
    print("  labels   = KMeans(n_clusters=K, random_state=42).fit_predict(features)")
    print("  → Run downstream phases with KMeans partition masks")
    print()
    print("  Expected result: DSS-LLM partition should show:")
    print("    - Higher Intra/Inter ratio (semantic boundaries > statistical clusters)")
    print("    - Better MAE in small-data / new domain scenarios (MAGE comparison)")


# ── A3: Homogeneous routing ────────────────────────────────────────────────────

def _abl_homogeneous_routing(cfg: dict):
    """Same partition, single best-performing architecture (Expert-A) for all subgraphs."""
    print("A3: Homogeneous routing — Expert-A for all subgraphs")
    print("  Config change: force router to always select Expert-A (idx=1)")
    print("  in router.route_hard(), return 1 unconditionally")
    print("  Retrain Phase 2 with fixed routing")
    print()
    print("  Expected result: GRASP heterogeneous routing should outperform,")
    print("  especially on high-speed / hub / residential nodes where A is suboptimal")


# ── A4: No SCES ───────────────────────────────────────────────────────────────

def _abl_no_sces(cfg: dict):
    """Disable FiLM — set γ=1, β=0 (identity). Isolates SCES contribution."""
    print("A4: SCES disabled — identity FiLM")
    print("  In SCES.forward(), return:")
    print("    gammas = [torch.ones(hidden_dim, device=...)] * L")
    print("    betas  = [torch.zeros(hidden_dim, device=...)] * L")
    print("  Freeze SCES (no gradient through γ,β)")
    print()
    print("  Expected: ~0.2% parameter reduction, measurable MAE increase,")
    print("  especially on subgraphs with strong semantic contrast")


# ── A5: Direct average ────────────────────────────────────────────────────────

def _abl_direct_average(cfg: dict):
    """Replace BFN with simple mean for boundary nodes."""
    print("A5: Boundary node direct average (no BFN)")
    print("  In _grasp_inference(), after scatter:")
    print("    out = out / count.clamp(min=1.0).view(1, N, 1, 1)  # already done")
    print("  Remove BFN forward pass entirely")
    print()
    print("  Metric: compare MAE specifically on boundary node set Ω")
    print("  (identify Ω via identify_boundary_nodes())")


# ── A6: Ensemble vs sparse MoE ────────────────────────────────────────────────

def _abl_ensemble(cfg: dict):
    """All M experts active at inference — weighted average output."""
    print("A6: Dense ensemble baseline (all experts active)")
    print("  In _grasp_inference(), replace argmax routing with:")
    print("    w = routing_probs  # (M,) soft weights")
    print("    pred = sum(w[m] * expert_m(x_k) for m in range(M))")
    print()
    print("  Key comparisons to report:")
    print("    Metric  | GRASP (sparse) | Ensemble (dense)")
    print("    MAE     | ?              | ?")
    print(f"    FLOPs   | 1×             | {cfg['experts']['num_experts']}×")
    print(f"    Params  | ~0.6×Φ(N)      | {cfg['experts']['num_experts']}×Φ(N/K)")


# ── A7: DSS prior vs random init (NEW v3) ────────────────────────────────────

def _abl_dss_prior(cfg: dict):
    """
    Compare DSS P_expert hot-start vs uniform random routing initialisation.
    Tests whether LLM prior r⁰ₖ accelerates convergence and improves final MAE.

    Protocol:
      - GRASP-DSS:    r⁰ₖ = softmax(P_expert[argmax_sem_type(h̄ₖˢᵉᵐ)])
      - GRASP-Random: r⁰ₖ = uniform(1/M, ..., 1/M)
      Both use identical architectures, phases, epochs.

    Expected:
      - DSS prior should reach validation MAE threshold in fewer Phase 2 epochs
      - Final MAE of DSS prior should be lower (especially on small datasets)
      - Effect strongest in few-shot / cross-domain scenarios (UrbanEV, KnowAir)
    """
    print("A7: DSS P_expert hot-start vs uniform routing initialisation")
    print()
    print("  Variant A — GRASP-DSS (default):")
    print("    r⁰ₖ from LLMEncoder.compute_routing_priors() using DSS.P_expert")
    print()
    print("  Variant B — GRASP-Random:")
    print("    r⁰ₖ = np.ones((K, M)) / M  (uniform prior)")
    print("    Change: in trainer._build_routing_priors():")
    print("      self.routing_priors = np.ones((K, M)) / M")
    print()
    print("  Metrics:")
    print("    1. Phase 2 convergence curve (val MAE vs epoch)")
    print("    2. Final test MAE / RMSE / MAPE")
    print("    3. Routing entropy H(rₖ) at convergence — DSS should give lower entropy")
    print("       (more confident routing → better specialisation)")
    print()
    print("  Datasets to test: CA (large), UrbanEV (small/energy), KnowAir (meteor)")
    print("  Expected: ~10-20% fewer epochs to converge, ~0.5-2% MAE improvement")


# ── A8: Cross-domain DSS switching (NEW v3) ──────────────────────────────────

def _abl_dss_switching(cfg: dict):
    """
    Single-domain training vs plug-in DSS domain switch.
    Tests GRASP's multi-domain generalisation without full re-training.

    Protocol 1 (Zero-shot DSS swap):
      - Train GRASP on CA (traffic, DSS-Traffic)
      - At test time, replace DSS with DSS-Energy / DSS-Mobile (no retraining)
      - Evaluate on UrbanEV / Milan
      Compare vs MAGE which requires full re-training for new domains.

    Protocol 2 (Few-shot domain adaptation):
      - Pre-train on CA (traffic)
      - Fine-tune ONLY SCES params on new domain (Phase 1 skipped)
      - Compare vs full re-training baseline

    Expected:
      - Zero-shot: GRASP DSS-swap should outperform MAGE zero-shot
        (LLM prior provides valid routing even without traffic data)
      - Few-shot: SCES-only fine-tune should be competitive with full retrain
        at fraction of cost (0.2% params)

    This directly addresses §3.3: "DSS 的价值恰在 MAGE 的盲区"
    """
    print("A8: DSS plug-in cross-domain generalisation")
    print()
    print("  Protocol 1 — Zero-shot DSS swap:")
    print("    from models.dss import get_dss")
    print("    trainer.dss = get_dss('energy')  # swap DSS without retraining")
    print("    # Re-build routing priors using new DSS P_expert:")
    print("    trainer._build_routing_priors(llm_enc)")
    print("    results = evaluate(trainer, energy_test_loader, ...)")
    print()
    print("  Protocol 2 — Few-shot SCES fine-tune:")
    print("    # Load pre-trained CA checkpoint")
    print("    trainer.load_checkpoint('checkpoints/ca/grasp_phase3_final.pt')")
    print("    # Freeze experts + router; only SCES trainable")
    print("    for expert in trainer.experts:")
    print("        for p in expert.parameters(): p.requires_grad = False")
    print("    for p in trainer.router.parameters(): p.requires_grad = False")
    print("    # Fine-tune SCES on new domain for N_ft epochs")
    print("    # N_ft << full training epochs (e.g. 10 vs 100)")
    print()
    print("  Baseline: MAGE retrained from scratch on UrbanEV/KnowAir/Milan")
    print()
    print("  Metrics:")
    print("    - MAE/RMSE vs MAGE on each domain")
    print("    - Training time: GRASP few-shot vs MAGE full-train")
    print("    - Routing entropy change after DSS swap (measures DSS influence)")


# ── Dispatch table ─────────────────────────────────────────────────────────────

_ABLATION_FNS = {
    "A1": _abl_random_partition,
    "A2": _abl_numerical_partition,
    "A3": _abl_homogeneous_routing,
    "A4": _abl_no_sces,
    "A5": _abl_direct_average,
    "A6": _abl_ensemble,
    "A7": _abl_dss_prior,       # NEW v3
    "A8": _abl_dss_switching,   # NEW v3
}
