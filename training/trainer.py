"""
training/trainer.py
GRASPTrainer: Orchestrates the GRASP training pipeline.

Paper-aligned phases:
  Phase 0: Offline preprocessing — LLM encoding + semantic graph decomposition (SGD)
  Phase 1: Preference calibration — factorized spatial/temporal proxy losses + calibrated priors
  Phase 2: End-to-end joint training — spatial ops + temporal ops + SpatialRouter + TemporalRouter + SCOS

Engineering extension (not described in paper):
  Phase 3 (BPA): Optional boundary-node fine-tuning (Definition 3 says "without cross-subgraph fusion")

Legacy phases (kept for backward compatibility):
  run_phase1_experts_legacy()   — monolithic expert pretraining
  run_phase2_routing_legacy()   — single router + SCES training
"""

import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple

from preprocessing.graph_builder import build_graph, get_r_hop_mask, compute_topo_features
from preprocessing.dataloader import (
    build_partition_loaders, load_dataset,
    get_dataset_info, StandardScaler,
)
from preprocessing.semantic_extractor import SemanticExtractor
from preprocessing.llm_encoder import LLMEncoder
from models.dss import BaseDSS, get_dss
from models.stage1_sgd.semantic_cluster import SemanticGraphDecomposer, SGDLoss
from models.stage2_smr.router import (
    SpatialRouter, TemporalRouter, SCOS,
    SemanticRouter,                         # legacy
    compute_llm_priors, calibrate_priors,
    build_subgraph_features,
)
from models.stage2_smr.spatial_ops import (
    SpatialDiffusion, SpatialHypergraph, SpatialAdaptiveGraph, SpatialAttention,
    NUM_SPATIAL_OPS,
)
from models.stage2_smr.st_embedding import STEmbedding
from models.stage2_smr.temporal_ops import (
    TemporalLinear, TemporalAttentionOp, TemporalWaveNet,
    NUM_TEMPORAL_OPS,
)
# Legacy expert imports (kept for run_phase1/2_legacy)
from models.stage2_smr.experts.expert_a import ExpertA
from models.stage2_smr.experts.expert_d import ExpertD
from models.stage2_smr.experts.expert_h import ExpertH
from models.stage2_smr.experts.expert_l import ExpertL
from models.stage2_smr.experts.expert_g import ExpertG
from models.stage2_smr.experts.expert_stid import ExpertSTID
from preprocessing.graph_builder import normalize_adj
from models.stage3_bpa.bfn import BoundaryFusionNetwork, FlowConservationLoss, identify_boundary_nodes
from training.losses import GRASPLoss
from utils.logger import get_logger

# Backward-compatibility alias (paper uses SCOS, old code used SCES)
SCES = SCOS

logger = get_logger(__name__)


class GRASPTrainer:

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.device = torch.device(cfg["device"])
        self._set_seed(cfg["training"]["seed"])
        os.makedirs(cfg["training"]["checkpoint_dir"], exist_ok=True)

        # ── DSS: load domain semantic skill first (drives all downstream) ─────
        domain   = cfg["data"].get("domain", "traffic")
        self.dss: BaseDSS = get_dss(domain)
        logger.info(f"DSS loaded: {self.dss}")

        # ── Graph ─────────────────────────────────────────────────────────────
        self.graph = build_graph(cfg)
        self.N     = self.graph["N"]
        self.K     = cfg["sgd"]["K"]
        self.M     = cfg["experts"]["num_experts"]

        # ── Semantic attributes — DSS-driven T_desc template ─────────────────
        sem_extractor  = SemanticExtractor(cfg, dss=self.dss)
        self.semantics = sem_extractor.extract(self.graph)

        # ── Dataset info ──────────────────────────────────────────────────────
        data_dir, _, _ = get_dataset_info(cfg["data"]["dataset"])
        self._data_dir = data_dir
        self._years    = cfg["data"]["years"]

        # Phase outputs ───────────────────────────────────────────────────────
        self.h_sem:              Optional[np.ndarray]     = None
        self.partition_masks:    Optional[List[np.ndarray]] = None
        self.rhop_masks:         Optional[List[np.ndarray]] = None
        self.sem_type_centroids: Optional[np.ndarray]     = None   # (K_sem, d')
        self.subgraph_features:  Optional[np.ndarray]     = None
        self.routing_priors:     Optional[np.ndarray]     = None
        self.scaler:             Optional[StandardScaler] = None

        # ── Paper-aligned model components ───────────────────────────────────
        self.decomposer:      Optional[SemanticGraphDecomposer] = None
        # Factorized operator library (F^S and F^T, paper §3.3)
        self.spatial_ops:     Optional[nn.ModuleList]           = None   # M_S=4 spatial ops
        self.temporal_ops:    Optional[nn.ModuleList]           = None   # M_T=3 temporal ops
        self.spatial_router:  Optional[SpatialRouter]           = None   # MLP^S
        self.temporal_router: Optional[TemporalRouter]          = None   # MLP^T
        self.scos_modules:    Optional[nn.ModuleList]           = None   # K per-subgraph SCOS

        # Operator embeddings E^S (M_S, d') and E^T (M_T, d')
        self.E_S: Optional[np.ndarray] = None
        self.E_T: Optional[np.ndarray] = None
        # Calibrated priors r̄^{S,0} (K, M_S) and r̄^{T,0} (K, M_T)
        self.r_S_cal: Optional[np.ndarray] = None
        self.r_T_cal: Optional[np.ndarray] = None

        # ── Legacy model components (kept for backward compat) ────────────
        self.experts:    Optional[nn.ModuleList]           = None
        self.sces:       Optional[nn.ModuleList]           = None   # alias for scos_modules
        self.router:     Optional[SemanticRouter]          = None
        self.bfn:        Optional[BoundaryFusionNetwork]   = None

        # Expert library: active_assignment[k] = architecture index for subgraph k
        # (Best-K: may have repeated architecture indices — each subgraph gets fresh instance)
        self.active_expert_indices: Optional[List[int]] = None  # unique arch indices used
        self.active_assignment:     Optional[List[int]] = None  # arch index per subgraph

        # Per-subgraph expert instances (K fresh models, one per subgraph)
        self.subgraph_experts: Optional[nn.ModuleList] = None
        # Per-subgraph SCES modules (K modules, one per subgraph)
        self.subgraph_sces:   Optional[nn.ModuleList] = None

        # Phase 3: augmented node sets (home + cross-partition 1-hop context)
        self.aug_node_ids_list: Optional[List[torch.Tensor]] = None  # (K,) global aug indices
        self.home_in_aug_list:  Optional[List[torch.Tensor]] = None  # (K,) local home indices in aug

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 0: SGD Precompute
    # ─────────────────────────────────────────────────────────────────────────

    def run_phase0_sgd(self):
        logger.info("=== Phase 0: Semantic Graph Decomposition ===")
        cfg = self.cfg

        # 1. LLM encoding (node texts generated by DSS T_desc)
        llm_enc = LLMEncoder(cfg, dss=self.dss)
        self.h_sem = llm_enc.encode_nodes(
            self.semantics["text"], cfg["data"]["dataset"]
        )

        # 2. (Optional) LLM-determined K
        if cfg["sgd"]["K_auto"]:
            zone_ids   = self.semantics["zone"]
            zone_names = ["commercial", "residential", "industrial", "transit_hub", "mixed"]
            dist = {z: float((zone_ids == i).mean())
                    for i, z in enumerate(zone_names) if (zone_ids == i).any()}
            self.K, anchor_labels = llm_enc.query_partition_k(dist)
            cfg["sgd"]["K"] = self.K
            logger.info(f"LLM determined K={self.K}, anchors: {anchor_labels}")
            anchor_embs   = llm_enc.encode_nodes(anchor_labels, dataset_name="anchors")
            anchor_tensor = torch.tensor(anchor_embs, dtype=torch.float32)
        else:
            anchor_tensor = None

        # 3. Partitioning: semantic (SGD) or spectral (topology-aware)
        partition_method = cfg["sgd"].get("partition_method", "semantic")

        if partition_method == "spectral":
            # ── Normalized spectral clustering (minimizes graph cut) ──────────
            # For dense graphs where all nodes have similar semantic embeddings,
            # this creates topologically coherent partitions with far fewer
            # cross-partition edges than semantic clustering.
            logger.info(
                f"[Phase0] Spectral partitioning (normalized cut, K={self.K})"
            )
            assignments = self._spectral_partition(
                adj   = self.graph["adj"],
                K     = self.K,
                seed  = cfg["training"]["seed"],
                h_sem = self.h_sem,
                sem_weight    = cfg["sgd"].get("spectral_sem_weight", 0.3),
                balance_ratio = cfg["sgd"].get("partition_balance_ratio", None),
            )
            self.decomposer = None  # not used in spectral mode
        else:
            # ── Original SGD semantic clustering ─────────────────────────────
            h_sem_t = torch.tensor(self.h_sem, dtype=torch.float32).to(self.device)
            adj_t   = torch.tensor(self.graph["adj"], dtype=torch.float32).to(self.device)

            self.decomposer = SemanticGraphDecomposer(
                N=self.N, K=self.K,
                embed_dim=cfg["sgd"]["embed_dim"],
                anchor_embeddings=anchor_tensor.to(self.device) if anchor_tensor is not None else None,
            ).to(self.device)

            loss_fn   = SGDLoss(cfg)
            optimizer = torch.optim.Adam(
                self.decomposer.parameters(), lr=cfg["sgd"]["cluster_lr"]
            )

            tau_start = cfg["sgd"]["gumbel_tau_start"]
            tau_end   = cfg["sgd"]["gumbel_tau_end"]
            n_epochs  = cfg["sgd"]["cluster_epochs"]

            for epoch in range(n_epochs):
                tau = max(tau_end, tau_start * (tau_end / tau_start) ** (epoch / n_epochs))
                A = self.decomposer(h_sem_t, tau=tau, hard=False)
                loss, loss_dict = loss_fn(A, h_sem_t, adj_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if epoch % 20 == 0:
                    logger.info(f"  Epoch {epoch}/{n_epochs} | τ={tau:.3f} | {loss_dict}")

            with torch.no_grad():
                A_hard = self.decomposer(h_sem_t, tau=tau_end, hard=True)
            assignments = A_hard.argmax(dim=1).cpu().numpy()
        self.partition_masks: List[np.ndarray] = [
            np.equal(assignments, k) for k in range(self.K)
        ]

        # 5. r-hop expansion for each core partition
        r = cfg["sgd"]["r_hop"]
        self.rhop_masks = []
        for mask in self.partition_masks:
            rhop = get_r_hop_mask(self.graph["adj"], mask, r=r)
            self.rhop_masks.append(rhop)

        logger.info(
            f"Core partition sizes: {[m.sum() for m in self.partition_masks]}"
        )
        logger.info(
            f"r-hop partition sizes: {[m.sum() for m in self.rhop_masks]}"
        )

        # 5. Build subgraph routing features + E^S/E^T embeddings
        self._build_routing_priors(llm_enc)
        self._save_checkpoint("phase0")

    # ─────────────────────────────────────────────────────────────────────────
    # Paper-aligned Phase 1: Preference Calibration (Eq. 18-19)
    # ─────────────────────────────────────────────────────────────────────────

    def _init_operator_library(self):
        """Initialize F^S (4 spatial ops) and F^T (3 temporal ops) from config."""
        cfg      = self.cfg
        in_s     = cfg["data"]["seq_len"]
        out_s    = cfg["data"]["horizon"]
        h        = cfg["experts"]["hidden_dim"]
        L        = cfg["experts"]["num_layers"]
        dr       = cfg["experts"]["dropout"]
        in_c     = cfg["data"]["input_dim"]
        out_c    = cfg["data"]["output_dim"]
        adj_norm = self.graph.get("adj_norm")
        N        = self.N

        self.spatial_ops = nn.ModuleList([
            SpatialDiffusion(in_channels=in_c, hidden_dim=h, num_layers=L, dropout=dr,
                             adj_norm=adj_norm, max_nodes=N).to(self.device),
            SpatialHypergraph(in_channels=in_c, hidden_dim=h, num_layers=L, dropout=dr,
                              num_hyperedges=cfg["experts"].get("expert_h", {}).get("hyperedge_hidden", 32)).to(self.device),
            SpatialAdaptiveGraph(in_channels=in_c, hidden_dim=h, num_layers=L, dropout=dr,
                                 max_nodes=N).to(self.device),
            SpatialAttention(in_channels=in_c, hidden_dim=h, num_layers=L, dropout=dr,
                             num_heads=cfg["experts"].get("expert_a", {}).get("num_heads", 4)).to(self.device),
        ])

        self.temporal_ops = nn.ModuleList([
            TemporalLinear(in_steps=in_s, out_steps=out_s, hidden_dim=h,
                           out_channels=out_c, dropout=dr).to(self.device),
            TemporalAttentionOp(in_steps=in_s, out_steps=out_s, hidden_dim=h,
                                out_channels=out_c, num_layers=L, dropout=dr,
                                num_heads=cfg["experts"].get("expert_a", {}).get("num_heads", 4)).to(self.device),
            TemporalWaveNet(in_steps=in_s, out_steps=out_s, hidden_dim=h,
                            out_channels=out_c, num_layers=L, dropout=dr).to(self.device),
        ])

        feat_dim   = cfg["router"]["feat_dim"]
        hidden_dim = cfg["router"]["hidden_dim"]
        self.spatial_router  = SpatialRouter(feat_dim=feat_dim, hidden_dim=hidden_dim,
                                             num_spatial=NUM_SPATIAL_OPS).to(self.device)
        self.temporal_router = TemporalRouter(feat_dim=feat_dim, hidden_dim=hidden_dim,
                                              num_temporal=NUM_TEMPORAL_OPS).to(self.device)

        scos_dim = cfg["router"]["sces_context_dim"]
        self.scos_modules = nn.ModuleList([
            SCOS(context_dim=scos_dim, hidden_dim=h, num_layers=L).to(self.device)
            for _ in range(self.K)
        ])
        # Keep legacy alias
        self.sces = self.scos_modules

        # Spatio-temporal identity embedding (ToD/DoW/node), added to Z^S_k in Phase 2
        if cfg["data"].get("add_time", False):
            self.st_embedding = STEmbedding(
                num_nodes     = N,
                hidden_dim    = h,
                steps_per_day = cfg["data"].get("steps_per_day", 288),
                emb_dim       = cfg["data"].get("time_emb_dim", 32),
            ).to(self.device)
            logger.info(
                f"  STEmbedding enabled (ToD/DoW/node, steps_per_day="
                f"{cfg['data'].get('steps_per_day', 288)}, emb_dim={cfg['data'].get('time_emb_dim', 32)})"
            )
        else:
            self.st_embedding = None
        logger.info(
            f"Operator library: {NUM_SPATIAL_OPS} spatial ops + {NUM_TEMPORAL_OPS} temporal ops"
        )

    def run_phase1_calibration(self):
        """
        Paper-aligned Phase 1: Preference Calibration (paper §3.4, Eq. 18-19).

        1. Encode operator descriptions into E^S (M_S, d') and E^T (M_T, d') via frozen LLM.
        2. Compute LLM priors r^{S,0}_k and r^{T,0}_k (Eq. 12).
        3. Factorized proxy losses: evaluate each spatial op alone and each temporal op alone.
        4. Calibrated priors r̄^{S,0}_k = α·r^{S,0}_k + (1-α)·r^{S,emp}_k (Eq. 19).
        """
        logger.info("=== Phase 1 (Paper): Preference Calibration ===")
        cfg = self.cfg
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        if self.spatial_ops is None:
            self._init_operator_library()

        # ── 1. Encode operator capability descriptions ─────────────────────
        llm_enc = LLMEncoder(cfg, dss=self.dss)
        spatial_texts  = self.dss.spatial_operator_descriptions   # list of 4 strings
        temporal_texts = self.dss.temporal_operator_descriptions  # list of 3 strings

        logger.info(f"  Encoding {len(spatial_texts)} spatial + {len(temporal_texts)} temporal op descriptions")
        self.E_S = llm_enc.encode_nodes(spatial_texts,  dataset_name="spatial_ops")     # (M_S, d')
        self.E_T = llm_enc.encode_nodes(temporal_texts, dataset_name="temporal_ops")    # (M_T, d')

        # ── 2. LLM priors (Eq. 12) ────────────────────────────────────────
        h_sem_means = np.stack([
            self.h_sem[self.partition_masks[k]].mean(0) for k in range(self.K)
        ])                                                              # (K, d')
        tau_p = cfg["router"].get("tau_prior", 0.1)
        r_S0, r_T0 = compute_llm_priors(self.E_S, self.E_T, h_sem_means, tau_p=tau_p)
        logger.info(f"  LLM spatial  priors r^{{S,0}}: {r_S0.round(3)}")
        logger.info(f"  LLM temporal priors r^{{T,0}}: {r_T0.round(3)}")

        # ── 3. Factorized proxy losses ─────────────────────────────────────
        k_loaders, self.scaler = build_partition_loaders(
            data_path       = self._data_dir,
            years           = self._years,
            partition_masks = self.rhop_masks,
            seq_len         = cfg["data"]["seq_len"],
            horizon         = cfg["data"]["horizon"],
            bs              = cfg["data"]["bs"],
            input_dim       = cfg["data"]["input_dim"],
            logger          = logger,
        )

        warmup_epochs  = cfg["experts"].get("warmup_epochs", 5)
        quick_batches  = cfg["experts"].get("warmup_quick_batches", 50)
        val_quick      = cfg["experts"].get("warmup_val_batches", None)   # None = full val set
        max_calib_N    = cfg["experts"].get("max_calib_nodes", None)      # None = always calibrate
        out_dim        = cfg["data"]["output_dim"]
        in_s           = cfg["data"]["seq_len"]

        # Spatial proxy losses: ℓ^{S,emp}_{k,m} — evaluate spatial_op[m] alone
        # (paired with a fixed TemporalLinear for output projection)
        ell_S = np.full((self.K, NUM_SPATIAL_OPS), float("inf"), dtype=np.float32)
        fixed_temp = TemporalLinear(
            in_steps=in_s, out_steps=cfg["data"]["horizon"],
            hidden_dim=cfg["experts"]["hidden_dim"], out_channels=out_dim, dropout=0.1,
        ).to(self.device)

        for m, sop in enumerate(self.spatial_ops):
            init_sop  = {k: v.clone() for k, v in sop.state_dict().items()}
            init_temp = {k: v.clone() for k, v in fixed_temp.state_dict().items()}
            for k in range(self.K):
                N_k = int(self.rhop_masks[k].sum())
                if max_calib_N is not None and N_k > max_calib_N:
                    logger.info(
                        f"  [Calib] skip spatial op {m} | subgraph {k} "
                        f"(N_k={N_k} > max_calib_nodes={max_calib_N})"
                    )
                    continue
                sop.load_state_dict(init_sop)
                fixed_temp.load_state_dict(init_temp)
                params = list(sop.parameters()) + list(fixed_temp.parameters())
                opt    = torch.optim.Adam(params, lr=cfg["experts"]["expert_lr"])
                sop.train(); fixed_temp.train()
                node_ids = torch.tensor(np.where(self.rhop_masks[k])[0],
                                        dtype=torch.long, device=self.device)
                for _ in range(warmup_epochs):
                    for i, (x, y) in enumerate(k_loaders[k]["train_loader"].get_iterator()):
                        if i >= quick_batches:
                            break
                        x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                        y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                        z_s  = sop(x_t)
                        pred = fixed_temp(z_s)[..., :out_dim]
                        loss = F.l1_loss(pred, y_t[..., :out_dim])
                        opt.zero_grad(); loss.backward(); opt.step()
                sop.eval(); fixed_temp.eval()
                val_loss, n = 0.0, 0
                with torch.no_grad():
                    for vi, (x, y) in enumerate(k_loaders[k]["val_loader"].get_iterator()):
                        if val_quick is not None and vi >= val_quick:
                            break
                        x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                        y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                        z_s  = sop(x_t)
                        pred = fixed_temp(z_s)[..., :out_dim]
                        val_loss += F.l1_loss(pred, y_t[..., :out_dim]).item(); n += 1
                ell_S[k, m] = val_loss / max(n, 1)
                logger.info(f"  [Calib] spatial op {m} | subgraph {k}: val={ell_S[k,m]:.4f}")
            sop.load_state_dict(init_sop)

        # Temporal proxy losses: ℓ^{T,emp}_{k,n} — evaluate temporal_op[n] alone
        # (paired with a fixed SpatialDiffusion for spatial context)
        ell_T = np.full((self.K, NUM_TEMPORAL_OPS), float("inf"), dtype=np.float32)
        fixed_spat = SpatialDiffusion(
            in_channels=cfg["data"]["input_dim"],
            hidden_dim=cfg["experts"]["hidden_dim"],
            num_layers=cfg["experts"]["num_layers"],
            dropout=0.1,
            adj_norm=self.graph.get("adj_norm"),
            max_nodes=self.N,
        ).to(self.device)

        for n, top in enumerate(self.temporal_ops):
            init_top  = {kk: v.clone() for kk, v in top.state_dict().items()}
            init_spat = {kk: v.clone() for kk, v in fixed_spat.state_dict().items()}
            for k in range(self.K):
                N_k = int(self.rhop_masks[k].sum())
                if max_calib_N is not None and N_k > max_calib_N:
                    logger.info(
                        f"  [Calib] skip temporal op {n} | subgraph {k} "
                        f"(N_k={N_k} > max_calib_nodes={max_calib_N})"
                    )
                    continue
                top.load_state_dict(init_top)
                fixed_spat.load_state_dict(init_spat)
                params = list(top.parameters()) + list(fixed_spat.parameters())
                opt    = torch.optim.Adam(params, lr=cfg["experts"]["expert_lr"])
                top.train(); fixed_spat.train()
                for _ in range(warmup_epochs):
                    for i, (x, y) in enumerate(k_loaders[k]["train_loader"].get_iterator()):
                        if i >= quick_batches:
                            break
                        x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                        y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                        z_s  = fixed_spat(x_t)
                        pred = top(z_s)[..., :out_dim]
                        loss = F.l1_loss(pred, y_t[..., :out_dim])
                        opt.zero_grad(); loss.backward(); opt.step()
                top.eval(); fixed_spat.eval()
                val_loss, cnt = 0.0, 0
                with torch.no_grad():
                    for vi, (x, y) in enumerate(k_loaders[k]["val_loader"].get_iterator()):
                        if val_quick is not None and vi >= val_quick:
                            break
                        x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                        y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                        z_s  = fixed_spat(x_t)
                        pred = top(z_s)[..., :out_dim]
                        val_loss += F.l1_loss(pred, y_t[..., :out_dim]).item(); cnt += 1
                ell_T[k, n] = val_loss / max(cnt, 1)
                logger.info(f"  [Calib] temporal op {n} | subgraph {k}: val={ell_T[k,n]:.4f}")
            top.load_state_dict(init_top)

        # ── 4. Empirical preferences (Eq. 18) ─────────────────────────────
        tau_e = cfg["router"].get("tau_empirical", 1.0)

        def _softmax_neg(ell, tau):
            logits = -ell / tau
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

        r_S_emp = _softmax_neg(ell_S, tau_e)   # (K, M_S)
        r_T_emp = _softmax_neg(ell_T, tau_e)   # (K, M_T)

        # ── 5. Calibrated priors (Eq. 19) ─────────────────────────────────
        alpha = cfg["router"].get("alpha_calibration", 0.5)
        self.r_S_cal, self.r_T_cal = calibrate_priors(r_S0, r_T0, r_S_emp, r_T_emp, alpha=alpha)
        logger.info(f"  Calibrated spatial  priors r̄^{{S,0}}: {self.r_S_cal.round(3)}")
        logger.info(f"  Calibrated temporal priors r̄^{{T,0}}: {self.r_T_cal.round(3)}")

        self._log_gpu_peak("Phase1")
        self._save_checkpoint("phase1")

    # ─────────────────────────────────────────────────────────────────────────
    # Paper-aligned Phase 2: End-to-End Joint Training (Eq. 20-22)
    # ─────────────────────────────────────────────────────────────────────────

    def run_phase2_joint_training(self):
        """
        Paper-aligned Phase 2: End-to-End Joint Training (paper §3.4, Eq. 20-22).

        Factorized soft allocation:
          Z^S_k = Σ_m [r^S_k]_m · f^{S,(m)}(X_k, G+_k)       (Eq. 21)
          Ŷ_k   = Σ_n [r^T_k]_n · f^{T,(n)}(Z^S_k)           (Eq. 22)

        Training loss (Eq. 20):
          L = L_pred + λ_div * (L^S_div + L^T_div)
        """
        logger.info("=== Phase 2 (Paper): End-to-End Joint Training ===")
        cfg = self.cfg
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        if self.spatial_ops is None:
            self._init_operator_library()
        if self.r_S_cal is None:
            logger.warning("  Calibrated priors not found — using uniform. Run phase1 first.")
            self.r_S_cal = np.ones((self.K, NUM_SPATIAL_OPS), dtype=np.float32) / NUM_SPATIAL_OPS
            self.r_T_cal = np.ones((self.K, NUM_TEMPORAL_OPS), dtype=np.float32) / NUM_TEMPORAL_OPS

        # Pre-compute constant per-subgraph tensors
        f_k_list    = [torch.tensor(self.subgraph_features[k], dtype=torch.float32).to(self.device)
                       for k in range(self.K)]
        r_S0_list   = [torch.tensor(self.r_S_cal[k], dtype=torch.float32).to(self.device)
                       for k in range(self.K)]
        r_T0_list   = [torch.tensor(self.r_T_cal[k], dtype=torch.float32).to(self.device)
                       for k in range(self.K)]
        sem_means   = [torch.tensor(self.h_sem[self.rhop_masks[k]].mean(0),
                                    dtype=torch.float32).to(self.device)
                       for k in range(self.K)]
        add_time = cfg["data"].get("add_time", False)
        in_dim   = cfg["data"]["input_dim"]
        k_loaders, self.scaler = build_partition_loaders(
            data_path       = self._data_dir,
            years           = self._years,
            partition_masks = self.rhop_masks,
            seq_len         = cfg["data"]["seq_len"],
            horizon         = cfg["data"]["horizon"],
            bs              = cfg["data"]["bs"],
            input_dim       = cfg["data"]["input_dim"],
            logger          = logger,
            add_time        = add_time,
            steps_per_day   = cfg["data"].get("steps_per_day", 288),
        )

        # Per-subgraph global node ids (ascending order matches node_mask indexing)
        node_ids_list = [
            torch.tensor(np.where(self.rhop_masks[k])[0], dtype=torch.long, device=self.device)
            for k in range(self.K)
        ]

        all_params = (
            list(self.spatial_router.parameters()) +
            list(self.temporal_router.parameters()) +
            [p for s in self.scos_modules for p in s.parameters()] +
            [p for op in self.spatial_ops  for p in op.parameters()] +
            [p for op in self.temporal_ops for p in op.parameters()]
        )
        if self.st_embedding is not None:
            all_params += list(self.st_embedding.parameters())
        optimizer  = torch.optim.Adam(all_params, lr=cfg["router"]["routing_lr"])
        loss_fn    = GRASPLoss(cfg, phase=2)
        use_amp         = (self.device.type == "cuda")
        scaler_amp      = torch.amp.GradScaler("cuda", enabled=use_amp)
        out_dim         = cfg["data"]["output_dim"]
        p2_quick        = cfg["router"].get("phase2_quick_batches", None)   # None = full set
        routing_patience = cfg["router"].get("routing_patience", None)       # None = no early stop
        tau_start        = cfg["router"].get("routing_tau_start", 1.0)       # 1.0 = no annealing
        tau_end          = cfg["router"].get("routing_tau_end",   1.0)

        def _forward_k(x_t: torch.Tensor, k: int, tau: float = 1.0, training: bool = True):
            """Factorized forward for subgraph k (Eq. 21-22)."""
            x_feat = x_t[..., :in_dim]                                          # data channels only
            r_S_k = self.spatial_router(f_k_list[k], r_S0_list[k], tau=tau).squeeze(0)   # (M_S,)
            r_T_k = self.temporal_router(f_k_list[k], r_T0_list[k], tau=tau).squeeze(0)  # (M_T,)

            gammas, betas = self.scos_modules[k](sem_means[k])

            # Eq. 21: soft aggregated spatial representation
            Z_S_k = sum(
                r_S_k[m] * self.spatial_ops[m](x_feat)
                for m in range(NUM_SPATIAL_OPS)
            )   # (B, N, T, H)

            # Inject spatio-temporal identity embedding (ToD/DoW/node) into Z^S_k
            if self.st_embedding is not None and x_t.shape[-1] >= in_dim + 2:
                x_time = x_t[..., in_dim:in_dim + 2]                            # (B, N, T, 2)
                Z_S_k = Z_S_k + self.st_embedding(x_time, node_ids_list[k])

            # Eq. 22: soft aggregated temporal prediction
            Y_k = sum(
                r_T_k[n] * self.temporal_ops[n](Z_S_k, gammas=gammas, betas=betas)
                for n in range(NUM_TEMPORAL_OPS)
            )   # (B, N, T_out, C)

            return Y_k[..., :out_dim], r_S_k, r_T_k

        # Modules whose weights we snapshot for best-val restore
        _p2_modules = [self.spatial_router, self.temporal_router,
                       *self.scos_modules, *self.spatial_ops, *self.temporal_ops]
        if self.st_embedding is not None:
            _p2_modules.append(self.st_embedding)

        def _snapshot_state():
            return [{kk: vv.detach().cpu().clone() for kk, vv in m.state_dict().items()}
                    for m in _p2_modules]

        def _restore_state(snap):
            for m, sd in zip(_p2_modules, snap):
                m.load_state_dict(sd)

        @torch.no_grad()
        def _val_mae(tau: float) -> float:
            """Mean masked-MAE over all subgraphs' val sets (early-stop signal)."""
            for m in _p2_modules: m.eval()
            tot = 0.0; nb = 0
            for k in range(self.K):
                for x, y in k_loaders[k]["val_loader"].get_iterator():
                    x_k = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                    y_k = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                        pred_k, _, _ = _forward_k(x_k, k, tau=tau, training=False)
                        l = loss_fn.pred_loss(pred_k, y_k[..., :out_dim])
                    tot += float(l); nb += 1
            return tot / max(nb, 1)

        best_val   = float("inf")
        best_state = None
        _val_patience_cnt = 0

        R = cfg["router"]["routing_epochs"]
        for epoch in range(R):
            # Routing temperature annealing (soft → sharp): tau_start → tau_end
            if tau_start > 0 and tau_end > 0 and tau_start != tau_end:
                tau = max(tau_end, tau_start * (tau_end / tau_start) ** (epoch / max(R - 1, 1)))
            else:
                tau = 1.0

            for op in self.spatial_ops:  op.train()
            for op in self.temporal_ops: op.train()
            self.spatial_router.train(); self.temporal_router.train()
            for s in self.scos_modules: s.train()

            epoch_loss = 0.0; n_batches = 0

            for k in range(self.K):
                for bi, (x, y) in enumerate(k_loaders[k]["train_loader"].get_iterator()):
                    if p2_quick is not None and bi >= p2_quick:
                        break
                    # k_loaders[k] already masks to subgraph k's N_k nodes
                    x_k = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                    y_k = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)

                    # bfloat16 avoids float16 overflow on large-valued datasets (e.g. ENERGY)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                        pred_k, r_S_k, r_T_k = _forward_k(x_k, k, tau=tau)

                        # Accumulate distributions for diversity loss
                        r_S_all = torch.stack([
                            self.spatial_router(f_k_list[kk], r_S0_list[kk], tau=tau).squeeze(0)
                            for kk in range(self.K)
                        ])   # (K, M_S)
                        r_T_all = torch.stack([
                            self.temporal_router(f_k_list[kk], r_T0_list[kk], tau=tau).squeeze(0)
                            for kk in range(self.K)
                        ])   # (K, M_T)

                        loss, _ = loss_fn(pred_k, y_k[..., :out_dim],
                                          routing_probs_S=r_S_all,
                                          routing_probs_T=r_T_all)

                    optimizer.zero_grad()
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(all_params, cfg["training"]["grad_clip"])
                    scaler_amp.step(optimizer); scaler_amp.update()
                    epoch_loss += loss.item(); n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            # Validation-based model selection (robust to noisy training loss)
            val_mae = _val_mae(tau)
            improved = val_mae < best_val - 1e-4
            if improved:
                best_val = val_mae; best_state = _snapshot_state(); _val_patience_cnt = 0
            else:
                _val_patience_cnt += 1

            if epoch % 5 == 0 or improved:
                logger.info(f"  Phase2 Epoch {epoch:3d} | train_loss={avg_loss:.4f} | "
                            f"val_mae={val_mae:.4f} | best={best_val:.4f}"
                            + ("  *" if improved else ""))

            if routing_patience is not None and _val_patience_cnt >= routing_patience:
                logger.info(f"  Phase2 early stop at epoch {epoch} "
                            f"(val patience={routing_patience}, best_val={best_val:.4f})")
                break

        # Restore best-val weights before caching routes / checkpoint
        if best_state is not None:
            _restore_state(best_state)
            logger.info(f"  Restored best-val weights (val_mae={best_val:.4f})")

        self._log_gpu_peak("Phase2")
        # Cache hard routing decisions for inference
        self._cache_hard_routes(f_k_list, r_S0_list, r_T0_list)
        self._save_checkpoint("phase2")

    def _log_gpu_peak(self, tag: str):
        """Log peak GPU memory since last reset, then reset — helps tune batch size."""
        if self.device.type != "cuda":
            return
        alloc = torch.cuda.max_memory_allocated(self.device) / 1024**3
        resv  = torch.cuda.max_memory_reserved(self.device)  / 1024**3
        total = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
        logger.info(
            f"  [GPU peak] {tag}: allocated={alloc:.2f} GB | reserved={resv:.2f} GB "
            f"/ {total:.0f} GB ({100*resv/total:.0f}% reserved)"
        )
        torch.cuda.reset_peak_memory_stats(self.device)

    def _cache_hard_routes(self, f_k_list, r_S0_list, r_T0_list):
        """Compute and log top-1 spatial/temporal operator per subgraph (Eq. 24-25)."""
        self.spatial_router.eval(); self.temporal_router.eval()
        with torch.no_grad():
            for k in range(self.K):
                m_S = self.spatial_router.route_hard(f_k_list[k], r_S0_list[k])
                m_T = self.temporal_router.route_hard(f_k_list[k], r_T0_list[k])
                logger.info(
                    f"  Subgraph {k}: spatial_op={m_S} "
                    f"({self.spatial_ops[m_S].OP_ID}), "
                    f"temporal_op={m_T} ({self.temporal_ops[m_T].OP_ID})"
                )

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1: Expert Pretraining (parallel) — LEGACY (kept for backward compat)
    # ─────────────────────────────────────────────────────────────────────────

    def run_phase1_experts(self):
        """
        Phase 1: Expert backbone pretraining — expert library selection + training.

        Step 1: _determine_expert_assignment()
          - Warmup all M experts on all K subgraphs (quick_batches per epoch)
          - Build K×M performance matrix (val MAE)
          - Hungarian algorithm → optimal 1-to-1 expert–subgraph assignment
          - Cache result in JSON + config for subsequent runs (skip warmup)
          - Freeze unselected M-K experts (available for other datasets)

        Step 2: Full training — only the K active experts
          - Each active expert trains on its assigned subgraph (no SCES)
          - Early stopping (patience from config)

        Scalability: each expert sees N_k ≪ N nodes → cost ∝ N_k, not N.
        """
        logger.info("=== Phase 1: Expert Library Selection + Backbone Pretraining ===")
        cfg = self.cfg

        if self.experts is None:
            self._init_experts()

        k_loaders, self.scaler = build_partition_loaders(
            data_path       = self._data_dir,
            years           = self._years,
            partition_masks = self.rhop_masks,
            seq_len         = cfg["data"]["seq_len"],
            horizon         = cfg["data"]["horizon"],
            bs              = cfg["data"]["bs"],
            input_dim       = cfg["data"]["input_dim"],
            logger          = logger,
        )

        # ── Step 1: determine optimal expert assignment (warmup or cached) ──────
        self._determine_expert_assignment(k_loaders)

        # ── Step 2: Create K fresh per-subgraph expert instances (Best-K) ───────
        # Each subgraph gets a fresh instance of its best architecture.
        # Repeated architectures (e.g., all G) become independent trained models.
        arch_names = [self.experts[m].EXPERT_ID for m in range(self.M)]
        self.subgraph_experts = nn.ModuleList([
            self._create_expert_instance(self.active_assignment[k])
            for k in range(self.K)
        ])

        # ── Step 3: full training of K subgraph experts ─────────────────────
        logger.info(
            f"Training {self.K} subgraph experts (Best-K): "
            f"arch={[arch_names[self.active_assignment[k]] for k in range(self.K)]}"
        )
        for k in range(self.K):
            arch_m   = self.active_assignment[k]
            expert   = self.subgraph_experts[k]
            node_ids = torch.tensor(
                np.where(self.rhop_masks[k])[0], dtype=torch.long, device=self.device
            )
            logger.info(
                f"  Subgraph {k}: {arch_names[arch_m]} (fresh, N_k={self.rhop_masks[k].sum()})"
            )
            self._train_one_expert(
                expert, sces_m=None,
                train_loader = k_loaders[k]["train_loader"],
                val_loader   = k_loaders[k]["val_loader"],
                phase=1, expert_id=k, node_ids=node_ids,
            )

        self._save_checkpoint("phase1")

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1 helpers: expert assignment determination
    # ─────────────────────────────────────────────────────────────────────────

    def _determine_expert_assignment(self, k_loaders):
        """
        Determine which expert is assigned to which subgraph.

        Priority (first match wins):
          1. cfg["experts"]["expert_assignment"] not null  → use config cache
          2. checkpoint_dir/expert_assignment.json exists  → use file cache
          3. Run warmup (M×K quick training runs) + Hungarian matching
        """
        cfg = self.cfg
        cache_path = os.path.join(
            cfg["training"]["checkpoint_dir"], "expert_assignment.json"
        )

        # ── Cache check 1: config field ───────────────────────────────────────
        cached = cfg["experts"].get("expert_assignment")
        if cached is not None:
            if len(cached) != self.K:
                logger.warning(
                    f"[Phase1-prep] Config assignment length {len(cached)} ≠ K={self.K} — ignoring"
                )
            else:
                self.active_assignment     = list(cached)
                self.active_expert_indices = sorted(set(self.active_assignment))
                logger.info(
                    f"[Phase1-prep] Assignment from config: "
                    f"subgraph→expert = {self.active_assignment}  "
                    f"(active = {self.active_expert_indices})"
                )
                return

        # ── Cache check 2: JSON file ──────────────────────────────────────────
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                data = json.load(f)
            cached_json = data["subgraph_to_expert"]
            if len(cached_json) != self.K:
                logger.warning(
                    f"[Phase1-prep] Cached assignment length {len(cached_json)} ≠ K={self.K} "
                    f"— ignoring stale cache (K changed)"
                )
            else:
                self.active_assignment     = cached_json
                self.active_expert_indices = data["active_expert_indices"]
                logger.info(
                    f"[Phase1-prep] Assignment from {cache_path}: "
                    f"subgraph→expert = {self.active_assignment}  "
                    f"(active = {self.active_expert_indices})"
                )
                return

        # ── Warmup + Hungarian ────────────────────────────────────────────────
        warmup_epochs  = cfg["experts"].get("warmup_epochs", 10)
        quick_batches  = cfg["experts"].get("warmup_quick_batches", 100)
        logger.info(
            f"[Phase1-prep] No cached assignment — running warmup "
            f"(M={self.M} experts × K={self.K} subgraphs × "
            f"{warmup_epochs} epochs, {quick_batches} batches/epoch)"
        )

        eval_matrix = np.full((self.K, self.M), float("inf"), dtype=np.float32)

        for m in range(self.M):
            # Save fresh random state so each subgraph run starts identically
            init_state = {k: v.clone() for k, v in self.experts[m].state_dict().items()}
            for k in range(self.K):
                self.experts[m].load_state_dict(init_state)
                val_loss = self._quick_train_eval(
                    self.experts[m],
                    k_loaders[k]["train_loader"],
                    k_loaders[k]["val_loader"],
                    warmup_epochs=warmup_epochs,
                    quick_batches=quick_batches,
                )
                eval_matrix[k, m] = val_loss
                logger.info(
                    f"  [warmup] expert={m} ({self.experts[m].EXPERT_ID}), "
                    f"subgraph={k}: val={val_loss:.4f}"
                )
            # Reset expert to fresh init (Phase 1 full training starts from scratch)
            self.experts[m].load_state_dict(init_state)

        # ── Best-K assignment: each subgraph picks its best architecture ─────
        # Allows repeated architectures — each subgraph gets a FRESH instance.
        # This is strictly better than Hungarian 1-to-1 when one architecture
        # (e.g., Expert_G) dominates all subgraphs in warmup.
        best_per_subgraph          = eval_matrix.argmin(axis=1).tolist()
        self.active_assignment     = [int(b) for b in best_per_subgraph]
        self.active_expert_indices = sorted(set(self.active_assignment))
        frozen = [m for m in range(self.M) if m not in self.active_expert_indices]

        logger.info(
            f"[Phase1-prep] Performance matrix (K×M):\n"
            + "\n".join(
                f"  subgraph {k}: {np.round(eval_matrix[k], 4).tolist()}"
                for k in range(self.K)
            )
        )
        logger.info(
            f"[Phase1-prep] Optimal assignment: "
            f"subgraph→expert = {self.active_assignment}"
        )
        logger.info(f"[Phase1-prep] Active  experts: {self.active_expert_indices}")
        logger.info(f"[Phase1-prep] Frozen  experts: {frozen} (saved, not trained)")

        # ── Persist cache ─────────────────────────────────────────────────────
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump({
                "subgraph_to_expert":    self.active_assignment,
                "active_expert_indices": self.active_expert_indices,
                "frozen_expert_indices": frozen,
                "eval_matrix":           eval_matrix.tolist(),
            }, f, indent=2)
        logger.info(f"[Phase1-prep] Assignment cached → {cache_path}")

        # Update config in memory so this run also skips re-warmup
        cfg["experts"]["expert_assignment"] = self.active_assignment

    @staticmethod
    def _greedy_assignment(cost: np.ndarray) -> np.ndarray:
        """Fallback greedy matching when scipy is unavailable."""
        K, M = cost.shape
        used = set()
        assignment = np.zeros(K, dtype=int)
        for k in range(K):
            best_m = int(np.argmin([cost[k, m] if m not in used else float("inf")
                                    for m in range(M)]))
            assignment[k] = best_m
            used.add(best_m)
        return assignment

    def _quick_train_eval(
        self,
        expert,
        train_loader,
        val_loader,
        warmup_epochs: int,
        quick_batches: int,
    ) -> float:
        """
        Quick warmup: train expert for warmup_epochs (capped at quick_batches
        batches/epoch) then evaluate on the full val set.
        Returns val MAE (z-score units).
        """
        optimizer  = torch.optim.Adam(expert.parameters(),
                                      lr=self.cfg["experts"]["expert_lr"])
        loss_fn    = GRASPLoss(self.cfg, phase=1)
        use_amp    = (self.device.type == "cuda")
        amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        k_idx    = train_loader.subgraph_id
        node_ids = torch.tensor(
            np.where(self.rhop_masks[k_idx])[0], dtype=torch.long, device=self.device
        )

        expert.train()
        for _ in range(warmup_epochs):
            for i, (x, y) in enumerate(train_loader.get_iterator()):
                if i >= quick_batches:
                    break
                x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred    = expert(x_t, node_ids=node_ids)
                    loss, _ = loss_fn(pred, y_t)
                optimizer.zero_grad()
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    list(expert.parameters()), self.cfg["training"]["grad_clip"]
                )
                amp_scaler.step(optimizer)
                amp_scaler.update()

        # ── Validation ────────────────────────────────────────────────────────
        expert.eval()
        val_loss, n_val = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader.get_iterator():
                x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred    = expert(x_t, node_ids=node_ids)
                    v, _    = loss_fn(pred, y_t)
                val_loss += v.item()
                n_val    += 1
        return val_loss / max(n_val, 1)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2: Router + SCES Joint Training
    # ─────────────────────────────────────────────────────────────────────────

    def run_phase2_routing(self):
        """
        Phase 2: Router + SCES joint training (K active experts only).

        Design:
          - Router outputs K_active-dim probs (local indices 0..K_active-1)
          - Local indices map to global expert indices via self.active_expert_indices
          - Only active experts + their SCES modules are updated
          - Frozen experts are completely excluded from this phase
          - Expert backbones get 0.1× lr fine-tune; router + SCES get full lr
        """
        logger.info("=== Phase 2: Per-Subgraph SCES Fine-Tuning ===")
        cfg = self.cfg

        # ── K per-subgraph SCES modules (one per subgraph expert) ─────────────
        sces_dim = cfg["router"]["sces_context_dim"]
        h        = cfg["experts"]["hidden_dim"]
        L        = cfg["experts"]["num_layers"]
        self.subgraph_sces = nn.ModuleList([
            SCES(context_dim=sces_dim, hidden_dim=h, num_layers=L).to(self.device)
            for _ in range(self.K)
        ])

        # ── K-dim router (subgraph k → subgraph_expert k identity) ───────────
        self.router = SemanticRouter(
            feat_dim    = cfg["router"]["feat_dim"],
            hidden_dim  = cfg["router"]["hidden_dim"],
            num_experts = self.K,
            prior_dim   = self.K,
        ).to(self.device)

        # Router supervised target: subgraph k → expert k (identity routing)
        routing_target = torch.arange(self.K, dtype=torch.long, device=self.device)

        # Freeze expert backbones; unfreeze only the final output head for SCES adaptation
        for expert in self.subgraph_experts:
            for p in expert.parameters():
                p.requires_grad = False
            # output_proj (most experts) or post_film (ExpertL)
            out_head = getattr(expert, 'output_proj', None) or getattr(expert, 'post_film', None)
            if out_head is not None:
                for p in out_head.parameters():
                    p.requires_grad = True

        expert_head_params = [
            p for e in self.subgraph_experts
            for p in (
                getattr(e, 'output_proj', getattr(e, 'post_film', nn.Sequential()))
            ).parameters()
            if p.requires_grad
        ]
        sces_router_params = (list(self.router.parameters()) +
                              [p for s in self.subgraph_sces for p in s.parameters()])
        optimizer  = torch.optim.Adam([
            {"params": sces_router_params,  "lr": cfg["router"]["routing_lr"]},
            {"params": expert_head_params,  "lr": cfg["router"]["routing_lr"] * 0.1},
        ])
        all_params = sces_router_params + expert_head_params
        loss_fn    = GRASPLoss(cfg, phase=1)   # pure MAE in Phase 2 (no div loss needed)
        use_amp    = (self.device.type == 'cuda')
        scaler     = torch.amp.GradScaler('cuda', enabled=use_amp)

        k_loaders, _ = build_partition_loaders(
            data_path       = self._data_dir,
            years           = self._years,
            partition_masks = self.rhop_masks,
            seq_len         = cfg["data"]["seq_len"],
            horizon         = cfg["data"]["horizon"],
            bs              = cfg["data"]["bs"],
            input_dim       = cfg["data"]["input_dim"],
            logger          = logger,
        )

        # Pre-compute constant per-subgraph tensors
        f_k_list  = [torch.tensor(self.subgraph_features[k], dtype=torch.float32).to(self.device)
                     for k in range(self.K)]
        # One-hot routing priors: subgraph k → expert k
        r0_k_list = [torch.eye(self.K, device=self.device)[k] for k in range(self.K)]
        sem_means = [torch.tensor(self.h_sem[self.rhop_masks[k]].mean(0),
                                  dtype=torch.float32).to(self.device)
                     for k in range(self.K)]
        node_ids_list = [
            torch.tensor(np.where(self.rhop_masks[k])[0],
                         dtype=torch.long, device=self.device)
            for k in range(self.K)
        ]

        for epoch in range(cfg["router"]["routing_epochs"]):
            epoch_loss = 0.0
            n_batches  = 0

            # ── Monitor router output ─────────────────────────────────────────
            with torch.no_grad():
                probs_epoch = torch.stack([
                    self.router(f_k_list[k], r0_k_list[k]).squeeze(0)
                    for k in range(self.K)
                ])                                        # (K, K)
            logger.info(
                f"  Epoch {epoch:3d} router argmax: {probs_epoch.argmax(dim=1).tolist()}"
            )

            # ── Train subgraph expert k + SCES k (fixed routing: k→k) ─────────
            for k in range(self.K):
                expert     = self.subgraph_experts[k]
                sces_k     = self.subgraph_sces[k]
                train_iter = k_loaders[k]["train_loader"].get_iterator()
                node_ids   = node_ids_list[k]

                for x, y in train_iter:
                    x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                    y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)

                    with torch.amp.autocast('cuda', enabled=use_amp):
                        # Router classification loss: learn subgraph→expert identity
                        probs_all = torch.stack([
                            self.router(f_k_list[kk], r0_k_list[kk]).squeeze(0)
                            for kk in range(self.K)
                        ])                               # (K, K)
                        router_loss = torch.nn.functional.cross_entropy(
                            probs_all, routing_target
                        )

                        gammas, betas = sces_k(sem_means[k])
                        pred          = expert(x_t, gammas=gammas, betas=betas, node_ids=node_ids)
                        task_loss, _  = loss_fn(pred, y_t)
                        loss = task_loss + 0.05 * router_loss

                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(all_params, self.cfg["training"]["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                    epoch_loss += task_loss.item()
                    n_batches  += 1

            if epoch % 3 == 0:
                logger.info(
                    f"  Phase2 Epoch {epoch:3d} | "
                    f"task_loss={epoch_loss / max(n_batches, 1):.4f} (avg per batch)"
                )

        self._save_checkpoint("phase2")

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3: BFN Fine-tuning (engineering extension, NOT in paper)
    # ─────────────────────────────────────────────────────────────────────────

    def run_phase3_bfn(self):
        """
        [Engineering Extension — NOT described in the paper]

        Paper Definition 3 states: "predictions are produced only for nodes in V_k,
        without cross-subgraph fusion." Scatter-only inference (Eq. 24-25) suffices.

        This phase is an optional engineering addition that fine-tunes the output
        head of each expert on its home-partition nodes. It may improve empirical
        performance but is not part of the GRASP framework described in the paper.
        Enable via cfg["bpa"]["bfn_epochs"] > 0.
        """
        logger.info("=== Phase 3: Global End-to-End Fine-tuning ===")
        cfg = self.cfg

        # Phase 3 uses legacy monolithic experts — skip if running paper-aligned pipeline
        if self.subgraph_experts is None:
            logger.info(
                "  Phase 3 skipped: subgraph_experts not initialized. "
                "Phase 3 requires the legacy Phase 1 (run_phase1_experts). "
                "Paper-aligned pipeline ends at Phase 2 (run_phase2_joint_training)."
            )
            return

        # ── Partition-interface boundary nodes (logging only) ─────────────────
        adj_binary = (self.graph["adj"] > 0)
        node_part  = np.full(self.N, -1, dtype=np.int32)
        for k, mask in enumerate(self.partition_masks):
            node_part[mask] = k
        same_part     = (node_part[:, None] == node_part[None, :])
        boundary_mask = (adj_binary & ~same_part).any(axis=1)
        logger.info(f"Partition-interface boundary nodes: {boundary_mask.sum()} / {self.N}")

        # ── Unfreeze output head only; backbone stays frozen ──────────────────
        # NOTE: unlocking backbone layers causes catastrophic forgetting even at
        # very low LR (observed: both train and val loss diverge upward).
        # output_proj alone is enough for cross-partition head re-calibration.
        for expert in self.subgraph_experts:
            for p in expert.parameters():
                p.requires_grad = False
            out_head = getattr(expert, 'output_proj', None) or getattr(expert, 'post_film', None)
            if out_head is not None:
                for p in out_head.parameters():
                    p.requires_grad = True

        all_finetune_params = [
            p for e in self.subgraph_experts
            for p in (
                getattr(e, 'output_proj', getattr(e, 'post_film', nn.Sequential()))
            ).parameters()
            if p.requires_grad
        ]
        optimizer = torch.optim.Adam(
            all_finetune_params, lr=cfg["bpa"]["bfn_lr"], weight_decay=1e-4
        )
        logger.info(f"  Phase3 trainable: {len(all_finetune_params)} output_proj params")

        loss_fn    = GRASPLoss(cfg, phase=1)
        use_amp    = (self.device.type == 'cuda')
        amp_scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        # ── Full-graph data loader ─────────────────────────────────────────────
        full_loaders, _ = build_partition_loaders(
            data_path       = self._data_dir,
            years           = self._years,
            partition_masks = [np.ones(self.N, dtype=bool)],
            seq_len         = cfg["data"]["seq_len"],
            horizon         = cfg["data"]["horizon"],
            bs              = cfg["data"]["bs"],
            input_dim       = cfg["data"]["input_dim"],
            logger          = logger,
        )
        train_loader = full_loaders[0]["train_loader"]
        val_loader   = full_loaders[0]["val_loader"]

        # Pre-compute per-subgraph tensors
        home_nids_list = [
            torch.tensor(np.where(self.partition_masks[k])[0],
                         dtype=torch.long, device=self.device)
            for k in range(self.K)
        ]
        sem_means = [
            torch.tensor(self.h_sem[self.partition_masks[k]].mean(0),
                         dtype=torch.float32, device=self.device)
            for k in range(self.K)
        ]

        out_dim  = cfg["data"]["output_dim"]
        # Phase 3 uses its own (shorter) patience: divergence is detected quickly
        # and the epoch-0 checkpoint (= Phase 2 quality) is preserved.
        patience = cfg["bpa"].get("bfn_patience", cfg["training"]["patience"])

        def _forward_partitions(x_t: torch.Tensor):
            """Returns list of (pred_k, nids_k) per partition."""
            results = []
            for k in range(self.K):
                nids  = home_nids_list[k]
                x_k   = x_t[:, nids, :, :]
                gammas, betas = (
                    self.subgraph_sces[k](sem_means[k])
                    if self.subgraph_sces else (None, None)
                )
                pred_k = self.subgraph_experts[k](
                    x_k, gammas=gammas, betas=betas, node_ids=nids)
                results.append((pred_k[..., :out_dim], nids))
            return results

        def _compute_partition_loss(x_t, y_t):
            """Per-partition MAE, averaged across partitions (equal gradient weight)."""
            total = torch.tensor(0.0, device=self.device)
            for pred_k, nids in _forward_partitions(x_t):
                y_k      = y_t[:, nids, :, :]
                loss_k, _ = loss_fn(pred_k, y_k)
                total    = total + loss_k
            return total / self.K

        def _forward_all_eval(x_t: torch.Tensor) -> torch.Tensor:
            """Gradient-safe global reconstruction for val/test (cat+argsort)."""
            home_preds = []
            for pred_k, _ in _forward_partitions(x_t):
                home_preds.append(pred_k)
            nids_cat = torch.cat(home_nids_list)
            inv_perm = torch.argsort(nids_cat)
            preds_cat = torch.cat(home_preds, dim=1)
            return preds_cat[:, inv_perm, :, :]

        best_val   = float('inf')
        no_improve = 0

        for epoch in range(cfg["bpa"]["bfn_epochs"]):
            # ── Training ──────────────────────────────────────────────────────
            for e in self.subgraph_experts:
                e.train()

            epoch_loss = 0.0
            n_batches  = 0
            for x, y in train_loader.get_iterator():
                x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    loss = _compute_partition_loss(x_t, y_t)

                optimizer.zero_grad()
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(all_finetune_params, cfg["training"]["grad_clip"])
                amp_scaler.step(optimizer)
                amp_scaler.update()
                epoch_loss += loss.item()
                n_batches  += 1

            # ── Validation (global, for fair comparison) ───────────────────────
            for e in self.subgraph_experts:
                e.eval()

            val_loss = 0.0
            n_val    = 0
            with torch.no_grad():
                for x, y in val_loader.get_iterator():
                    x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                    y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                    v_loss, _ = loss_fn(_forward_all_eval(x_t), y_t)
                    val_loss += v_loss.item()
                    n_val    += 1

            avg_train = epoch_loss / max(n_batches, 1)
            avg_val   = val_loss   / max(n_val,    1)

            if epoch % 5 == 0:
                logger.info(
                    f"  Phase3 Epoch {epoch:3d} | train={avg_train:.4f} | val={avg_val:.4f}"
                )

            if avg_val < best_val - 1e-4:
                best_val   = avg_val
                no_improve = 0
                self._save_checkpoint("phase3_final")
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(
                        f"  Phase3 early stop at epoch {epoch} (best val={best_val:.4f})"
                    )
                    break

        logger.info(f"  Phase3 complete | best val={best_val:.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _init_experts(self):
        cfg  = self.cfg
        in_s = cfg["data"]["seq_len"]
        out_s = cfg["data"]["horizon"]
        h    = cfg["experts"]["hidden_dim"]
        L    = cfg["experts"]["num_layers"]
        dr   = cfg["experts"]["dropout"]

        in_c      = cfg["data"]["input_dim"]
        out_c     = cfg["data"]["output_dim"]   # 1 (speed only)
        adj_norm  = self.graph.get("adj_norm")   # [fwd, bwd] normalised adj matrices
        e_d_cfg    = cfg["experts"].get("expert_d",    {})
        e_a_cfg    = cfg["experts"].get("expert_a",    {})
        e_h_cfg    = cfg["experts"].get("expert_h",    {})
        e_g_cfg    = cfg["experts"].get("expert_g",    {})
        e_stid_cfg = cfg["experts"].get("expert_stid", {})

        # Expert index: 0=D 1=A 2=H 3=L 4=G 5=STID
        self.experts = nn.ModuleList([
            ExpertD(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                    hidden_dim=h, num_layers=L, dropout=dr,
                    diffusion_steps=e_d_cfg.get("diffusion_steps", 2),
                    adj_norm=adj_norm).to(self.device),
            ExpertA(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                    hidden_dim=h, num_layers=L, dropout=dr,
                    num_heads=e_a_cfg.get("num_heads", 4)).to(self.device),
            ExpertH(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                    hidden_dim=h, num_layers=L, dropout=dr,
                    hyperedge_hidden=e_h_cfg.get("hyperedge_hidden", 32)).to(self.device),
            ExpertL(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                    hidden_dim=h, num_layers=L, dropout=dr).to(self.device),
            ExpertG(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                    hidden_dim=h, num_layers=L, dropout=dr,
                    adaptive_adj=e_g_cfg.get("adaptive_adj", True),
                    adj_norm=adj_norm).to(self.device),
            ExpertSTID(N=self.N, in_steps=in_s, out_steps=out_s, in_channels=in_c, out_channels=out_c,
                       hidden_dim=h, num_layers=L, dropout=dr,
                       node_emb_dim=e_stid_cfg.get("node_emb_dim", 32)).to(self.device),
        ])

        sces_dim = cfg["router"]["sces_context_dim"]
        # hidden_dim must match expert's hidden_dim (gamma/beta output size = h)
        self.sces = nn.ModuleList([
            SCES(context_dim=sces_dim, hidden_dim=h, num_layers=L).to(self.device)
            for _ in range(self.M)
        ])

    def _create_expert_instance(self, m: int) -> nn.Module:
        """
        Create a fresh expert instance of architecture index m.
        Used by Best-K assignment to give each subgraph its own trained model.
        """
        cfg      = self.cfg
        in_s     = cfg["data"]["seq_len"]
        out_s    = cfg["data"]["horizon"]
        h        = cfg["experts"]["hidden_dim"]
        L        = cfg["experts"]["num_layers"]
        dr       = cfg["experts"]["dropout"]
        in_c     = cfg["data"]["input_dim"]
        out_c    = cfg["data"]["output_dim"]
        adj_norm = self.graph.get("adj_norm")
        makers   = {
            0: lambda: ExpertD(N=self.N, in_steps=in_s, out_steps=out_s,
                               in_channels=in_c, out_channels=out_c,
                               hidden_dim=h, num_layers=L, dropout=dr,
                               diffusion_steps=cfg["experts"].get("expert_d", {}).get("diffusion_steps", 2),
                               adj_norm=adj_norm),
            1: lambda: ExpertA(N=self.N, in_steps=in_s, out_steps=out_s,
                               in_channels=in_c, out_channels=out_c,
                               hidden_dim=h, num_layers=L, dropout=dr,
                               num_heads=cfg["experts"].get("expert_a", {}).get("num_heads", 4)),
            2: lambda: ExpertH(N=self.N, in_steps=in_s, out_steps=out_s,
                               in_channels=in_c, out_channels=out_c,
                               hidden_dim=h, num_layers=L, dropout=dr,
                               hyperedge_hidden=cfg["experts"].get("expert_h", {}).get("hyperedge_hidden", 32)),
            3: lambda: ExpertL(N=self.N, in_steps=in_s, out_steps=out_s,
                               in_channels=in_c, out_channels=out_c,
                               hidden_dim=h, num_layers=L, dropout=dr),
            4: lambda: ExpertG(N=self.N, in_steps=in_s, out_steps=out_s,
                               in_channels=in_c, out_channels=out_c,
                               hidden_dim=h, num_layers=L, dropout=dr,
                               adaptive_adj=cfg["experts"].get("expert_g", {}).get("adaptive_adj", True),
                               adj_norm=adj_norm),
            5: lambda: ExpertSTID(N=self.N, in_steps=in_s, out_steps=out_s,
                                  in_channels=in_c, out_channels=out_c,
                                  hidden_dim=h, num_layers=L, dropout=dr,
                                  node_emb_dim=cfg["experts"].get("expert_stid", {}).get("node_emb_dim", 32)),
        }
        return makers[m]().to(self.device)

    def _train_one_expert(self, expert, sces_m, train_loader, val_loader,
                          phase, expert_id, node_ids=None):
        """
        Train one expert backbone (+optional SCES) for one phase.

        sces_m=None    → Phase 1 pretraining (no SCES conditioning).
        sces_m=<SCES>  → Phase 2 subgraph-specific fine-tuning with FiLM.
        node_ids       → (N_k,) global LongTensor for node identity experts.
        """
        cfg     = self.cfg
        use_amp = (self.device.type == 'cuda')
        amp_scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        params = list(expert.parameters())
        if sces_m is not None:
            params += list(sces_m.parameters())

        optimizer = torch.optim.Adam(params, lr=cfg["experts"]["expert_lr"])
        loss_fn   = GRASPLoss(cfg, phase=1)

        # SCES context: only used when sces_m is provided (Phase 2 subgraph training)
        sem_mean = None
        if sces_m is not None:
            k_idx    = train_loader.subgraph_id
            sem_mean = torch.tensor(
                self.h_sem[self.rhop_masks[k_idx]].mean(0),
                dtype=torch.float32,
            ).to(self.device)

        patience    = cfg["training"].get("patience", 10)
        max_epochs  = cfg["experts"]["expert_pretrain_epochs"]
        best_val    = float("inf")
        best_state  = {k: v.clone() for k, v in expert.state_dict().items()}
        no_improve  = 0

        for epoch in range(max_epochs):
            # ── Train ─────────────────────────────────────────────────────────
            expert.train()
            if sces_m is not None:
                sces_m.train()
            train_loader.shuffle()
            epoch_loss = 0.0
            for x, y in train_loader.get_iterator():
                x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    gammas, betas = sces_m(sem_mean) if sces_m is not None else (None, None)
                    pred    = expert(x_t, gammas=gammas, betas=betas, node_ids=node_ids)
                    loss, _ = loss_fn(pred, y_t)

                optimizer.zero_grad()
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, self.cfg["training"]["grad_clip"])
                amp_scaler.step(optimizer)
                amp_scaler.update()
                epoch_loss += loss.item()

            train_avg = epoch_loss / train_loader.num_batch

            # ── Validation + early stopping ───────────────────────────────────
            expert.eval()
            if sces_m is not None:
                sces_m.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, y in val_loader.get_iterator():
                    x_t = torch.from_numpy(x).float().to(self.device).permute(0, 2, 1, 3)
                    y_t = torch.from_numpy(y).float().to(self.device).permute(0, 2, 1, 3)
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        gammas, betas = sces_m(sem_mean) if sces_m is not None else (None, None)
                        pred    = expert(x_t, gammas=gammas, betas=betas, node_ids=node_ids)
                        v, _    = loss_fn(pred, y_t)
                    val_loss += v.item()
            val_avg = val_loss / val_loader.num_batch

            if epoch % 5 == 0:
                logger.info(
                    f"    Expert {expert_id} epoch {epoch:3d} | "
                    f"train={train_avg:.4f} | val={val_avg:.4f}"
                )

            if val_avg < best_val - 1e-5:
                best_val   = val_avg
                best_state = {k: v.clone() for k, v in expert.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(
                        f"    Expert {expert_id} early stop at epoch {epoch} "
                        f"(best val={best_val:.4f})"
                    )
                    break

        expert.load_state_dict(best_state)   # restore best checkpoint

    def _build_routing_priors(self, llm_enc: LLMEncoder):
        """
        Build subgraph features f_k ∈ ℝ^138 for all K subgraphs (Eq. 11).

        Also computes operator embedding matrices E^S and E^T (Eq. 12) from DSS
        operator description texts encoded by the frozen LLM.  These are stored in
        self.E_S and self.E_T and used in run_phase1_calibration() to compute
        LLM-derived priors r^{S,0}_k and r^{T,0}_k.

        For backward compatibility, also builds self.routing_priors (K, M_legacy)
        using the DSS P_expert table for legacy pipeline phases.
        """
        self.subgraph_features = np.zeros((self.K, 138), dtype=np.float32)

        # ── Encode operator capability profiles (paper §3.1) ────────────────
        try:
            self.E_S = llm_enc.encode_nodes(
                self.dss.spatial_operator_descriptions, dataset_name="spatial_ops"
            )   # (M_S, d')
            self.E_T = llm_enc.encode_nodes(
                self.dss.temporal_operator_descriptions, dataset_name="temporal_ops"
            )   # (M_T, d')
            logger.info(
                f"  Encoded E^S {self.E_S.shape}, E^T {self.E_T.shape} from DSS profiles"
            )
        except Exception as e:
            logger.warning(f"  E^S/E^T encoding failed ({e}); will use uniform priors")
            self.E_S = None
            self.E_T = None

        # ── Legacy: P_expert routing priors (for old pipeline) ──────────────
        self.sem_type_centroids = llm_enc._encode_sem_type_centroids()   # (K_sem, d')
        self.routing_priors = llm_enc.compute_routing_priors(
            self.h_sem, self.partition_masks, self.sem_type_centroids
        )   # (K, M_legacy)
        M_dss = self.routing_priors.shape[1]
        if M_dss < self.M:
            extra_prior = np.full((self.K, self.M - M_dss),
                                  1.0 / self.M, dtype=np.float32)
            self.routing_priors = np.concatenate(
                [self.routing_priors, extra_prior], axis=1
            )
            self.routing_priors /= self.routing_priors.sum(axis=1, keepdims=True)

        # ── Build f_k = [h̄_k^sem ‖ μ_k^stat ‖ e_k^topo] (Eq. 11) ─────────
        for k, mask in enumerate(self.partition_masks):
            sem_mean = self.h_sem[mask].mean(axis=0)   # (128,)
            stats_k  = self.semantics.get("stats")
            mu_stat  = (stats_k[mask].mean(axis=0)[:5]
                        if stats_k is not None
                        else np.zeros(5, dtype=np.float32))
            if mu_stat.shape[0] < 5:
                mu_stat = np.pad(mu_stat, (0, 5 - mu_stat.shape[0]))
            topo_vec = compute_topo_features(self.graph["adj"], mask)   # (5,)
            self.subgraph_features[k] = np.concatenate([sem_mean, mu_stat, topo_vec])
            logger.info(
                f"  Subgraph {k} | N_k={mask.sum()} | "
                f"legacy_r⁰ₖ={self.routing_priors[k].round(2)}"
            )

    def _save_checkpoint(self, tag: str):
        path = os.path.join(self.cfg["training"]["checkpoint_dir"], f"grasp_{tag}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "cfg":    self.cfg,
            "domain": self.dss.DOMAIN,   # v3: persist domain for safe resume
        }
        if self.decomposer: state["decomposer"] = self.decomposer.state_dict()
        # Paper-aligned components
        if self.spatial_ops:     state["spatial_ops"]     = [op.state_dict() for op in self.spatial_ops]
        if self.temporal_ops:    state["temporal_ops"]    = [op.state_dict() for op in self.temporal_ops]
        if self.spatial_router:  state["spatial_router"]  = self.spatial_router.state_dict()
        if self.temporal_router: state["temporal_router"] = self.temporal_router.state_dict()
        if self.scos_modules:    state["scos_modules"]    = [s.state_dict() for s in self.scos_modules]
        for attr in ("E_S", "E_T", "r_S_cal", "r_T_cal"):
            v = getattr(self, attr, None)
            if v is not None:
                state[attr] = v
        # Legacy components
        if self.experts:    state["experts"]    = [e.state_dict() for e in self.experts]
        if self.sces:       state["sces"]       = [s.state_dict() for s in self.sces]
        if self.router:     state["router"]     = self.router.state_dict()
        if self.bfn:        state["bfn"]        = self.bfn.state_dict()
        for attr in ("partition_masks", "rhop_masks", "h_sem",
                     "sem_type_centroids", "subgraph_features", "routing_priors"):
            v = getattr(self, attr, None)
            if v is not None:
                state[attr] = v
        if self.scaler is not None:
            state["scaler_mean"] = self.scaler.mean.numpy()
            state["scaler_std"]  = self.scaler.std.numpy()
        if self.active_expert_indices is not None:
            state["active_expert_indices"] = self.active_expert_indices
            state["active_assignment"]     = self.active_assignment
        if self.subgraph_experts is not None:
            state["subgraph_experts"] = [e.state_dict() for e in self.subgraph_experts]
        if self.subgraph_sces is not None:
            state["subgraph_sces"]    = [s.state_dict() for s in self.subgraph_sces]
        torch.save(state, path)
        logger.info(f"Checkpoint saved → {path}")

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device)
        # Verify domain consistency
        ckpt_domain = state.get("domain", "traffic")
        if ckpt_domain != self.dss.DOMAIN:
            logger.warning(
                f"Checkpoint domain '{ckpt_domain}' ≠ current DSS "
                f"'{self.dss.DOMAIN}' — proceed with caution."
            )

        logger.info(f"Checkpoint keys: {[k for k in state.keys() if k != 'cfg']}")

        # Restore numpy arrays first (needed by _init_experts via self.N etc.)
        for attr in ("partition_masks", "rhop_masks", "h_sem",
                     "sem_type_centroids", "subgraph_features", "routing_priors"):
            if attr in state:
                setattr(self, attr, state[attr])
        if "scaler_mean" in state and "scaler_std" in state:
            self.scaler = StandardScaler(
                mean=state["scaler_mean"], std=state["scaler_std"]
            )

        # Restore active expert assignment
        if "active_expert_indices" in state:
            self.active_expert_indices = state["active_expert_indices"]
            self.active_assignment     = state["active_assignment"]

        # ── Restore paper-aligned operator library if present in checkpoint ──────
        if "spatial_router" in state:
            if self.spatial_ops is None:
                self._init_operator_library()
            for m, sd in enumerate(state.get("spatial_ops", [])):
                self.spatial_ops[m].load_state_dict(sd)
            for m, sd in enumerate(state.get("temporal_ops", [])):
                self.temporal_ops[m].load_state_dict(sd)
            self.spatial_router.load_state_dict(state["spatial_router"])
            self.temporal_router.load_state_dict(state["temporal_router"])
            for m, sd in enumerate(state.get("scos_modules", [])):
                self.scos_modules[m].load_state_dict(sd)
            for attr in ("E_S", "E_T", "r_S_cal", "r_T_cal"):
                if attr in state:
                    setattr(self, attr, state[attr])
            logger.info("  Paper-aligned operator library (spatial_ops/temporal_ops/routers) restored")

        # ── Always initialize legacy model components if not yet created ──────────
        if self.experts is None:
            self._init_experts()

        # Restore per-subgraph expert instances (Best-K)
        if "subgraph_experts" in state:
            if self.subgraph_experts is None:
                self.subgraph_experts = nn.ModuleList([
                    self._create_expert_instance(self.active_assignment[k])
                    for k in range(self.K)
                ])
            for k, sd in enumerate(state["subgraph_experts"]):
                self.subgraph_experts[k].load_state_dict(sd)
        elif self.active_assignment is not None and self.subgraph_experts is None:
            # Old checkpoint without subgraph_experts — create fresh instances
            self.subgraph_experts = nn.ModuleList([
                self._create_expert_instance(self.active_assignment[k])
                for k in range(self.K)
            ])

        # Restore per-subgraph SCES modules
        if "subgraph_sces" in state:
            cfg      = self.cfg
            sces_dim = cfg["router"]["sces_context_dim"]
            h        = cfg["experts"]["hidden_dim"]
            L        = cfg["experts"]["num_layers"]
            if self.subgraph_sces is None:
                self.subgraph_sces = nn.ModuleList([
                    SCES(context_dim=sces_dim, hidden_dim=h, num_layers=L).to(self.device)
                    for _ in range(self.K)
                ])
            for k, sd in enumerate(state["subgraph_sces"]):
                self.subgraph_sces[k].load_state_dict(sd)

        if self.router is None:
            cfg = self.cfg
            self.router = SemanticRouter(
                feat_dim    = cfg["router"]["feat_dim"],
                hidden_dim  = cfg["router"]["hidden_dim"],
                num_experts = self.K,
                prior_dim   = self.K,
            ).to(self.device)

        if self.decomposer is None:
            self.decomposer = SemanticGraphDecomposer(
                N=self.N, K=self.K,
                embed_dim=self.cfg["sgd"]["embed_dim"],
            ).to(self.device)

        if self.bfn is None:
            cfg = self.cfg
            self.bfn = BoundaryFusionNetwork(
                attn_dim    = cfg["bpa"]["attn_dim"],
                context_dim = cfg["sgd"]["embed_dim"],
                in_steps    = cfg["data"]["seq_len"],
            ).to(self.device)

        # ── Load weights from checkpoint (warn if key missing) ─────────────────
        for key, obj, loader in [
            ("decomposer", self.decomposer,  lambda sd: self.decomposer.load_state_dict(sd)),
            ("router",     self.router,      lambda sd: self.router.load_state_dict(sd)),
            ("bfn",        self.bfn,         lambda sd: self.bfn.load_state_dict(sd)),
        ]:
            if key in state:
                loader(state[key])
            else:
                logger.warning(f"  '{key}' not found in checkpoint — using random init")

        if "experts" in state:
            for m, sd in enumerate(state["experts"]):
                self.experts[m].load_state_dict(sd)
        else:
            logger.warning("  'experts' not found in checkpoint — using random init")

        if "sces" in state:
            for m, sd in enumerate(state["sces"]):
                self.sces[m].load_state_dict(sd)
        else:
            logger.warning("  'sces' not found in checkpoint — using random init")

        logger.info(f"Loaded checkpoint from {path} (domain={ckpt_domain})")

    @staticmethod
    def _spectral_partition(
        adj:           np.ndarray,
        K:             int,
        seed:          int   = 42,
        h_sem:         np.ndarray = None,
        sem_weight:    float = 0.3,
        balance_ratio: float = None,
    ) -> np.ndarray:
        """
        Normalized spectral clustering for graph-topology-aware partitioning.

        Minimizes normalized cut (Shi & Malik 2000), producing partitions with
        far fewer cross-partition edges than semantic clustering — critical for
        dense graphs where semantic embeddings are homogeneous (e.g., all traffic
        sensors in one city have near-identical LLM descriptions).

        Optionally blends graph affinity with semantic similarity:
            W = (1 - sem_weight) * A_binary + sem_weight * cosine_sim(h_sem)

        Args:
            adj:           (N, N) raw adjacency matrix
            K:             number of partitions
            seed:          random seed for k-means
            h_sem:         (N, d) LLM semantic embeddings (optional blend)
            sem_weight:    blend weight for semantic affinity in [0, 1)
            balance_ratio: if set (>0), enforce balanced partitions via
                           capacitated k-means: each partition holds at most
                           ceil(balance_ratio * N/K) nodes. ratio=1.0 ⇒ near-equal
                           sizes (maximally balanced, more cut edges); larger ⇒
                           looser balance. None ⇒ vanilla k-means (no constraint).

        Returns:
            (N,) integer partition assignments 0..K-1
        """
        import scipy.sparse as sp
        from scipy.sparse.linalg import eigsh
        from sklearn.cluster import KMeans

        N = adj.shape[0]

        # Build symmetric binary adjacency
        A = np.maximum(np.asarray(adj), np.asarray(adj).T)
        A = (A > 0).astype(np.float32)

        # Optionally blend with semantic similarity
        if h_sem is not None and sem_weight > 0:
            h_norm = h_sem / (np.linalg.norm(h_sem, axis=1, keepdims=True) + 1e-8)
            S = np.clip(h_norm @ h_norm.T, 0, None)   # cosine similarity ≥ 0
            W = (1 - sem_weight) * A + sem_weight * S.astype(np.float32)
        else:
            W = A

        d      = W.sum(axis=1)
        d_safe = np.where(d > 0, d, 1.0)
        D_inv_sqrt = sp.diags(1.0 / np.sqrt(d_safe))
        W_sp   = sp.csr_matrix(W)
        L_sym  = sp.eye(N) - D_inv_sqrt @ W_sp @ D_inv_sqrt

        # K smallest eigenvectors of L_sym  (spectral embedding)
        try:
            _, V = eigsh(L_sym, k=K, which='SM', tol=1e-3, maxiter=2000)
        except Exception as e:
            logger.warning(f"[SpectralPartition] eigsh failed ({e}), falling back to random init")
            V = np.random.randn(N, K)

        # Row-normalise before k-means (standard spectral clustering)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        V_norm = V / np.where(norms > 0, norms, 1.0)

        if balance_ratio is not None and balance_ratio > 0:
            assignments = GRASPTrainer._balanced_kmeans(
                V_norm, K, balance_ratio, seed
            )
        else:
            km = KMeans(n_clusters=K, n_init=20, random_state=seed)
            assignments = km.fit_predict(V_norm)

        # Log partition quality
        A_bin  = (A > 0).astype(np.int32)
        n_part = np.array([int((assignments == k).sum()) for k in range(K)])
        node_part = assignments
        cross_edges = int(((A_bin > 0) & (node_part[:, None] != node_part[None, :])).sum() // 2)
        boundary = ((A_bin & (node_part[:, None] != node_part[None, :])).any(axis=1)).sum()
        _cap = (f" | cap={int(np.ceil(balance_ratio * N / K))}"
                if (balance_ratio is not None and balance_ratio > 0) else "")
        logger.info(
            f"[SpectralPartition] sizes={n_part.tolist()} | "
            f"size[min/max/mean]={int(n_part.min())}/{int(n_part.max())}/{N // K}{_cap} | "
            f"cross-partition edges={cross_edges} / {int(A_bin.sum()//2)} | "
            f"boundary nodes={boundary}/{N}"
        )

        return assignments.astype(np.int32)

    @staticmethod
    def _balanced_kmeans(
        X:             np.ndarray,
        K:             int,
        balance_ratio: float,
        seed:          int = 42,
        max_iter:      int = 15,
    ) -> np.ndarray:
        """
        Capacitated (balanced) k-means on the spectral embedding.

        Each cluster holds at most cap = ceil(balance_ratio * N / K) points, so
        partition sizes stay within balance_ratio× of the mean — preventing the
        giant/tiny split vanilla k-means produces on graphs with a dense core
        (e.g. CA: [3000, ..., dozens]) that starves Stage-2 training.

        Lloyd-style: alternate (a) greedy capacitated assignment — nodes with the
        largest "regret" (2nd-nearest minus nearest centroid distance) claim their
        nearest non-full cluster first — and (b) centroid re-estimation.

        Args:
            X:             (N, d) spectral embedding (row-normalised)
            K:             number of clusters
            balance_ratio: capacity multiplier over the mean size N/K (≥ 1.0)
            seed:          RNG seed for centroid init
            max_iter:      max Lloyd iterations

        Returns:
            (N,) integer cluster assignments 0..K-1, each cluster ≤ cap nodes.
        """
        from scipy.spatial.distance import cdist
        from sklearn.cluster import KMeans

        N   = X.shape[0]
        cap = int(np.ceil(max(balance_ratio, 1.0) * N / K))

        # Init centroids from a quick standard k-means
        km     = KMeans(n_clusters=K, n_init=10, random_state=seed)
        labels = km.fit_predict(X)
        centroids = km.cluster_centers_.copy()

        for _ in range(max_iter):
            d2 = cdist(X, centroids, metric="sqeuclidean")     # (N, K)

            # Assign high-"regret" nodes first (those with a clear preference)
            two_best = np.partition(d2, 1, axis=1)[:, :2]
            regret   = two_best[:, 1] - two_best[:, 0]
            order    = np.argsort(-regret)

            counts     = np.zeros(K, dtype=int)
            new_labels = np.full(N, -1, dtype=int)
            pref       = np.argsort(d2, axis=1)                # (N, K) nearest→farthest
            for i in order:
                for k in pref[i]:
                    if counts[k] < cap:
                        new_labels[i] = k
                        counts[k] += 1
                        break

            # Re-estimate centroids
            for k in range(K):
                members = X[new_labels == k]
                if len(members) > 0:
                    centroids[k] = members.mean(axis=0)

            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

        return labels.astype(np.int32)

    @staticmethod
    def _set_seed(seed: int):
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
