"""
GRASP: Graph Routing with Adaptive Semantic Partitioning
Main Entry Point

Usage:
  # Full 4-phase pipeline
  python main.py --config configs/ca.yaml --phase all --device cuda

  # Single phase
  python main.py --config configs/ca.yaml --phase 1 --device cuda

  # Evaluation
  python main.py --config configs/ca.yaml --mode eval --ckpt <checkpoint.pt> --device cuda

  # Ablation
  python main.py --config configs/ca.yaml --mode ablation --ablation A1
"""

import os
import sys
import argparse

import numpy as np
import torch
import yaml

# Allow running from repo root without installing as a package
sys.path.insert(0, os.path.dirname(__file__))

from training.trainer import GRASPTrainer
from evaluation.metrics import evaluate, run_ablation
from utils.logger import get_logger

logger = get_logger(__name__)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="GRASP: Graph Routing with Adaptive Semantic Partitioning"
    )
    parser.add_argument(
        "--config", type=str, default="configs/electricity.yaml",
        help="Path to YAML config file, e.g. configs/largeST.yaml",
    )
    parser.add_argument(
        "--phase", type=str, default="all",
        choices=["0", "1", "2", "3", "all"],
        help=(
            "Training phase to run: "
            "0=SGD decomposition, 1=Preference calibration (Eq.18-19), "
            "2=Factorized joint training (Eq.21-22), 3=BPA fine-tune (engineering ext), "
            "all=full pipeline"
        ),
    )
    parser.add_argument(
        "--mode", type=str, default="train",
        choices=["train", "eval", "ablation"],
    )
    parser.add_argument(
        "--ablation", type=str, default=None,
        choices=["A1", "A2", "A3", "A4", "A5", "A6"],
        help="Which ablation study to run (requires --mode ablation)",
    )
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Checkpoint path for eval mode or resuming training",
    )
    parser.add_argument(
        "--device", type=str, default='cuda',
        help="Override device: cuda / cpu / cuda:1 etc. Default: auto-detect",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed from config",
    )
    return parser.parse_args()


# ─── Config loading ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    # Resolve _base_ inheritance (simple single-level)
    if "_base_" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("_base_"))
        with open(base_path) as f:
            base_cfg = yaml.safe_load(f)
        base_cfg = _deep_merge(base_cfg, cfg)
        cfg = base_cfg

    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ─── Seed ─────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False  # keep True only for exact repro
    torch.backends.cudnn.benchmark     = False


# ─── Eval helper ──────────────────────────────────────────────────────────────

def _run_eval(trainer, cfg: dict):
    """Load test data and report MAE / RMSE / MAPE."""
    from preprocessing.dataloader import load_dataset, get_dataset_info

    data_dir, _, _ = get_dataset_info(
        cfg["data"]["dataset"],
        base_dir=cfg["data"].get("base_dir", "data"),
    )

    class _Args:
        years         = cfg["data"]["years"]
        seq_len       = cfg["data"]["seq_len"]
        horizon       = cfg["data"]["horizon"]
        input_dim     = cfg["data"]["input_dim"]
        bs            = cfg["data"]["bs"]
        add_time      = cfg["data"].get("add_time", False)
        steps_per_day = cfg["data"].get("steps_per_day", 288)

    loaders, scaler = load_dataset(data_dir, _Args(), logger)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    quick_batches = cfg.get("training", {}).get("eval_quick_batches", None)
    results = evaluate(trainer, loaders["test_loader"], scaler, cfg,
                       quick_batches=quick_batches)
    logger.info(
        f"[TEST] MAE={results['MAE']:.4f} | "
        f"RMSE={results['RMSE']:.4f} | "
        f"MAPE={results['MAPE']:.2f}%"
    )
    if torch.cuda.is_available():
        _dev = torch.device(cfg.get("device", "cuda"))
        alloc = torch.cuda.max_memory_allocated() / 1024**3
        resv  = torch.cuda.max_memory_reserved()  / 1024**3
        total = torch.cuda.get_device_properties(_dev).total_memory / 1024**3
        logger.info(f"  [GPU peak] Eval: allocated={alloc:.2f} GB | reserved={resv:.2f} GB "
                    f"/ {total:.0f} GB ({100*resv/total:.0f}% reserved)")
    return results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # CLI overrides
    if args.device is not None:
        cfg["device"] = args.device
    elif "device" not in cfg or not cfg.get("device"):
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    if args.seed is not None:
        cfg["training"]["seed"] = args.seed

    set_seed(cfg["training"]["seed"])
    logger.info(
        f"GRASP | dataset={cfg['data']['dataset']} | "
        f"mode={args.mode} | phase={args.phase} | "
        f"device={cfg['device']} | seed={cfg['training']['seed']}"
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    if args.mode == "train":
        trainer = GRASPTrainer(cfg)

        # Optionally resume from checkpoint
        if args.ckpt is not None:
            logger.info(f"Resuming from checkpoint: {args.ckpt}")
            trainer.load_checkpoint(args.ckpt)

        phase_map = {
            "0":   [trainer.run_phase0_sgd],
            "1":   [trainer.run_phase1_calibration],
            "2":   [trainer.run_phase2_joint_training],
            "3":   [trainer.run_phase3_bfn],
            "all": [
                trainer.run_phase0_sgd,
                trainer.run_phase1_calibration,
                trainer.run_phase2_joint_training,
                trainer.run_phase3_bfn,
            ],
        }
        for fn in phase_map[args.phase]:
            fn()

        # ── Auto-eval on the best available checkpoint after training ────────
        # Check paper-aligned (phase2) first, then legacy (phase3_final).
        _eval_done = False
        for _ckpt_name in ["grasp_phase2.pt", "grasp_phase3_final.pt"]:
            _final_ckpt = os.path.join(cfg["training"]["checkpoint_dir"], _ckpt_name)
            if os.path.exists(_final_ckpt):
                logger.info(f"Training done — running eval (checkpoint: {_ckpt_name})")
                _run_eval(trainer, cfg)
                _eval_done = True
                break
        if not _eval_done:
            logger.info("No final checkpoint found, skipping auto-eval.")

    # ── Eval ───────────────────────────────────────────────────────────────────
    elif args.mode == "eval":
        assert args.ckpt is not None, "--ckpt is required for --mode eval"
        trainer = GRASPTrainer(cfg)
        trainer.load_checkpoint(args.ckpt)
        _run_eval(trainer, cfg)

    # ── Ablation ───────────────────────────────────────────────────────────────
    elif args.mode == "ablation":
        assert args.ablation is not None, "--ablation is required for --mode ablation"
        run_ablation(args.ablation, cfg)


if __name__ == "__main__":
    main()
