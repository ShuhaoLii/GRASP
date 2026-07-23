"""
training/losses.py
All GRASP loss functions:
  - ℒ_pred   : MAE prediction loss (main)
  - ℒ_SGD    : multi-constraint clustering loss (Stage I)
  - ℒ_diversity: routing diversity regularizer (Stage II)
  - ℒ_flow   : flow conservation (Stage III, optional)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask_val: float = 0.0) -> torch.Tensor:
    """MAE ignoring zero-value entries (missing sensors)."""
    mask = (target != mask_val).float()
    loss = (pred - target).abs() * mask
    return loss.sum() / (mask.sum() + 1e-8)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask_val: float = 0.0) -> torch.Tensor:
    mask = (target != mask_val).float()
    loss = ((pred - target) ** 2) * mask
    return loss.sum() / (mask.sum() + 1e-8)


class PredictionLoss(nn.Module):
    """Standard MAE prediction loss on unnormalized values."""
    def __init__(self, loss_type: str = "mae"):
        super().__init__()
        self.fn = masked_mae if loss_type == "mae" else masked_mse

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.fn(pred, target)


class RoutingDiversityLoss(nn.Module):
    """
    Per-branch diversity regularization (Eq. 16-17).
      ℒ^X_div = ‖(1/K)Σₖ r^X_k - (1/M_X)·𝟏‖²_2 + λ_conf·(1/K)Σₖ H(r^X_k)
      ℒ_div   = ℒ^S_div + ℒ^T_div

    Term 1: push mean routing toward uniform (balanced operator usage)
    Term 2: minimize per-subgraph entropy (each subgraph commits to one operator)
    Together: different subgraphs pick different operators confidently.
    """

    def __init__(self, lambda_conf: float = 0.1):
        super().__init__()
        self.lambda_conf = lambda_conf

    def _branch_loss(self, routing_probs: torch.Tensor) -> torch.Tensor:
        """Compute diversity loss for one branch (S or T). routing_probs: (K, M)."""
        K, M = routing_probs.shape
        mean_routing = routing_probs.mean(dim=0)                      # (M,)
        uniform      = torch.ones(M, device=routing_probs.device) / M
        diversity    = ((mean_routing - uniform) ** 2).sum()          # global balance
        entropy      = -(routing_probs * (routing_probs + 1e-8).log()).sum(dim=-1)
        conf_loss    = entropy.mean()                                  # local confidence
        return diversity + self.lambda_conf * conf_loss

    def forward(
        self,
        routing_probs_S: torch.Tensor,              # (K, M_S)
        routing_probs_T: Optional[torch.Tensor] = None,  # (K, M_T)
    ) -> torch.Tensor:
        """
        Returns ℒ^S_div (+ ℒ^T_div if T probs provided).
        Accepts old single-distribution calls: forward(probs) → backward-compat.
        """
        L_S = self._branch_loss(routing_probs_S)
        if routing_probs_T is not None:
            L_T = self._branch_loss(routing_probs_T)
            return L_S + L_T
        return L_S


class BoundaryLoss(nn.Module):
    """MSE on boundary node predictions specifically."""
    def forward(
        self,
        pred_boundary: torch.Tensor,    # (|Ω|, T_out, C)
        target_boundary: torch.Tensor,
    ) -> torch.Tensor:
        return F.mse_loss(pred_boundary, target_boundary)


class GRASPLoss(nn.Module):
    """
    Unified loss wrapper for each training phase.
    Weights are controlled by config.
    """
    def __init__(self, cfg: dict, phase: int):
        super().__init__()
        self.phase = phase
        self.pred_loss  = PredictionLoss(loss_type="mae")
        self.div_loss   = RoutingDiversityLoss(
            lambda_conf=cfg["router"].get("lambda_conf", 0.1)
        )
        self.bnd_loss   = BoundaryLoss()
        self.lambda_div  = cfg["router"]["lambda_diversity"]
        self.lambda_flow = cfg["bpa"].get("lambda_flow", 0.01)
        self.use_flow    = cfg["bpa"]["flow_conservation"]

    def forward(
        self,
        pred:              torch.Tensor,
        target:            torch.Tensor,
        routing_probs_S:   Optional[torch.Tensor] = None,   # (K, M_S)
        routing_probs_T:   Optional[torch.Tensor] = None,   # (K, M_T)
        pred_boundary:     Optional[torch.Tensor] = None,
        target_boundary:   Optional[torch.Tensor] = None,
        # Legacy single-distribution arg (backward compat)
        routing_probs:     Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        L_pred = self.pred_loss(pred, target)
        losses = {"L_pred": L_pred}
        total  = L_pred

        # Diversity loss (Eq. 16-17): separate S and T branches
        if self.phase == 2:
            r_S = routing_probs_S if routing_probs_S is not None else routing_probs
            r_T = routing_probs_T
            if r_S is not None:
                L_div = self.div_loss(r_S, r_T)
                losses["L_diversity"] = L_div
                total = total + self.lambda_div * L_div

        if self.phase == 3 and pred_boundary is not None:
            L_bnd = self.bnd_loss(pred_boundary, target_boundary)
            losses["L_boundary"] = L_bnd
            total = total + L_bnd

        losses["total"] = total
        return total, losses
