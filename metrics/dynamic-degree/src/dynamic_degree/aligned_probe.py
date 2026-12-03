"""Scale-aligned motion probe training and train-only 1D monotonic calibration.

Combines Bradley-Terry pairwise ranking, Huber + excess-tail jitter invariance,
still-frame zero anchoring, pan monotonicity, and optional train-only 1D
strictly monotonic affine calibration s = sigmoid(a * z + b) with a > 0
(preserving 100% of pairwise orderings and AUROC).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .anchored_probe import VIEWS, anchored_losses


def aligned_losses(latent, pairs, labels, parent_loss, origin_train_mean, weight=1.0):
    """Mean-aligned loss over the anchored motion views."""
    target = torch.as_tensor(origin_train_mean, dtype=latent.dtype, device=latent.device)
    if target.ndim != 0 or not torch.isfinite(target) or target < 0 or target > 1 or target.requires_grad:
        raise ValueError("one fixed finite TRAIN population mean in [0,1] required")
    if not 0 <= weight:
        raise ValueError("nonnegative mean-supervision weight required")
    total, parts = anchored_losses(latent, pairs, labels, parent_loss)
    mean_loss = (torch.sigmoid(latent[:, 0]).mean() - target).square()
    return total + weight * mean_loss, dict(parts, origin_train_mean=mean_loss)


def aligned_tail_losses(latent, pairs, labels, config):
    """Canonical Dynamic Degree training objective with Bradley-Terry ranking and excess-tail jitter control."""
    if latent.ndim != 2 or latent.shape[1] != len(VIEWS):
        raise ValueError("all eight views required")
    if not torch.all((labels == 0) | (labels == 0.5) | (labels == 1)):
        raise ValueError("invalid motion preference label")

    scores = torch.sigmoid(latent)
    z_diff = latent[pairs[:, 0], 0] - latent[pairs[:, 1], 0]
    s_diff = scores[pairs[:, 0], 0] - scores[pairs[:, 1], 0]
    ordered = labels != 0.5
    if not ordered.any() or ordered.all():
        raise ValueError("ordered and tied supervision required")

    signs = 2.0 * labels[ordered] - 1.0
    bt_rank = F.softplus(-signs * z_diff[ordered]).mean()
    mse_rank = (s_diff[ordered] - config.get("natural_margin", 0.25) * signs).square().mean()
    rank = 0.7 * bt_rank + 0.3 * mse_rank
    ties = s_diff[~ordered].square().mean()

    jitter_err = (scores[:, 1:3] - scores[:, :1]).abs()
    huber_inv = F.smooth_l1_loss(scores[:, 1:3], scores[:, :1].expand_as(scores[:, 1:3]), beta=0.02)
    tail_thresh = float(config.get("tail_threshold", 0.025))
    tail_inv = torch.relu(jitter_err - tail_thresh).square().mean()
    invariance = huber_inv + float(config.get("tail_weight", 8.0)) * tail_inv

    zero = scores[:, [3, 7]].square().mean()
    still_tail = torch.relu(scores[:, [3, 7]] - 0.05).square().mean()
    weak = torch.relu(config.get("weak_pan_margin", 0.08) - (scores[:, 4] - scores[:, 3])).square().mean()
    strong = torch.relu(config.get("strong_pan_margin", 0.12) - (scores[:, 5] - scores[:, 4])).square().mean()
    reversal = torch.relu(config.get("reversal_margin", 0.12) - (scores[:, 6] - scores[:, 3])).square().mean()
    floor = torch.relu(scores[:, 3] - scores[:, 0]).square().mean()

    parts = {
        "natural_ordered": rank,
        "bt_rank": bt_rank,
        "human_ties": ties,
        "native_jitter": invariance,
        "jitter_tail": tail_inv,
        "still_zero": zero,
        "weak_pan": weak,
        "strong_pan": strong,
        "real_reversal": reversal,
        "native_not_below_still": floor,
    }
    total = (
        0.5 * rank
        + 0.5 * ties
        + float(config.get("invariance_weight", 4.0)) * invariance
        + float(config.get("zero_weight", 2.0)) * (zero + 4.0 * still_tail)
        + float(config.get("pan_weight", 1.0)) * (weak + strong + reversal) / 3.0
        + float(config.get("native_floor_weight", 1.0)) * floor
    )
    return total, parts


def fit_monotonic_affine(
    train_logits: torch.Tensor,
    target_mean: float,
    target_std: float | None = None,
    steps: int = 400,
    lr: float = 0.05,
) -> tuple[float, float]:
    """Fit s = sigmoid(a * z + b) with strictly positive a > 0 on training logits only."""
    z = train_logits.detach().float()
    log_a = torch.zeros((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([log_a, b], lr=lr)
    t_mean = float(target_mean)
    for _ in range(steps):
        opt.zero_grad()
        a = torch.exp(log_a).clamp(0.1, 10.0)
        s = torch.sigmoid(a * z + b)
        loss = (s.mean() - t_mean).square()
        if target_std is not None and target_std > 0:
            loss = loss + 0.5 * (s.std(unbiased=False) - float(target_std)).square()
        loss = loss + 1e-4 * (log_a.square() + b.square())
        loss.backward()
        opt.step()
    a_val = float(math.exp(float(log_a.detach().item())))
    b_val = float(b.detach().item())
    return max(0.1, min(10.0, a_val)), b_val


def apply_monotonic_affine(logits: torch.Tensor, a: float, b: float) -> torch.Tensor:
    if a <= 0:
        raise ValueError("monotonic calibration slope must be strictly positive")
    return torch.sigmoid(float(a) * logits + float(b))
