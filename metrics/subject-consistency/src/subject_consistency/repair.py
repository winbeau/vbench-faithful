"""Canonical Subject Consistency repair: tracked soft-feathered isolation + DINO self-attention fallback.

Unifies:
- Class-consistent, centrality- and IoU-tracked primary subject localization.
- Soft-feathered temporal mask stabilization with constant neutral/mean background fill.
- Open-vocabulary VBench-native DINO ViT-B/16 self-attention foreground isolation fallback
  when COCO Mask R-CNN detects fewer than the minimum valid-frame threshold.
- Symmetric local (adjacent) + global (all-pairs) cosine aggregation (100% video coverage).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .subject_evidence import _fill_missing, subject_vectors


@dataclass(frozen=True)
class SubjectRepairDiagnostics:
    num_frames: int
    num_present_frames: int
    num_missing_frames: int
    missing_fraction: float
    cls_weight: float
    adj_weight: float
    missing_policy: str
    fallback_used: bool
    local_score: float
    global_score: float
    score: float
    coverage: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    if inter <= 0.0:
        return 0.0
    return inter / float(np.logical_or(a, b).sum())


def extract_tracked_masks(
    preds: list[dict[str, Any]],
    height: int,
    width: int,
    *,
    score_threshold: float = 0.55,
    min_area_fraction: float = 0.025,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one temporally consistent, class-consistent primary subject track across frames."""
    num_frames = len(preds)
    min_px = height * width * min_area_fraction
    frame_candidates: list[list[dict[str, Any]]] = []

    for pred in preds:
        scores = np.asarray(pred["scores"])
        labels = np.asarray(pred["labels"])
        masks = np.asarray(pred["masks"])
        if masks.ndim == 4:
            masks = masks[:, 0] >= 0.5
        else:
            masks = masks >= 0.5
        cands = []
        for s_i, l_i, m_i in zip(scores, labels, masks):
            area = float(m_i.sum())
            if float(s_i) >= score_threshold and area >= min_px:
                ys, xs = np.where(m_i)
                cy, cx = ys.mean() / height, xs.mean() / width
                centrality = 1.0 - 0.5 * math.hypot(cx - 0.5, cy - 0.5)
                salience = float(s_i) * ((area / (height * width)) ** 0.35) * centrality
                cands.append({"score": float(s_i), "label": int(l_i), "mask": m_i.astype(bool), "salience": salience})
        frame_candidates.append(cands)

    class_salience: dict[int, float] = defaultdict(float)
    for cands in frame_candidates:
        for cand in cands:
            class_salience[cand["label"]] += cand["salience"]

    tracked = np.zeros((num_frames, height, width), dtype=bool)
    valid = np.zeros(num_frames, dtype=bool)
    if not class_salience:
        return tracked, valid

    primary_class = max(class_salience, key=lambda key: class_salience[key])
    prev_mask = None
    for idx, cands in enumerate(frame_candidates):
        same = [c for c in cands if c["label"] == primary_class]
        if not same:
            continue
        if prev_mask is None:
            chosen = max(same, key=lambda c: c["salience"])
        else:
            chosen = max(same, key=lambda c: c["salience"] + 0.6 * mask_iou(c["mask"], prev_mask))
        tracked[idx] = chosen["mask"]
        valid[idx] = True
        prev_mask = chosen["mask"]
    return tracked, valid


def soften_and_stabilize_alpha(
    masks: np.ndarray,
    valid: np.ndarray,
    *,
    dilate_px: int = 13,
    blur_kernel: int = 21,
    temporal_smooth: bool = True,
) -> np.ndarray:
    """Build smooth [0, 1] alpha mattes that suppress binary silhouette jitter while neutralizing background."""
    import cv2

    num_frames, height, width = masks.shape
    alpha = np.zeros((num_frames, height, width), dtype=np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    for t in range(num_frames):
        if not valid[t]:
            continue
        m = masks[t].astype(np.uint8) * 255
        m = cv2.dilate(m, kernel, iterations=1)
        m = cv2.GaussianBlur(m, (blur_kernel, blur_kernel), 0)
        alpha[t] = m.astype(np.float32) / 255.0

    if temporal_smooth and int(valid.sum()) >= 3:
        smoothed = alpha.copy()
        for t in range(num_frames):
            if not valid[t]:
                continue
            neighbors = [alpha[t]]
            if t > 0 and valid[t - 1]:
                neighbors.append(0.5 * alpha[t - 1])
            if t + 1 < num_frames and valid[t + 1]:
                neighbors.append(0.5 * alpha[t + 1])
            smoothed[t] = np.maximum.reduce(neighbors)
        alpha = smoothed
    return alpha


def score_subject_repair(
    isolated_cls: Any,
    isolated_patches: Any | None,
    grid_masks: Any | None,
    instance_present: Any,
    *,
    fallback_cls: Any | None = None,
    cls_weight: float = 1.0,
    adj_weight: float = 0.5,
    missing_policy: str = "fallback_dino_attn",
    min_present_ratio: float = 0.25,
    instance_mode: str = "union",
    attn_blend_weight: float = 0.0,
) -> SubjectRepairDiagnostics:
    """Symmetric local+global subject consistency with explicit foreground fallback.

    - ``isolated_cls``: [T, D] L2-normalized DINO CLS embeddings on background-isolated full-canvas frames.
    - ``fallback_cls``: [T, D] L2-normalized DINO embeddings (from DINO self-attention foreground isolation
      or whole-frame symmetric CLS) used for fallback and optional hybrid blending.
    """
    import torch

    if not 0.0 <= cls_weight <= 1.0:
        raise ValueError("cls_weight must be in [0, 1]")
    if not 0.0 <= adj_weight <= 1.0:
        raise ValueError("adj_weight must be in [0, 1]")
    if not 0.0 <= attn_blend_weight <= 1.0:
        raise ValueError("attn_blend_weight must be in [0, 1]")
    frames = int(isolated_cls.shape[0])
    if frames < 2:
        raise ValueError("Subject Consistency requires at least two frames")

    frame_present = instance_present.to(device=isolated_cls.device, dtype=torch.bool)
    if frame_present.ndim == 2:
        frame_present = frame_present.any(dim=1)

    if isolated_patches is not None and grid_masks is not None and cls_weight < 1.0:
        patch_vecs, coverage_t = subject_vectors(
            isolated_patches, grid_masks, instance_present, mode=instance_mode
        )
        fused = cls_weight * isolated_cls + (1.0 - cls_weight) * patch_vecs
        vectors = torch.nn.functional.normalize(fused, dim=-1, p=2)
        coverage = tuple(float(x) for x in coverage_t.detach().cpu().tolist())
    else:
        vectors = torch.nn.functional.normalize(isolated_cls, dim=-1, p=2)
        coverage = tuple(1.0 if bool(x) else 0.0 for x in frame_present.detach().cpu().tolist())

    present_count = int(frame_present.sum().item())
    min_required = max(2, int(math.ceil(min_present_ratio * frames)))
    fallback_used = False

    def _symmetric_scores(embs: Any, valid_mask: Any, policy: str, used_fb: bool) -> tuple[float, float, float]:
        sim = (embs @ embs.transpose(0, 1)).clamp_min(0.0)
        upper = torch.triu_indices(frames, frames, offset=1, device=sim.device)
        adj_mask = (upper[1] - upper[0]) == 1
        if policy == "exclude" and not used_fb:
            keep = valid_mask[upper[0]] & valid_mask[upper[1]]
            global_vals = sim[upper[0][keep], upper[1][keep]]
            adj_keep = keep & adj_mask
            local_vals = sim[upper[0][adj_keep], upper[1][adj_keep]]
        elif policy == "zero" and not used_fb:
            keep = frame_present[upper[0]] & frame_present[upper[1]]
            vals = torch.where(keep, sim[upper[0], upper[1]], torch.zeros_like(sim[upper[0], upper[1]]))
            global_vals = vals
            local_vals = vals[adj_mask]
        else:
            global_vals = sim[upper[0], upper[1]]
            local_vals = global_vals[adj_mask]
        g_score = float(global_vals.mean().item()) if int(global_vals.numel()) else 0.0
        l_score = float(local_vals.mean().item()) if int(local_vals.numel()) else g_score
        return l_score, g_score, adj_weight * l_score + (1.0 - adj_weight) * g_score

    if present_count < min_required:
        if missing_policy in ("fallback_dino_attn", "fallback_full") and fallback_cls is not None:
            effective = torch.nn.functional.normalize(fallback_cls.to(vectors.device), dim=-1, p=2)
            fallback_used = True
            valid_mask = torch.ones(frames, dtype=torch.bool, device=vectors.device)
        elif present_count >= 2:
            effective, valid_mask = _fill_missing(vectors, frame_present)
        else:
            raise ValueError("fewer than two frames carry subject evidence")
    else:
        if missing_policy in ("fallback_dino_attn", "fallback_full", "carry"):
            effective, valid_mask = _fill_missing(vectors, frame_present)
        elif missing_policy == "exclude":
            effective = vectors
            valid_mask = frame_present
        else:
            effective = vectors
            valid_mask = torch.ones(frames, dtype=torch.bool, device=vectors.device)

    local_score, global_score, final_score = _symmetric_scores(effective, valid_mask, missing_policy, fallback_used)

    if not fallback_used and attn_blend_weight > 0.0 and fallback_cls is not None:
        fb_norm = torch.nn.functional.normalize(fallback_cls.to(vectors.device), dim=-1, p=2)
        fb_local, fb_global, fb_final = _symmetric_scores(fb_norm, torch.ones(frames, dtype=torch.bool, device=vectors.device), "carry", True)
        w = float(attn_blend_weight)
        local_score = (1.0 - w) * local_score + w * fb_local
        global_score = (1.0 - w) * global_score + w * fb_global
        final_score = (1.0 - w) * final_score + w * fb_final

    missing_count = frames - present_count
    return SubjectRepairDiagnostics(
        num_frames=frames,
        num_present_frames=present_count,
        num_missing_frames=missing_count,
        missing_fraction=missing_count / frames,
        cls_weight=float(cls_weight),
        adj_weight=float(adj_weight),
        missing_policy=missing_policy,
        fallback_used=fallback_used,
        local_score=local_score,
        global_score=global_score,
        score=final_score,
        coverage=coverage,
    )
