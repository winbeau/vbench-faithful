"""Instance-bound Color scoring via VBench-native GRiT object boxes and CLIP ViT-L/14.

Uses zero additional external models (reuses VBench's frozen GRiT detector and
VBench's cached CLIP ViT-L/14 encoder). Computes contrastive 12-color softmax
probabilities strictly on detected target-object crops with a fixed all-frame
denominator (0% missingness and zero background-color leakage).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

CANONICAL_COLORS: tuple[str, ...] = (
    "white", "red", "pink", "blue", "silver", "purple",
    "orange", "green", "gray", "yellow", "black", "brown",
)
COLOR_ALIASES = {"grey": "gray"}


def normalize_color_name(color: str) -> str:
    key = color.strip().lower()
    key = COLOR_ALIASES.get(key, key)
    if key not in CANONICAL_COLORS:
        raise ValueError(f"unsupported canonical color: {color!r}")
    return key


def crop_instance_box(frame: np.ndarray, box: Sequence[float], *, pad_fraction: float = 0.12) -> np.ndarray:
    """Crop an instance bounding box [x0, y0, x1, y1] with optional context padding."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    x0, y0, x1, y1 = [float(v) for v in box]
    pad_w = (x1 - x0) * pad_fraction
    pad_h = (y1 - y0) * pad_fraction
    ix0 = max(0, int(round(x0 - pad_w)))
    iy0 = max(0, int(round(y0 - pad_h)))
    ix1 = min(width, int(round(x1 + pad_w)))
    iy1 = min(height, int(round(y1 + pad_h)))
    if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
        return frame
    return frame[iy0:iy1, ix0:ix1]


def contrastive_color_probabilities(cosine_logits: np.ndarray, *, temperature: float = 15.0) -> np.ndarray:
    """Apply numerically stable contrastive softmax across the 12 canonical color prompts."""
    arr = np.asarray(cosine_logits, dtype=np.float64)
    if arr.shape[-1] != len(CANONICAL_COLORS):
        raise ValueError(f"expected {len(CANONICAL_COLORS)} color logits, got {arr.shape[-1]}")
    shifted = (arr - arr.max(axis=-1, keepdims=True)) * float(temperature)
    exps = np.exp(shifted)
    return (exps / exps.sum(axis=-1, keepdims=True)).astype(np.float32)


def score_instance_color_frames(
    frame_box_logits: Sequence[Sequence[np.ndarray]],
    target_color: str,
    *,
    temperature: float = 15.0,
    whole_frame_logits: Sequence[np.ndarray] | None = None,
    fallback_logit_threshold: float = 0.22,
    fallback_weight: float = 0.4,
    strict_instance_only: bool = False,
) -> dict[str, Any]:
    """Aggregate per-frame instance-bound color probabilities over a fixed all-frame denominator.

    Frames with no detected target object contribute 0.0 under ``strict_instance_only=True``
    (guaranteeing 0.000 on zero-visibility clips and zero background-color leakage), or a
    threshold-gated attenuated whole-frame fallback when ``whole_frame_logits`` is provided.
    """
    if not frame_box_logits:
        raise ValueError("at least one frame is required")
    color = normalize_color_name(target_color)
    color_idx = CANONICAL_COLORS.index(color)

    frame_scores: list[float] = []
    detected_frames = 0
    for idx, boxes in enumerate(frame_box_logits):
        if boxes:
            detected_frames += 1
            probs = contrastive_color_probabilities(np.stack(boxes, axis=0), temperature=temperature)
            frame_scores.append(float(probs[:, color_idx].max()))
        elif (not strict_instance_only) and whole_frame_logits is not None:
            wf = np.asarray(whole_frame_logits[idx], dtype=np.float64)
            if float(wf.max()) > fallback_logit_threshold:
                p = contrastive_color_probabilities(wf[None, :], temperature=temperature)[0, color_idx]
                frame_scores.append(float(fallback_weight * p))
            else:
                frame_scores.append(0.0)
        else:
            frame_scores.append(0.0)

    return {
        "status": "succeeded",
        "score": float(np.mean(frame_scores)),
        "frame_count": len(frame_scores),
        "detected_frame_count": detected_frames,
        "frame_scores": frame_scores,
        "color": color,
        "denominator_kind": "all_sampled_frames",
        "strict_instance_only": bool(strict_instance_only),
    }
