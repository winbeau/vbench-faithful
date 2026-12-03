"""Contract and behavior tests for the consolidated canonical repair modules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from color.algorithms import color_support, score_frames
from color.instance_clip import CANONICAL_COLORS, contrastive_color_probabilities, score_instance_color_frames
from vbench_audit_models.caption_foreground import normalize_caption
from vbench_audit_models.labels import LabelVocabulary
from vbench_prompts_compile.action_lexicon import retrieve_k400_candidates
from vbench_prompts_compile.experiments import text_key
from vbench_prompts_compile.objects_repair import video_scores as objects_video_scores
from vbench_prompts_compile.records import canonical_entity_name
from vbench_prompts_compile.scoring import score_one


def _make_vocab(tmp_path: Path) -> LabelVocabulary:
    payload = {
        "objects": {
            "car": ["car", "cars", "automobile"],
            "bicycle": ["bicycle", "bicycles", "bike"],
            "scissors": ["scissors"],
            "dog": ["dog", "dogs"],
        },
        "colors": {
            "red": ["red"],
            "blue": ["blue"],
            "green": ["green"],
            "yellow": ["yellow"],
        },
    }
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return LabelVocabulary.from_file(p)


def test_plurale_tantum_preserved():
    assert canonical_entity_name("scissors") == "scissors"
    assert canonical_entity_name("red scissors") == "red scissors"
    assert canonical_entity_name("glasses") == "glasses"
    assert canonical_entity_name("cars") == "car"


def test_objects_confidence_gated_confirms_fast_motion_and_rejects_low_conf_flash():
    frames = [
        [{"label": "car", "box": [0, 0, 10, 10], "score": 0.90}],
        [{"label": "car", "box": [80, 80, 90, 90], "score": 0.30}],
        [{"label": "car", "box": [2, 2, 12, 12], "score": 0.40}],
        [{"label": "car", "box": [2, 2, 12, 12], "score": 0.40}],
    ]
    res = objects_video_scores(["car"], frames, confirmation="confidence_gated", num_frames=4)
    assert res["objects_resolution"]["version"] == "repair"
    assert res["frame_scores"] == [1.0, 0.0, 1.0, 1.0]
    assert res["score"] == pytest.approx(0.75)


def test_color_caption_binding_handles_hyphenated_and_passive_and_rejects_negation(tmp_path):
    vocab = _make_vocab(tmp_path)
    assert color_support("a red-painted car on the street", "red", "car", vocab)["supported"] is True
    assert color_support("the car is painted bright blue", "blue", "car", vocab)["supported"] is True
    assert color_support("the car is not red", "red", "car", vocab)["supported"] is False
    frames = [
        {"status": "succeeded", "binding": {"pairs": [
            {"caption_index": 0, "object_index": 0, "method": "verified_index",
             "object": {"text": "car"}, "caption": {"text": "a red-colored car"}}
        ]}},
        {"status": "succeeded", "binding": {"pairs": []}},
    ]
    scored = score_frames(frames, "car", "red", vocab, variant="repair")
    assert scored["score"] == pytest.approx(0.5)
    assert scored["denominator_kind"] == "all_sampled_frames"


def test_color_instance_clip_strict_and_bg_invariance():
    logits = np.zeros((1, len(CANONICAL_COLORS)), dtype=np.float32)
    red_i = CANONICAL_COLORS.index("red")
    blue_i = CANONICAL_COLORS.index("blue")
    logits[0, red_i] = 0.35
    logits[0, blue_i] = 0.10
    probs = contrastive_color_probabilities(logits, temperature=20.0)
    assert probs[0, red_i] > 0.85 and probs[0, blue_i] < 0.05

    strict = score_instance_color_frames([[logits[0]], []], "red", temperature=20.0, strict_instance_only=True)
    assert strict["status"] == "succeeded"
    assert strict["detected_frame_count"] == 1
    assert 0.4 < strict["score"] < 0.55

    # Zero-visibility clip deterministically scores 0.0 (0% missingness)
    zero_vis = score_instance_color_frames([[], []], "red", temperature=20.0, strict_instance_only=True)
    assert zero_vis["status"] == "succeeded"
    assert zero_vis["score"] == 0.0


def test_action_lexicon_retrieval_and_continuous_prob_scoring():
    labels = ["applauding", "clapping", "jogging", "playing guitar", "cutting watermelon", "drinking beer"]
    top = retrieve_k400_candidates("someone applauding loudly after a show", labels, top_k=3)
    assert "applauding" in top[:2] and "clapping" in top[:2]

    k400_labels = tuple(labels)

    class _Vocab:
        labels = k400_labels
        aliases = {}
        def resolve(self, phrase):
            low = phrase.lower().strip()
            return low if low in k400_labels else None

    row = {"task": "action", "prompt": "a person is jogging", "eligible": True, "official_target": "jogging"}
    ev = {"status": "ok", "top5": [{"label": "jogging", "score": 0.9}], "class_probs": {"jogging": 0.72, "clapping": 0.05}}
    preds = {text_key("action", "a person is jogging"): {"actions": ["jogging"]}}
    out = score_one(row, "Repair-model", ev, preds, _Vocab(), spatial_backend="repair", action_interface="repair", objects_backend="repair")
    assert out["status"] == "ok"
    assert out["score"] == pytest.approx(0.72)


def test_caption_viewpoint_normalization():
    policy = {"viewpoint_prefix_regex": r"^(?:a\s+)?(?:close[- ]up|wide\s+shot)\s+of\s+"}
    assert normalize_caption("A close-up of a brown dog", policy) == "a brown dog"


def test_aligned_monotonic_calibration_preserves_exact_order():
    torch = pytest.importorskip("torch")
    from dynamic_degree.aligned_probe import apply_monotonic_affine, fit_monotonic_affine

    z = torch.linspace(-2.5, 2.5, 40)
    a, b = fit_monotonic_affine(z, target_mean=0.68, steps=300)
    assert a > 0
    s = apply_monotonic_affine(z, a, b)
    assert abs(float(s.mean()) - 0.68) < 0.03
    assert torch.all(s[1:] > s[:-1])


def test_subject_repair_fallback_and_symmetry():
    torch = pytest.importorskip("torch")
    from subject_consistency.repair import score_subject_repair

    cls_iso = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    fb_cls = torch.nn.functional.normalize(torch.ones(8, 16), dim=-1)
    present_none = torch.zeros(8, dtype=torch.bool)
    diag = score_subject_repair(cls_iso, None, None, present_none, fallback_cls=fb_cls, missing_policy="fallback_dino_attn")
    assert diag.fallback_used is True
    assert diag.score == pytest.approx(1.0, abs=1e-5)

    present_all = torch.ones(8, dtype=torch.bool)
    diag_iso = score_subject_repair(cls_iso, None, None, present_all, fallback_cls=fb_cls, missing_policy="fallback_dino_attn")
    assert diag_iso.fallback_used is False
    assert 0.0 <= diag_iso.score <= 1.0
