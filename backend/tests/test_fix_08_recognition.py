"""Fix 08 recognition tests (value contract, symbol evidence, trace, builder).

Run (CPU only, direct script — not pytest):
    .venv\\Scripts\\python.exe backend\\tests\\test_fix_08_recognition.py

Fail-before baselines are recorded in each test docstring.  These tests do not
relax any Fix 07/08 gate and never turn a source label into ground truth: the
review manifest must stay pending and predictions/OCR/file names are only
evidence, never label rewrites.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.services.sign_symbol_refiner import (  # noqa: E402
    distinguish_p130_p131a_evidence,
)
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402

VAL_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v2" / "val" / "images"
CLEAN_ROOT = PROJECT / "preprocessing_output" / "clean_det_v2"
FIX08_DIR = PROJECT / "preprocessing_output" / "fix_08" / "20261216_fix08_recognition"
MANIFEST_PATH = FIX08_DIR / "review_queue_manifest.json"
OFFICIAL_1424 = PROJECT / "preprocessing_output" / "official82" / "val" / "images" / "1424.jpg"
QCVN = BACKEND / "app" / "assets" / "qcvn"
VALUE_REVIEW_REASONS = TrafficSignVisionEngine.VALUE_REVIEW_REASONS

_ENGINE: TrafficSignVisionEngine | None = None
_CASE_RESULTS: dict[str, dict] = {}


def _engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    return _ENGINE


def _finalize(payload: dict) -> dict:
    return TrafficSignVisionEngine._finalize_detection_payload(copy.deepcopy(payload))


def _case_result(name: str) -> dict:
    if name not in _CASE_RESULTS:
        image = cv2.imread(str(VAL_IMAGES / f"{name}.jpg"))
        assert image is not None, name
        _CASE_RESULTS[name] = _engine().process_frame(image, dict(UPLOAD_PARAMS))
    return _CASE_RESULTS[name]


def _family_dets(detections: list[dict], base: str = "P.127") -> list[dict]:
    return [
        det for det in detections
        if det.get("code") == base or str(det.get("code") or "").startswith(base + "-")
    ]


def _value_family_dets(detections: list[dict]) -> list[dict]:
    out = []
    for det in detections:
        code = str(det.get("code") or "")
        if TrafficSignVisionEngine._is_value_like(code):
            out.append(det)
    return out


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _load_qcvn(code: str) -> np.ndarray:
    path = QCVN / f"{code}.png"
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, path
    return image


def _iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. Final payload contract
# ---------------------------------------------------------------------------


def test_finalize_value_contract_and_idempotence() -> None:
    """Fail-before: code prior kept a stale digit_template source/1.0 score and
    looked like an independent value; specific missing values could be verified
    without a readable value; generic P.127 showed the number-50 template; no
    value_confirmed flag existed for the UI/voice gate."""
    specific_missing = {
        "code": "P.127-80", "verified": True, "needs_review": False, "board": False,
        "value_text": "", "value": "", "value_source": "digit_template",
        "value_confidence": 1.0, "has_template": True,
        "template_data_url": "data:image/png;base64,AAAA", "confidence": 0.9,
    }
    out = _finalize(specific_missing)
    assert out["value_text"] == "80 km/h", out
    assert out["value_source"] == "code", out
    assert out["value_confidence"] == 0.0, out
    assert out["value_evidence"]["derived_from_code"] is True, out
    assert out["value_evidence"]["independent"] is False, out
    assert out["value_evidence"]["value"] == "80", out
    assert out["value_confirmed"] is False, out
    assert out["verified"] is True and out["needs_review"] is False, out
    again = _finalize(out)
    assert again == out, "finalize must be idempotent"

    conflict = {
        "code": "P.127-80", "verified": True, "needs_review": False, "board": False,
        "value_text": "50 km/h", "value": "50", "value_unit": "km/h",
        "value_source": "ocr", "value_confidence": 0.9, "has_template": True,
        "template_data_url": "data:image/png;base64,AAAA", "confidence": 0.9,
    }
    out = _finalize(conflict)
    assert out["review_reason"] == "value_conflict", out
    assert out["verified"] is False and out["needs_review"] is True, out
    assert out["has_template"] is False and not out["template_data_url"], out
    assert out["value_confirmed"] is False, out
    assert _finalize(out) == out, "conflict payload must be idempotent"

    specific_ok = {
        "code": "P.127-80", "verified": True, "needs_review": False, "board": False,
        "value_text": "80 km/h", "value": "80", "value_unit": "km/h",
        "value_source": "classifier_value", "value_confidence": 0.97,
        "has_template": True, "template_data_url": "data:image/png;base64,AAAA",
        "confidence": 0.95,
        "value_evidence": {
            "source": "classifier_value", "confidence": 0.97,
            "independent": True, "conflict": False,
            "derived_from_code": False, "missing": False,
        },
    }
    out = _finalize(specific_ok)
    assert out["value_confirmed"] is True, out
    assert out["verified"] is True and out["needs_review"] is False, out

    generic_missing = {
        "code": "P.127", "verified": True, "needs_review": False, "board": False,
        "value_text": "", "value": "", "value_source": "", "has_template": True,
        "template_data_url": "data:image/png;base64,AAAA", "confidence": 0.9,
    }
    out = _finalize(generic_missing)
    assert out["review_reason"] == "value_missing", out
    assert out["verified"] is False and out["needs_review"] is True, out
    assert out["has_template"] is False and not out["template_data_url"], out
    assert out["value_confirmed"] is False, out

    generic_ok = {
        "code": "P.127", "verified": True, "needs_review": False, "board": False,
        "value_text": "60 km/h", "value": "60", "value_unit": "km/h",
        "value_source": "ocr", "value_confidence": 0.8, "has_template": True,
        "template_data_url": "data:image/png;base64,AAAA", "confidence": 0.9,
        "value_evidence": {
            "source": "ocr", "confidence": 0.8, "independent": True,
            "conflict": False, "missing": False,
        },
    }
    out = _finalize(generic_ok)
    assert out["value_confirmed"] is True, out
    assert out["has_template"] is False, "generic P.127 template must stay hidden"

    board = {
        "code": "P.127-80", "verified": True, "needs_review": False, "board": True,
        "value_text": "80 km/h", "value": "80", "value_unit": "km/h",
        "value_source": "classifier_value", "value_confidence": 0.99,
        "has_template": True, "template_data_url": "data:image/png;base64,AAAA",
        "value_evidence": {"source": "classifier_value", "confidence": 0.99,
                           "independent": True, "conflict": False},
    }
    out = _finalize(board)
    assert out["verified"] is False, out
    assert out["value_confirmed"] is False, out

    symbol = {
        "code": "P.130", "verified": True, "needs_review": True,
        "review_reason": "symbol_conflict_p130_p131a", "board": False,
        "has_template": True, "template_data_url": "data:image/png;base64,AAAA",
        "confidence": 0.99,
    }
    out = _finalize(symbol)
    assert out["verified"] is False and out["needs_review"] is True, out
    assert out["review_reason"] == "symbol_conflict_p130_p131a", out
    assert out["has_template"] is True, "symbol-only template may stay visible in review"
    assert out.get("value_confirmed") is not True, out

    # Merge ordering: a high-confidence conflict payload must never outrank a
    # verified payload for the same box.
    a = copy.deepcopy(conflict)
    a.update({"confidence": 0.99, "bbox_px": [10, 10, 100, 100], "_proposal_id": 1})
    b = copy.deepcopy(specific_ok)
    b.update({"confidence": 0.60, "bbox_px": [12, 12, 102, 102], "_proposal_id": 2})
    kept = TrafficSignVisionEngine._merge_detections([a, b])
    assert len(kept) == 1, kept
    assert kept[0]["value_text"] == "80 km/h" and kept[0]["verified"] is True, kept
    assert kept[0]["value_confirmed"] is True, kept
    print("  [OK] value prior/conflict/missing/generic/board/symbol contract + merge order + idempotence")


# ---------------------------------------------------------------------------
# 2. Known real cases and double-value image
# ---------------------------------------------------------------------------


def test_known_value_cases_3461_3468_3597_4280_4361_4122() -> None:
    """Fail-before: 3461 verified the wrong 40; 3468/3597 verified a generic
    P.127 with an empty value; 4280/4361 leaked a weak 50 as verified; and a
    single image with two correct values was not regression-covered.  The
    checks below use source labels only as acceptance, never as predictions."""
    gt = {
        "3461": {"P.127-50"},
        "3468": {"P.127-50"},
        "3597": {"P.127-50"},
        "4280": {"P.127-100", "P.127-50"},
        "4361": {"P.127-120", "P.127-80", "P.127-50", "P.127-30"},
        "4122": {"P.127-30", "P.127-50"},
    }
    expected = {
        "3461": {"code": "P.127-40", "review": "value_conflict"},
        "3468": {"code": "P.127", "review": "value_missing"},
        "3597": {"code": "P.127-50", "review": "value_conflict"},
    }
    for name, exp in expected.items():
        dets = _family_dets(_case_result(name)["detections"])
        assert len(dets) == 1, (name, dets)
        det = dets[0]
        assert det["code"] == exp["code"], (name, det)
        assert det["review_reason"] == exp["review"], (name, det)
        assert det["verified"] is False and det["needs_review"] is True, (name, det)
        assert det["value_confirmed"] is False, (name, det)
        assert det["has_template"] is False and not det.get("template_data_url"), (name, det)

    for name in ("4280", "4361"):
        family = _family_dets(_case_result(name)["detections"])
        verified = [d for d in family if d["verified"]]
        review = [d for d in family if d["needs_review"]]
        assert len(verified) == 1, (name, family)
        assert len(review) == 1, (name, family)
        assert verified[0]["code"] in gt[name], (name, verified)
        assert verified[0]["value_confirmed"] is True, (name, verified)
        assert verified[0]["value_text"] == f"{verified[0]['code'].split('-', 1)[1]} km/h", verified
        assert review[0]["code"] == "P.127-50", (name, review)
        assert review[0]["value_confirmed"] is False, (name, review)

    assert _case_result("4280")["detections"] and any(
        d["code"] == "P.127-100" and d["verified"] and d["value_confirmed"]
        for d in _family_dets(_case_result("4280")["detections"])
    )
    assert any(
        d["code"] == "P.127-80" and d["verified"] and d["value_confirmed"]
        for d in _family_dets(_case_result("4361")["detections"])
    )

    double = _family_dets(_case_result("4122")["detections"])
    assert {d["code"] for d in double} == {"P.127-30", "P.127-50"}, double
    assert len(double) == 2, double
    assert all(d["verified"] and d["value_confirmed"] for d in double), double
    assert {d["value_text"] for d in double} == {"30 km/h", "50 km/h"}, double
    assert _iou(double[0]["bbox_px"], double[1]["bbox_px"]) < 0.5, double

    # Global invariants across every value-family detection in these cases.
    for name, result in _CASE_RESULTS.items():
        for det in _value_family_dets(result["detections"]):
            code = det["code"]
            if det.get("value_confirmed"):
                assert det["verified"] is True and not det["needs_review"], (name, det)
                assert det.get("value_source") not in ("", "code"), (name, det)
                assert det.get("value_evidence", {}).get("independent") is not False, (name, det)
            if det.get("review_reason") in VALUE_REVIEW_REASONS:
                assert det["verified"] is False and det["needs_review"] is True, (name, det)
            if det["verified"]:
                assert code in gt[name], (name, code, gt[name])
                assert det.get("value_text"), (name, det)
            if det["review_reason"] in (
                "value_missing", "value_conflict", "value_evidence_insufficient"
            ):
                assert det["has_template"] is False, (name, det)
                assert not det.get("template_data_url"), (name, det)
    print("  [OK] 3461/3468/3597 review-only; 4280/4361 one verified value each; 4122 two distinct confirmed values")


# ---------------------------------------------------------------------------
# 3. P.130 / P.131a evidence
# ---------------------------------------------------------------------------


def _variants(base: np.ndarray) -> dict[str, np.ndarray]:
    h, w = base.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 18.0, 1.0)
    occluded = base.copy()
    occluded[0:int(h * 0.45), 0:int(w * 0.45)] = 255
    return {
        "orig": base,
        "small": cv2.resize(base, (40, 40), interpolation=cv2.INTER_AREA),
        "dark": np.clip(base.astype(np.float32) * 0.42, 0, 255).astype(np.uint8),
        "blur": cv2.GaussianBlur(base, (7, 7), 0),
        "rot18": cv2.warpAffine(base, matrix, (w, h), borderValue=(255, 255, 255)),
        "occluded": occluded,
    }


def test_symbol_evidence_p130_vs_p131a_not_flipped() -> None:
    """Fail-before: YOLO P.131a was silently overwritten to verified P.130
    (7793/7798) while a real P.130 could be swapped by a weak classifier.  The
    evidence probe must separate one slash from two crossing slashes even when
    dark/tilted/blurred/occluded/adjacent, and stay inconclusive when evidence
    is insufficient (engine then reviews instead of verifying)."""
    p130 = _load_qcvn("P.130")
    p131a = _load_qcvn("P.131a")
    for name, image in _variants(p130).items():
        code, score = distinguish_p130_p131a_evidence(image)
        assert code == "P.130" and score >= 0.55, (name, code, score)
    for name, image in _variants(p131a).items():
        code, score = distinguish_p130_p131a_evidence(image)
        assert code == "P.131a" and score >= 0.55, (name, code, score)

    # Adjacent sign intruding at the crop edge (10..30% of the width) must not
    # flip the dominant sign; a 50/50 two-sign canvas is not a single ROI.
    size = 256
    p130_big = cv2.resize(p130, (size, size), interpolation=cv2.INTER_CUBIC)
    p131_big = cv2.resize(p131a, (size, size), interpolation=cv2.INTER_CUBIC)
    for frac in (0.10, 0.15, 0.20, 0.30):
        left = p130_big.copy()
        x = int((1.0 - frac) * size)
        left[:, x:] = cv2.resize(p131_big, (size - x, size), interpolation=cv2.INTER_AREA)
        code, score = distinguish_p130_p131a_evidence(left)
        assert code == "P.130" and score >= 0.55, ("p130_intrude", frac, code, score)

        right = p131_big.copy()
        right[:, x:] = cv2.resize(p130_big, (size - x, size), interpolation=cv2.INTER_AREA)
        code, score = distinguish_p130_p131a_evidence(right)
        assert code == "P.131a" and score >= 0.55, ("p131_intrude", frac, code, score)

    assert distinguish_p130_p131a_evidence(np.full((64, 64, 3), 255, np.uint8)) == (None, 0.0)
    assert distinguish_p130_p131a_evidence(np.full((64, 64, 3), 10, np.uint8)) == (None, 0.0)

    # Real val images: true P.130 stays verified; lower P.131a stays review.
    for name in ("7793", "7798"):
        dets = [d for d in _case_result(name)["detections"] if d["code"] in ("P.130", "P.131a")]
        p130_dets = [d for d in dets if d["code"] == "P.130"]
        p131_dets = [d for d in dets if d["code"] == "P.131a"]
        assert p130_dets and all(d["verified"] and not d["needs_review"] for d in p130_dets), (name, dets)
        assert p131_dets and all(
            not d["verified"] and d["needs_review"] and d["review_reason"] == "classifier_disagrees"
            for d in p131_dets
        ), (name, dets)
    print("  [OK] P.130/P.131a evidence stable across dark/tilt/blur/occlusion/adjacency; 7793/7798 not flipped")


# ---------------------------------------------------------------------------
# 4. Crop-mode trace parity
# ---------------------------------------------------------------------------


def test_raw_classifier_crop_mode_trace_matches_actual_input() -> None:
    """Fail-before: default proposals logged ``exact_only`` even though
    ``raw_classifier_crop`` was None and the context-padded crop was passed to
    ``_classify_257``.  This test captures the actual array and compares its
    shape+SHA with the debug trace, and requires the true default mode."""
    assert TrafficSignVisionEngine._actual_raw_classifier_crop_mode(
        raw_crop_created=False, raw_crop_mode="", fallback=False
    ) == "context_pad_default"
    assert TrafficSignVisionEngine._actual_raw_classifier_crop_mode(
        raw_crop_created=False, raw_crop_mode="small_raw_pad", fallback=True
    ) == "fallback_context_pad"
    assert TrafficSignVisionEngine._actual_raw_classifier_crop_mode(
        raw_crop_created=True, raw_crop_mode="relative_classifier_crop", fallback=False
    ) == "relative_classifier_crop"

    image = cv2.imread(str(OFFICIAL_1424))
    assert image is not None
    captured: list[dict] = []
    original = TrafficSignVisionEngine._classify_257

    def wrapped(self, crop):
        captured.append({
            "shape_hw": [int(crop.shape[0]), int(crop.shape[1])],
            "sha256": _array_sha(crop),
        })
        return original(self, crop)

    TrafficSignVisionEngine._classify_257 = wrapped
    try:
        result = _engine().process_frame(
            image, {**UPLOAD_PARAMS, "debug": True, "debug_images": False}
        )
    finally:
        TrafficSignVisionEngine._classify_257 = original

    by_sha = {item["sha256"]: item for item in captured}
    entries = (
        list((result.get("debug") or {}).get("yolo_proposals") or [])
        + list((result.get("debug") or {}).get("fallback_proposals") or [])
    )
    analysis = [e for e in entries if e.get("analysis")]
    checked = 0
    defaults = 0
    for entry in analysis:
        raw = entry.get("raw_classifier_input") or {}
        if not raw:
            continue
        sha = str(raw.get("sha256") or "")
        assert sha in by_sha, (entry.get("det_bbox"), raw)
        cap = by_sha[sha]
        assert raw.get("shape_hw") == cap["shape_hw"], (entry.get("det_bbox"), raw, cap)
        assert raw.get("context_crop_shape_hw") == raw.get("shape_hw"), (entry.get("det_bbox"), raw)
        box = raw.get("box") or []
        assert len(box) == 4, (entry.get("det_bbox"), raw)
        assert [int(box[2]) - int(box[0]), int(box[3]) - int(box[1])] == [
            int(raw["shape_hw"][1]), int(raw["shape_hw"][0])
        ], (entry.get("det_bbox"), raw)
        exact = raw.get("exact_roi_box") or []
        if len(exact) == 4:
            assert box[0] <= exact[0] and box[1] <= exact[1], (entry.get("det_bbox"), raw)
            assert box[2] >= exact[2] and box[3] >= exact[3], (entry.get("det_bbox"), raw)
        mode = raw.get("mode")
        requested = entry.get("raw_classifier_crop_mode_requested")
        assert mode in ("context_pad_default", "fallback_context_pad"), (entry.get("det_bbox"), raw)
        assert requested == "exact_only", (entry.get("det_bbox"), requested)
        if mode == "context_pad_default":
            defaults += 1
        checked += 1
    assert checked >= 6, f"expected several traced proposals, got {checked}"
    assert defaults >= 1, "default preset must record context_pad_default"
    assert any(
        (e.get("raw_classifier_input") or {}).get("mode") == "context_pad_default"
        for e in analysis
    )
    print(f"  [OK] {checked} crop-mode traces match captured shape+SHA; default records context_pad_default")


# ---------------------------------------------------------------------------
# 5. Builder sampling, dedup, conflict guard and provenance
# ---------------------------------------------------------------------------


def _draw_family_template(text: str | None) -> np.ndarray:
    image = np.full((256, 256, 3), 245, np.uint8)
    cv2.circle(image, (128, 128), 110, (40, 40, 205), 14, cv2.LINE_AA)
    if text:
        cv2.putText(image, text, (52, 170), cv2.FONT_HERSHEY_SIMPLEX,
                    3.2, (0, 0, 0), 10, cv2.LINE_AA)
    return image


def _value_template() -> np.ndarray:
    image = np.full((256, 256, 3), 235, np.uint8)
    cv2.circle(image, (128, 128), 108, (210, 130, 35), -1, cv2.LINE_AA)
    cv2.circle(image, (128, 128), 70, (245, 245, 245), -1, cv2.LINE_AA)
    return image


def test_builder_stratified_sampling_conflict_guard_and_provenance() -> None:
    """Fail-before: real crops were taken by sorted filename until a per-class
    quota filled, generic P.127 (showing 50) and P.127-50 were emitted as two
    different answers, and no per-crop provenance existed.  The builder must
    stratify by source/size/condition/cluster with a fixed seed, keep val
    separate, and neutralize family templates that render a concrete value."""
    from scripts._impl import build_qcvn257_cls as builder

    assert builder.PROVENANCE_SCHEMA == "fix08.builder_crop_provenance.v1"
    candidates = []
    for source in ("clean", "external"):
        for size_bin in ("8-12", "30+"):
            for condition in ("normal", "dark"):
                for cluster in ("c1", "c2"):
                    for i in range(3):
                        candidates.append({
                            "source": source,
                            "size_bin": size_bin,
                            "condition": condition,
                            "cluster_id": cluster,
                            "image": f"{source}_{size_bin}_{condition}_{cluster}_{i}.jpg",
                            "box_px": [i, i, i + 10, i + 10],
                        })
    key = lambda c: (c["source"], c["size_bin"], c["condition"])  # noqa: E731
    selected = builder._stratified_select(candidates, 12, 7, key)
    assert len(selected) == 12, len(selected)
    assert selected == builder._stratified_select(candidates, 12, 7, key), "seed must be deterministic"
    assert {key(c) for c in selected} == {key(c) for c in candidates}, "all strata must be represented"
    all_selected = builder._stratified_select(candidates, None, 7, key)
    assert len(all_selected) == len(candidates)

    # Filename order must not fill the quota from one cluster.
    clustered = [
        {"source": "clean", "size_bin": "8-12", "condition": "normal",
         "cluster_id": "a", "image": f"a{i}.jpg"}
        for i in range(8)
    ] + [
        {"source": "clean", "size_bin": "8-12", "condition": "normal",
         "cluster_id": "b", "image": f"b{i}.jpg"}
        for i in range(2)
    ]
    picked = builder._stratified_select(clustered, 4, 11, key)
    counts: dict[str, int] = {}
    for cand in picked:
        counts[cand["cluster_id"]] = counts.get(cand["cluster_id"], 0) + 1
    assert counts == {"a": 2, "b": 2}, counts

    # Conflict guard: every family template that renders a value-class number
    # must be blocked even with a different SHA, and replaced by a neutral one.
    families = {
        "P.127": ("P.127-60", "60"),
        "P.115": ("P.115-3t", "3"),
        "P.116": ("P.116-5t", "5"),
        "P.117": ("P.117-3.3m", "3.3"),
        "P.118": ("P.118-3.5m", "3.5"),
        "R.306": ("R.306-60", "60"),
    }
    for family, (value_code, number_text) in families.items():
        family_image = _draw_family_template(number_text)
        value_image = _value_template()
        family_sha = _array_sha(family_image)
        value_sha = _array_sha(value_image)
        assert family_sha != value_sha

        def ocr_fn(img, _sha=family_sha, _text=number_text):
            return _text if _array_sha(img) == _sha else ""

        guarded, conflict, neutralized = builder.apply_content_conflict_guard(
            {family: [family_image], value_code: [value_image]}, ocr_fn=ocr_fn
        )
        assert family in conflict["blocked_family_variants"], (family, conflict)
        assert neutralized.get(family, 0) >= 1, (family, neutralized)
        assert all(_array_sha(v) != family_sha for v in guarded[family]), family
        assert any(builder.template_content_numbers(ocr_fn(v)) == set() for v in guarded[family]), family
        assert [_array_sha(v) for v in guarded[value_code]] == [value_sha], family
        assert any(
            item.get("family_code") == family and "ocr_content" in str(item.get("type"))
            for item in conflict["content_conflicts"]
        ), (family, conflict["content_conflicts"])

    # Val/train duplicates and class conflicts are removed before augmentation.
    crop_a = np.zeros((10, 10, 3), np.uint8)
    crop_b = np.ones((10, 10, 3), np.uint8)
    crop_c = np.full((10, 10, 3), 7, np.uint8)
    train = {
        "P.127-50": [
            {"crop": crop_a, "provenance": {"code": "P.127-50"}},
            {"crop": crop_b, "provenance": {"code": "P.127-50"}},
            {"crop": crop_b, "provenance": {"code": "P.127-50"}},
        ],
        "P.130": [{"crop": crop_c, "provenance": {"code": "P.130"}}],
    }
    val = {
        "P.127-50": [{"crop": crop_a, "provenance": {"code": "P.127-50"}}],
        "P.130": [{"crop": crop_c, "provenance": {"code": "P.130"}}],
    }
    stats = builder.deduplicate_crop_records(train, val)
    assert stats["conflicts"] >= 2, stats
    assert stats["duplicates"] >= 1, stats
    assert len(train["P.127-50"]) == 1, train
    assert len(val["P.127-50"]) == 1, val
    assert all(rec["crop"] is not crop_a for rec in train["P.127-50"])

    summary = builder._cluster_check_summary(
        {"P.127-50": [{"crop": crop_b, "provenance": {"cluster_id": "c1"}},
                      {"crop": crop_b, "provenance": {"cluster_id": "c2"}}]},
        {"P.127-50": [{"crop": crop_c, "provenance": {"cluster_id": "c1"}}]},
        [{"provenance": {"cluster_id": "bg1"}}],
        [],
        stats,
    )
    assert summary["train_unique_clusters"] == 2, summary
    assert summary["train_val_cluster_overlap_count"] == 1, summary
    assert summary["duplicate_crop_stats"] == stats, summary

    # compose(return_meta=True) records geometry and never flips.
    sign = _draw_family_template(None)
    mask = np.zeros(sign.shape[:2], np.uint8)
    cv2.circle(mask, (128, 128), 110, 255, -1)
    background = np.dstack([
        np.tile(np.linspace(40, 180, 224, dtype=np.uint8), (224, 1)),
        np.tile(np.linspace(80, 200, 224, dtype=np.uint8), (224, 1)),
        np.tile(np.linspace(120, 220, 224, dtype=np.uint8), (224, 1)),
    ])
    composed, meta = builder.compose(
        sign, mask, background, random.Random(3), numeric=True, return_meta=True
    )
    assert composed.shape == (224, 224, 3) and composed.dtype == np.uint8, composed.shape
    assert meta["horizontal_flip"] is False and meta["vertical_flip"] is False, meta
    for key_name in (
        "background_source_kind", "sign_box_px", "perspective",
        "rotation_deg", "horizontal_flip", "vertical_flip",
    ):
        assert key_name in meta, (key_name, meta)
    x1, y1, x2, y2 = meta["sign_box_px"]
    assert 0 <= x1 < x2 <= 224 and 0 <= y1 < y2 <= 224, meta
    assert builder.compose(sign, mask, background, random.Random(4)).shape == (224, 224, 3)
    sensitive = set(builder.horizontal_flip_sensitive_codes())
    assert {"W.201a", "W.202b", "P.123a", "R.301a"} <= sensitive, sorted(sensitive)[:5]
    print("  [OK] stratified seed/cluster sampling, family conflict guard, val dedup, compose provenance, no flips")


# ---------------------------------------------------------------------------
# 6. Review manifest: 91 items, labels/boxes/SHA, no auto-decision
# ---------------------------------------------------------------------------


def test_review_queue_manifest_91_items_pending_and_consistent() -> None:
    """Fail-before: review items were not accompanied by a reproducible
    manifest; speed ID 41 (80) and ID 57 (10) were at risk of being described
    as 60/40, 3707 was counted correct thanks to a wrong label, and surplus
    boxes had no auditable category.  This test re-checks all 91 items."""
    assert MANIFEST_PATH.is_file(), MANIFEST_PATH
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "fix08.review_manifest.v1", manifest.get("schema_version")
    items = manifest["items"]
    assert len(items) == 91, len(items)
    summary = manifest["summary"]
    assert summary["total"] == 91
    assert summary["validation_error_count"] == 0, summary["validation_errors"]
    assert summary["linked_v8_total"] == 24
    assert summary["linked_v8_checked"] == 24
    assert summary["linked_v8_byte_matches"] == 24
    assert summary["by_proposed_category"] == {
        "missing_gt_candidate": 23,
        "true_wrong_prediction": 17,
        "unconfirmed_code": 3,
        "wrong_value_label": 48,
    }, summary["by_proposed_category"]
    assert summary["by_proposed_subtype"] == {
        "matcher_erased_value": 1,
        "missing_value": 6,
        "speed_80_vs_60": 47,
        "symbol_p130_vs_p131a": 9,
        "value_conflict": 1,
        "value_label": 1,
        "verified_surplus_box": 23,
    }, summary["by_proposed_subtype"]
    assert summary["by_split"] == {"train": 23, "val": 68}, summary["by_split"]
    assert summary["by_decision"] == {"pending": 91}, summary["by_decision"]

    names = _engine().yolo_model.names
    mapping: dict[int, str] = {}
    keys = set()
    linked_checked = 0
    for item in items:
        assert item["decision"] == "pending", item
        assert item["review"] == "pending", item
        assert item["decision_evidence"] == "", item
        assert item["requires_human_approval"] is True, item
        assert item["validation_errors"] == [], item
        assert item["manifest_key"] not in keys, item["manifest_key"]
        keys.add(item["manifest_key"])
        for check in (
            "image_exists", "label_exists", "sha256_matches", "gt_index_valid",
            "gt_box_matches", "gt_code_matches",
        ):
            assert item["checks"][check] is True, (item["manifest_key"], check, item["checks"])

        split, image_name = item["split"], item["image"]
        image_path = CLEAN_ROOT / split / "images" / image_name
        label_path = CLEAN_ROOT / split / "labels" / (Path(image_name).stem + ".txt")
        assert image_path.is_file() and label_path.is_file(), item["manifest_key"]
        raw = image_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"], item["manifest_key"]
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None, item["manifest_key"]
        h, w = image.shape[:2]
        lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gt_index = item["gt_index"]
        if gt_index is None:
            assert item["gt_bbox"] is None and item["proposed_category"] == "missing_gt_candidate", item
            assert item["label"] == "Không khớp GT", item
            assert item.get("serving_bbox"), item
            continue
        assert 0 <= int(gt_index) < len(lines), (item["manifest_key"], gt_index, len(lines))
        parts = lines[int(gt_index)].split()
        assert len(parts) == 5, (item["manifest_key"], lines[int(gt_index)])
        cls_id = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        rebuilt = [
            (cx - bw / 2.0) * w, (cy - bh / 2.0) * h,
            (cx + bw / 2.0) * w, (cy + bh / 2.0) * h,
        ]
        assert max(abs(rebuilt[i] - float(item["gt_bbox"][i])) for i in range(4)) <= 0.01, item
        assert cls_id == int(item["checks"]["gt_label_class_id"]), item
        resolved = resolve_yolo_label(names[cls_id]) if cls_id < len(names) else None
        assert resolved is not None, (item["manifest_key"], cls_id, names.get(cls_id))
        assert resolved["code"] == item["checks"]["gt_label_code"], (item["manifest_key"], resolved)
        previous = mapping.setdefault(cls_id, item["checks"]["gt_label_code"])
        assert previous == item["checks"]["gt_label_code"], (cls_id, previous, item)
        assert item["label"] == item["checks"]["gt_label_code"], item

        linked = item.get("linked_v8")
        check = item.get("linked_v8_check") or {}
        if linked:
            assert check.get("present") is True and check.get("checked") is True, item
            assert check.get("byte_match") is True, item
            assert check.get("linked_name") == linked, item
            linked_path = PROJECT / check["path"]
            assert linked_path.is_file(), linked_path
            linked_sha = _sha256_file(linked_path)
            assert linked_sha == check["sha256"] == check["rebuilt_sha256"], item
            linked_checked += 1
        else:
            assert check.get("present") is False, item
    assert linked_checked == 24, linked_checked

    # Speed class mapping must not be swapped (ID 41=80, ID 57=10, 39=50).
    assert resolve_yolo_label(names[41])["code"] == "P.127-80"
    assert resolve_yolo_label(names[57])["code"] == "P.127-10"
    assert resolve_yolo_label(names[39])["code"] == "P.127-50"
    by_image = {item["image"]: item for item in items}
    item_4393 = by_image["4393.jpg"]
    assert item_4393["checks"]["gt_label_code"] == "P.127-10", item_4393
    assert item_4393["checks"]["gt_label_class_id"] == 57, item_4393
    assert item_4393["serving"] == "P.127-40", item_4393
    assert item_4393["decision"] == "pending", item_4393
    item_3707 = by_image["3707.jpg"]
    assert item_3707["checks"]["gt_label_code"] == "P.127-80", item_3707
    assert item_3707["linked_v8_check"]["byte_match"] is True, item_3707
    assert item_3707["proposed_subtype"] == "speed_80_vs_60", item_3707
    assert item_3707["decision"] == "pending", item_3707
    surplus = [item for item in items if item["proposed_subtype"] == "verified_surplus_box"]
    assert len(surplus) == 23, len(surplus)
    assert all(item["gt_index"] is None and item["gt_bbox"] is None for item in surplus), surplus
    assert all(not item.get("linked_v8") for item in surplus), surplus
    print("  [OK] 91 pending items, SHA/GT/box/link re-checked, ID41=80/ID57=10/ID39=50, 3707/4393 left pending")


def test_detector_class_ids_unconfirmed_and_traffic_lights() -> None:
    """Fail-before: unconfirmed classes 11/31/37 could be paired with a template
    or voice guidance, and traffic lights 54/55 could be confused with the
    traffic-light-intersection sign 22.  Mapping must stay separate."""
    names = _engine().yolo_model.names
    for cls_id, code in ((11, "CLS-11"), (31, "CLS-31"), (37, "CLS-37")):
        record = resolve_yolo_label(names[cls_id])
        assert record is not None and record["code"] == code, (cls_id, record)
        assert record.get("unconfirmed_mapping") is True, (cls_id, record)
        assert record.get("template_code") == "", (cls_id, record)
    for cls_id, code in ((54, "CLS-54"), (55, "CLS-55")):
        record = resolve_yolo_label(names[cls_id])
        assert record is not None and record["code"] == code, (cls_id, record)
        assert record.get("non_sign") is True, (cls_id, record)
        assert record.get("template_code") == "", (cls_id, record)
    sign_22 = resolve_yolo_label(names[22])
    assert sign_22 is not None and sign_22["code"] == "W.209", sign_22
    assert sign_22.get("template_code") == "W.209", sign_22
    assert sign_22.get("non_sign") is not True, sign_22
    assert resolve_yolo_label(names[41])["code"] == "P.127-80"
    assert resolve_yolo_label(names[57])["code"] == "P.127-10"
    print("  [OK] IDs 11/31/37 unconfirmed with no template; 54/55 lights stay non-sign; 22 is W.209")


# ---------------------------------------------------------------------------


def run_all() -> int:
    tests = [
        test_finalize_value_contract_and_idempotence,
        test_known_value_cases_3461_3468_3597_4280_4361_4122,
        test_symbol_evidence_p130_vs_p131a_not_flipped,
        test_raw_classifier_crop_mode_trace_matches_actual_input,
        test_builder_stratified_sampling_conflict_guard_and_provenance,
        test_review_queue_manifest_91_items_pending_and_consistent,
        test_detector_class_ids_unconfirmed_and_traffic_lights,
    ]
    print("[FIX 08 RECOGNITION TESTS]")
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            import traceback
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 08 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 08 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
