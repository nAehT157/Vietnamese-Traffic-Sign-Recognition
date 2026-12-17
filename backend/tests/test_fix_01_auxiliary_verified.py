"""Fix 01 red/regression tests: fallback auxiliary S.* must not auto-verify.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_fix_01_auxiliary_verified.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services import vision_engine as ve_module  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"  # active C2 detector+classifier
BG_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
VAL_IMAGES = PROJECT / "preprocessing_output" / "official82" / "val" / "images"
PARAMS_JSON = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "acceptance_after.json"
UPLOAD_PARAMS = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))["params"]

EMPTY_SEG = {
    "found": False, "usable": False, "image": None, "mask": None,
    "method": "test", "shape": "", "coverage": 0.0, "solidity": 0.0,
    "bbox": [0, 0, 0, 0], "quality": 0.0, "quad": None,
}


def _stub_cls(code: str, score: float, margin: float) -> dict:
    return {
        "code": code, "label": code, "score": score, "margin": margin,
        "top": [{"code": code, "label": code, "score": score}],
    }


def test_bg_00214_no_verified(eng: TrafficSignVisionEngine) -> None:
    path = BG_DIR / "bg_00214.jpg"
    assert path.is_file(), path
    image = cv2.imread(str(path))
    assert image is not None
    for pad in (False, True):
        params = {
            **UPLOAD_PARAMS,
            "small_raw_pad": bool(pad),
            "letterbox_trim": False,
            "debug": True,
            "debug_images": False,
        }
        result = eng.process_frame(image, params)
        detections = result.get("detections") or []
        assert not any(d.get("verified") is True for d in detections), (
            "bg_00214 auxiliary fallback must never be verified",
            pad,
            [(d.get("code"), d.get("verified"), d.get("needs_review"), d.get("code_source")) for d in detections],
        )
        assert not detections, (
            "isolated background must produce 0 detections",
            pad,
            [(d.get("code"), d.get("bbox_px"), d.get("verified"), d.get("code_source")) for d in detections],
        )
    print("  [OK] bg_00214: 0 detection / 0 verified for small_raw_pad False and True")


def test_auxiliary_plate_fallback_without_primary(eng: TrafficSignVisionEngine) -> None:
    blank = np.full((100, 160, 3), (245, 245, 245), np.uint8)
    orig_cls = eng._classify_257
    orig_seg = ve_module.segment_and_enhance
    orig_match = eng.prohibitory_matcher.match
    orig_read = ve_module.read_sign_value
    orig_place = ve_module.read_place_text
    debug: dict = {}
    try:
        eng._classify_257 = lambda _crop: _stub_cls("S.509", 0.85, 0.60)
        ve_module.segment_and_enhance = lambda _crop, **_kw: dict(EMPTY_SEG)
        eng.prohibitory_matcher.match = lambda _crop: None
        ve_module.read_sign_value = lambda *_args, **_kw: None
        ve_module.read_place_text = lambda *_args, **_kw: None
        result = eng._analyze_crop(
            blank,
            fallback=True,
            yolo_code=None,
            yolo_present=False,
            color_gate_mode="graded",
            code_override_mode="yolo_only",
            source_min_side=100,
            refiner_min_side=0,
            debug=debug,
        )
    finally:
        eng._classify_257 = orig_cls
        ve_module.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_match
        ve_module.read_sign_value = orig_read
        ve_module.read_place_text = orig_place
    if result is not None:
        assert result.get("verified") is False and result.get("needs_review") is True, result
        assert result.get("review_reason"), result
    else:
        assert debug.get("reject_reason"), debug
        chain = debug.get("decision_chain") or debug.get("trace") or (debug.get("reject_context") or {}).get("decision_chain") or []
        assert chain, debug
    print("  [OK] fallback auxiliary S.509 on blank patch: rejected or review-only, never verified")


def test_positive_auxiliary_with_primary_and_valid_time(eng: TrafficSignVisionEngine) -> None:
    blank = np.full((100, 160, 3), (245, 245, 245), np.uint8)
    existing = [{"bbox_px": [40, 20, 120, 100]}]  # primary sign directly above
    plate_box = [40, 104, 120, 150]
    for text in ("6h-8h", "22h-5h", "6:00-22:00"):
        allowed, reason = eng._fallback_context_decision(
            {"code": "S.508b", "bits": [], "value": {"text": text}, "value_text": text},
            blank, plate_box, (200, 200), existing,
        )
        assert allowed is True, (text, reason)
    # Far-away plate without geometric context is still rejected.
    far_allowed, far_reason = eng._fallback_context_decision(
        {"code": "S.508b", "bits": [], "value": {"text": "6:00-22:00"}},
        blank, [300, 300, 360, 340], (640, 640), existing,
    )
    assert far_allowed is False, far_reason

    orig_cls = eng._classify_257
    orig_seg = ve_module.segment_and_enhance
    orig_match = eng.prohibitory_matcher.match
    orig_read = ve_module.read_sign_value
    try:
        eng._classify_257 = lambda _crop: _stub_cls("S.508b", 0.99, 0.95)
        ve_module.segment_and_enhance = lambda _crop, **_kw: dict(EMPTY_SEG)
        eng.prohibitory_matcher.match = lambda _crop: None
        for text in ("6h-8h", "22h-5h"):
            ve_module.read_sign_value = lambda *_args, _text=text, **_kw: {
                "text": _text, "value": "", "code": "S.508b", "suffix": "",
                "ocr_suffix": "", "ocr_text": _text, "confidence": 0.95, "source": "ocr",
            }
            result = eng._analyze_crop(
                blank,
                fallback=True,
                yolo_code=None,
                yolo_present=True,
                color_gate_mode="graded",
                code_override_mode="yolo_only",
                source_min_side=100,
                refiner_min_side=0,
            )
            assert result is not None, (text, result)
            assert result["code"] == "S.508b", (text, result)
            assert (result.get("value") or {}).get("text") == text, (text, result)
            assert result.get("needs_review") is True and result.get("verified") is False, (text, result)
            assert result.get("review_reason") == "fallback_classifier_only", (text, result)
    finally:
        eng._classify_257 = orig_cls
        ve_module.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_match
        ve_module.read_sign_value = orig_read
    print("  [OK] real S.508b below primary + valid time kept as review-only with value_text preserved")


def test_1853_primary_preserved_auxiliary_not_verified(eng: TrafficSignVisionEngine) -> None:
    path = VAL_IMAGES / "1853.jpg"
    assert path.is_file(), path
    image = cv2.imread(str(path))
    assert image is not None
    result = eng.process_frame(
        image,
        {**UPLOAD_PARAMS, "small_raw_pad": False, "letterbox_trim": False},
    )
    detections = result.get("detections") or []
    codes = [str(d.get("code") or "") for d in detections]
    assert "P.106a" in codes, codes
    primary = next(d for d in detections if d.get("code") == "P.106a")
    assert primary.get("verified") is True and primary.get("needs_review") is False, primary
    aux = [d for d in detections if str(d.get("code") or "").startswith("S.508")]
    # C2 no longer emits the C0 S.508 auxiliary detection on this street photo;
    # the invariant is that P.106a stays verified and any auxiliary stays review-only.
    for det in aux:
        assert det.get("verified") is False, det
        assert det.get("needs_review") is True, det
    assert all(
        d.get("code") == "P.106a" or (
            d.get("verified") is False and d.get("needs_review") is True
        )
        for d in detections
    ), detections
    print("  [OK] 1853.jpg: P.106a preserved verified; no auxiliary is verified on C2")


def run_all() -> int:
    print("[FIX 01 AUXILIARY VERIFIED TESTS]")
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    tests = [
        test_bg_00214_no_verified,
        test_auxiliary_plate_fallback_without_primary,
        test_positive_auxiliary_with_primary_and_valid_time,
        test_1853_primary_preserved_auxiliary_not_verified,
    ]
    failed = 0
    for test in tests:
        try:
            test(eng)
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 01 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 01 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
