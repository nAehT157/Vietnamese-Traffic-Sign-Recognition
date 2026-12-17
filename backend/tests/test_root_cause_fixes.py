"""Root-cause regression tests for the V7 post-processing fixes.

The five red cases reproduce real errors on official82/val crops with the
detector/classifier evidence observed in val685_final.json.  Controls prove
that protecting YOLO+classifier consensus does not freeze genuinely wrong
YOLO output or disable out-of-vocabulary QCVN resolution.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_root_cause_fixes.py
"""

from __future__ import annotations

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
from app.services import sign_value_reader as svr_module  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"
ASSETS = BACKEND / "app" / "assets" / "qcvn"
VALUE_ASSETS = BACKEND / "app" / "assets" / "qcvn_values"
VAL_IMAGES = PROJECT / "preprocessing_output" / "official82" / "val" / "images"

EMPTY_SEG = {
    "found": False, "usable": False, "image": None, "mask": None,
    "method": "test", "shape": "", "coverage": 0.0, "solidity": 0.0,
    "bbox": [0, 0, 0, 0], "quality": 0.0, "quad": None,
}


def _cls(code: str, score: float, margin: float) -> dict:
    return {
        "code": code,
        "label": code,
        "score": score,
        "margin": margin,
        "top": [
            {"code": code, "label": code, "score": score},
            {"code": "background", "label": "background", "score": max(0.0, 1.0 - score)},
        ],
    }


def _analyze(
    eng: TrafficSignVisionEngine,
    crop: np.ndarray,
    *,
    yolo_code: str | None,
    yolo_conf: float,
    cls_code: str,
    cls_score: float,
    cls_margin: float,
    source_min_side: int,
    fallback: bool = False,
    yolo_present: bool = False,
    debug: dict | None = None,
    matcher_result: dict | None = None,
    use_real_matcher: bool = True,
    use_real_seg: bool = False,
):
    original_cls = eng._classify_257
    original_seg = ve_module.segment_and_enhance
    original_match = eng.prohibitory_matcher.match
    try:
        eng._classify_257 = lambda _crop: _cls(cls_code, cls_score, cls_margin)
        if not use_real_matcher:
            eng.prohibitory_matcher.match = lambda _crop: matcher_result
        if not use_real_seg:
            ve_module.segment_and_enhance = lambda _crop, **_kw: dict(EMPTY_SEG)
        return eng._analyze_crop(
            crop,
            yolo_code=yolo_code,
            yolo_conf=yolo_conf,
            yolo_label=yolo_code or "",
            fallback=fallback,
            yolo_present=yolo_present,
            color_gate_mode="graded",
            code_override_mode="yolo_only",
            source_min_side=source_min_side,
            refiner_min_side=48,
            debug=debug,
        )
    finally:
        eng._classify_257 = original_cls
        ve_module.segment_and_enhance = original_seg
        eng.prohibitory_matcher.match = original_match


def _val_crop(eng: TrafficSignVisionEngine, name: str, bbox: list[int]) -> np.ndarray:
    image = cv2.imread(str(VAL_IMAGES / name))
    assert image is not None, name
    crop = eng._crop_from_source(image, bbox, image.shape[:2], pad_ratio=0.08)
    assert crop is not None and min(crop.shape[:2]) >= 16, (name, None if crop is None else crop.shape)
    return crop


def _tight(asset: Path, size: int = 120) -> np.ndarray:
    icon = cv2.imdecode(np.fromfile(str(asset), np.uint8), cv2.IMREAD_COLOR)
    assert icon is not None, asset
    canvas = np.full((size + 16, size + 16, 3), (238, 244, 248), np.uint8)
    canvas[8:8 + size, 8:8 + size] = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
    return canvas


def _asset(asset: Path) -> np.ndarray:
    icon = cv2.imdecode(np.fromfile(str(asset), np.uint8), cv2.IMREAD_COLOR)
    assert icon is not None, asset
    return icon


def _event(debug: dict, name: str) -> dict | None:
    chain = debug.get("decision_chain") or debug.get("trace") or []
    return next((e for e in chain if e.get("event") == name), None)


# ---------------------------------------------------------------------------
# P0 red cases (must fail before P1 product changes)
# ---------------------------------------------------------------------------

def test_red_0599_matcher_does_not_break_consensus(eng: TrafficSignVisionEngine) -> None:
    crop = _val_crop(eng, "0599.jpg", [276, 234, 297, 258])
    debug: dict = {}
    res = _analyze(
        eng, crop, yolo_code="P.124d", yolo_conf=0.9484,
        cls_code="P.124d", cls_score=0.9616, cls_margin=0.9255,
        source_min_side=21, debug=debug,
    )
    assert res is not None, "0599 must be accepted"
    assert res["code"] == "P.124d", res
    assert "matcher" not in res.get("bits", []), res
    blocked = _event(debug, "matcher_blocked")
    assert blocked is not None and blocked.get("candidate") == "P.137", debug.get("decision_chain")
    assert blocked.get("from") == "P.124d" and blocked.get("to") == "P.124d", blocked


def test_red_1062_symbol_refiner_consensus_and_zero_confidence(eng: TrafficSignVisionEngine) -> None:
    crop = _val_crop(eng, "1062.jpg", [503, 140, 582, 209])
    debug: dict = {}
    res = _analyze(
        eng, crop, yolo_code="P.124a", yolo_conf=0.9331,
        cls_code="P.124a", cls_score=1.0, cls_margin=1.0,
        source_min_side=69, debug=debug,
    )
    assert res is not None, "1062 must be accepted"
    assert res["code"] == "P.124a", res
    assert res["confidence"] > 0.0, res
    assert res.get("code_source") not in ("", None), res
    assert "sign_symbol_refiner" not in res.get("bits", []), res
    blocked = _event(debug, "sign_symbol_refiner_blocked")
    assert blocked is not None and blocked.get("candidate") == "P.137", debug.get("decision_chain")
    assert blocked.get("to") == "P.124a", blocked


def test_red_1424_matcher_does_not_break_consensus(eng: TrafficSignVisionEngine) -> None:
    crop = _val_crop(eng, "1424.jpg", [296, 167, 347, 217])
    debug: dict = {}
    res = _analyze(
        eng, crop, yolo_code="P.104", yolo_conf=0.9975,
        cls_code="P.104", cls_score=0.9998, cls_margin=0.9995,
        source_min_side=50, debug=debug,
    )
    assert res is not None, "1424 must be accepted"
    assert res["code"] == "P.104", res
    assert "matcher" not in res.get("bits", []), res
    blocked = _event(debug, "matcher_blocked")
    assert blocked is not None and blocked.get("candidate") == "P.107", debug.get("decision_chain")


def test_red_2481_tiny_box_keeps_classifier_speed(eng: TrafficSignVisionEngine) -> None:
    crop = _val_crop(eng, "2481.jpg", [528, 140, 550, 154])
    debug: dict = {}
    res = _analyze(
        eng, crop, yolo_code="P.127-60", yolo_conf=0.8566,
        cls_code="P.127-60", cls_score=0.7426, cls_margin=0.5954,
        source_min_side=14, debug=debug,
    )
    assert res is not None, "2481 must be accepted"
    assert res["code"] == "P.127-60", res
    assert "number_refiner" not in res.get("bits", []), res
    blocked = _event(debug, "value_read_blocked")
    assert blocked is not None, debug.get("decision_chain")


def test_red_0602_weak_classifier_yolo_not_verified(eng: TrafficSignVisionEngine) -> None:
    crop = _val_crop(eng, "0602.jpg", [276, 222, 300, 246])
    debug: dict = {}
    res = _analyze(
        eng, crop, yolo_code="P.104", yolo_conf=0.7372,
        cls_code="P.123b", cls_score=0.4352, cls_margin=0.3295,
        source_min_side=24, debug=debug,
    )
    assert res is not None, "0602 must be accepted"
    assert res["code"] == "P.104", res
    assert res.get("verified") is False, res
    assert res.get("needs_review") is True, res
    assert res.get("review_reason"), res
    # decision_chain/code_scores must be persisted in debug for auditability.
    assert debug.get("decision_chain"), debug
    assert isinstance(debug.get("code_scores"), dict), debug


# ---------------------------------------------------------------------------
# Positive/negative controls
# ---------------------------------------------------------------------------

def test_controls_yolo_wrong_still_corrected(eng: TrafficSignVisionEngine) -> None:
    # A real P.137 is still recovered when YOLO says P.124a and the classifier
    # says P.137 (matcher/symbol refiner rescue remains active on disagreement).
    res = _analyze(
        eng, _tight(ASSETS / "P.137.png"), yolo_code="P.124a", yolo_conf=0.80,
        cls_code="P.137", cls_score=0.95, cls_margin=0.50, source_min_side=136,
    )
    assert res is not None and res["code"] == "P.137", res

    # True P.107 vs wrong YOLO P.107a (detector-only class alias).
    res = _analyze(
        eng, _tight(ASSETS / "P.107.png"), yolo_code="P.107a", yolo_conf=0.80,
        cls_code="P.107", cls_score=0.99, cls_margin=0.90, source_min_side=136,
    )
    assert res is not None and res["code"] == "P.107", res

    # Matcher remains available when YOLO and classifier disagree.
    res = _analyze(
        eng, _tight(ASSETS / "P.112.png"), yolo_code="P.106a", yolo_conf=0.80,
        cls_code="P.124c", cls_score=0.90, cls_margin=0.50, source_min_side=136,
        use_real_matcher=False,
        matcher_result={
            "best_code": "P.112", "best_score": 0.80, "margin": 0.20,
            "top": [("P.112", 0.80)], "scores": {"P.112": 0.80, "P.106a": 0.10},
        },
    )
    assert res is not None and res["code"] == "P.112", res
    assert "matcher" in res.get("bits", []), res


def test_controls_value_signs_and_gate_cases(eng: TrafficSignVisionEngine) -> None:
    # P.115-3t: clear full-resolution gate asset keeps the exact 3t class/value.
    res = _analyze(
        eng, _asset(VALUE_ASSETS / "P.115-3t.png"),
        yolo_code="P.127-30", yolo_conf=0.96,
        cls_code="P.115-3t", cls_score=0.99, cls_margin=0.99,
        source_min_side=256,
    )
    assert res is not None and res["code"] == "P.115-3t", res
    assert (res.get("value") or {}).get("text") == "3t", res

    # P.117-2.2m: clear full-resolution gate asset keeps 2,2m.
    res = _analyze(
        eng, _asset(VALUE_ASSETS / "P.117-2.2m.png"),
        yolo_code="P.106a", yolo_conf=0.96,
        cls_code="P.117-2.2m", cls_score=0.99, cls_margin=0.99,
        source_min_side=256,
    )
    assert res is not None and res["code"] == "P.117-2.2m", res
    assert (res.get("value") or {}).get("text") == "2,2m", res

    # OCR digit+unit rescue on the P.115 asset must still produce the 3t value
    # when the classifier only returns the generic speed family.
    original_ocr = svr_module._ocr_roi
    try:
        svr_module._ocr_roi = lambda roi, code=None: {"text": "3t", "confidence": 0.92, "items": ["3t"]}
        eng._ocr_calls = 0
        eng._ocr_max_calls = 3
        res = _analyze(
            eng, _tight(VALUE_ASSETS / "P.115-3t.png"),
            yolo_code="P.127-30", yolo_conf=0.80,
            cls_code="P.127-30", cls_score=0.80, cls_margin=0.30,
            source_min_side=120,
        )
        assert res is not None and (res.get("value") or {}).get("text") == "3t", res
    finally:
        svr_module._ocr_roi = original_ocr

    # P.127-80 on a clear crop stays 80 km/h.
    res = _analyze(
        eng, _tight(ASSETS / "P.127-80.png"), yolo_code="P.127-80", yolo_conf=0.92,
        cls_code="P.127-80", cls_score=0.97, cls_margin=0.90, source_min_side=120,
    )
    assert res is not None and res["code"] == "P.127-80", res

    # Out-of-vocabulary QCVN classes: P.112 / P.104 / P.110a still resolved
    # from the classifier when YOLO only has the closest 82-class label.
    for asset, yolo, expected in (
        ("P.112", "P.106a", "P.112"),
        ("P.104", "P.106a", "P.104"),
        ("P.110a", "P.106a", "P.110a"),
    ):
        res = _analyze(
            eng, _tight(ASSETS / f"{asset}.png"), yolo_code=yolo, yolo_conf=0.80,
            cls_code=expected, cls_score=0.95 if asset != "P.104" else 0.99,
            cls_margin=0.50 if asset != "P.104" else 0.90, source_min_side=136,
        )
        assert res is not None and res["code"] == expected, (asset, res)


def run_all() -> int:
    print("[ROOT CAUSE FIX TESTS]")
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    tests = [
        test_red_0599_matcher_does_not_break_consensus,
        test_red_1062_symbol_refiner_consensus_and_zero_confidence,
        test_red_1424_matcher_does_not_break_consensus,
        test_red_2481_tiny_box_keeps_classifier_speed,
        test_red_0602_weak_classifier_yolo_not_verified,
        test_controls_yolo_wrong_still_corrected,
        test_controls_value_signs_and_gate_cases,
    ]
    failures = 0
    for test in tests:
        try:
            test(eng)
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failures += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    if failures:
        print(f"[SUMMARY] {failures}/{len(tests)} root-cause checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} root-cause checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
