"""Fix 03 red/regression tests: tiny rescue quality + P2.2 scope.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_fix_03_small_rescue_p2.py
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

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"
VAL_IMAGES = PROJECT / "preprocessing_output" / "official82" / "val" / "images"
PARAMS_JSON = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "acceptance_after.json"
UPLOAD_PARAMS = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))["params"]


def _gate(
    eng: TrafficSignVisionEngine,
    *,
    code: str,
    cls_code: str,
    yolo_conf: float,
    cls_score: float,
    cls_margin: float,
    inner: np.ndarray,
    side: int,
    roi: np.ndarray | None = None,
):
    meta = resolve_yolo_label(code)
    assert meta is not None, code
    cls_best = {
        "code": cls_code, "label": cls_code,
        "score": cls_score, "margin": cls_margin,
        "top": [{"code": cls_code, "label": cls_code, "score": cls_score}],
    }
    if roi is None:
        roi = np.full((18, 18, 3), (238, 244, 248), np.uint8)
    return eng._color_gate_decision(
        roi, meta, yolo_code=code, yolo_conf=yolo_conf,
        cls_best=cls_best, cls_score=cls_score, cls_margin=cls_margin,
        bits=[], touches_edge=False, fallback=False,
        source_min_side=side, inner_bgr=inner,
    )


def test_red_tiny_uniform_blob_not_rescued(eng: TrafficSignVisionEngine) -> None:
    blank = np.full((18, 18, 3), (238, 244, 248), np.uint8)

    # 8x8 uniform blue spot: classifier can score 0.999 while there is no
    # border/core contrast. Must not pass as small_crop/small_sign rescue.
    blue = np.full((8, 8, 3), (210, 80, 20), np.uint8)
    res_blue = _gate(
        eng, code="R.302a", cls_code="R.302a",
        yolo_conf=0.60, cls_score=0.999, cls_margin=0.99,
        inner=blue, side=8, roi=blank,
    )

    # 8x8 red/white uniform blob: path A classifier_colour must not rescue it
    # solely because cls_score is high.
    red_white = np.full((8, 8, 3), (235, 235, 235), np.uint8)
    red_white[:4, :] = (0, 0, 210)
    res_red = _gate(
        eng, code="P.102", cls_code="P.102",
        yolo_conf=0.58, cls_score=0.99, cls_margin=0.90,
        inner=red_white, side=8, roi=blank,
    )
    failures = []
    if res_blue.get("accepted") is not False:
        failures.append(("blue8", res_blue))
    if res_red.get("accepted") is not False:
        failures.append(("red8", res_red))
    assert not failures, failures
    print("  [OK] 8x8 uniform colour blobs are not rescued")


def test_red_weak_proposal_not_rescued(eng: TrafficSignVisionEngine) -> None:
    # Weak both ways: yolo_conf < 0.50, cls_score < 0.70, crop <= 13 px.
    blank = np.full((20, 20, 3), (238, 244, 248), np.uint8)
    red_white = np.full((12, 12, 3), (235, 235, 235), np.uint8)
    red_white[:, :4] = (0, 0, 210)
    res = _gate(
        eng, code="P.127-80", cls_code="P.127-80",
        yolo_conf=0.45, cls_score=0.60, cls_margin=0.40,
        inner=red_white, side=12, roi=blank,
    )
    # Path A specifically also rejects yolo_conf < 0.50 + cls_score < 0.75.
    res2 = _gate(
        eng, code="P.102", cls_code="P.102",
        yolo_conf=0.48, cls_score=0.72, cls_margin=0.50,
        inner=red_white,
        side=12, roi=blank,
    )
    failures = []
    if res.get("accepted") is not False:
        failures.append(("weak_both", res))
    if res2.get("accepted") is not False:
        failures.append(("weak_path_a", res2))
    assert not failures, failures
    print("  [OK] weak tiny proposals are not rescued")


def test_red_real_p2_extras_blocked(eng: TrafficSignVisionEngine) -> None:
    cases = (
        ("0935.jpg", {"letterbox_trim": True, "small_raw_pad": False}, "P.102"),
        ("0941.jpg", {"letterbox_trim": True, "small_raw_pad": True}, "R.302a"),
        ("1868.jpg", {"letterbox_trim": False, "small_raw_pad": True}, "P.127-80"),
    )
    failures = []
    for name, flags, forbidden in cases:
        image = cv2.imread(str(VAL_IMAGES / name))
        assert image is not None, name
        res = eng.process_frame(image, {**UPLOAD_PARAMS, **flags, "debug": False})
        codes = [str(d.get("code") or "") for d in (res.get("detections") or [])]
        if forbidden in codes:
            failures.append((
                name, flags, forbidden,
                [(d.get("code"), d.get("bbox_px"), d.get("code_source")) for d in res["detections"]],
            ))
    assert not failures, failures
    print("  [OK] real P2 extras 0935/0941/1868 are blocked")


def test_positive_tiny_true_signs_preserved(eng: TrafficSignVisionEngine) -> None:
    # Real small signs in the 72 images / control and P2 configs.
    cases = (
        ("0564.jpg", {"letterbox_trim": False, "small_raw_pad": False},
         {"P.127-40", "P.130"}),
        # Fix 06: detector class ID 37 is unconfirmed and must stay CLS-37
        # (review/no template) instead of being merged into P.104.
        ("1018.jpg", {"letterbox_trim": False, "small_raw_pad": True},
         {"P.130", "CLS-37"}),
        ("1026.jpg", {"letterbox_trim": False, "small_raw_pad": True},
         {"P.130", "P.124a", "CLS-37", "W.224"}),
        ("1063.jpg", {"letterbox_trim": True, "small_raw_pad": True},
         {"P.102", "R.302a", "W.225"}),
        ("2689.jpg", {"letterbox_trim": False, "small_raw_pad": True},
         {"P.127-60"}),
        ("2913.jpg", {"letterbox_trim": False, "small_raw_pad": True},
         {"P.127-50"}),
    )
    for name, flags, expected in cases:
        image = cv2.imread(str(VAL_IMAGES / name))
        assert image is not None, name
        res = eng.process_frame(image, {**UPLOAD_PARAMS, **flags, "debug": False})
        codes = {str(d.get("code") or "") for d in (res.get("detections") or [])}
        assert expected <= codes, (
            name, flags, "true small signs must not be killed", expected, sorted(codes),
        )
        for det in res.get("detections") or []:
            if det.get("code") in expected and det.get("code_source") == "small_sign_rescue":
                assert det.get("verified") is False and det.get("needs_review") is True, det

    # Synthetic structured 10x10 sign (red border + white core) still rescues.
    structured = np.full((10, 10, 3), (238, 244, 248), np.uint8)
    structured[1:9, 1:9] = (240, 240, 240)
    structured[:2, :] = (0, 0, 210)
    structured[-2:, :] = (0, 0, 210)
    structured[:, :2] = (0, 0, 210)
    structured[:, -2:] = (0, 0, 210)
    res = _gate(
        eng, code="P.102", cls_code="P.102",
        yolo_conf=0.60, cls_score=0.90, cls_margin=0.80,
        inner=structured, side=10,
    )
    assert res.get("accepted") is True, res
    assert res.get("reason") in ("small_sign_rescue", "small_crop_colour_evidence"), res
    print("  [OK] positive tiny true signs (10-18 px) and rescue controls preserved")


def run_all() -> int:
    print("[FIX 03 SMALL RESCUE / P2 TESTS]")
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    tests = [
        test_red_tiny_uniform_blob_not_rescued,
        test_red_weak_proposal_not_rescued,
        test_red_real_p2_extras_blocked,
        test_positive_tiny_true_signs_preserved,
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
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 03 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 03 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
