"""Stage 3.4 tests: real-bug fixes (roi_R308b, speed OCR audit) and C2 test audit.

Run (CPU only):
    VISION_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv\\Scripts\\python.exe ^
        backend\\tests\\test_stage3_4_real_bugs_and_c2_audit.py
"""
from __future__ import annotations

import ast
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
CLEAN_TRAIN_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "train" / "images"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"

TARGET_TEST_FILES = [
    "test_v7_regressions.py",
    "test_bbox_and_pipeline.py",
    "test_fix_01_auxiliary_verified.py",
    "test_fix_02_multiscale_and_verifier.py",
    "test_fix_06_current_audit.py",
    "test_icon_regression.py",
    "test_recognition_cases.py",
]

_ENGINE: TrafficSignVisionEngine | None = None


def _engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    return _ENGINE


def _load_bgr(path: Path) -> np.ndarray:
    assert path.is_file(), path
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size, path
    return img


def _det_sig(det: dict) -> tuple:
    return (
        det.get("code"),
        round(float(det.get("confidence") or 0.0), 3),
        bool(det.get("verified")),
        bool(det.get("needs_review")),
        str(det.get("review_reason") or ""),
        str(det.get("value_text") or ""),
    )


def test_roi_small_default_clahe_three_codes() -> None:
    eng = _engine()
    expected = {
        "roi_R308b.png": "R.308b",
        "roi_W201a.png": "W.201a",
        "roi_P138.png": "P.138",
    }
    observed = {}
    failures = []
    for filename, expected_code in expected.items():
        result = eng.process_frame(_load_bgr(GPU_DIR / filename), {})
        dets = result.get("detections") or []
        codes = [str(d.get("code") or "") for d in dets]
        observed[filename] = (len(dets), codes, [_det_sig(d) for d in dets])
        if len(dets) != 1 or codes[0] != expected_code:
            failures.append((filename, expected_code, observed[filename]))
    assert not failures, f"default CLAHE roi failures: {failures}"
    print(f"  [OK] default CLAHE ROI 3/3: {observed}")


def test_speed_value_independent_ocr_audit_conflicts() -> None:
    eng = _engine()
    cases = [
        ("3715.jpg", "P.127-80", "60"),
        ("4393.jpg", "P.127-10", "40"),
    ]
    observations = []
    failures = []
    for filename, wrong_code, true_value in cases:
        result = eng.process_frame(_load_bgr(CLEAN_TRAIN_IMAGES / filename), {})
        dets = [
            d for d in (result.get("detections") or [])
            if str(d.get("code") or "").startswith("P.127")
        ]
        if len(dets) != 1:
            failures.append((filename, "expected one P.127 detection", [_det_sig(d) for d in dets]))
            observations.append((filename, None))
            continue
        det = dets[0]
        evidence = det.get("value_evidence") or {}
        votes = list(evidence.get("votes") or [])
        own_votes = [
            v for v in votes
            if str(v.get("source") or "") in ("ocr", "ocr+digit", "digit_template")
            and str(v.get("value") or "").strip() == true_value
        ]
        obs = {
            "filename": filename,
            "sig": _det_sig(det),
            "value_confirmed": det.get("value_confirmed"),
            "evidence_conflict": evidence.get("conflict"),
            "votes": [(v.get("source"), v.get("value"), v.get("confidence"), v.get("usable")) for v in votes],
        }
        observations.append((filename, obs))
        if (
            str(det.get("code") or "") != wrong_code
            or det.get("verified") is not False
            or det.get("needs_review") is not True
            or str(det.get("review_reason") or "") != "value_conflict"
            or evidence.get("conflict") is not True
            or not own_votes
        ):
            failures.append((filename, true_value, obs))
    assert not failures, f"speed OCR audit conflict failures: {failures}"
    print(f"  [OK] speed OCR audit conflicts 2/2: {observations}")


def test_speed_value_positive_controls_not_false_conflict() -> None:
    eng = _engine()
    cases = [
        (REAL_IMAGES / "bien_bao_4_zing.jpg", "P.127-50", "50 km/h"),
        (CLEAN_TEST_IMAGES / "0480.png", "P.127-40", "40 km/h"),
        (CLEAN_TEST_IMAGES / "1687.png", "P.127-50", "50 km/h"),
        (CLEAN_TEST_IMAGES / "1913.png", "P.127-60", "60 km/h"),
        (CLEAN_TEST_IMAGES / "1684.png", "P.127-80", "80 km/h"),
    ]
    failures = []
    observed = []
    for path, expected_code, expected_value in cases:
        result = eng.process_frame(_load_bgr(path), {})
        dets = [
            d for d in (result.get("detections") or [])
            if str(d.get("code") or "") == expected_code
        ]
        verified = [d for d in dets if d.get("verified") is True and d.get("needs_review") is False]
        observed.append((path.name, expected_code, [_det_sig(d) for d in dets]))
        if not verified:
            failures.append((path.name, expected_code, "no verified detection", observed[-1][2]))
            continue
        det = verified[0]
        if (
            str(det.get("review_reason") or "") == "value_conflict"
            or str(det.get("value_text") or "") != expected_value
            or (det.get("value_evidence") or {}).get("conflict") is True
        ):
            failures.append((path.name, expected_code, det.get("review_reason"), det.get("value_text"), det.get("value_evidence")))
    assert not failures, f"positive speed controls failed: {failures}"
    print(f"  [OK] positive speed controls verified/no false conflict: {observed}")


def test_7_target_tests_do_not_load_archive_c0_serving() -> None:
    tests_dir = BACKEND / "tests"
    offenders = []
    for filename in TARGET_TEST_FILES:
        path = tests_dir / filename
        assert path.is_file(), path
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        constants = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "archive_c0_serving" in node.value
        ]
        if constants or "archive_c0_serving" in source:
            offenders.append((filename, constants or ["source mention"]))
    assert not offenders, f"{len(offenders)}/7 tests still pin archive_c0_serving: {offenders}"
    print("  [OK] 0/7 target test files mention/load archive_c0_serving")


def run_all() -> int:
    print("[STAGE 3.4 REAL BUGS & C2 AUDIT TESTS]")
    tests = [
        test_roi_small_default_clahe_three_codes,
        test_speed_value_independent_ocr_audit_conflicts,
        test_speed_value_positive_controls_not_false_conflict,
        test_7_target_tests_do_not_load_archive_c0_serving,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    print(f"[SUMMARY] {len(tests) - failed}/{len(tests)} Stage 3.4 checks passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
