"""Stage 3.2 production tests for the deployed C2 (det_v3 + cls_v9) checkpoint.

These tests lock the actual quality of backend/models/ (Model Freeze V3),
separate from the historical C0/v7 regression fixtures.

Run:
    VISION_DEVICE=cpu .venv\\Scripts\\python.exe backend\\tests\\test_stage3_c2_production.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app import create_app  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402
from scripts._impl.eval_gpu_regression_acceptance import GATE_CASES, make_board  # noqa: E402

MODELS = BACKEND / "models"
ARCHIVE = MODELS / "archive_c0_serving"
MODEL_FREEZE_MANIFEST = PROJECT / "preprocessing_output" / "stage3_1_model_freeze_onnx" / "MODEL_FREEZE_V3_MANIFEST.json"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
UNSEEN_SUBSET = PROJECT / "preprocessing_output" / "stage2_3_final_ab" / "strictly_unseen_subset.json"
NEG_EXTRA50_MANIFEST = PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
BG_VAL = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
VALUE_ASSETS = BACKEND / "app" / "assets" / "qcvn_values"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"

_APP = None
_ENGINE: TrafficSignVisionEngine | None = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_app():
    global _APP
    if _APP is None:
        _APP = create_app()
    return _APP


def _get_engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _get_app().config["VISION_ENGINE"]
    return _ENGINE


def _params() -> dict:
    p = dict(UPLOAD_PARAMS)
    p["debug"] = False
    p["debug_images"] = False
    return p


def _process_frame(path: Path, params: dict | None = None, image: np.ndarray | None = None) -> dict:
    if image is None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert image is not None, path
    return _get_engine().process_frame(image, params or _params())


def _codes(result: dict) -> list[str]:
    return [str(d.get("code") or "") for d in (result.get("detections") or [])]


def _assert_no_bad_number(value: object, path: str = "root") -> None:
    if isinstance(value, float):
        assert math.isfinite(value), (path, value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_no_bad_number(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _assert_no_bad_number(v, f"{path}[{i}]")


def test_model_freeze_manifest_and_hashes() -> None:
    assert MODEL_FREEZE_MANIFEST.is_file(), MODEL_FREEZE_MANIFEST
    manifest = json.loads(MODEL_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    assert manifest.get("status") == "FROZEN", manifest.get("status")
    assert manifest.get("all_checks_pass") is True

    deployed = manifest["deployed_models"]
    for key in ("detector", "classifier", "metrics_json", "best_cls257_prev_untouched"):
        rec = deployed[key]
        p = PROJECT / rec["path"]
        assert p.is_file(), p
        assert p.stat().st_size == rec["size_bytes"], (key, p.stat().st_size, rec["size_bytes"])
        assert _sha256(p) == rec["sha256"], (key, _sha256(p), rec["sha256"])

    # Expected C2 / unchanged-prev hashes from the approved Model Freeze V3.
    assert _sha256(MODELS / "best.pt") == "0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618"
    assert _sha256(MODELS / "best_cls257.pt") == "cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a"
    assert _sha256(MODELS / "best_cls257_prev.pt") == "89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6"

    onnx_files = manifest["onnx"]["files"]
    for name, rec in onnx_files.items():
        for where in ("stage", "backend_models"):
            f = PROJECT / rec[where]["path"]
            assert f.is_file(), f
            assert f.stat().st_size == rec[where]["size_bytes"], (name, where)
            assert _sha256(f) == rec["sha256"], (name, where, _sha256(f), rec["sha256"])
        assert rec["stage"]["sha256"] == rec["backend_models"]["sha256"], name
        assert (MODELS / "onnx" / name).is_file(), name

    archive_files = manifest["archive_c0_serving"]["files"]
    rel_hashes = {r["relative_path"]: r["sha256"] for r in archive_files}
    assert rel_hashes.get("best.pt") == "a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec"
    assert rel_hashes.get("best_cls257.pt") == "09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6"
    assert rel_hashes.get("metrics.json") == "3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728"
    assert "archive_manifest.json" in rel_hashes
    for rec in archive_files:
        p = PROJECT / rec["path"]
        assert p.is_file() and p.stat().st_size == rec["size_bytes"] and _sha256(p) == rec["sha256"], p

    metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"]["sha256"].lower() == _sha256(MODELS / "best.pt")
    assert metrics["model"]["classifier"]["sha256"].lower() == _sha256(MODELS / "best_cls257.pt")
    assert metrics["evaluation"]["dataset"] == "clean_det_v3/test"
    assert metrics["evaluation"]["map50"] == 0.9587
    print("  [OK] MODEL_FREEZE_V3_MANIFEST: deployed models / ONNX / archive C0 SHA256 match")


def test_health_and_metrics_endpoints() -> None:
    client = _get_app().test_client()
    resp_h = client.get("/api/v1/health")
    assert resp_h.status_code == 200
    health = resp_h.get_json()
    assert health["status"] == "ok" and health["scope"] == "static-image"
    assert health["yolo_loaded"] is True and health["classifier_loaded"] is True
    assert health["yolo_num_classes"] == 82 and health["classifier_num_classes"] == 346
    assert health["inference_errors"] == []

    resp_m = client.get("/api/v1/metrics")
    assert resp_m.status_code == 200
    metrics = resp_m.get_json()
    assert metrics["schema_version"] == 2
    assert metrics["model"]["sha256"].lower() == _sha256(MODELS / "best.pt")
    assert metrics["model"]["classifier"]["sha256"].lower() == _sha256(MODELS / "best_cls257.pt")
    ev = metrics["evaluation"]
    assert ev["dataset"] == "clean_det_v3/test" and ev["split"] == "test"
    assert ev["images"] == 1560 and ev["gt_boxes"] == 2871 and ev["sign_only_gt_boxes"] == 2753
    assert ev["map50"] == 0.9587 and ev["map50_95"] == 0.8157
    assert ev["raw_82_class"]["map50"] == 0.9353
    e2e = ev["end_to_end_pipeline"]
    assert e2e["tp"] == 2434 and e2e["gt"] == 2753 and e2e["e2e_recall"] == 0.8841
    assert e2e["strictly_unseen_e2e_recall"] == 0.8690
    assert ev["independence_warning"]["independent_clean_holdout"] is True
    for key in ("dataset", "images", "gt_boxes", "precision", "recall", "map50", "map50_95"):
        assert ev[key] is not None, key
    _assert_no_bad_number(metrics)
    print("  [OK] /api/v1/health 200 (82/346) and /api/v1/metrics 200 (C2 clean_det_v3/test map50=0.9587)")


def test_street_and_unseen_cases() -> None:
    unseen = set(json.loads(UNSEEN_SUBSET.read_text(encoding="utf-8"))["strictly_unseen_by_C0_names"])
    # Real street image from clean_det_v3/test.
    res_0005 = _process_frame(CLEAN_TEST_IMAGES / "0005.png")
    assert "P.131a" in _codes(res_0005), _codes(res_0005)

    # Three strictly_unseen_by_C0 representatives: prohibitory / warning / mandatory.
    representatives = [
        ("0842.png", "P.131a", "prohibitory"),
        ("0395.png", "W.246a", "warning"),
        ("1301.png", "R.303", "mandatory"),
    ]
    for name, expected_code, category in representatives:
        assert name in unseen, (name, "not in strictly_unseen_by_C0")
        result = _process_frame(CLEAN_TEST_IMAGES / name)
        assert expected_code in _codes(result), (name, category, expected_code, _codes(result))
        det = next(d for d in result["detections"] if d.get("code") == expected_code)
        assert det.get("verified") is True and det.get("needs_review") is False, (name, det)

    # C2 production lock for the restored tilted STOP real case.
    res_stop = _process_frame(REAL_IMAGES / "duong-sat.jpg")
    stop = next((d for d in res_stop["detections"] if d.get("code") == "R.122"), None)
    assert stop is not None, _codes(res_stop)
    print("  [OK] 0005.png P.131a; unseen prohibitory/warning/mandatory 3/3 TP; duong-sat R.122")


def test_constructed_board_both_sizes() -> None:
    expected = {
        "W.208", "R.308b", "P.106a", "R.122",
        "W.201a", "W.210", "R.303", "P.139",
    }
    for width, height in ((316, 166), (700, 367)):
        board_bgr = make_board(width, height)
        result = _process_frame(Path(f"constructed_board_{width}x{height}.png"), image=board_bgr)
        dets = result.get("detections") or []
        assert len(dets) == 8, (width, height, [(d.get("code"), d.get("bbox_px")) for d in dets])
        assert {d.get("code") for d in dets} == expected, (width, height, _codes(result))
        assert all(d.get("board") is True for d in dets), (width, height, dets)
        assert all(d.get("needs_review") is True for d in dets), (width, height, dets)
        assert all(d.get("verified") is False for d in dets), (width, height, dets)
        board = result.get("board") or {}
        assert board.get("count") == 8 and board.get("rows") == 2 and board.get("cols") == 4, (width, height, board)
    print("  [OK] constructed_board 316x166 & 700x367: 8/8 box, board=True, review-only, never verified")


def test_gate_six_cases_and_p115_10t() -> None:
    params = _params()
    for case_name, asset_path, expected_code, expected_value in GATE_CASES:
        result = _process_frame(asset_path, params=params)
        dets = result.get("detections") or []
        assert len(dets) == 1, (case_name, len(dets), _codes(result))
        det = dets[0]
        assert det.get("code") == expected_code, (case_name, det.get("code"), expected_code)
        assert str(det.get("value_text") or "") == str(expected_value), (
            case_name, det.get("value_text"), expected_value,
        )

    # P.115-10t full-resolution asset: cls_v9 top-2 contains P.115-10t and the
    # full pipeline reads the "10t" payload via read_sign_value / OCR.
    p115_path = VALUE_ASSETS / "P.115-10t.png"
    p115_bgr = cv2.imread(str(p115_path), cv2.IMREAD_COLOR)
    assert p115_bgr is not None
    cls = _get_engine()._classify_257(p115_bgr)
    assert cls is not None and any(
        item.get("code") == "P.115-10t" for item in (cls.get("top") or [])[:2]
    ), cls
    p115_params = {**params, "yolo_conf": 0.30}
    full = _process_frame(p115_path, params=p115_params)
    dets = [d for d in (full.get("detections") or []) if d.get("code") == "P.115-10t"]
    assert dets, full.get("detections")
    assert dets[0].get("value_text") == "10t", dets[0]
    print("  [OK] gate_recognition_ab 6/6 + P.115-10t full pipeline value_text='10t'")


def test_clean_negatives_zero_detection() -> None:
    manifest = json.loads(NEG_EXTRA50_MANIFEST.read_text(encoding="utf-8"))
    items = manifest["items"]
    assert len(items) == 50
    idxs = [0, 12, 24, 37, 49]
    paths = []
    for i in idxs:
        p = Path(items[i]["path"])
        if not p.is_absolute():
            p = PROJECT / p
        paths.append(p)
    paths.extend([BG_VAL / "bg_00136.jpg", BG_VAL / "bg_00311.jpg"])
    for path in paths:
        result = _process_frame(path)
        assert (result.get("detections") or []) == [], (path.name, _codes(result))
    print("  [OK] 5 negatives_extra_50 + bg_00136 + bg_00311: 0 detection")


def test_debug_parity_and_fast_stream() -> None:
    eng = _get_engine()
    image_path = CLEAN_TEST_IMAGES / "0005.png"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert image is not None
    base_params = _params()
    off = eng.process_frame(image, base_params)
    assert "debug" not in off
    on = eng.process_frame(image, {**base_params, "debug": True, "debug_images": False})
    assert on.get("debug", {}).get("enabled") is True
    off_sig = [
        (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4))
        for d in (off.get("detections") or [])
    ]
    on_sig = [
        (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4))
        for d in (on.get("detections") or [])
    ]
    assert off_sig == on_sig, (off_sig, on_sig)

    full_start = time.perf_counter()
    full = eng.process_frame(image, base_params)
    full_ms = (time.perf_counter() - full_start) * 1000.0
    fast_start = time.perf_counter()
    fast = eng.process_frame(image, {**base_params, "fast_stream": True})
    fast_ms = (time.perf_counter() - fast_start) * 1000.0
    assert fast.get("fast_stream") is True
    assert fast.get("stages") == []
    assert fast.get("histograms") == {}
    assert _codes(fast) == _codes(full), (_codes(fast), _codes(full))
    assert fast_ms < full_ms, (fast_ms, full_ms)
    print(f"  [OK] debug on==off; fast_stream works ({fast_ms:.0f}ms < full {full_ms:.0f}ms)")


def run_all() -> int:
    print("[STAGE 3.2 C2 PRODUCTION TESTS]")
    tests = [
        test_model_freeze_manifest_and_hashes,
        test_health_and_metrics_endpoints,
        test_street_and_unseen_cases,
        test_constructed_board_both_sizes,
        test_gate_six_cases_and_p115_10t,
        test_clean_negatives_zero_detection,
        test_debug_parity_and_fast_stream,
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
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} C2 production checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} C2 production checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
