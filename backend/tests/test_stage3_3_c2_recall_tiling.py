"""Stage 3.3 tests for the C2 recall/tiling operating point and safety gates.

Run (CPU only):
    VISION_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv\\Scripts\\python.exe ^
        backend\\tests\\test_stage3_3_c2_recall_tiling.py
"""
from __future__ import annotations

import os
import sys
import traceback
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

from app.services import vision_engine as ve_module  # noqa: E402
from app.services.vision_engine import (  # noqa: E402
    DEFAULT_ENABLE_LOW_CONF_CLS_GATE,
    DEFAULT_MULTISCALE_CONF,
    DEFAULT_TILE_CONF,
    DEFAULT_TILING_MIN_SIDE,
    DEFAULT_YOLO_CONF,
    TrafficSignVisionEngine,
)
from scripts._impl.eval_gpu_regression_acceptance import GATE_CASES, make_board  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402

# Winning Stage 3.3 operating point (locked after GPU A/B Hard Gates).
EXPECTED_YOLO_CONF = 0.35
EXPECTED_TILING_MIN_SIDE = 800
EXPECTED_ENABLE_LOW_CONF_CLS_GATE = True
EXPECTED_MULTISCALE_CONF = 0.25
EXPECTED_TILE_CONF = 0.25

MODELS = BACKEND / "models"
QCVN_ASSETS = BACKEND / "app" / "assets" / "qcvn"
VALUE_ASSETS = BACKEND / "app" / "assets" / "qcvn_values"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
NEG_EXTRA50_MANIFEST = PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
BG_VAL = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"

EXPECTED_BOARD_CODES = {
    "W.208", "R.308b", "P.106a", "R.122",
    "W.201a", "W.210", "R.303", "P.139",
}

_ENGINE: TrafficSignVisionEngine | None = None


def _engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TrafficSignVisionEngine(MODELS, PROJECT)
    return _ENGINE


def _prod_params() -> dict:
    params = dict(UPLOAD_PARAMS)
    params.update({
        "yolo_conf": DEFAULT_YOLO_CONF,
        "tiling_min_side": DEFAULT_TILING_MIN_SIDE,
        "low_conf_cls_gate": DEFAULT_ENABLE_LOW_CONF_CLS_GATE,
        "debug": False,
        "debug_images": False,
    })
    return params


def _codes(result: dict) -> list[str]:
    return [str(d.get("code") or "") for d in (result.get("detections") or [])]


def _load_asset(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, path
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = np.clip(
            img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha),
            0, 255,
        ).astype(np.uint8)
    return img


def _qcvn(code: str, size: int = 96) -> np.ndarray:
    img = _load_asset(QCVN_ASSETS / f"{code}.png")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def test_default_constants() -> None:
    assert DEFAULT_YOLO_CONF == EXPECTED_YOLO_CONF, DEFAULT_YOLO_CONF
    assert DEFAULT_TILING_MIN_SIDE == EXPECTED_TILING_MIN_SIDE, DEFAULT_TILING_MIN_SIDE
    assert DEFAULT_ENABLE_LOW_CONF_CLS_GATE is EXPECTED_ENABLE_LOW_CONF_CLS_GATE
    assert DEFAULT_MULTISCALE_CONF == EXPECTED_MULTISCALE_CONF, DEFAULT_MULTISCALE_CONF
    assert DEFAULT_TILE_CONF == EXPECTED_TILE_CONF, DEFAULT_TILE_CONF
    # Route default recall mode must stay enabled and fast_stream stays cheap.
    params = {k: v for k, v in UPLOAD_PARAMS.items() if k not in (
        "yolo_conf", "tiling_min_side", "low_conf_cls_gate",
    )}
    eng = _engine()
    calls = {"predict": [], "fallback": 0}

    def fake_predict(
        source, conf, iou, imgsz, agnostic_nms, offset=(0, 0), frame_size=None,
        tag="base", min_box_side=20, debug=None,
    ):
        calls["predict"].append({
            "tag": tag,
            "shape": [int(source.shape[0]), int(source.shape[1])],
            "conf": float(conf),
            "imgsz": int(imgsz),
            "offset": [int(offset[0]), int(offset[1])],
        })
        return []

    def fake_fallback(*_args, **_kwargs):
        calls["fallback"] += 1
        return []

    image = np.full((600, 900, 3), (238, 244, 248), np.uint8)
    orig_predict = eng._predict_yolo_boxes
    orig_fallback = eng._run_fallback_detections
    try:
        eng._predict_yolo_boxes = fake_predict
        eng._run_fallback_detections = fake_fallback
        normal = eng.process_frame(
            image, {**params, "debug": True, "debug_images": False},
        )
        predict_calls = list(calls["predict"])
        tile_calls = [c for c in predict_calls if c["tag"] == "tile"]
        ms_calls = [c for c in predict_calls if c["tag"] == "multiscale"]
        base_calls = [c for c in predict_calls if c["tag"] == "base"]
        assert len(base_calls) == 1, predict_calls
        assert len(ms_calls) == 1, predict_calls
        assert len(tile_calls) == 4, tile_calls
        assert all(c["imgsz"] == 640 for c in tile_calls), tile_calls
        assert all(min(c["shape"]) >= 160 for c in tile_calls), tile_calls
        expected_tile_conf = DEFAULT_TILE_CONF
        expected_ms_conf = DEFAULT_MULTISCALE_CONF
        assert all(abs(c["conf"] - expected_tile_conf) < 1e-6 for c in tile_calls), tile_calls
        assert abs(ms_calls[0]["conf"] - expected_ms_conf) < 1e-6, ms_calls
        assert calls["fallback"] == 1
        yolo_input_dbg = ((normal.get("debug") or {}).get("stages") or {}).get("yolo_input") or {}
        assert yolo_input_dbg.get("tiling_enabled") is True, yolo_input_dbg
        assert yolo_input_dbg.get("tiling_min_side") == DEFAULT_TILING_MIN_SIDE, yolo_input_dbg
        assert yolo_input_dbg.get("tiling_active") is True, yolo_input_dbg
        assert yolo_input_dbg.get("low_conf_cls_gate_enabled") is True, yolo_input_dbg
        assert yolo_input_dbg.get("circle_aspect_guard_enabled") is False, yolo_input_dbg
        assert yolo_input_dbg.get("multiscale_conf_param") == DEFAULT_MULTISCALE_CONF, yolo_input_dbg
        assert yolo_input_dbg.get("tile_conf_param") == DEFAULT_TILE_CONF, yolo_input_dbg

        # fast_stream=True must keep base-only YOLO, no multiscale/tile/fallback.
        calls["predict"].clear()
        calls["fallback"] = 0
        fast = eng.process_frame(
            image, {**params, "fast_stream": True, "debug": True, "debug_images": False},
        )
        fast_calls = list(calls["predict"])
        assert [c["tag"] for c in fast_calls] == ["base"], fast_calls
        assert calls["fallback"] == 0, calls["fallback"]
        fast_dbg = ((fast.get("debug") or {}).get("stages") or {}).get("yolo_input") or {}
        assert fast_dbg.get("tiling_active") is False, fast_dbg
        assert fast.get("fast_stream") is True
        assert fast.get("stages") == [] and fast.get("histograms") == {}
    finally:
        eng._predict_yolo_boxes = orig_predict
        eng._run_fallback_detections = orig_fallback
    print("  [OK] defaults + 900x600 upload tiling 2x2 (4 tiles) vs fast_stream base-only")


def test_low_conf_cls_gate_unit() -> None:
    eng = _engine()
    crop = _qcvn("P.102", 96)
    orig_cls = eng._classify_257
    orig_seg = ve_module.segment_and_enhance
    orig_matcher = eng.prohibitory_matcher.match
    seg_stub = lambda _crop, **_kwargs: {"found": False, "usable": False}
    ve_module.segment_and_enhance = seg_stub
    eng.prohibitory_matcher.match = lambda _crop: None

    def run(cls_result: dict, *, yolo_code: str = "P.102", yolo_conf: float = 0.28):
        debug: dict = {}
        eng._classify_257 = lambda _crop: cls_result
        result = eng._analyze_crop(
            crop,
            yolo_code=yolo_code,
            yolo_conf=yolo_conf,
            yolo_label=yolo_code,
            color_gate_mode="graded",
            code_override_mode="yolo_only",
            source_min_side=96,
            refiner_min_side=48,
            low_conf_cls_gate=True,
            debug=debug,
        )
        return result, debug

    try:
        # Confirmed by cls_v9 but not strong consensus -> kept, review-only.
        mid = {
            "code": "P.102", "label": "P.102", "score": 0.60, "margin": 0.40,
            "top": [{"code": "P.102", "label": "P.102", "score": 0.60}],
        }
        res_mid, dbg_mid = run(mid)
        assert res_mid is not None and res_mid["code"] == "P.102", res_mid
        assert res_mid["verified"] is False and res_mid["needs_review"] is True, res_mid
        assert res_mid["review_reason"] == "low_yolo_conf_review", res_mid
        gate_mid = dbg_mid.get("low_conf_cls_gate") or {}
        assert gate_mid.get("applied") is True and gate_mid.get("confirmed") is True, gate_mid
        assert gate_mid.get("strong_consensus") is False, gate_mid
        chain_mid = dbg_mid.get("decision_chain") or []
        events_mid = [e.get("event") for e in chain_mid]
        assert "low_conf_yolo_confirmed" in events_mid, events_mid
        assert "low_yolo_conf_review" in events_mid, events_mid

        # Strong consensus (same code, very high score/margin, not edge/value-conflict)
        # is the only path that may stay verified.
        strong = {
            "code": "P.102", "label": "P.102", "score": 0.96, "margin": 0.92,
            "top": [{"code": "P.102", "label": "P.102", "score": 0.96}],
        }
        res_strong, dbg_strong = run(strong)
        assert res_strong is not None and res_strong["code"] == "P.102", res_strong
        gate_strong = dbg_strong.get("low_conf_cls_gate") or {}
        assert gate_strong.get("confirmed") is True and gate_strong.get("strong_consensus") is True, gate_strong
        assert res_strong["verified"] is True and res_strong["needs_review"] is False, res_strong

        # Background top-1 -> rejected with uniform gate reason.
        background = {
            "code": "background", "label": "background", "score": 0.99, "margin": 0.95,
            "top": [{"code": "background", "label": "background", "score": 0.99}],
        }
        res_bg, dbg_bg = run(background)
        assert res_bg is None, res_bg
        assert dbg_bg.get("reject_reason") == "low_conf_yolo_unconfirmed", dbg_bg.get("reject_reason")
        chain_bg = dbg_bg.get("decision_chain") or []
        events_bg = [e.get("event") for e in chain_bg]
        assert "low_conf_yolo_rejected" in events_bg, events_bg
        gate_bg = dbg_bg.get("low_conf_cls_gate") or {}
        assert gate_bg.get("confirmed") is False and gate_bg.get("classifier_background") is True, gate_bg

        # Low classifier score with no strong structural confirmation -> rejected.
        low = {
            "code": "P.102", "label": "P.102", "score": 0.25, "margin": 0.10,
            "top": [{"code": "P.102", "label": "P.102", "score": 0.25}],
        }
        res_low, dbg_low = run(low)
        assert res_low is None, res_low
        assert dbg_low.get("reject_reason") == "low_conf_yolo_unconfirmed", dbg_low.get("reject_reason")
        chain_low = dbg_low.get("decision_chain") or []
        events_low = [e.get("event") for e in chain_low]
        assert "low_conf_yolo_rejected" in events_low, events_low
        gate_low = dbg_low.get("low_conf_cls_gate") or {}
        assert gate_low.get("confirmed") is False, gate_low
    finally:
        eng._classify_257 = orig_cls
        ve_module.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_matcher
    print("  [OK] low_conf_cls_gate unit: moderate confirm review-only, strong consensus verified, background/low-score rejected")


def test_preview_board_and_constructed_boards() -> None:
    eng = _engine()
    params = _prod_params()
    preview_bgr = cv2.imread(str(GPU_DIR / "preview_700x367.png"), cv2.IMREAD_COLOR)
    assert preview_bgr is not None
    res = eng.process_frame(preview_bgr, params)
    dets = res.get("detections") or []
    codes = [d.get("code") for d in dets]
    assert len(dets) == 8, codes
    assert set(codes) == EXPECTED_BOARD_CODES, codes
    assert "R.308b" in codes, codes
    board = res.get("board") or {}
    assert board.get("count") == 8 and board.get("rows") == 2 and board.get("cols") == 4, board
    assert int(board.get("missing_cells", 0)) == 0, board
    assert all(d.get("board") is True for d in dets), dets
    assert all(d.get("verified") is False for d in dets), dets
    assert all(d.get("needs_review") is True for d in dets), dets

    for width, height in ((316, 166), (700, 367)):
        board_bgr = make_board(width, height)
        bres = eng.process_frame(board_bgr, params)
        bdets = bres.get("detections") or []
        bcodes = [d.get("code") for d in bdets]
        assert len(bdets) == 8, (width, height, bcodes)
        assert set(bcodes) == EXPECTED_BOARD_CODES, (width, height, bcodes)
        assert all(d.get("board") is True for d in bdets), (width, height, bdets)
        assert all(d.get("verified") is False for d in bdets), (width, height, bdets)
        bboard = bres.get("board") or {}
        assert bboard.get("count") == 8 and bboard.get("rows") == 2 and bboard.get("cols") == 4, bboard
        assert int(bboard.get("missing_cells", 0)) == 0, bboard

    # duong-sat.jpg tilted STOP must remain detected as R.122.
    duong = eng.process_frame(cv2.imread(str(REAL_IMAGES / "duong-sat.jpg"), cv2.IMREAD_COLOR), params)
    assert "R.122" in _codes(duong), _codes(duong)
    print("  [OK] preview 700x367 8/8 + R.308b + board 2x4; constructed boards 8/8; duong-sat R.122")


def test_gate_cases_p115_10t_and_value_conflict_50() -> None:
    eng = _engine()
    params = _prod_params()
    for case_name, asset_path, expected_code, expected_value in GATE_CASES:
        bgr = cv2.imread(str(asset_path), cv2.IMREAD_COLOR)
        assert bgr is not None, asset_path
        res = eng.process_frame(bgr, params)
        dets = res.get("detections") or []
        assert len(dets) == 1, (case_name, len(dets), _codes(res))
        det = dets[0]
        assert det.get("code") == expected_code, (case_name, det.get("code"), expected_code)
        assert str(det.get("value_text") or "") == str(expected_value), (
            case_name, det.get("value_text"), expected_value,
        )

    # P.115-10t full pipeline value_text="10t".
    p115_bgr = cv2.imread(str(VALUE_ASSETS / "P.115-10t.png"), cv2.IMREAD_COLOR)
    assert p115_bgr is not None
    p115_res = eng.process_frame(p115_bgr, {**params, "yolo_conf": 0.30})
    p115_dets = [d for d in (p115_res.get("detections") or []) if d.get("code") == "P.115-10t"]
    assert p115_dets and p115_dets[0].get("value_text") == "10t", p115_dets

    # Live-testing value_conflict hotfix: a "50" sign with a digit_template disagreement
    # must stay P.127-50 (never be overwritten to P.127-60) when OCR agrees with the neural code.
    crop = _qcvn("P.127-50", 96)
    conflict_value = {
        "text": "60 km/h", "value": "60", "code": "P.127-50", "suffix": "",
        "unit": "km/h", "source": "digit_template", "confidence": 0.90,
        "independent": True, "conflict": True, "usable": True,
        "votes": [
            {"source": "digit_template", "value": "60", "suffix": "", "confidence": 0.90,
             "usable": True, "accepted": False, "reason": "test_digit_mismatch"},
            {"source": "ocr", "value": "50", "suffix": "", "confidence": 0.88,
             "usable": True, "accepted": True, "reason": "test_ocr"},
        ],
        "rejection_reasons": ["vote_conflict"],
    }
    orig_cls = eng._classify_257
    orig_read = ve_module.read_sign_value
    orig_seg = ve_module.segment_and_enhance
    orig_matcher = eng.prohibitory_matcher.match
    debug: dict = {}
    try:
        eng._classify_257 = lambda _crop: {
            "code": "P.127-50", "label": "P.127-50", "score": 0.80, "margin": 0.70,
            "top": [{"code": "P.127-50", "label": "P.127-50", "score": 0.80}],
        }
        ve_module.read_sign_value = lambda _crop, _code, use_ocr=True: dict(conflict_value)
        ve_module.segment_and_enhance = lambda _crop, **_kwargs: {"found": False, "usable": False}
        eng.prohibitory_matcher.match = lambda _crop: None
        res_conflict = eng._analyze_crop(
            crop,
            yolo_code="P.127-50",
            yolo_conf=0.85,
            yolo_label="P.127-50",
            color_gate_mode="graded",
            code_override_mode="yolo_only",
            source_min_side=96,
            refiner_min_side=48,
            debug=debug,
        )
    finally:
        eng._classify_257 = orig_cls
        ve_module.read_sign_value = orig_read
        ve_module.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_matcher
    assert res_conflict is not None, debug
    assert res_conflict["code"] == "P.127-50" and res_conflict["code"] != "P.127-60", res_conflict
    assert str((res_conflict.get("value") or {}).get("text") or "") == "50 km/h", res_conflict
    chain = debug.get("decision_chain") or debug.get("trace") or []
    assert any(e.get("event") == "value_conflict_resolved" for e in chain), [e.get("event") for e in chain]
    print("  [OK] gate_recognition_ab 6/6 + P.115-10t value_text='10t'; value_conflict 50 stays P.127-50")


def test_negatives_controls_and_debug_parity() -> None:
    eng = _engine()
    params = _prod_params()
    manifest = __import__("json").loads(NEG_EXTRA50_MANIFEST.read_text(encoding="utf-8"))
    items = manifest["items"]
    assert len(items) == 50
    paths = []
    for i in (0, 12, 24, 37, 49):
        p = Path(items[i]["path"])
        if not p.is_absolute():
            p = PROJECT / p
        paths.append(p)
    paths.extend([BG_VAL / "bg_00136.jpg", BG_VAL / "bg_00311.jpg"])
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert bgr is not None, path
        result = eng.process_frame(bgr, params)
        assert (result.get("detections") or []) == [], (path.name, _codes(result))

    # Extra clean negative control bg_00162.jpg stays zero-detection.
    bg162 = cv2.imread(str(BG_VAL / "bg_00162.jpg"), cv2.IMREAD_COLOR)
    assert bg162 is not None
    assert (eng.process_frame(bg162, params).get("detections") or []) == []

    # debug on == off parity on 0005.png.
    image = cv2.imread(str(CLEAN_TEST_IMAGES / "0005.png"), cv2.IMREAD_COLOR)
    assert image is not None
    off = eng.process_frame(image, {**params, "debug": False})
    on = eng.process_frame(image, {**params, "debug": True, "debug_images": False})
    off_sig = [
        (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4),
         bool(d.get("verified")), bool(d.get("needs_review")), str(d.get("review_reason") or ""))
        for d in (off.get("detections") or [])
    ]
    on_sig = [
        (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4),
         bool(d.get("verified")), bool(d.get("needs_review")), str(d.get("review_reason") or ""))
        for d in (on.get("detections") or [])
    ]
    assert off_sig == on_sig, (off_sig, on_sig)
    print("  [OK] negatives_extra_50 controls + bg_00136/bg_00311 0 det; debug on==off")


def run_all() -> int:
    print("[STAGE 3.3 C2 RECALL & TILING TESTS]")
    tests = [
        test_default_constants,
        test_low_conf_cls_gate_unit,
        test_preview_board_and_constructed_boards,
        test_gate_cases_p115_10t_and_value_conflict_50,
        test_negatives_controls_and_debug_parity,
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
        print(f"[SUMMARY] {failed}/{len(tests)} Stage 3.3 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Stage 3.3 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
