"""Regression tests for the upload-pipeline fixes.

Covers:
  - boxes smaller than 20 px (min_box_side is applied to predictions)
  - blurred/low-saturation sign borders (strict gate vs evidence-aware gate)
  - signs clipped by the image border
  - adjacent signs stay separate
  - multi-size images keep a consistent working coordinate system
  - negative controls (text board, foliage, car/logo) stay rejected
  - debug on/off does not change detections and image payload is opt-out

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_upload_pipeline_regressions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.sign_registry import resolve_yolo_label  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"
ASSETS = BACKEND / "app" / "assets" / "qcvn"
OFFICIAL = PROJECT / "preprocessing_output" / "official82"
UPLOAD_PARAMS = {
    "detector_mode": "yolo",
    "yolo_conf": 0.45,
    "yolo_iou": 0.45,
    "yolo_imgsz": 640,
    "agnostic_nms": True,
    "enable_bilateral": True,
    "bilateral_d": 5,
    "sigma_color": 40,
    "sigma_space": 40,
    "enable_clahe": True,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "review_conf": 0.55,
    "enable_tiling": False,
    "enable_multiscale": False,
    "enable_fallback": False,
}


class _Scalar:
    def __init__(self, value):
        self._value = float(value)

    def item(self):
        return self._value


class _Vector:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._values

    def tolist(self):
        return self._values.tolist()


class _Box:
    def __init__(self, bbox, cls_id=0, conf=0.9):
        self.xyxy = [_Vector(bbox)]
        self.cls = [_Scalar(cls_id)]
        self.conf = [_Scalar(conf)]


class _Result:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class _FakeModel:
    def __init__(self, boxes, names):
        self._result = _Result(boxes, names)

    def predict(self, **_kwargs):
        return [self._result]


def load_qcvn(code: str, size: int = 64) -> np.ndarray:
    path = ASSETS / f"{code}.png"
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, path
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = np.clip(img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def evidence(code: str, score: float = 0.99) -> dict:
    return {"code": code, "score": score, "margin": 0.50}


def test_small_box_min_side() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    names = {0: "Cấm đi ngược chiều"}
    fake = _FakeModel([_Box([10, 10, 19, 19], 0, 0.91)], names)
    original = eng.yolo_model
    try:
        eng.yolo_model = fake
        source = np.zeros((640, 640, 3), np.uint8)
        rejected = eng._predict_yolo_boxes(
            source, 0.45, 0.45, 640, True, frame_size=(640, 640), min_box_side=20
        )
        kept = eng._predict_yolo_boxes(
            source, 0.45, 0.45, 640, True, frame_size=(640, 640), min_box_side=8
        )
    finally:
        eng.yolo_model = original
    assert rejected == [], rejected
    assert len(kept) == 1 and kept[0]["bbox"] == [10, 10, 19, 19], kept

    payload = eng._make_detection("P.102", 0.91, [10, 10, 19, 19], (640, 640), 0, "YOLO")
    assert payload is not None
    assert payload["needs_review"] is True and payload["verified"] is False, payload
    print("  [OK] min_box_side keeps tiny proposals when explicitly enabled; tiny box is needs_review")


def test_low_saturation_border() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    sign = load_qcvn("P.104", 64)
    hsv = cv2.cvtColor(sign, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.25
    hsv[:, :, 2] *= 0.65
    hazy = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    meta = resolve_yolo_label("P.104")
    assert eng._color_is_hopeless(hazy, meta), "synthetic haze must still fail the strict gate"
    gate = eng._color_gate_decision(
        hazy, meta, yolo_code="P.104", yolo_conf=0.95,
        cls_best=evidence("P.104"), cls_score=0.99, cls_margin=0.50,
        bits=[], touches_edge=False, fallback=False,
    )
    assert gate["accepted"] is True and gate["reason"] == "prohibitory_red_core", gate
    weak = eng._color_gate_decision(
        hazy, meta, yolo_code="P.104", yolo_conf=0.50,
        cls_best=None, cls_score=0.0, cls_margin=0.0,
        bits=[], touches_edge=False, fallback=False,
    )
    assert weak["accepted"] is False, weak
    print("  [OK] hazy/low-saturation border: strict rejects, independent evidence accepts")


def test_edge_clipped_sign() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    sign = load_qcvn("P.124d", 64)
    clipped = np.full((64, 64, 3), 110, np.uint8)
    clipped[:, 32:] = sign[:, 32:]  # right half of the sign, touching the frame edge
    meta = resolve_yolo_label("P.124d")
    assert eng._color_is_hopeless(clipped, meta), "edge-clipped ring must fail the strict closed-ring gate"
    with_edge = eng._color_gate_decision(
        clipped, meta, yolo_code="P.124d", yolo_conf=0.75,
        cls_best=evidence("P.124d", 0.95), cls_score=0.95, cls_margin=0.40,
        bits=[], touches_edge=True, fallback=False,
    )
    without_edge = eng._color_gate_decision(
        clipped, meta, yolo_code="P.124d", yolo_conf=0.75,
        cls_best=evidence("P.124d", 0.95), cls_score=0.95, cls_margin=0.40,
        bits=[], touches_edge=False, fallback=False,
    )
    assert with_edge["accepted"] is True, with_edge
    assert without_edge["accepted"] is False, without_edge
    print("  [OK] border-clipped sign accepted only with the edge flag and independent evidence")


def test_negative_controls_graded_gate() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    board = np.full((140, 220, 3), 245, np.uint8)
    cv2.putText(board, "CONG TY ABC", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    tree = np.full((120, 120, 3), (40, 130, 45), np.uint8)
    tree = np.clip(
        tree.astype(np.int16) + np.random.default_rng(3).integers(-15, 16, tree.shape), 0, 255
    ).astype(np.uint8)
    car = np.full((120, 160, 3), (75, 80, 85), np.uint8)
    cv2.rectangle(car, (20, 35), (140, 95), (20, 20, 180), -1)
    cv2.circle(car, (45, 95), 12, (20, 20, 20), -1)
    cv2.circle(car, (115, 95), 12, (20, 20, 20), -1)
    leaf = np.full((100, 100, 3), (20, 150, 200), np.uint8)
    leaf = np.clip(
        leaf.astype(np.int16) + np.random.default_rng(5).integers(-25, 26, leaf.shape), 0, 255
    ).astype(np.uint8)
    for crop, code in ((board, "P.106a"), (tree, "W.201a"), (car, "P.106a"), (leaf, "W.242a")):
        meta = resolve_yolo_label(code)
        gate = eng._color_gate_decision(
            crop, meta, yolo_code=code, yolo_conf=0.95,
            cls_best=evidence(code), cls_score=0.99, cls_margin=0.50,
            bits=[], touches_edge=False, fallback=False,
        )
        assert gate["accepted"] is False, (code, gate)
    print("  [OK] text board, green tree, yellow leaf and red car/logo stay rejected by the graded gate")


def test_adjacent_signs_are_not_merged() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    props = [
        {"bbox": [10, 10, 60, 60], "conf": 0.9, "cls_id": 0, "label": "P.102", "tag": "base"},
        {"bbox": [67, 10, 117, 60], "conf": 0.8, "cls_id": 0, "label": "P.102", "tag": "base"},
    ]
    assert len(eng._dedup_proposals(props)) == 2
    print("  [OK] adjacent signs remain two distinct proposals")


def test_multisize_coordinates() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    names = {0: "Cấm đi ngược chiều"}
    # 2000x1500 source -> working frame 1280x960 (scale 0.64).
    fake = _FakeModel([_Box([320, 256, 371, 307], 0, 0.95)], names)
    image = np.full((1500, 2000, 3), 170, np.uint8)
    sign = load_qcvn("P.102", 80)
    image[400:480, 500:580] = sign
    original = eng.yolo_model
    try:
        eng.yolo_model = fake
        result = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True})
    finally:
        eng.yolo_model = original
    assert result["resolution"] == {"width": 1280, "height": 960}, result["resolution"]
    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox_px"]
        assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 960, det
    proposals = result["debug"]["yolo_proposals"]
    mapped = [p for p in proposals if p.get("analysis")]
    assert mapped, proposals
    p = mapped[0]
    assert p["source_shape"] == [1500, 2000], p
    assert abs(p["source_scale"][0] - 2000 / 1280) < 1e-6, p
    assert p["source_min_side"] == 79, p
    assert abs(p["source_min_side"] - 51 * (2000 / 1280)) < 1.0, p
    x1, y1, x2, y2 = p["crop_box"]
    assert 0 <= x1 < x2 <= 2000 and 0 <= y1 < y2 <= 1500, p
    print("  [OK] multi-size image: working resolution 1280x960, crop mapped back to 2000x1500")


def test_trace_classifier_diagnostics() -> None:
    from app.services import vision_engine as ve_module
    from scripts._impl.eval_upload_pipeline_ablation import classifier_diag_from_entry

    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    crop = load_qcvn("P.102", 96)
    original_cls = eng._classify_257
    original_seg = ve_module.segment_and_enhance

    def run(calls, *, yolo_code, yolo_conf, patch_seg=True):
        debug: dict = {}
        count = {"n": 0}

        def fake_cls(_crop):
            idx = min(count["n"], len(calls) - 1)
            count["n"] += 1
            return calls[idx]

        eng._classify_257 = fake_cls
        try:
            if patch_seg:
                ve_module.segment_and_enhance = lambda _crop, **_kwargs: {
                    "found": True, "usable": True, "image": crop.copy(),
                    "mask": np.full(crop.shape[:2], 255, np.uint8),
                    "method": "test", "shape": "circle", "coverage": 1.0, "solidity": 1.0,
                    "bbox": [0, 0, 96, 96], "quality": 1.0, "quad": None,
                }
            result = eng._analyze_crop(
                crop, yolo_code=yolo_code, yolo_conf=yolo_conf,
                yolo_label=yolo_code or "", color_gate_mode="graded",
                code_override_mode="yolo_only", source_min_side=80, debug=debug,
            )
            return result, debug
        finally:
            eng._classify_257 = original_cls
            ve_module.segment_and_enhance = original_seg

    # 1. seg branch wins raw; raw and seg values remain separately visible.
    raw = {"code": "P.106a", "label": "P.106a", "score": 0.55, "margin": 0.05,
           "top": [{"code": "P.106a", "label": "P.106a", "score": 0.55}]}
    seg = {"code": "P.102", "label": "P.102", "score": 0.90, "margin": 0.50,
           "top": [{"code": "P.102", "label": "P.102", "score": 0.90}]}
    _res, dbg = run([raw, seg], yolo_code="P.106a", yolo_conf=0.80)
    diag = classifier_diag_from_entry(dbg)
    assert diag["branch"] == "seg" and diag["seg_ran"] is True, diag
    assert diag["raw"]["code"] == "P.106a" and diag["raw"]["score"] == 0.55, diag
    assert diag["seg"]["code"] == "P.102" and diag["seg"]["score"] == 0.90, diag
    assert diag["gate"]["code"] == "P.102" and diag["gate"]["score"] == 0.90, diag
    assert diag["gate"]["margin"] == 0.50 and diag["gate"]["present"] is True, diag

    # 2. background classifier is explicit (not missing, not zero score).
    bg = {"code": "background", "label": "background", "score": 0.99, "margin": 0.90,
          "top": [{"code": "background", "label": "background", "score": 0.99}]}
    res_bg, dbg_bg = run([bg], yolo_code="P.102", yolo_conf=0.50)
    assert res_bg is None and dbg_bg["reject_reason"] == "classifier_background", dbg_bg
    diag_bg = classifier_diag_from_entry(dbg_bg)
    assert diag_bg["raw"]["is_background"] is True and diag_bg["raw"]["code"] == "background", diag_bg
    assert diag_bg["gate"]["present"] is False and diag_bg["gate"]["score"] is None, diag_bg
    assert diag_bg["gate"]["status"] == "background_rejected", diag_bg
    assert diag_bg["dropped_background"] is True, diag_bg
    assert dbg_bg["reject_context"].get("classifier_diag") is not None, dbg_bg

    # 3. genuine zero score stays distinct from missing data.
    zero = {"code": "P.102", "label": "P.102", "score": 0.0, "margin": 0.0,
            "top": [{"code": "P.102", "label": "P.102", "score": 0.0}]}
    _res_zero, dbg_zero = run([zero], yolo_code="P.102", yolo_conf=0.50, patch_seg=False)
    diag_zero = classifier_diag_from_entry(dbg_zero)
    assert diag_zero["gate"]["present"] is True and diag_zero["gate"]["code"] == "P.102", diag_zero
    assert diag_zero["gate"]["score"] == 0.0 and diag_zero["gate"]["status"] == "zero_score", diag_zero
    assert diag_zero["gate"]["score_passed"] == 0.0, diag_zero

    # 4. Missing classifier data is marked missing, never fabricated as score 0.
    _res_missing, dbg_missing = run([None], yolo_code="P.102", yolo_conf=0.50, patch_seg=False)
    diag_missing = classifier_diag_from_entry(dbg_missing)
    assert diag_missing["raw"]["present"] is False and diag_missing["raw"]["score"] is None, diag_missing
    assert diag_missing["raw"]["status"] == "missing", diag_missing
    assert diag_missing["gate"]["present"] is False and diag_missing["gate"]["score"] is None, diag_missing
    assert diag_missing["gate"]["status"] == "missing", diag_missing
    empty = classifier_diag_from_entry({})
    assert empty["gate"]["present"] is False and empty["gate"]["score"] is None, empty
    assert empty["raw"]["present"] is False and empty["raw"]["status"] == "not_run", empty
    print("  [OK] trace classifier diag: seg wins raw, background and zero score kept distinct from missing")


def test_source_side_resolutions_border_tile() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    names = {0: "Cấm đi ngược chiều"}
    original_classify = eng._classify_257
    original_model = eng.yolo_model
    eng._classify_257 = lambda _crop: {
        "code": "P.102", "label": "P.102", "score": 0.95, "margin": 0.80,
        "top": [{"code": "P.102", "label": "P.102", "score": 0.95}],
    }
    cases = [
        ((640, 480), (640, 480), (100, 100, 150, 150)),
        ((1280, 720), (1280, 720), (100, 100, 150, 150)),
        ((1920, 1080), (1280, 720), (100, 100, 150, 150)),
        ((1080, 1920), (720, 1280), (100, 100, 150, 150)),
    ]
    try:
        for (sw, sh), (ww, whr), det_box in cases:
            sx, sy = sw / float(ww), sh / float(whr)
            source_box = [
                int(round(det_box[0] * sx)), int(round(det_box[1] * sy)),
                int(round(det_box[2] * sx)), int(round(det_box[3] * sy)),
            ]
            image = np.full((sh, sw, 3), 170, np.uint8)
            side = min(source_box[2] - source_box[0], source_box[3] - source_box[1])
            sign = load_qcvn("P.102", max(8, side))
            image[source_box[1]:source_box[1] + sign.shape[0],
                  source_box[0]:source_box[0] + sign.shape[1]] = sign
            eng.yolo_model = _FakeModel([_Box(list(det_box), 0, 0.95)], names)
            result = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True})
            mapped = [p for p in result["debug"]["yolo_proposals"] if p.get("analysis")]
            assert mapped, (sw, sh, result["debug"]["yolo_proposals"])
            p = mapped[0]
            expected = int(min((det_box[2] - det_box[0]) * sx,
                               (det_box[3] - det_box[1]) * sy))
            assert p["source_shape"] == [sh, sw], p
            assert abs(p["source_scale"][0] - sx) < 1e-6 and abs(p["source_scale"][1] - sy) < 1e-6, p
            assert p["det_frame_shape"] == [whr, ww], p
            assert p["source_min_side"] == expected, (sw, sh, expected, p)
            cx1, cy1, cx2, cy2 = p["crop_box"]
            assert 0 <= cx1 < cx2 <= sw and 0 <= cy1 < cy2 <= sh, p
            assert result["resolution"] == {"width": ww, "height": whr}, result["resolution"]

        # Edge-clipped box: crop mapping stays in-bounds and source_min_side is
        # still measured from the unpadded source box.
        image = np.full((720, 1280, 3), 170, np.uint8)
        image[0:50, 0:50] = load_qcvn("P.102", 50)
        eng.yolo_model = _FakeModel([_Box([0, 0, 50, 50], 0, 0.95)], names)
        edge = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True})
        edge_p = next(p for p in edge["debug"]["yolo_proposals"] if p.get("analysis"))
        assert edge_p["source_min_side"] == 50, edge_p
        assert edge_p["crop_box"][0] == 0 and edge_p["crop_box"][1] == 0, edge_p
        assert edge_p["crop_box"][2] <= 1280 and edge_p["crop_box"][3] <= 720, edge_p

        # Tile proposal on a 1920x1080 source: the offset box lives in the
        # 1280x720 working frame; source_min_side/scale map it back to 1920x1080.
        class _TileModel:
            model_names = names

            def predict(self, *, source, **_kwargs):
                if source.shape[:2] == (720, 1280):
                    return [_Result([], self.model_names)]
                return [_Result([_Box([10, 10, 60, 60], 0, 0.90)], self.model_names)]

        sw, sh = 1920, 1080
        sx, sy = sw / 1280.0, sh / 720.0
        image = np.full((sh, sw, 3), 170, np.uint8)
        sign = load_qcvn("P.102", 75)
        for ox, oy in ((0, 0), (577, 0), (0, 324), (577, 324)):
            x0 = int(round((ox + 10) * sx))
            y0 = int(round((oy + 10) * sy))
            image[y0:y0 + sign.shape[0], x0:x0 + sign.shape[1]] = sign
        eng.yolo_model = _TileModel()
        tiled = eng.process_frame(image, {
            **UPLOAD_PARAMS, "enable_tiling": True, "enable_multiscale": False, "debug": True,
        })
        tiles = [p for p in tiled["debug"]["yolo_proposals"]
                 if p.get("tag") == "tile" and p.get("source_min_side") is not None]
        assert tiles, tiled["debug"]["yolo_proposals"]
        for p in tiles:
            assert p["source_shape"] == [sh, sw], p
            assert p["source_min_side"] == 75, p
            assert abs(p["source_scale"][0] - sx) < 1e-6 and abs(p["source_scale"][1] - sy) < 1e-6, p

        # Review flag uses the source-side measurement: same working-frame box
        # is acceptable at source_min_side=30 but review at 18.
        eng._classify_257 = original_classify
        ok = eng._make_detection("P.102", 0.90, [100, 100, 115, 200], (1000, 1000),
                                 0, "YOLO", source_min_side=30)
        small = eng._make_detection("P.102", 0.90, [100, 100, 115, 200], (1000, 1000),
                                    0, "YOLO", source_min_side=18)
        assert ok is not None and ok["verified"] is True and ok["needs_review"] is False, ok
        assert small is not None and small["verified"] is False and small["needs_review"] is True, small
    finally:
        eng._classify_257 = original_classify
        eng.yolo_model = original_model
    print("  [OK] source_min_side maps 640/1280/1920/portrait/border/tile to source pixels before padding")


def test_debug_toggle_and_payload() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    image = np.full((320, 480, 3), 170, np.uint8)
    off = eng.process_frame(image, UPLOAD_PARAMS)
    on = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
    assert "debug" not in off
    assert on["debug"]["enabled"] is True
    assert [(d["code"], tuple(d["bbox_px"])) for d in off["detections"]] == [
        (d["code"], tuple(d["bbox_px"])) for d in on["detections"]
    ]
    assert all("_proposal_id" not in d for d in off["detections"])
    assert all("_proposal_id" in d for d in on["detections"])
    assert all("crop_data_url" not in p for p in on["debug"]["yolo_proposals"])
    reject_debug: dict = {}
    rejected = eng._analyze_crop(
        np.full((64, 64, 3), 245, np.uint8), yolo_code="P.106a", yolo_conf=0.90,
        yolo_label="Cấm đi ngược chiều", color_gate_mode="strict", debug=reject_debug,
    )
    assert rejected is None and reject_debug["status"] == "rejected", reject_debug
    assert reject_debug.get("reject_reason"), reject_debug
    ctx = reject_debug.get("reject_context") or {}
    assert ctx.get("yolo_code") == "P.106a" and ctx.get("yolo_conf") == 0.9, ctx
    assert "cls_best" in ctx and "matcher" in ctx and "color_gate" in ctx, ctx
    assert "raw_top" in ctx and "pre_gate_code" in ctx, ctx
    print("  [OK] debug off/on produces identical detections; reject logs reason and per-code scores")


def test_value_family_and_size_guard() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)

    def analyze(asset, size, source_side, yolo, yolo_conf, cls_code, score, margin,
                *, matcher_result=None, refiner_min_side=0):
        original = eng._classify_257
        original_matcher = eng.prohibitory_matcher.match
        try:
            eng._classify_257 = lambda _crop: {
                "code": cls_code, "label": cls_code, "score": score, "margin": margin,
                "top": [{"code": cls_code, "label": cls_code, "score": score}],
            }
            eng.prohibitory_matcher.match = lambda _crop: matcher_result
            return eng._analyze_crop(
                load_qcvn(asset, size),
                yolo_code=yolo, yolo_conf=yolo_conf, yolo_label=yolo,
                color_gate_mode="graded", code_override_mode="yolo_only",
                source_min_side=source_side, refiner_min_side=refiner_min_side,
            )
        finally:
            eng._classify_257 = original
            eng.prohibitory_matcher.match = original_matcher

    detector_codes = eng._detector_value_codes()
    assert {"P.127-10", "P.127-20", "P.127-70", "P.127-90", "P.127-100",
            "P.127-110", "P.127-120"} <= detector_codes, detector_codes
    assert "P.127-25" not in detector_codes, detector_codes

    # Every speed step supported by the loaded detector can be moved with a
    # large-enough ROI and strong, high-margin classifier evidence.
    for target in ("P.127-10", "P.127-20", "P.127-70", "P.127-90",
                   "P.127-100", "P.127-110", "P.127-120"):
        moved = analyze(target, 64, 64, "P.127-30", 0.90, target, 0.85, 0.40)
        assert moved is not None and moved["code"] == target, (target, moved)

    tiny = analyze("P.127-60", 64, 24, "P.127-60", 0.90, "P.127-40", 0.99, 0.90)
    assert tiny is not None and tiny["code"] == "P.127-60", tiny
    changed = analyze("P.127-60", 64, 32, "P.127-60", 0.90, "P.127-40", 0.85, 0.40)
    assert changed is not None and changed["code"] == "P.127-40", changed
    same_blocked = analyze("P.127-30", 64, 64, "P.127-30", 0.90, "P.127-20", 0.70, 0.30)
    assert same_blocked is not None and same_blocked["code"] == "P.127-30", same_blocked
    same_ok = analyze("P.127-20", 64, 64, "P.127-30", 0.90, "P.127-20", 0.85, 0.40)
    assert same_ok is not None and same_ok["code"] == "P.127-20", same_ok

    # A confident detector speed may not be changed to a speed class that the
    # loaded detector does not contain (15/25/35 are classifier-only).
    outside = analyze("P.127-60", 64, 64, "P.127-60", 0.90, "P.127-25", 0.99, 0.90)
    assert outside is not None and outside["code"] == "P.127-60", outside
    assert outside["needs_review"] is True and outside["verified"] is False, outside
    assert outside["confidence"] <= 0.90 + 1e-6, outside

    # Cross-family/unit confusion (speed vs height/width/weight/load) is blocked
    # and the old code's high classifier score is never borrowed.
    for cls_code, yolo, asset in (
        ("P.127-100", "P.115", "P.115"),
        ("P.117-3.3m", "P.127-60", "P.127-60"),
        ("P.115-10t", "P.127-60", "P.127-60"),
        ("P.127-60", "R.306-60", "R.306"),
    ):
        cross = analyze(asset, 96, 96, yolo, 0.90, cls_code, 0.99, 0.90)
        assert cross is not None and cross["code"] == yolo, (cls_code, cross)
        assert cross["needs_review"] is True and cross["verified"] is False, cross
        assert cross["confidence"] < 0.98, cross

    # Confident speed codes are not flipped to height/weight classes, and
    # P.124a/P.124d/P.112 symbol/icon guards keep the YOLO code; strong
    # classifier disagreement marks review and keeps the detector's own score.
    kept = analyze("P.130", 64, 64, "P.130", 0.95, "P.127-60", 0.95, 0.90)
    assert kept is not None and kept["code"] == "P.130", kept

    # Safe internal-prohibitory branch B: needs very high score/margin or
    # matcher agreement; symbol guards and icon-family targets stay protected.
    safe_b = analyze("P.130", 96, 96, "P.130", 0.95, "P.107", 0.99, 0.90)
    assert safe_b is not None and safe_b["code"] == "P.107", safe_b
    assert "cls257" in safe_b["bits"], safe_b
    below_b = analyze("P.130", 96, 96, "P.130", 0.95, "P.107", 0.95, 0.50)
    assert below_b is not None and below_b["code"] == "P.130", below_b
    matcher_b = analyze(
        "P.130", 96, 96, "P.130", 0.95, "P.107", 0.95, 0.50,
        matcher_result={
            "best_code": "P.107", "best_score": 0.60, "margin": 0.10,
            "scores": {"P.130": 0.20, "P.107": 0.60},
        },
    )
    assert matcher_b is not None and matcher_b["code"] == "P.107", matcher_b
    for asset, yolo, cls_code in (
        ("P.107", "P.107", "P.130"),
        ("P.124a", "P.124a", "P.124d"),
        ("P.124d", "P.124d", "P.112"),
        ("P.112", "P.112", "P.104"),
    ):
        kept = analyze(asset, 96, 96, yolo, 0.80, cls_code, 0.99, 0.90)
        assert kept is not None and kept["code"] == yolo, (asset, cls_code, kept)
        assert kept["needs_review"] is True and kept["verified"] is False, kept
        assert kept["confidence"] <= 0.80 + 1e-6, kept

    # Strong YOLO+classifier consensus must not be broken by a weak-margin
    # template matcher override (root-cause P1.1).
    independent = analyze(
        "P.130", 96, 96, "P.130", 0.90, "P.130", 0.99, 0.90,
        matcher_result={
            "best_code": "P.107", "best_score": 0.60, "margin": 0.10,
            "scores": {"P.130": 0.20, "P.107": 0.60},
        },
    )
    assert independent is not None and independent["code"] == "P.130", independent
    assert "matcher" not in independent.get("bits", []), independent

    # When classifier and YOLO disagree, matcher rescue is still allowed.
    disagreed = analyze(
        "P.130", 96, 96, "P.130", 0.90, "P.124c", 0.50, 0.10,
        matcher_result={
            "best_code": "P.107", "best_score": 0.60, "margin": 0.10,
            "scores": {"P.130": 0.20, "P.107": 0.60},
        },
    )
    assert disagreed is not None and disagreed["code"] == "P.107", disagreed
    assert "matcher" in disagreed.get("bits", []), disagreed
    assert abs(disagreed["confidence"] - 0.60) < 1e-6, disagreed

    # refiner_min_side compares the unpadded source side, not the padded crop.
    no_refine = analyze("P.117", 96, 24, "P.127-30", 0.90, "P.127-30", 0.85, 0.40,
                        refiner_min_side=48)
    assert no_refine is not None and no_refine["code"] == "P.127-30", no_refine
    refined = analyze("P.117", 96, 64, "P.127-30", 0.90, "P.127-30", 0.85, 0.40,
                      refiner_min_side=48)
    assert refined is not None and refined["code"] == "P.117", refined
    assert refined["needs_review"] is True and refined["verified"] is False, refined
    assert refined["confidence"] < 0.98, refined
    print("  [OK] cls257_value uses source-side, detector-supported speed set and base families; "
          "strong conflicts review without borrowing scores")


def test_fallback_context_gate() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    existing = [{"bbox_px": [100, 100, 200, 200]}]
    crop = load_qcvn("P.106a", 64)
    box = [100, 210, 200, 300]

    def decision(code, bits=(), matcher=0.0, cls=0.0, crop_img=None, value_text="",
                 matcher_code=None, cls_code=None, face_shape="", existing_boxes=None):
        return eng._fallback_context_decision(
            {
                "code": code,
                "bits": list(bits),
                "matcher_score": matcher,
                "cls_score": cls,
                "matcher_code": code if matcher_code is None else matcher_code,
                "cls_code": code if cls_code is None else cls_code,
                "face_shape": face_shape,
                "value": {"text": value_text},
            },
            crop_img if crop_img is not None else crop,
            box, (640, 640), existing_boxes if existing_boxes is not None else existing,
        )

    assert decision("P.106a", ("green_guide_rule",)) == (False, "fallback_guide_with_yolo")
    assert decision("P.106a", matcher=0.70, cls=0.80) == (True, "")
    assert decision("P.106a", matcher=0.60, cls=0.80)[0] is False
    assert decision("P.106a", matcher=0.70, cls=0.70)[0] is False
    assert decision("P.106a", matcher=0.70, cls=0.80, matcher_code="P.102")[0] is False
    assert decision("I.408", matcher=0.90, cls=0.90)[0] is False
    assert decision("S.508b", ("ocr_place",))[0] is False
    assert decision("S.508b", ("ocr_place",), value_text="abc")[0] is False
    assert decision("S.508b", ("ocr_place",), value_text="7:30-10:30")[0] is True
    assert decision("R.122", ("stop_verifier",), cls=0.80, cls_code="R.122")[0] is True
    assert decision("R.122", ("stop_verifier",), cls=0.50, cls_code="R.122")[0] is False
    far = [{"bbox_px": [500, 500, 600, 600]}]
    assert decision("R.122", ("stop_verifier",), cls=0.80, cls_code="R.122",
                    existing_boxes=far)[0] is False
    w208 = load_qcvn("W.208", 96)
    assert decision("W.208", crop_img=w208)[0] is True
    grid = [{"bbox_px": [x, y, x + 60, y + 60]} for y in (40, 140) for x in (40, 120, 200)]
    assert decision("R.308b", ("face_check",), face_shape="blue_disc",
                    existing_boxes=grid)[0] is True
    assert decision("R.308b", ("face_check",), face_shape="blue_disc")[0] is False
    print("  [OK] fallback with YOLO context keeps plates/STOP/W.208/board blue-disc/consensus boxes")


def test_warning_core_review_size() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    blank = np.full((160, 160, 3), (238, 244, 248), np.uint8)
    tri = np.array([[80, 20], [20, 140], [140, 140]], np.int32)
    cv2.fillPoly(blank, [tri], (40, 220, 240))
    cv2.polylines(blank, [tri], True, (20, 20, 220), 8)
    assert eng._warning_core_really_empty(blank) is True
    assert eng._warning_core_really_empty(load_qcvn("W.201a", 64)) is False
    assert eng._warning_core_really_empty(load_qcvn("W.201a", 24)) is False
    print("  [OK] empty_core_review only for large flat warning cores")


def test_real_small_sign_regression() -> None:
    image_path = OFFICIAL / "test" / "images" / "0617.jpg"
    if not image_path.is_file():
        print("  [SKIP] official82/test/0617.jpg not available")
        return
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    image = cv2.imread(str(image_path))
    assert image is not None
    result = eng.process_frame(
        image,
        {**UPLOAD_PARAMS, "min_box_side": 8, "enable_tiling": True, "enable_multiscale": True},
    )
    codes = {d["code"]: d for d in result["detections"]}
    assert "P.130" in codes, codes
    tiny = codes["P.130"]
    assert tiny["bbox_px"][2] - tiny["bbox_px"][0] < 20, tiny
    assert tiny["needs_review"] is True and tiny["verified"] is False, tiny
    print("  [OK] 0617.jpg: sub-20 px P.130 recovered from source crop, marked needs_review")


def test_small_sign_rescue_rule() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    blank = np.full((18, 18, 3), 245, np.uint8)
    red_white = np.full((16, 16, 3), 235, np.uint8)
    red_white[:, :5] = (0, 0, 210)
    grey = np.full((16, 16, 3), 30, np.uint8)
    blue_disc = np.full((16, 16, 3), (210, 80, 20), np.uint8)
    blue_disc[6:10, 6:10] = (235, 235, 235)

    def gate(
        roi, inner, code, cls_code, score=0.96, margin=0.90, *, yolo_conf=0.50,
        yolo_code=None, side=14, fallback=False, cls_present=True,
    ):
        meta = resolve_yolo_label(code)
        cls_best = None
        if cls_present:
            cls_best = {
                "code": cls_code, "label": cls_code, "score": score, "margin": margin,
                "top": [{"code": cls_code, "label": cls_code, "score": score}],
            }
        return eng._color_gate_decision(
            roi, meta, yolo_code=None if fallback else (yolo_code or code),
            yolo_conf=yolo_conf, cls_best=cls_best,
            cls_score=score if cls_best else 0.0,
            cls_margin=margin if cls_best else 0.0,
            bits=[], touches_edge=False, fallback=fallback,
            source_min_side=side, inner_bgr=inner,
        )

    accepted = gate(blank, red_white, "P.127-60", "P.127-60")
    assert accepted["accepted"] is True and accepted["reason"] == "small_sign_rescue", accepted
    assert accepted["evidence"] == 2, accepted
    assert accepted["rescue"]["path"] == "classifier_colour", accepted
    # Different speed value must never borrow the other class's score.
    conflict = gate(blank, red_white, "P.127-60", "P.127-40")
    assert conflict["accepted"] is False, conflict
    # Background / missing classifier cannot rescue.
    assert gate(blank, red_white, "P.127-60", "P.127-60", cls_present=False)["accepted"] is False
    bg = gate(blank, red_white, "P.127-60", "background", score=0.99, margin=0.99)
    assert bg["accepted"] is False, bg
    # Colour inconsistent with the code family is rejected even with score 1.
    assert gate(blank, grey, "P.127-60", "P.127-60", score=0.99, margin=0.99)["accepted"] is False
    # White-face speed sign needs the stricter score/margin branch.
    white = np.full((16, 16, 3), 235, np.uint8)
    white_ok = gate(blank, white, "P.127-60", "P.127-60", score=0.95, margin=0.90)
    assert white_ok["accepted"] is True and white_ok["reason"] == "small_sign_rescue", white_ok
    assert gate(blank, white, "P.127-60", "P.127-60", score=0.60, margin=0.30)["accepted"] is False
    # Rule is limited to tiny YOLO proposals, never fallback or larger boxes.
    assert gate(blank, red_white, "P.127-60", "P.127-60", side=20)["accepted"] is False
    assert gate(blank, red_white, "P.127-60", "P.127-60", side=0)["accepted"] is False
    assert gate(blank, red_white, "P.127-60", "P.127-60", fallback=True)["accepted"] is False
    # Tiny high-confidence YOLO proposal with some sign colour survives even
    # when the classifier disagrees / is under-confident (review-only path C).
    yolo_only = gate(
        blank, red_white, "P.127-60", "P.127-40",
        score=0.40, margin=0.10, yolo_conf=0.80,
    )
    assert yolo_only["accepted"] is True and yolo_only["reason"] == "small_sign_rescue", yolo_only
    assert yolo_only["rescue"]["path"] == "yolo_confirmed", yolo_only
    assert gate(
        blank, red_white, "P.127-60", "P.127-40",
        score=0.40, margin=0.10, yolo_conf=0.70,
    )["accepted"] is False
    assert gate(
        blank, grey, "P.127-60", "P.127-60",
        score=0.40, margin=0.10, yolo_conf=0.90,
    )["accepted"] is False

    # Blue-disc path: classifier reads another direction; its score is not used.
    blue_ok = gate(
        blank, blue_disc, "R.302a", "R.301h", score=0.99, margin=0.99,
        yolo_conf=0.60, side=12,
    )
    assert blue_ok["accepted"] is True and blue_ok["reason"] == "small_sign_rescue", blue_ok
    assert blue_ok["evidence"] == 1 and blue_ok["rescue"]["path"] == "blue_disc_colour", blue_ok
    assert "not used" in blue_ok["rescue"]["note"], blue_ok
    assert gate(blank, blue_disc, "R.302a", "R.301h", cls_present=False,
                yolo_conf=0.60, side=12)["accepted"] is False
    flat = np.full((16, 16, 3), (210, 80, 20), np.uint8)
    assert gate(blank, flat, "R.302a", "R.301h", yolo_conf=0.60, side=12)["accepted"] is False
    non_square = np.full((16, 28, 3), (210, 80, 20), np.uint8)
    non_square[6:10, 12:16] = (235, 235, 235)
    assert gate(blank, non_square, "R.302a", "R.301h", yolo_conf=0.60, side=12)["accepted"] is False

    # Direct analysis keeps the detector code and always flags review.
    original_cls = eng._classify_257

    def fake_cls(_crop):
        return {
            "code": "R.301h", "label": "R.301h", "score": 0.99, "margin": 0.90,
            "top": [{"code": "R.301h", "label": "R.301h", "score": 0.99}],
        }

    try:
        eng._classify_257 = fake_cls
        crop = np.full((16, 16, 3), 180, np.uint8)
        crop[4:12, 4:12] = (210, 80, 20)
        analyzed = eng._analyze_crop(
            crop, yolo_code="R.302a", yolo_conf=0.60, yolo_label="Hướng phải đi vòng",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=8, inner_crop=blue_disc,
        )
    finally:
        eng._classify_257 = original_cls
    assert analyzed is not None and analyzed["code"] == "R.302a", analyzed
    assert analyzed["needs_review"] is True and analyzed["verified"] is False, analyzed
    assert analyzed["review_reason"] == "small_sign_rescue", analyzed
    assert "small_sign_rescue" in analyzed["bits"], analyzed
    print("  [OK] small-sign rescue: exact classifier+inner colour or blue-disc evidence, review only, conflicts blocked")


def test_small_sign_rescue_pipeline_and_merge() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    image_path = OFFICIAL / "val" / "images" / "1066.jpg"
    image = cv2.imread(str(image_path))
    assert image is not None and image.shape[:2] == (640, 640), image_path
    names = {0: "Cấm đi ngược chiều"}
    original_cls = eng._classify_257
    original_model = eng.yolo_model

    def fake_cls(_crop):
        return {
            "code": "P.102", "label": "P.102", "score": 0.9667, "margin": 0.9349,
            "top": [{"code": "P.102", "label": "P.102", "score": 0.9667}],
        }

    def run(debug):
        return eng._run_yolo_detections(
            image, 0.45, 0.45, 640, True, classify_src=image,
            enable_tiling=False, enable_multiscale=False, review_conf=0.55,
            min_box_side=8, color_gate_mode="graded", keep_edge_clipped=True,
            code_override_mode="yolo_only", refiner_min_side=48,
            fast_stream=False, debug=debug,
        )

    try:
        eng._classify_257 = fake_cls
        # Real P.102 crop from 1066.jpg that the baseline colour gate rejects
        # (20x19 padded crop, 12x11 exact box).
        eng.yolo_model = _FakeModel([_Box([20, 309, 31, 321], 0, 0.5775)], names)
        entries: list[dict] = []
        dets = run(entries)
        dets_off = run(None)
    finally:
        eng._classify_257 = original_cls
        eng.yolo_model = original_model
    assert len(dets) == 1, dets
    det = dets[0]
    assert det["code"] == "P.102", det
    assert det["verified"] is False and det["needs_review"] is True, det
    assert det["review_reason"] == "small_sign_rescue", det
    assert "small_sign_rescue" in det["detection_reason"], det
    assert det["code_source"] == "small_sign_rescue", det
    analysis = [e for e in entries if e.get("analysis") and e.get("final_code") == "P.102"]
    assert analysis, entries
    entry = analysis[0]
    assert entry["source_min_side"] == 11 and entry["crop_shape"] == [20, 19], entry
    assert entry["color_gate"]["reason"] == "small_sign_rescue", entry["color_gate"]
    assert entry["color_gate"]["rescue"]["path"] == "classifier_colour", entry["color_gate"]
    assert entry["after_color_gate"]["passed"] is True, entry["after_color_gate"]
    assert entry["padding_diag"]["inner"]["shape"] == [12, 11], entry["padding_diag"]
    assert entry["padding_diag"]["padded"]["shape"] == [20, 19], entry["padding_diag"]
    summary = lambda items: [
        (d["code"], tuple(d["bbox_px"]), d["verified"], d["needs_review"],
         d["review_reason"], d["detection_reason"], d["code_source"], d["confidence"])
        for d in items
    ]
    assert summary(dets) == summary(dets_off), (summary(dets), summary(dets_off))
    assert all(k not in det for k in ("debug", "padding_diag", "color_gate", "rescue"))

    # Merge keeps verified/good boxes and adjacent small signs; a rescued box
    # can never displace a verified detection of the same sign.
    verified = {
        "code": "P.102", "bbox_px": [100, 100, 200, 200], "confidence": 0.80,
        "verified": True, "needs_review": False, "_proposal_id": 1,
    }
    rescued_same = {
        "code": "P.102", "bbox_px": [105, 105, 195, 195], "confidence": 0.99,
        "verified": False, "needs_review": True, "_proposal_id": 2,
    }
    kept = eng._merge_detections([rescued_same, verified], iou_thresh=0.55)
    assert len(kept) == 1 and kept[0]["_proposal_id"] == 1, kept
    left = {**rescued_same, "bbox_px": [100, 100, 140, 140], "_proposal_id": 3}
    right = {**rescued_same, "bbox_px": [145, 100, 185, 140], "_proposal_id": 4}
    assert len(eng._merge_detections([left, right], iou_thresh=0.55)) == 2

    # A tiny rescue box must not shift board detection for existing detections.
    board_image = np.full((640, 640, 3), 235, np.uint8)
    base_dets = [
        {"bbox_px": [543, 140, 638, 203], "codex": 0},
        {"bbox_px": [547, 272, 575, 299], "codex": 1},
        {"bbox_px": [548, 300, 575, 323], "codex": 2},
        {"bbox_px": [237, 278, 253, 293], "codex": 3},
        {"bbox_px": [237, 294, 252, 310], "codex": 4},
        {"bbox_px": [324, 338, 332, 347], "codex": 5},
    ]
    rescued_tiny = {
        "bbox_px": [398, 332, 406, 343], "code": "I.434a",
        "detection_reason": "small_sign_rescue", "needs_review": True, "verified": False,
    }
    base_board = eng._detect_sign_board(base_dets, board_image)
    assert base_board is not None, base_board
    filtered = eng._board_detection_candidates(base_dets + [rescued_tiny])
    assert filtered == base_dets, filtered
    assert eng._detect_sign_board(filtered, board_image) == base_board
    print("  [OK] rescue survives pipeline with review flags, debug parity, safe merge and board isolation")


def test_trace_records_and_matching() -> None:
    from scripts._impl.eval_upload_pipeline_ablation import trace_image

    boxes = [
        [10.0, 10.0, 40.0, 40.0],
        [100.0, 10.0, 130.0, 40.0],
        [200.0, 10.0, 230.0, 40.0],
        [300.0, 10.0, 330.0, 40.0],
        [400.0, 10.0, 430.0, 40.0],
    ]
    gt = {
        "boxes": boxes,
        "codes": ["P.102"] * 5,
        "ids": [0, 1, 2, 3, 4],
        "sizes": [30.0] * 5,
        "size_px": [640, 640],
    }

    def raw_entry(pid, bbox):
        return {
            "source": "yolo", "tag": "base", "proposal_id": pid,
            "det_bbox": [int(v) for v in bbox], "yolo_conf": 0.70,
            "label": "Cấm đi ngược chiều", "status": "raw_proposal",
        }

    def analysis_entry(pid, bbox, *, status="accepted", reject_reason=None,
                       gate_accepted=True, gate_reason="strict_gate_passed",
                       after_passed=True):
        return {
            "source": "yolo", "tag": "base", "proposal_id": pid, "analysis": True,
            "det_bbox": [int(v) for v in bbox],
            "det_size_px": [int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])],
            "det_frame_shape": [640, 640], "source_shape": [640, 640],
            "source_scale": [1.0, 1.0], "source_bbox_raw": list(bbox),
            "source_size_raw": [bbox[2] - bbox[0], bbox[3] - bbox[1]],
            "source_min_side": int(bbox[2] - bbox[0]), "touches_edge": False,
            "yolo_code": "P.102", "yolo_label": "P.102", "yolo_conf": 0.70,
            "pre_gate_code": "P.102",
            "final_code": "P.102" if status == "accepted" else None,
            "status": status, "reject_reason": reject_reason,
            "bits": [], "pre_gate_bits": [],
            "color_gate": {
                "accepted": gate_accepted, "reason": gate_reason, "evidence": 0,
            },
            "after_color_gate": {
                "passed": after_passed, "code": "P.102" if after_passed else None,
                "pre_gate_code": "P.102", "gate_applied": True,
                "reason": gate_reason, "evidence": 0,
            },
        }

    entries: list[dict] = []
    for pid, bbox, kwargs in (
        (1, boxes[0], {}),
        (2, boxes[1], {
            "status": "rejected", "reject_reason": "color_gate_hopeless",
            "gate_accepted": False, "gate_reason": "no_independent_evidence",
            "after_passed": False,
        }),
        (3, boxes[2], {"status": "rejected", "reject_reason": "tiny_box_conflicting_views"}),
        (4, boxes[3], {}),
        (5, boxes[4], {}),
    ):
        entries.append(raw_entry(pid, bbox))
        entries.append(analysis_entry(pid, bbox, **kwargs))
    entries.append({
        "source": "merge", "proposal_id": 5, "det_bbox": [int(v) for v in boxes[4]],
        "final_code": "P.102", "confidence": 0.90, "status": "rejected",
        "reject_reason": "merge_iou",
    })

    def prop(pid, bbox, code, entry):
        return {"bbox": list(bbox), "code": code, "entry": entry}

    analysis_by_pid = {e["proposal_id"]: e for e in entries if e.get("analysis")}
    s7 = [
        prop(pid, boxes[pid - 1], "P.102", analysis_by_pid[pid])
        for pid in range(1, 6)
    ]
    s8 = [
        prop(1, boxes[0], "P.102", analysis_by_pid[1]),
        prop(4, boxes[3], "P.104", analysis_by_pid[4]),  # code changed at S8
        prop(5, boxes[4], "P.102", analysis_by_pid[5]),
    ]
    final_dets = [
        {"_proposal_id": 1, "code": "P.102", "bbox_px": [int(v) for v in boxes[0]],
         "confidence": 0.9, "verified": True, "needs_review": False, "review_reason": "",
         "detection_reason": "", "source_engine": "YOLO", "code_source": "yolo"},
        {"_proposal_id": 4, "code": "P.104", "bbox_px": [int(v) for v in boxes[3]],
         "confidence": 0.9, "verified": False, "needs_review": True,
         "review_reason": "classifier_disagrees", "detection_reason": "",
         "source_engine": "YOLO", "code_source": "yolo"},
    ]
    stages = {
        "S7_after_classifier": s7,
        "S8_after_color_gate": s8,
        "S9_after_fallback": s8,
        "S10_final_merged": [
            {"bbox": [float(v) for v in d["bbox_px"]], "code": d["code"], "entry": d}
            for d in final_dets
        ],  # final props carry _proposal_id only, like process_frame detections
    }
    bundle = trace_image(gt, stages, entries, final_dets, "trace.jpg")
    by_pid = {c["proposal_id"]: c for c in bundle["candidates"]}
    assert by_pid[1]["decision"] == "kept", by_pid[1]
    assert by_pid[2]["decision"] == "rejected_color_gate", by_pid[2]
    assert by_pid[3]["decision"] == "rejected_after_color_gate", by_pid[3]
    assert by_pid[4]["decision"] == "kept", by_pid[4]
    assert by_pid[5]["decision"] == "merge_dropped", by_pid[5]
    # Analysis-entry source fields must survive merging with the raw profile entry.
    assert by_pid[1]["source_min_side"] == 30 and by_pid[1]["source_size_raw"] == [30.0, 30.0], by_pid[1]
    assert by_pid[1]["source_shape"] == [640, 640] and by_pid[1]["raw_profile"] is not None, by_pid[1]
    assert by_pid[1]["stages"]["after_gate"]["present"] is True, by_pid[1]["stages"]
    assert by_pid[1]["stages"]["S10"]["result"] == "tp", by_pid[1]["stages"]
    assert by_pid[2]["stages"]["after_gate"]["present"] is False, by_pid[2]["stages"]
    assert by_pid[5]["stages"]["S8"]["result"] == "tp", by_pid[5]["stages"]
    assert by_pid[5]["stages"]["S10"]["present"] is False, by_pid[5]["stages"]
    causes = {
        r["s7_bbox"][0]: r["loss_cause"] for r in bundle["s7_s8_loss_records"]
    }
    assert causes[100.0] == "color_gate_rejected", causes
    assert causes[200.0] == "iou_rematch_or_dedupe_after_gate", causes
    assert causes[300.0] == "code_change_or_iou_rematch_at_s8", causes
    gt_loss = {g["gt_index"]: g for g in bundle["gt_records"]}
    assert gt_loss[1]["loss_cause_s7_s8"] == "color_gate_rejected", gt_loss[1]
    assert gt_loss[2]["loss_cause_s7_s8"] == "iou_rematch_or_dedupe_after_gate", gt_loss[2]
    assert gt_loss[3]["loss_cause_s7_s8"] == "code_change_or_iou_rematch_at_s8", gt_loss[3]
    assert gt_loss[4]["loss_cause_s8_final"] == "merge_dropped:merge_iou", gt_loss[4]

    # One-to-one IoU>=0.5 matching: two boxes on one GT cannot both claim it.
    one_gt = {
        "boxes": [boxes[0]], "codes": ["P.102"], "ids": [0],
        "sizes": [30.0], "size_px": [640, 640],
    }
    dup_entries = [
        raw_entry(6, boxes[0]), analysis_entry(6, boxes[0]),
        raw_entry(7, [11.0, 11.0, 41.0, 41.0]),
        analysis_entry(7, [11.0, 11.0, 41.0, 41.0]),
    ]
    dup_by_pid = {e["proposal_id"]: e for e in dup_entries if e.get("analysis")}
    dup_s7 = [
        prop(6, boxes[0], "P.102", dup_by_pid[6]),
        prop(7, [11.0, 11.0, 41.0, 41.0], "P.102", dup_by_pid[7]),
    ]
    dup_stages = {
        "S7_after_classifier": dup_s7,
        "S8_after_color_gate": dup_s7,
        "S9_after_fallback": dup_s7,
        "S10_final_merged": [
            {"bbox": [float(v) for v in box], "code": "P.102", "entry": {"_proposal_id": pid}}
            for box, pid in ((boxes[0], 6), ([11.0, 11.0, 41.0, 41.0], 7))
        ],
    }
    dup_bundle = trace_image(
        one_gt, dup_stages, dup_entries,
        [
            {"_proposal_id": 6, "code": "P.102", "bbox_px": boxes[0]},
            {"_proposal_id": 7, "code": "P.102", "bbox_px": [11.0, 11.0, 41.0, 41.0]},
        ],
        "dup.jpg",
    )
    results = [c["stages"]["S10"]["result"] for c in dup_bundle["candidates"]]
    assert results.count("tp") == 1 and results.count("spurious") == 1, results
    print("  [OK] trace keeps after_gate/S8/S10 states, loss causes, candidate decisions and 1-1 matching")


def run_all() -> None:
    print("[UPLOAD PIPELINE REGRESSION TESTS]")
    test_small_box_min_side()
    test_low_saturation_border()
    test_edge_clipped_sign()
    test_negative_controls_graded_gate()
    test_adjacent_signs_are_not_merged()
    test_multisize_coordinates()
    test_trace_classifier_diagnostics()
    test_source_side_resolutions_border_tile()
    test_debug_toggle_and_payload()
    test_value_family_and_size_guard()
    test_fallback_context_gate()
    test_warning_core_review_size()
    test_real_small_sign_regression()
    test_small_sign_rescue_rule()
    test_small_sign_rescue_pipeline_and_merge()
    test_trace_records_and_matching()
    print("[SUMMARY] All upload pipeline regression checks passed.")


if __name__ == "__main__":
    run_all()
