"""Regression tests for box mapping, aspect preservation and the three real cases.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_bbox_and_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from app.domain.catalog import resolve_yolo_label  # noqa: E402
from scripts._impl.real_eval_common import LABELS_DIR, box_iou, load_labels  # noqa: E402

REAL = PROJECT / "dataset" / "real_eval" / "images"
MODELS = BACKEND / "models"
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
    "noise_sigma": 0,
    "blur_kernel": 1,
    "brightness_shift": 0,
    "rotate_deg": 0,
}


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = float(value)

    def item(self) -> float:
        return self._value


class _FakeVector:
    def __init__(self, values) -> None:
        self._values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._values

    def tolist(self) -> list[float]:
        return self._values.tolist()


class _FakeBox:
    def __init__(self, bbox, cls_id: int = 0, conf: float = 0.9) -> None:
        self.xyxy = [_FakeVector(bbox)]
        self.cls = [_FakeScalar(cls_id)]
        self.conf = [_FakeScalar(conf)]


class _FakeResult:
    def __init__(self, boxes) -> None:
        self.names = {0: "P.102"}
        self.boxes = boxes


class _FakeModel:
    def __init__(self, boxes) -> None:
        self._result = _FakeResult(boxes)

    def predict(self, **_kwargs):
        return [self._result]


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def test_source_mapping() -> None:
    source = np.zeros((500, 1000, 3), np.uint8)
    mapped = TrafficSignVisionEngine._padded_box_from_source(
        source, [100, 100, 200, 200], (250, 500), pad_ratio=0.08
    )
    assert mapped is not None
    box, scale = mapped
    assert scale == (2.0, 2.0), scale
    assert box == [184, 184, 416, 416], box
    crop = TrafficSignVisionEngine._crop_from_source(
        source, [100, 100, 200, 200], (250, 500), pad_ratio=0.08
    )
    assert crop is not None and crop.shape[:2] == (232, 232), crop.shape

    # Non-uniform source/detection size must still map X and Y independently.
    source2 = np.zeros((600, 800, 3), np.uint8)
    box2, scale2 = TrafficSignVisionEngine._padded_box_from_source(
        source2, [10, 10, 110, 60], (300, 400), pad_ratio=0.08
    )
    assert scale2 == (2.0, 2.0), scale2
    assert box2 == [4, 4, 236, 136], box2

    # Box at the frame edge is clipped, never negative / out of bounds.
    edge, _ = TrafficSignVisionEngine._padded_box_from_source(
        source, [0, 0, 50, 50], (250, 500), pad_ratio=0.08
    )
    assert edge[0] >= 0 and edge[1] >= 0 and edge[2] <= 1000 and edge[3] <= 500, edge

    # Large image resized to a smaller detector frame keeps the same mapping.
    large = np.zeros((1000, 2000, 3), np.uint8)
    large_box, large_scale = TrafficSignVisionEngine._padded_box_from_source(
        large, [100, 100, 200, 200], (500, 1000), pad_ratio=0.08
    )
    assert large_scale == (2.0, 2.0), large_scale
    assert large_box == [184, 184, 416, 416], large_box

    # A very small distant sign still produces a padded crop (never empty).
    small_crop = TrafficSignVisionEngine._crop_from_source(
        source, [240, 120, 250, 130], (250, 500), pad_ratio=0.08
    )
    assert small_crop is not None and min(small_crop.shape[:2]) >= 12, small_crop.shape
    print("  [OK] crop mapping: scale X/Y, padding, edge clipping, large resize, small sign")


def test_letterbox_preserves_aspect() -> None:
    canvas = np.full((50, 100, 3), 255, np.uint8)
    cv2.circle(canvas, (50, 25), 18, (0, 0, 255), -1, cv2.LINE_AA)
    out = TrafficSignVisionEngine._letterbox_square(canvas, 224)
    assert out.shape == (224, 224, 3), out.shape
    mask = cv2.inRange(out, (0, 0, 200), (30, 30, 255))
    ys, xs = np.where(mask > 0)
    assert xs.size > 100
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    ratio = bw / float(max(1, bh))
    assert 0.90 <= ratio <= 1.10, ratio
    print(f"  [OK] letterbox 224² preserves circle aspect (w/h={ratio:.2f})")


def test_tile_offset_and_close_signs() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    original = eng.yolo_model
    try:
        eng.yolo_model = _FakeModel([
            _FakeBox([10, 20, 60, 70]),
            _FakeBox([70, 20, 120, 70]),  # second sign, 10 px gap
        ])
        dets = eng._predict_yolo_boxes(
            np.zeros((600, 800, 3), np.uint8), 0.25, 0.45, 640, True,
            offset=(500, 300), frame_size=(1000, 800), tag="tile",
        )
    finally:
        eng.yolo_model = original
    assert [d["bbox"] for d in dets] == [[510, 320, 560, 370], [570, 320, 620, 370]], dets
    assert all(d["tag"] == "tile" for d in dets), dets

    props = [
        {"bbox": [10, 10, 60, 60], "conf": 0.9, "cls_id": 0, "label": "P.102", "tag": "base"},
        {"bbox": [67, 10, 117, 60], "conf": 0.8, "cls_id": 0, "label": "P.102", "tag": "base"},
        {"bbox": [12, 12, 58, 58], "conf": 0.7, "cls_id": 0, "label": "P.102", "tag": "tile"},
    ]
    kept = TrafficSignVisionEngine._dedup_proposals(props)
    assert len(kept) == 2, kept
    print("  [OK] tile offset + two close signs are kept independently")


def test_debug_mode_off_by_default() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    image = load_bgr(REAL / "bienbao-1-1493093381.jpg")
    off = eng.process_frame(image, UPLOAD_PARAMS)
    assert "debug" not in off, "debug must be opt-in"
    on = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True})
    assert on.get("debug", {}).get("enabled") is True
    assert [(d["code"], tuple(d["bbox_px"]), round(d["confidence"], 4)) for d in off["detections"]] == [
        (d["code"], tuple(d["bbox_px"]), round(d["confidence"], 4)) for d in on["detections"]
    ], "debug must not change detections"
    assert on["debug"].get("stages", {}).get("yolo_input")
    proposals = on["debug"].get("yolo_proposals") or []
    assert proposals, "debug must list YOLO proposals"
    assert any(p.get("raw_cls") is not None for p in proposals)
    assert any(p.get("color_profile") is not None for p in proposals)
    accepted = [p for p in proposals if p.get("status") == "accepted"]
    assert accepted, proposals
    a = accepted[0]
    assert a.get("crop_box") and a.get("det_bbox"), a
    assert a.get("crop_data_url", "").startswith("data:image/"), a
    if a.get("norm"):
        assert a["norm"].get("quad"), a["norm"]
        assert a["norm"].get("mask_data_url", "").startswith("data:image/png"), a["norm"]
    print("  [OK] debug default off; proposal/branch/colour/crop/mask/quad logs present")


def test_three_real_cases() -> None:
    # Active C2 production real-case regression (P.125 YOLO, I.452 guide review, STOP).
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    cases = {
        "2021_03_22_17_53_IMG_4997-6652ea3395824f8196967eef236f68de.jpg": {"P.125"},
        "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG": {"R.303"},
        "duong-sat.jpg": {"R.122"},
    }
    for name, expected in cases.items():
        image = load_bgr(REAL / name)
        result = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True})
        codes = {d["code"] for d in result["detections"]}
        assert expected <= codes, (name, codes)
        assert not ({"DP.133", "IE.451", "I.422a"} & codes), (name, codes)
        for det in result["detections"]:
            assert det["top3"] and det["top3"][0]["code"] == det["code"], det
            if det["needs_review"]:
                assert not det["verified"], det
        proposals = (result["debug"].get("yolo_proposals") or []) + (
            result["debug"].get("fallback_proposals") or []
        )
        if name.startswith("2021"):
            # C2 detects this P.125 through the fallback proposal path; lock
            # the functional invariant rather than the old C0 YOLO branch.
            p125 = next(
                p for p in proposals
                if p.get("status") == "accepted" and p.get("final_code") == "P.125"
            )
            raw_code = str(((p125.get("raw_cls") or {}).get("code") or ""))
            seg_code = str(((p125.get("seg_cls") or {}).get("code") or ""))
            assert "P.125" in (raw_code, seg_code), p125
            assert p125["final_code"] == "P.125", p125
        if name.startswith("Road_sign"):
            r303 = next(
                p for p in proposals
                if p.get("status") == "accepted" and p.get("final_code") == "R.303"
            )
            assert r303["final_code"] == "R.303", r303
            guide_gate = r303.get("guide_gate") or {}
            if guide_gate:
                assert guide_gate.get("green_guide_like") is False, r303
            # C0 produced a review-only I.452 here; on C2 no spurious I.452 is
            # emitted.  If present, it must remain review-only.
            for det in result["detections"]:
                if det.get("code") == "I.452":
                    assert det.get("needs_review") is True and det.get("verified") is False, det
        if name == "duong-sat.jpg":
            stop = next(
                p for p in proposals
                if p.get("status") == "accepted" and p.get("final_code") == "R.122"
            )
            assert stop["stop_probe"]["score"] >= 0.70, stop
            assert "stop_verifier" in stop["bits"], stop
            approved = load_labels(LABELS_DIR)[name]
            gt = next(g for g in approved["labels"] if g["code"] == "R.122")
            det = next(d for d in result["detections"] if d["code"] == "R.122")
            assert box_iou(det["bbox_px"], gt["bbox"]) >= 0.5, (det["bbox_px"], gt["bbox"])
            assert stop["final_code"] == "R.122", stop
        print(f"  [OK] real case {name}: {sorted(codes)}")
    print("  [OK] P.125 / R.303 / STOP cases no longer overwritten or deleted")


def test_stop_rescue_negative_controls() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    # P.102 is a red disc with one white bar; P.125 is a red ring with cars.
    # Neither may be rescued as STOP by the tilted-octagon retry.
    for code in ("P.102", "P.125"):
        path = BACKEND / "app" / "assets" / "qcvn" / f"{code}.png"
        crop = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert crop is not None, path
        result = eng._analyze_crop(crop, yolo_code=code, yolo_conf=0.90, yolo_label=code)
        assert result is not None and result["code"] == code, (code, result)
    print("  [OK] STOP rescue does not convert red disc P.102/P.125")


def test_negative_clutter_controls() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    # White company/text board with black letters is not a QCVN sign face.
    text_board = np.full((140, 220, 3), 245, np.uint8)
    cv2.putText(text_board, "CONG TY ABC", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    assert eng._color_is_hopeless(text_board, resolve_yolo_label("P.106a"))
    # Green foliage and a car-like coloured blob must not pass a red warning gate.
    tree = np.full((120, 120, 3), (40, 130, 45), np.uint8)
    tree = np.clip(tree.astype(np.int16) + np.random.default_rng(3).integers(-15, 16, tree.shape), 0, 255).astype(np.uint8)
    assert eng._color_is_hopeless(tree, resolve_yolo_label("W.201a"))
    car = np.full((120, 160, 3), (75, 80, 85), np.uint8)
    cv2.rectangle(car, (20, 35), (140, 95), (20, 20, 180), -1)
    cv2.circle(car, (45, 95), 12, (20, 20, 20), -1)
    cv2.circle(car, (115, 95), 12, (20, 20, 20), -1)
    assert eng._color_is_hopeless(car, resolve_yolo_label("P.106a"))
    print("  [OK] negative controls: text board, tree, car/logo stay rejected")


def run_all() -> None:
    print("[BBOX & REAL-CASE TESTS]")
    test_source_mapping()
    test_letterbox_preserves_aspect()
    test_tile_offset_and_close_signs()
    test_debug_mode_off_by_default()
    test_negative_clutter_controls()
    test_stop_rescue_negative_controls()
    test_three_real_cases()
    print("[SUMMARY] All bbox, debug and real-case checks passed.")


if __name__ == "__main__":
    run_all()
