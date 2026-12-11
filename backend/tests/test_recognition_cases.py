"""Regression cases: multi-sign cluster, auxiliary time plate, close-up I.408.

Chạy:
    .venv\\Scripts\\python.exe backend\\tests\\test_recognition_cases.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.services.sign_value_reader import read_sign_value  # noqa: E402

QCVN = BACKEND / "app" / "assets" / "qcvn"
PARAMS = {
    "detector_mode": "yolo",
    "yolo_conf": 0.30,
    "yolo_imgsz": 800,
    "enable_tiling": True,
    "enable_multiscale": True,
    "enable_fallback": True,
    "review_conf": 0.55,
}


def load_sign(code: str) -> np.ndarray:
    return cv2.imdecode(
        np.fromfile(str(QCVN / f"{code}.png"), dtype=np.uint8), cv2.IMREAD_COLOR
    )


def paste(canvas: np.ndarray, sign: np.ndarray, x: int, y: int, width: int) -> None:
    height = int(round(sign.shape[0] * width / sign.shape[1]))
    resized = cv2.resize(sign, (width, height), interpolation=cv2.INTER_CUBIC)
    canvas[y:y + height, x:x + width] = resized


def make_multi_scene() -> np.ndarray:
    canvas = np.full((853, 1280, 3), 110, np.uint8)
    for x in range(0, 1280, 47):
        cv2.line(canvas, (x, 0), (x, 853), (120, 120, 120), 1)
    for code, x, y, width in (
        ("P.110a", 80, 300, 150),
        ("P.112", 290, 300, 150),
        ("P.104", 500, 300, 150),
        ("P.115", 710, 300, 150),
        ("P.117", 950, 300, 150),
    ):
        paste(canvas, load_sign(code), x, y, width)
    paste(canvas, load_sign("S.508b"), 700, 475, 180)
    return canvas


def make_i408_scene() -> np.ndarray:
    canvas = np.full((853, 1280, 3), 255, np.uint8)
    paste(canvas, load_sign("I.408"), 390, 200, 500)
    return canvas


def make_single_sign_scene(code: str, width: int = 180) -> np.ndarray:
    canvas = np.full((454, 680, 3), 118, np.uint8)
    sign = load_sign(code)
    height = int(round(sign.shape[0] * width / sign.shape[1]))
    paste(canvas, sign, (680 - width) // 2, (454 - height) // 2, width)
    return canvas


def make_context_scene() -> np.ndarray:
    """Small street-like canvas: one real sign on the left, clutter on the right."""
    canvas = np.full((454, 680, 3), 118, np.uint8)
    paste(canvas, load_sign("P.127-100"), 70, 140, 160)
    cv2.rectangle(canvas, (500, 50), (660, 200), (200, 90, 20), -1)      # blue billboard
    cv2.rectangle(canvas, (470, 280), (660, 440), (35, 115, 45), -1)    # green tree canopy
    cv2.circle(canvas, (520, 320), 28, (20, 185, 230), -1)              # yellow blob
    return canvas


def make_speed_pair_scene() -> np.ndarray:
    canvas = np.full((454, 680, 3), 118, np.uint8)
    paste(canvas, load_sign("P.127-100"), 90, 150, 150)
    paste(canvas, load_sign("R.306"), 430, 150, 150)
    cv2.rectangle(canvas, (260, 340), (420, 450), (35, 115, 45), -1)   # tree canopy
    cv2.circle(canvas, (300, 40), 22, (20, 185, 230), -1)             # yellow leaf
    return canvas


def test_color_gates(engine: TrafficSignVisionEngine) -> None:
    """Bắt buộc các box lá cây / xe máy / cột cỏ không qua cổng QCVN."""
    rng = np.random.default_rng(7)

    leaf = np.full((110, 110, 3), (35, 115, 45), np.uint8)
    leaf = np.clip(
        leaf.astype(np.int16) + rng.integers(-18, 19, leaf.shape, dtype=np.int16),
        0, 255,
    ).astype(np.uint8)
    assert engine._color_is_hopeless(leaf, resolve_yolo_label("R.415a")), "tán cây không được qua R.415a"
    assert engine._color_is_hopeless(leaf, resolve_yolo_label("IE.468c")), "lá cây không được qua IE.468c"

    yellow_leaf = np.full((110, 110, 3), (25, 175, 225), np.uint8)
    cv2.ellipse(yellow_leaf, (55, 55), (48, 35), 25, 0, 360, (20, 120, 190), -1)
    assert engine._color_is_hopeless(yellow_leaf, resolve_yolo_label("W.242a")), "lá vàng không được qua W.242a"

    motorcycle = np.full((120, 120, 3), (95, 100, 105), np.uint8)
    cv2.circle(motorcycle, (38, 92), 18, (20, 20, 20), -1)
    cv2.circle(motorcycle, (88, 92), 18, (20, 20, 20), -1)
    cv2.rectangle(motorcycle, (42, 38), (78, 78), (30, 30, 195), -1)
    cv2.circle(motorcycle, (62, 25), 13, (20, 190, 230), -1)
    assert engine._color_is_hopeless(motorcycle, resolve_yolo_label("W.242a")), "xe máy không được qua W.242a"

    pole_grass = np.full((130, 110, 3), (90, 92, 94), np.uint8)
    cv2.rectangle(pole_grass, (48, 0), (62, 130), (120, 125, 130), -1)
    cv2.rectangle(pole_grass, (0, 95), (110, 130), (35, 120, 45), -1)
    assert engine._color_is_hopeless(pole_grass, resolve_yolo_label("R.306")), "cột+cỏ không được qua R.306"

    for code in ("P.127-100", "R.306", "W.201a", "I.408", "S.508b"):
        assert not engine._color_is_hopeless(load_sign(code), resolve_yolo_label(code)), code
    print("  [OK] cổng màu/hình học loại lá cây, xe máy, cột cỏ; giữ biển QCVN thật")


def main() -> None:
    engine = TrafficSignVisionEngine(BACKEND / "models", BACKEND.parent)

    for value in (20, 30, 40, 50, 60, 70, 80, 90, 100, 120):
        code = f"P.127-{value}"
        meta = resolve_yolo_label(code)
        assert meta is not None and meta["code"] == code, code
    print("  [OK] catalog có đủ P.127-20/30/40/50/60/70/80/90/100/120")

    test_color_gates(engine)

    multi = engine.process_frame(make_multi_scene(), PARAMS)
    codes = {det["code"] for det in multi["detections"]}
    expected = {"P.110a", "P.112", "P.104", "P.115", "P.117", "S.508b"}
    missing = expected - codes
    assert not missing, f"Thiếu biển trong cụm nhiều biển: {sorted(missing)} | got={sorted(codes)}"
    assert not any(code.startswith("CLS-") for code in codes), codes

    by_code = {det["code"]: det for det in multi["detections"]}
    assert by_code["P.115"].get("value_text") == "10t", by_code["P.115"].get("value_text")
    assert by_code["P.117"].get("value_text", "").endswith("m"), by_code["P.117"].get("value_text")
    print(f"  [OK] cụm nhiều biển: {sorted(expected)} + giá trị P.115/P.117")

    close_up = engine.process_frame(make_i408_scene(), PARAMS)
    close_codes = {det["code"] for det in close_up["detections"]}
    assert "I.408" in close_codes, f"Không nhận được I.408 cận cảnh: {sorted(close_codes)}"
    print("  [OK] I.408 cận cảnh nền xanh chữ P")

    speed_100 = engine.process_frame(make_single_sign_scene("P.127-100"), PARAMS)
    speed_codes = {det["code"] for det in speed_100["detections"]}
    assert "P.127-100" in speed_codes, f"Không nhận được P.127-100: {sorted(speed_codes)}"
    assert "P.115" not in speed_codes, f"Biển 100 bị nhận nhầm P.115: {sorted(speed_codes)}"
    speed_det = next(d for d in speed_100["detections"] if d["code"] == "P.127-100")
    assert speed_det.get("value_text", "").startswith("100"), speed_det.get("value_text")
    speed_crop = load_sign("P.127-100")
    digits = read_sign_value(speed_crop, "P.115")
    assert digits is not None and digits.get("value") == "100", digits
    forced = engine._analyze_crop(
        speed_crop, yolo_code="P.115", yolo_conf=0.90,
        yolo_label="Biển Cấm Hạn chế chiều cao", fallback=False,
    )
    assert forced is not None and forced["code"] == "P.127-100", forced
    # Exercise the P.115 → P.127-<value> rescue when QCVN257 itself is stuck
    # on P.115 and the template matcher cannot help.
    orig_cls = engine._classify_257
    orig_match = engine.prohibitory_matcher.match
    try:
        engine._classify_257 = lambda _crop: {
            "code": "P.115", "label": "P.115", "score": 0.90, "margin": 0.80,
            "top": [
                {"code": "P.115", "label": "P.115", "score": 0.90},
                {"code": "P.127-100", "label": "P.127-100", "score": 0.10},
            ],
        }
        engine.prohibitory_matcher.match = lambda _crop: None
        rescued = engine._analyze_crop(
            speed_crop, yolo_code="P.115", yolo_conf=0.90,
            yolo_label="Biển Cấm Hạn chế chiều cao", fallback=False,
        )
    finally:
        engine._classify_257 = orig_cls
        engine.prohibitory_matcher.match = orig_match
    assert rescued is not None and rescued["code"] == "P.127-100", rescued
    assert "speed_value" in rescued["bits"], rescued
    print("  [OK] biển tốc độ 100 -> P.127-100 (không phải P.115)")

    min_speed_60 = engine.process_frame(make_single_sign_scene("R.306"), PARAMS)
    min_speed_codes = {det["code"] for det in min_speed_60["detections"]}
    assert "R.306" in min_speed_codes, f"Không giữ được R.306: {sorted(min_speed_codes)}"
    print("  [OK] biển tốc độ tối thiểu 60 -> R.306")

    pair = engine.process_frame(make_speed_pair_scene(), PARAMS)
    pair_codes = {det["code"] for det in pair["detections"]}
    assert "P.127-100" in pair_codes and "R.306" in pair_codes, sorted(pair_codes)
    assert "P.115" not in pair_codes, sorted(pair_codes)
    assert not (pair_codes & {"W.242a", "IE.468c", "R.415a", "W.201a"}), sorted(pair_codes)
    hybrid_params = dict(PARAMS)
    hybrid_params["detector_mode"] = "hybrid"
    pair_hybrid = engine.process_frame(make_speed_pair_scene(), hybrid_params)
    hybrid_codes = {det["code"] for det in pair_hybrid["detections"]}
    assert "P.127-100" in hybrid_codes and "R.306" in hybrid_codes, sorted(hybrid_codes)
    assert "P.115" not in hybrid_codes, sorted(hybrid_codes)
    print("  [OK] ảnh 100 + 60 lẫn cây/xe: không box rác, đúng P.127-100 và R.306")

    warning = engine.process_frame(make_single_sign_scene("W.201a"), PARAMS)
    warning_codes = {det["code"] for det in warning["detections"]}
    assert "W.201a" in warning_codes, f"Không giữ được W.201a: {sorted(warning_codes)}"
    assert "W.247" not in warning_codes, f"W.201a bị ghi đè thành W.247: {sorted(warning_codes)}"
    # Force QCVN257 to claim W.247 with very high confidence; the guarded
    # warning pair W.201a/W.247 must still keep the YOLO label.
    orig_cls = engine._classify_257
    try:
        engine._classify_257 = lambda _crop: {
            "code": "W.247", "label": "W.247", "score": 0.99, "margin": 0.95,
            "top": [
                {"code": "W.247", "label": "W.247", "score": 0.99},
                {"code": "W.201a", "label": "W.201a", "score": 0.01},
            ],
        }
        guarded = engine._analyze_crop(
            load_sign("W.201a"), yolo_code="W.201a", yolo_conf=0.90,
            yolo_label="Cua gấp trái", fallback=False,
        )
    finally:
        engine._classify_257 = orig_cls
    assert guarded is not None and guarded["code"] == "W.201a", guarded
    print("  [OK] tam giác vàng W.201a không bị ghi đè W.247")

    context = engine.process_frame(make_context_scene(), PARAMS)
    context_codes = {det["code"] for det in context["detections"]}
    assert "P.127-100" in context_codes, f"Không nhận được biển chính: {sorted(context_codes)}"
    far_boxes = [
        det for det in context["detections"]
        if (det["bbox_px"][0] + det["bbox_px"][2]) / 2.0 > 400
    ]
    assert not far_boxes, f"Fallback bắn box rác xa biển YOLO: {far_boxes}"
    print("  [OK] ảnh nhỏ 680×454: không tiling, không fallback rác xa biển chính")

    print("[SUMMARY] Các ca nhận dạng trọng điểm đều đạt.")


if __name__ == "__main__":
    main()
