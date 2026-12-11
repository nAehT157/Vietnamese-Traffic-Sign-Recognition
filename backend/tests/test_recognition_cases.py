"""Regression cases: multi-sign cluster, auxiliary time plate, close-up I.408.

Chạy:
    .venv\\Scripts\\python.exe backend\\tests\\test_recognition_cases.py
"""

from __future__ import annotations

import base64
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.services.sign_value_reader import read_sign_value  # noqa: E402

QCVN = BACKEND / "app" / "assets" / "qcvn"
QCVN_VALUES = BACKEND / "app" / "assets" / "qcvn_values"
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


def load_value_sign(name: str) -> np.ndarray:
    path = QCVN_VALUES / name
    if not path.exists():
        path = QCVN / name
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def family_detections(detections: list[dict], base_code: str) -> list[dict]:
    return [
        det for det in detections
        if det.get("code") == base_code or str(det.get("code", "")).startswith(f"{base_code}-")
    ]


def decode_data_url(url: str) -> np.ndarray | None:
    if not url.startswith("data:image/"):
        return None
    raw = base64.b64decode(url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def ascii_upper(text: str) -> str:
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("Đ", "D").replace("đ", "d").upper()


def paste(canvas: np.ndarray, sign: np.ndarray, x: int, y: int, width: int) -> None:
    height = int(round(sign.shape[0] * width / sign.shape[1]))
    resized = cv2.resize(sign, (width, height), interpolation=cv2.INTER_CUBIC)
    canvas[y:y + height, x:x + width] = resized


def make_p117_33() -> np.ndarray:
    """P.117 template edited from 3,5m → 3,3m using its own '3' glyph."""
    img = load_sign("P.117").copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    mx, my = int(0.15 * w), int(0.15 * h)
    inner = img[y + my:y + h - my, x + mx:x + w - mx].copy()
    ih, iw = inner.shape[:2]
    sx, sy = iw / 84.0, ih / 84.0

    def box(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
        return (
            int(round(x1 * sx)), int(round(y1 * sy)),
            int(round(x2 * sx)), int(round(y2 * sy)),
        )

    gx1, gy1, gx2, gy2 = box(7, 23, 24, 63)       # glyph "3"
    glyph3 = inner[gy1:gy2, gx1:gx2].copy()
    ex1, ey1, ex2, ey2 = box(34, 35, 56, 67)      # glyph "5" + margin
    inner[ey1:ey2, ex1:ex2] = 255
    tx1, ty1, tx2, ty2 = box(36, 37, 54, 65)
    inner[ty1:ty2, tx1:tx2] = cv2.resize(
        glyph3, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_AREA
    )
    img[y + my:y + h - my, x + mx:x + w - mx] = inner
    return img


def make_multi_scene() -> np.ndarray:
    canvas = np.full((853, 1280, 3), 110, np.uint8)
    for x in range(0, 1280, 47):
        cv2.line(canvas, (x, 0), (x, 853), (120, 120, 120), 1)
    for code, x, y, width in (
        ("P.110a", 80, 300, 150),
        ("P.112", 290, 300, 150),
        ("P.104", 500, 300, 150),
        ("P.115", 710, 300, 150),
    ):
        paste(canvas, load_sign(code), x, y, width)
    paste(canvas, make_p117_33(), 950, 300, 150)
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


def make_empty_triangle() -> np.ndarray:
    """Tam giác vàng rỗng ruột (mẫu W.247 cũ lỗi) trên nền đường."""
    canvas = np.full((454, 680, 3), 118, np.uint8)
    sign = np.full((256, 256, 3), 255, np.uint8)
    pts = np.array([[128, 10], [12, 236], [244, 236]], np.int32)
    cv2.fillPoly(sign, [pts], (0, 215, 245), cv2.LINE_AA)
    cv2.polylines(sign, [pts], True, (30, 30, 220), 12, cv2.LINE_AA)
    paste(canvas, sign, 250, 100, 180)
    return canvas


def test_value_classes(engine: TrafficSignVisionEngine) -> None:
    """Classifier phải đọc trực tiếp từng mức số, kể cả biển 20 km/h bị mờ."""
    for name in ("P.127-20.png", "P.127-20-kmh.png"):
        crop = load_value_sign(name)
        cls = engine._classify_257(crop)
        assert cls is not None and cls["code"] == "P.127-20", (name, cls)
        forced = engine._analyze_crop(
            crop,
            yolo_code="P.127-30",
            yolo_conf=0.90,
            yolo_label="Giới hạn tốc độ 30km/h",
            fallback=False,
        )
        assert forced is not None and forced["code"] == "P.127-20", (name, forced)
    print("  [OK] 20 km/h (cả kiểu có chữ km/h) -> P.127-20, ghi đè P.127-30")

    for name, expected in (
        ("P.117-3.3m.png", "P.117-3.3m"),
        ("P.115-10t.png", "P.115-10t"),
        ("R.306-60.png", "R.306-60"),
    ):
        cls = engine._classify_257(load_value_sign(name))
        assert cls is not None and cls["code"] == expected, (name, cls)
    print("  [OK] classifier đọc trực tiếp P.117-3.3m / P.115-10t / R.306-60")

    r411 = engine._classify_257(load_sign("R.411"))
    assert r411 is not None and r411["code"] == "R.411", r411
    assert not (r411 and str(r411["code"]).startswith("R.420")), r411
    print("  [OK] R.411 mũi tên thẳng+phải không nhầm R.420")

    p113 = engine._classify_257(load_value_sign("P.113-combo1.png"))
    assert p113 is not None and p113["code"] == "P.113", p113
    print("  [OK] P.113 biến thể ghép xích lô + xe lam")

    template = decode_data_url(engine._qcvn_template_url("W.225"))
    assert template is not None, "W.225 không có template"
    assert float(template[0, 0].mean()) > 200, "W.225 vẫn dùng nền đen"
    print("  [OK] W.225 lấy PNG nền trắng chuẩn (không phải mẫu nền đen)")

    empty = engine.process_frame(make_empty_triangle(), PARAMS)
    empty_codes = {det["code"] for det in empty["detections"]}
    assert "W.247" not in empty_codes, f"Tam giác rỗng bị gán W.247: {sorted(empty_codes)}"
    empty_crop = make_empty_triangle()[100:280, 250:430]
    forced = engine._analyze_crop(
        empty_crop,
        yolo_code="W.247",
        yolo_conf=0.90,
        yolo_label="Chú ý đỗ xe",
        fallback=False,
    )
    assert forced is None or forced["code"] != "W.247", forced
    print("  [OK] tam giác vàng rỗng không bị gán W.247")


def test_new_qcvn_codes(engine: TrafficSignVisionEngine) -> None:
    """27 mã QCVN mới: catalog + template + classifier top-5 + OCR địa danh."""
    from app.services.sign_value_reader import read_place_text

    new_codes = (
        "R.404a", "R.404b", "R.412",
        "I.425", "I.427", "I.428", "I.429", "I.430", "I.431", "I.432",
        "I.433", "I.435", "I.438", "I.439", "I.440", "I.441", "I.443",
        "I.444", "I.452", "I.463a",
        "S.504", "S.507", "S.509",
        "IE.450", "IE.451", "IE.454", "IE.465",
    )
    skip_top5 = {"I.452", "IE.451", "IE.465"}
    for code in new_codes:
        meta = resolve_yolo_label(code)
        assert meta is not None, code
        sign = load_sign(code)
        assert sign is not None, code
        cls = engine._classify_257(sign)
        top = [str(item.get("code")) for item in (cls or {}).get("top", [])]
        if code not in skip_top5:
            assert code in top, (code, top)
    print(f"  [OK] {len(new_codes) - len(skip_top5)}/{len(new_codes)} mã mới có classifier top-5; 3 mã dùng quy tắc màu/OCR")

    engine._ocr_calls = 0
    place452 = read_place_text(load_sign("I.452"))
    assert place452 and (
        "HA NOI" in ascii_upper(place452["text"]) or "HAI PHONG" in ascii_upper(place452["text"])
    ), place452
    res452 = engine._analyze_crop(
        load_sign("I.452"), yolo_code="I.419a", yolo_conf=0.50,
        yolo_label="Chỉ dẫn địa danh", fallback=True,
    )
    assert res452 is not None and res452["code"] in ("I.452", "I.463a"), res452
    res451 = engine._analyze_crop(
        load_sign("IE.451"), yolo_code="IE.451", yolo_conf=0.90,
        yolo_label="Lối vào đường cao tốc", fallback=False,
    )
    assert res451 is not None and res451["code"] == "IE.451", res451
    res465 = engine._analyze_crop(
        load_sign("IE.465"), yolo_code="DP.135", yolo_conf=0.90,
        yolo_label="Hết cấm", fallback=False,
    )
    assert res465 is not None and res465["code"] == "IE.465", res465
    print("  [OK] I.452 OCR địa danh; IE.451 quy tắc nền xanh; IE.465 quy tắc sọc vàng-đen")

    place = read_place_text(load_sign("IE.451"))
    assert place and ("KM" in ascii_upper(place["text"]) or "HA NOI" in ascii_upper(place["text"])), place
    plate = read_place_text(load_sign("S.509"))
    assert plate and ("4,5" in plate["text"] or "CAO" in plate["text"].upper()), plate
    engine._ocr_calls = 0
    analyzed = engine._analyze_crop(
        load_sign("IE.451"), yolo_code="IE.451", yolo_conf=0.90,
        yolo_label="Lối vào đường cao tốc", fallback=False,
    )
    assert analyzed is not None and analyzed.get("value"), analyzed
    assert "km" in analyzed["value"].get("text", "").lower(), analyzed
    print("  [OK] OCR địa danh IE.451/S.509 và value_text trên kết quả")


def main() -> None:
    engine = TrafficSignVisionEngine(BACKEND / "models", BACKEND.parent)

    for value in (10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 110, 120):
        code = f"P.127-{value}"
        meta = resolve_yolo_label(code)
        assert meta is not None and meta["code"] == code, code
    for code, expected in (("P.117-3.3m", "3,3m"), ("P.115-10t", "10t"), ("R.306-60", "60 km/h")):
        meta = resolve_yolo_label(code)
        assert meta is not None and meta.get("value_text") == expected, (code, meta)
    print("  [OK] catalog có đủ P.127-10..120 + lớp giá trị P.115/P.117/R.306")

    test_color_gates(engine)
    test_value_classes(engine)
    test_new_qcvn_codes(engine)

    multi = engine.process_frame(make_multi_scene(), PARAMS)
    codes = {det["code"] for det in multi["detections"]}
    expected = {"P.110a", "P.112", "P.104", "P.115", "P.117", "S.508b"}
    missing = [base for base in expected if not family_detections(multi["detections"], base)]
    assert not missing, f"Thiếu biển trong cụm nhiều biển: {sorted(missing)} | got={sorted(codes)}"
    assert not any(code.startswith("CLS-") for code in codes), codes

    p115 = family_detections(multi["detections"], "P.115")
    p117 = family_detections(multi["detections"], "P.117")
    assert p115 and p115[0].get("value_text") == "10t", p115
    assert p117 and p117[0].get("value_text") == "3,3m", p117
    by_code = {det["code"]: det for det in multi["detections"]}
    assert ":" in by_code["S.508b"].get("value_text", ""), by_code["S.508b"].get("value_text")
    print(
        "  [OK] cụm nhiều biển: "
        f"{sorted(expected)} + P.115={p115[0].get('value_text')!r}"
        f", P.117={p117[0].get('value_text')!r}"
        f", S.508b={by_code['S.508b'].get('value_text')!r}"
    )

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
    assert "speed_value" in rescued["bits"] or "ocr_value" in rescued["bits"], rescued
    print("  [OK] biển tốc độ 100 -> P.127-100 (không phải P.115)")

    min_speed_60 = engine.process_frame(make_single_sign_scene("R.306"), PARAMS)
    assert family_detections(min_speed_60["detections"], "R.306"), (
        f"Không giữ được R.306: {[d['code'] for d in min_speed_60['detections']]}"
    )
    print("  [OK] biển tốc độ tối thiểu 60 -> R.306-60/R.306")

    pair = engine.process_frame(make_speed_pair_scene(), PARAMS)
    pair_codes = {det["code"] for det in pair["detections"]}
    assert family_detections(pair["detections"], "P.127-100"), sorted(pair_codes)
    assert family_detections(pair["detections"], "R.306"), sorted(pair_codes)
    assert not family_detections(pair["detections"], "P.115"), sorted(pair_codes)
    assert not (pair_codes & {"W.242a", "IE.468c", "R.415a", "W.201a"}), sorted(pair_codes)
    hybrid_params = dict(PARAMS)
    hybrid_params["detector_mode"] = "hybrid"
    pair_hybrid = engine.process_frame(make_speed_pair_scene(), hybrid_params)
    hybrid_codes = {det["code"] for det in pair_hybrid["detections"]}
    assert family_detections(pair_hybrid["detections"], "P.127-100"), sorted(hybrid_codes)
    assert family_detections(pair_hybrid["detections"], "R.306"), sorted(hybrid_codes)
    assert not family_detections(pair_hybrid["detections"], "P.115"), sorted(hybrid_codes)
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
