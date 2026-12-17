"""Regression tests for ambiguous QCVN icons and the 2x4 illustration board.

These tests use only project assets/source images. Screenshot paths are never
committed. Expected codes are written explicitly, independent of the resolver
under test.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_icon_regression.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.domain.sign_registry import resolve_class  # noqa: E402
from app.services.face_evidence import inspect_face  # noqa: E402
from app.services.prohibitory_matcher import ProhibitoryMatcher  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"
ASSETS = BACKEND / "app" / "assets" / "qcvn"
REAL = PROJECT / "dataset" / "real_eval" / "images"
DATA_YAML = PROJECT / "preprocessing_output" / "data_official82.yaml"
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
}
BOARD_CODES = [
    ["W.208", "R.308b", "P.106a", "R.122"],
    ["W.201a", "W.210", "R.303", "P.139"],
]


def load_icon(code: str) -> np.ndarray:
    path = ASSETS / f"{code}.png"
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, path
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        img = np.clip(rgb * alpha + 238.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return img


def single_scene(
    code: str, size: int = 96, canvas: int = 340,
    background: tuple[int, int, int] = (238, 244, 248),
) -> np.ndarray:
    img = np.full((canvas, canvas, 3), background, np.uint8)
    icon = cv2.resize(load_icon(code), (size, size), interpolation=cv2.INTER_AREA)
    x = (canvas - size) // 2
    y = (canvas - size) // 2
    img[y:y + size, x:x + size] = icon
    return img


def board_scene(width: int, height: int) -> np.ndarray:
    img = np.full((height, width, 3), (238, 244, 248), np.uint8)
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    for row, codes in enumerate(BOARD_CODES):
        for col, code in enumerate(codes):
            size = min(cellw, cellh) - 4
            icon = cv2.resize(load_icon(code), (size, size), interpolation=cv2.INTER_AREA)
            x = mx + col * cellw + (cellw - size) // 2
            y = my + row * cellh + (cellh - size) // 2
            img[y:y + size, x:x + size] = icon
    return img


def match_cells(detections: list[dict], width: int, height: int) -> dict[str, str]:
    """Assign detections to 2x4 cells by centre; returns cell index -> code."""
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    out: dict[str, str] = {}
    for det in detections:
        x1, y1, x2, y2 = det["bbox_px"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        col = int((cx - mx) // max(1, cellw))
        row = int((cy - my) // max(1, cellh))
        if 0 <= row < 2 and 0 <= col < 4:
            out[f"{row}:{col}"] = det["code"]
    return out


def test_detector_class_mapping() -> None:
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = data["names"]
    expected = {
        0: "P.102",
        1: "R.302a",
        10: "W.246a",
        13: "P.104",
        17: "P.123a",
        18: "P.123b",
        19: "P.124a",
        20: "P.124c",
        21: "P.124d",
        25: "P.139",
        26: "P.137",
        34: "W.203b",
        35: "W.203c",
        36: "W.203a",
        42: "W.210",
        46: "W.225",
        47: "W.224",
        49: "R.302b",
        56: "R.303",
        64: "P.122",
        68: "I.408",
    }
    for class_id, code in expected.items():
        assert resolve_class(names[class_id], class_id)["code"] == code, (class_id, names[class_id])
        assert resolve_yolo_label(names[class_id])["code"] == code, (class_id, names[class_id])
    assert "rẽ đi thẳng" not in resolve_class("P.138", -1)["name_vi"]
    assert "trái" in resolve_class("P.138", -1)["name_vi"]
    assert "phải" in resolve_class("P.139", -1)["name_vi"]
    signal_ahead = resolve_class(names[22], 22)
    assert signal_ahead["code"] == "W.209" and not signal_ahead.get("non_sign"), signal_ahead
    for light_id in (54, 55):
        light = resolve_class(names[light_id], light_id)
        assert light.get("non_sign") is True, (light_id, light)
    print("  [OK] detector class 25 -> P.139; W.203a/b/c and R.301/R.302 pairs consistent; ID22 W.209 kept distinct from light IDs 54/55")


def test_roundtrip_all_82() -> None:
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = data["names"]
    for class_id, name in enumerate(names):
        by_class = resolve_class(name, class_id)
        by_yolo = resolve_yolo_label(name)
        assert by_class.get("code") == by_yolo.get("code"), (class_id, name)
        code = by_class.get("code")
        if code and not str(code).startswith("CLS-"):
            back = resolve_class(code, -1)
            assert back.get("code") == code, (class_id, name, code, back)
            assert back.get("name_vi"), (class_id, name, code)
    print("  [OK] 82-class name -> code -> code round-trip is consistent")


def tight_icon(code: str, size: int = 96) -> np.ndarray:
    canvas = size + 16
    img = np.full((canvas, canvas, 3), (238, 244, 248), np.uint8)
    icon = cv2.resize(load_icon(code), (size, size), interpolation=cv2.INTER_AREA)
    img[8:8 + size, 8:8 + size] = icon
    return img


def test_face_evidence_symbols() -> None:
    for code in ("P.136", "P.138", "P.139"):
        face = inspect_face(tight_icon(code, 160))
        expected = code if code in ("P.138", "P.139") else ""
        assert face.symbol == expected, (code, face)
    for code in ("W.201a", "W.201b"):
        face = inspect_face(tight_icon(code, 160))
        assert face.symbol == code, (code, face)
    for code in ("W.202a", "W.202b", "W.203a", "W.203b", "W.203c"):
        face = inspect_face(tight_icon(code, 160))
        assert face.shape == "warning" and not face.symbol, (code, face)
    assert inspect_face(tight_icon("W.208", 96)).symbol == "W.208"
    assert inspect_face(tight_icon("I.408", 96)).shape == "blue_panel"
    assert inspect_face(tight_icon("R.308b", 96)).shape == "blue_disc"
    print("  [OK] face evidence distinguishes branches, curves/reverse/narrowing, W.208, I.408/R.308b")


def test_w201a_single_wrong_yolo_family() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    result = eng._analyze_crop(
        tight_icon("W.201a", 96),
        yolo_code="P.127-20", yolo_conf=0.53,
        yolo_label="Giới hạn tốc độ 20km/h",
    )
    assert result is not None and result["code"] == "W.201a", result
    print("  [OK] W.201a single sign overrides wrong YOLO speed family via face evidence")


def test_prohibitory_matcher_branch() -> None:
    matcher = ProhibitoryMatcher()
    for code in ("P.136", "P.138", "P.139"):
        result = matcher.match(cv2.resize(load_icon(code), (160, 160), interpolation=cv2.INTER_AREA))
        assert result and result["best_code"] == code, (code, result and result["best_code"])
    for code in ("P.123a", "P.124a", "P.124c", "P.124d"):
        result = matcher.match(cv2.resize(load_icon(code), (160, 160), interpolation=cv2.INTER_AREA))
        assert result and result["best_code"] == code, (code, result and result["best_code"])
    print("  [OK] matcher keeps P.136/P.138/P.139 and does not promote P.123/P.124 arrows")


def test_board_2x4_both_sizes() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    for width, height in ((316, 166), (700, 367)):
        result = eng.process_frame(board_scene(width, height), dict(UPLOAD_PARAMS))
        detections = result["detections"]
        assert len(detections) == 8, [(d["code"], d["bbox_px"]) for d in detections]
        cells = match_cells(detections, width, height)
        for row, codes in enumerate(BOARD_CODES):
            for col, code in enumerate(codes):
                assert cells.get(f"{row}:{col}") == code, (width, row, col, cells)
        assert result["board"] is not None and result["board"]["count"] == 8, result["board"]
        for det in detections:
            assert det["board"] is True, det
            assert det["needs_review"] is True and det["verified"] is False, det
            assert det["top3"] and det["top3"][0]["code"] == det["code"], det
        print(f"  [OK] {width}x{height}: 8/8 cells, W.208 present, all board/needs_review")


def variant_board(
    codes: list[list[str]], width: int, height: int, background: tuple[int, int, int],
    margins: tuple[float, float], icon_scale: float, contrast: float, quality: int,
) -> np.ndarray:
    rows, cols = len(codes), len(codes[0])
    img = np.full((height, width, 3), background, np.uint8)
    mx, my = int(width * margins[0]), int(height * margins[1])
    cellw = (width - 2 * mx) // cols
    cellh = (height - 2 * my) // rows
    for row, row_codes in enumerate(codes):
        for col, code in enumerate(row_codes):
            size = int(min(cellw, cellh) * icon_scale)
            icon = cv2.resize(load_icon(code), (size, size), interpolation=cv2.INTER_AREA)
            x = mx + col * cellw + (cellw - size) // 2 + (1 if col % 2 else 0)
            y = my + row * cellh + (cellh - size) // 2
            img[y:y + size, x:x + size] = icon
    if contrast != 1.0:
        img = np.clip((img.astype(np.float32) - 128.0) * contrast + 128.0, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def test_board_variants_generalize() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    reordered = [
        ["R.122", "W.201a", "P.139", "W.208"],
        ["R.308b", "W.210", "P.106a", "R.303"],
    ]
    variants = [
        ("reordered 480x260 contrast 0.85", variant_board(
            reordered, 480, 260, (238, 244, 248), (0.06, 0.08), 0.90, 0.85, 90,
        ), reordered),
        ("dark 420x220 jpeg q75", variant_board(
            BOARD_CODES, 420, 220, (95, 100, 105), (0.05, 0.08), 0.86, 1.0, 75,
        ), BOARD_CODES),
    ]
    for label, image, codes in variants:
        result = eng.process_frame(image, dict(UPLOAD_PARAMS))
        detections = result["detections"]
        assert len(detections) == 8, (label, [(d["code"], d["bbox_px"]) for d in detections])
        expected = {code for row in codes for code in row}
        got = {d["code"] for d in detections}
        assert got == expected, (label, got, expected)
        assert result["board"] is not None and result["board"]["count"] == 8, (label, result["board"])
        assert all(d["board"] and d["needs_review"] and not d["verified"] for d in detections), label
        print(f"  [OK] board variant {label}: 8/8 board icons, all needs_review")


def test_r308b_blue_background_and_controls() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    blue_bg = (150, 110, 40)
    blue_board = variant_board(
        BOARD_CODES, 420, 220, blue_bg, (0.05, 0.08), 0.86, 1.0, 75,
    )
    result = eng.process_frame(
        blue_board, dict(UPLOAD_PARAMS, debug=True, debug_images=False),
    )
    detections = result["detections"]
    assert len(detections) == 8, [(d["code"], d["bbox_px"]) for d in detections]
    assert {d["code"] for d in detections} == {c for row in BOARD_CODES for c in row}, [
        d["code"] for d in detections
    ]
    assert result["board"] is not None and result["board"]["count"] == 8, result["board"]
    assert all(d["board"] and d["needs_review"] and not d["verified"] for d in detections)
    r308 = next(d for d in detections if d["code"] == "R.308b")
    assert r308["code_source"] == "face_check" and "face_check" in r308["detection_reason"], r308
    proposal = next(
        p for p in result["debug"]["yolo_proposals"]
        if p.get("analysis") and p.get("final_code") == "R.308b"
    )
    assert proposal["face"]["shape"] == "blue_disc", proposal["face"]
    assert proposal["face"]["crop"] == "inner", proposal["face"]
    assert "face_check" in proposal["bits"], proposal["bits"]
    assert proposal["padding_diag"]["padded"]["border_blue_fraction"] >= 0.5, proposal["padding_diag"]

    # Swapped/reordered cells on the same saturated blue background.
    swapped = [
        ["R.122", "W.201a", "W.208", "R.308b"],
        ["W.210", "P.106a", "R.303", "P.139"],
    ]
    swapped_result = eng.process_frame(
        variant_board(swapped, 480, 260, blue_bg, (0.06, 0.08), 0.90, 0.85, 85),
        dict(UPLOAD_PARAMS),
    )
    swapped_dets = swapped_result["detections"]
    assert len(swapped_dets) == 8, [(d["code"], d["bbox_px"]) for d in swapped_dets]
    assert {d["code"] for d in swapped_dets} == {c for row in swapped for c in row}
    assert all(d["board"] and d["needs_review"] and not d["verified"] for d in swapped_dets)

    # Single icon (no board layout required): blue and neutral backgrounds.
    for background in (blue_bg, (238, 244, 248)):
        single = eng.process_frame(
            single_scene("R.308b", 110, 340, background), dict(UPLOAD_PARAMS),
        )
        codes = [d["code"] for d in single["detections"]]
        assert codes == ["R.308b"], (background, codes)
        assert single.get("board") is None, single.get("board")
        assert "I.409" not in codes

    # Controls: real I.409 / I.408 blue panels must not flip to R.308b.
    for code in ("I.409", "I.408"):
        for background in (blue_bg, (238, 244, 248)):
            control = eng.process_frame(
                single_scene(code, 110, 340, background),
                dict(UPLOAD_PARAMS, debug=True, debug_images=False),
            )
            codes = [d["code"] for d in control["detections"]]
            assert codes == [code], (code, background, codes)
            proposals = (
                control["debug"]["yolo_proposals"]
                + control["debug"]["fallback_proposals"]
            )
            proposal = next(
                p for p in proposals
                if p.get("analysis") and p.get("final_code") == code
            )
            assert proposal["face"]["shape"] == "blue_panel", (code, background, proposal["face"])
        assert inspect_face(single_scene(code, 110, 160)).shape == "blue_panel", code
    print("  [OK] R.308b survives blue-on-blue boards/swapped/single; I.409/I.408 controls keep blue_panel")


def test_forced_source_conflicts() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    # Simulate the screenshot board: YOLO says P.124e, classifier says P.136,
    # but the visible right branch is P.139.
    original_cls = eng._classify_257
    try:
        eng._classify_257 = lambda _crop: {
            "code": "P.136", "label": "P.136", "score": 0.9948, "margin": 0.90,
            "top": [{"code": "P.136", "label": "P.136", "score": 0.9948}],
        }
        result = eng._analyze_crop(
            single_scene("P.139", 120, 240), yolo_code="P.124e", yolo_conf=0.54,
            yolo_label="Cấm ô tô quay đầu và rẽ trái",
        )
    finally:
        eng._classify_257 = original_cls
    assert result is not None and result["code"] == "P.139", result
    assert result["needs_review"] is True and result["verified"] is False, result
    assert result["confidence"] < 0.95, result

    # Simulate the mislabeled P.138 training crop: classifier says P.138 on a
    # right-branch sign; the visible branch must map it to P.139.
    try:
        eng._classify_257 = lambda _crop: {
            "code": "P.138", "label": "P.138", "score": 0.93, "margin": 0.89,
            "top": [{"code": "P.138", "label": "P.138", "score": 0.93}],
        }
        right = eng._analyze_crop(
            tight_icon("P.139", 120), yolo_code="P.136", yolo_conf=0.70,
            yolo_label="Cấm đi thẳng",
        )
        left = eng._analyze_crop(
            tight_icon("P.138", 120), yolo_code="P.136", yolo_conf=0.70,
            yolo_label="Cấm đi thẳng",
        )
    finally:
        eng._classify_257 = original_cls
    assert right is not None and right["code"] == "P.139" and right["needs_review"] is True, right
    assert left is not None and left["code"] == "P.138", left

    # YOLO says W.203c; the visible symbol is a single curve (W.201a).
    result = eng._analyze_crop(
        single_scene("W.201a", 120, 240), yolo_code="W.203c", yolo_conf=0.87,
        yolo_label="Đường hẹp bên phải",
    )
    assert result is not None and result["code"] == "W.201a", result

    # YOLO says DP.135; the blue square P is I.408.
    result = eng._analyze_crop(
        single_scene("I.408", 120, 240), yolo_code="DP.135", yolo_conf=0.47,
        yolo_label="Hết tất cả các lệnh cấm",
    )
    assert result is not None and result["code"] == "I.408", result
    print("  [OK] forced source conflicts resolve P.139/W.201a/I.408 and keep review flags")


def test_w208_both_sizes_and_negative() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    for size in (48, 64, 96, 135):
        result = eng._analyze_crop(
            tight_icon("W.208", size),
            yolo_code="W.208", yolo_conf=0.60,
            yolo_label="Giao nhau với đường ưu tiên",
        )
        assert result is not None and result["code"] == "W.208", (size, result)
    upright = np.rot90(tight_icon("W.208", 96), 2)
    assert eng._analyze_crop(
        upright, yolo_code="W.208", yolo_conf=0.60,
        yolo_label="Giao nhau với đường ưu tiên",
    ) is None
    fallback = eng._analyze_crop(
        tight_icon("W.208", 96), yolo_code=None, yolo_conf=0.0,
        fallback=True, yolo_present=True,
    )
    assert fallback is not None and fallback["code"] == "W.208", fallback
    print("  [OK] W.208 empty inverted triangle accepted (YOLO and fallback); upright empty triangle rejected")


def test_empty_upright_triangle_negative() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    img = np.full((160, 160, 3), (238, 244, 248), np.uint8)
    tri = np.array([[80, 20], [20, 140], [140, 140]], np.int32)
    cv2.fillPoly(img, [tri], (40, 220, 240))
    cv2.polylines(img, [tri], True, (20, 20, 220), 8)
    result = eng._analyze_crop(
        img, yolo_code="W.201a", yolo_conf=0.75,
        yolo_label="Cua gap trai",
    )
    assert result is None or (
        result["verified"] is False and result["needs_review"] is True
    ), result
    print("  [OK] empty upright warning triangle is rejected or kept only for review")


def test_w203_controls() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    expected = {"W.203a": "W.203a", "W.203b": "W.203b", "W.203c": "W.203c"}
    for asset, code in expected.items():
        result = eng.process_frame(single_scene(asset, 96, 360), dict(UPLOAD_PARAMS))
        codes = [d["code"] for d in result["detections"]]
        assert code in codes, (asset, codes)
        det = next(d for d in result["detections"] if d["code"] == code)
        if det["needs_review"]:
            assert det["verified"] is False, det
    print("  [OK] W.203a/b/c controls keep their own direction/width")


def test_street_regressions() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    # Safety assertions are separated from GT-code accuracy.  For w211a the
    # current C2 output keeps P.106a verified and the warning candidate
    # review-only (residual code mismatch W.211a GT -> W.221a is tracked in the
    # Stage 3.5 report and the dedicated GT accuracy test, not accepted here).
    cases = {
        "2021_03_22_17_53_IMG_4997-6652ea3395824f8196967eef236f68de.jpg": {"P.125"},
        "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG": {"R.303"},
        "duong-sat.jpg": {"R.122"},
        "bienbao-1-1493093381.jpg": {"W.245a"},
        "Bien-bao-cho-ngoat-phai-W_202b.jpg": {"W.202b"},
    }
    for name, expected in cases.items():
        result = eng.process_frame(cv2.imread(str(REAL / name)), dict(UPLOAD_PARAMS))
        dets = result["detections"]
        codes = {d["code"] for d in dets}
        assert expected <= codes, (name, sorted(codes))
        assert not ({"DP.133", "IE.451", "I.422a"} & codes), (name, sorted(codes))
        print(f"  [OK] street {name}: {sorted(codes)}")
    # w211a street safety invariants only (no GT-code acceptance).
    result = eng.process_frame(cv2.imread(str(REAL / "w211a-thuc-te (2).jpg")), dict(UPLOAD_PARAMS))
    dets = result["detections"]
    codes = {d["code"] for d in dets}
    assert "P.106a" in codes, sorted(codes)
    assert not ({"DP.133", "IE.451", "I.422a"} & codes), sorted(codes)
    p106 = next(d for d in dets if d["code"] == "P.106a")
    assert p106["verified"] is True and p106["needs_review"] is False, p106
    others = [d for d in dets if d["code"] != "P.106a"]
    assert others, dets
    for det in others:
        assert det["verified"] is False and det["needs_review"] is True, det
    print(f"  [OK] w211a safety: P.106a verified + other candidates review-only; codes={sorted(codes)} (GT code accuracy tracked separately)")
    print("  [OK] P.125 / R.303 / STOP / W.245a / W.202b / w211a safety intact on C2")


def test_debug_toggle() -> None:
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    image = board_scene(316, 166)
    off = eng.process_frame(image, dict(UPLOAD_PARAMS))
    on = eng.process_frame(image, dict(UPLOAD_PARAMS, debug=True, debug_images=False))
    assert [(d["code"], tuple(d["bbox_px"])) for d in off["detections"]] == [
        (d["code"], tuple(d["bbox_px"])) for d in on["detections"]
    ]
    assert "debug" not in off
    assert on["debug"]["enabled"] is True
    assert any(p.get("face") is not None for p in on["debug"]["yolo_proposals"] if p.get("analysis"))
    print("  [OK] debug off/on identical; face evidence is logged")


def run_all() -> None:
    print("[ICON / BOARD REGRESSION TESTS]")
    test_detector_class_mapping()
    test_roundtrip_all_82()
    test_face_evidence_symbols()
    test_w201a_single_wrong_yolo_family()
    test_prohibitory_matcher_branch()
    test_board_2x4_both_sizes()
    test_board_variants_generalize()
    test_r308b_blue_background_and_controls()
    test_forced_source_conflicts()
    test_w208_both_sizes_and_negative()
    test_empty_upright_triangle_negative()
    test_w203_controls()
    test_street_regressions()
    test_debug_toggle()
    print("[SUMMARY] Icon/board regression checks passed.")


if __name__ == "__main__":
    run_all()
