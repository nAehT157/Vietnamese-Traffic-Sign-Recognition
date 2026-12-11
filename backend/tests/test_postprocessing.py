"""Kiểm thử hậu xử lý: mẫu cấm, biển số, phát hiện bảng thông tin.

Chạy:
    .venv\\Scripts\\python.exe backend\\tests\\test_postprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.prohibitory_matcher import ProhibitoryMatcher
from app.services.sign_number_refiner import refine_number_sign
from app.services.sign_symbol_refiner import distinguish_124_variants
from app.services.vision_engine import TrafficSignVisionEngine

QCVN = Path(__file__).resolve().parents[1] / "app" / "assets" / "qcvn"
ICONS = Path(__file__).resolve().parents[1] / "app" / "assets" / "sign_icons"


def _load(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def test_prohibitory_matcher() -> None:
    matcher = ProhibitoryMatcher()
    assert matcher.templates, "không nạp được mẫu QCVN nhóm cấm"
    cases = {
        "P111a.png": "P.111a",
        "P110a.png": "P.110a",
        "P112.png": "P.112",
        "P104.png": "P.104",
    }
    for filename, expected in cases.items():
        img = _load(ICONS / filename)
        result = matcher.match(img)
        assert result is not None, filename
        assert result["best_code"] == expected, (filename, result["best_code"])
        assert result["best_score"] >= 0.55, (filename, result["best_score"])
        assert result["best_score"] - result["scores"].get("P.106a", 0.0) >= 0.06, filename
    print("  [OK] matcher nhận đúng P.111a/P.110a/P.112/P.104, hơn P.106a ≥ 0.06")


def test_number_refiner() -> None:
    expect = {
        "P.115.png": ("P.127-30", "P.115"),
        "P.117.png": ("P.127-30", "P.117"),
        "P.118.png": ("P.127-30", "P.118"),
        "P.127-30.png": ("P.127-30", None),
        "P.127-50.png": ("P.127-50", None),
        "P.127-80.png": ("P.127-80", None),
    }
    for filename, (code, target) in expect.items():
        img = _load(QCVN / filename)
        result = refine_number_sign(img, code)
        got = result["code"] if result else None
        assert got == target, (filename, got, target)

    # Crop rộng dính biển bên cạnh từng bị đếm thành 4 tam giác → P.118.
    # Chữ "t" phải được ưu tiên và giữ P.115.
    p115 = _load(QCVN / "P.115.png")
    fixed = refine_number_sign(p115, "P.118")
    assert fixed is not None and fixed["code"] == "P.115", fixed

    # Cấu trúc khớp đúng nhãn phải trả "confirmed" để không bị matcher phủ quyết.
    confirmed = refine_number_sign(_load(QCVN / "P.117.png"), "P.117")
    assert confirmed is not None and confirmed.get("confirmed"), confirmed
    confirmed = refine_number_sign(_load(QCVN / "P.118.png"), "P.118")
    assert confirmed is not None and confirmed.get("confirmed"), confirmed
    print("  [OK] phân biệt P.127 / P.115 / P.117 / P.118 (ưu tiên 't', xác nhận cấu trúc)")


def test_124_variants() -> None:
    expect = {
        "P.124c.png": "P.124c",
        "P.124d.png": "P.124d",
        "P.124e.png": "P.124e",
        "P.124f.png": "P.124f",
    }
    for filename, target in expect.items():
        img = _load(QCVN / filename)
        if img is None:
            continue
        got = distinguish_124_variants(img, target)
        assert got == target, (filename, got, target)
    print("  [OK] phân biệt P.124c/P.124e và P.124d/P.124f")


def test_board_detection() -> None:
    grid = []
    idx = 1
    for row in range(2):
        for col in range(4):
            x = 100 + col * 160
            y = 80 + row * 150
            grid.append({"index": idx, "bbox_px": [x, y, x + 110, y + 110]})
            idx += 1
    white_board = np.full((620, 1000, 3), 255, np.uint8)
    board = TrafficSignVisionEngine._detect_sign_board(grid, white_board)
    assert board is not None, "không phát hiện bảng 2×4 trên nền trắng"
    assert board["count"] == 8
    assert board["rows"] == 2

    # Nền giữa các biển là cây xanh tối → không phải bảng thông tin.
    tree_bg = np.full((620, 1000, 3), (40, 90, 40), np.uint8)
    assert TrafficSignVisionEngine._detect_sign_board(grid, tree_bg) is None

    single_row = grid[:4]
    assert TrafficSignVisionEngine._detect_sign_board(single_row, white_board) is None
    vertical = [
        {"index": i + 1, "bbox_px": [100, 80 + i * 120, 210, 190 + i * 120]}
        for i in range(4)
    ]
    assert TrafficSignVisionEngine._detect_sign_board(vertical, white_board) is None
    print("  [OK] nhận bảng lưới 2×4 trên nền liên tục; tách khi nền là cây")


def test_sky_and_ood() -> None:
    sky = np.full((120, 120, 3), (200, 150, 60), np.uint8)  # BGR xanh trời
    assert TrafficSignVisionEngine._color_is_hopeless(
        sky, {"code": "P.127-30", "category": "prohibitory"}
    ), "bầu trời xanh gán P.127 phải bị coi là vô vọng về màu"

    red_sign = np.full((120, 120, 3), (255, 255, 255), np.uint8)
    cv2.circle(red_sign, (60, 60), 55, (36, 34, 214), -1)
    cv2.circle(red_sign, (60, 60), 40, (255, 255, 255), -1)
    assert not TrafficSignVisionEngine._color_is_hopeless(
        red_sign, {"code": "P.106a", "category": "prohibitory"}
    )

    square = np.full((140, 140, 3), 255, np.uint8)
    cv2.rectangle(square, (0, 0), (139, 139), (36, 34, 214), -1)
    cv2.rectangle(square, (18, 18), (121, 121), (255, 255, 255), -1)
    assert TrafficSignVisionEngine._red_square_corners(square)

    circle = np.full((140, 140, 3), 255, np.uint8)
    cv2.circle(circle, (70, 70), 68, (36, 34, 214), -1)
    cv2.circle(circle, (70, 70), 48, (255, 255, 255), -1)
    assert not TrafficSignVisionEngine._red_square_corners(circle)
    print("  [OK] loại bầu trời theo màu; biển vuông viền đỏ ngoài QCVN")


def run_all() -> None:
    print("[POSTPROCESSING TESTS]")
    test_prohibitory_matcher()
    test_number_refiner()
    test_124_variants()
    test_board_detection()
    test_sky_and_ood()
    print("[SUMMARY] Tất cả kiểm thử hậu xử lý đều đạt.")


if __name__ == "__main__":
    run_all()
