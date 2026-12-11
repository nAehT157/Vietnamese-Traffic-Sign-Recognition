"""Sinh template PNG cho các lớp giá trị số, R.411 và sửa W.247."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "backend"))
from app.domain.value_classes import (  # noqa: E402
    P115_VALUES,
    P116_VALUES,
    P117_VALUES,
    P118_VALUES,
    R306_VALUES,
    SPEED_VALUES,
)

ASSET = PROJECT / "backend" / "app" / "assets" / "qcvn"
VALUES = PROJECT / "backend" / "app" / "assets" / "qcvn_values"
SIZE = 256
FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text(img: np.ndarray, text: str, size: int, center: tuple[int, int], fill=(0, 0, 0)) -> None:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    bbox = draw.textbbox((0, 0), text, font=font)
    x = center[0] - (bbox[2] - bbox[0]) // 2 - bbox[0]
    y = center[1] - (bbox[3] - bbox[1]) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _speed(value: int, with_unit: bool) -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 118, (30, 30, 220), -1, cv2.LINE_AA)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 96, (255, 255, 255), -1, cv2.LINE_AA)
    if with_unit:
        _text(img, str(value), 96 if value >= 100 else 108, (SIZE // 2, 108))
        _text(img, "km/h", 34, (SIZE // 2, 188))
    else:
        _text(img, str(value), 112 if value < 100 else 100, (SIZE // 2, SIZE // 2))
    return img


def _r306(value: int, with_unit: bool) -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 120, (170, 80, 0), -1, cv2.LINE_AA)
    if with_unit:
        _text(img, str(value), 96 if value >= 100 else 108, (SIZE // 2, 108), (255, 255, 255))
        _text(img, "km/h", 34, (SIZE // 2, 188), (255, 255, 255))
    else:
        _text(img, str(value), 112, (SIZE // 2, SIZE // 2), (255, 255, 255))
    return img


def _base(code: str) -> np.ndarray:
    img = cv2.imread(str(ASSET / f"{code}.png"))
    if img is None:
        raise FileNotFoundError(code)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def _ring_base() -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 118, (30, 30, 220), -1, cv2.LINE_AA)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 96, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def _clear(img: np.ndarray, radius: int = 88) -> None:
    cv2.circle(img, (SIZE // 2, SIZE // 2), radius, (255, 255, 255), -1, cv2.LINE_AA)


def _number_suffix(img: np.ndarray, value: str, suffix: str, center_y: int, number_size: int, suffix_size: int) -> None:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_num = _font(number_size)
    f_suf = _font(suffix_size)
    b1 = draw.textbbox((0, 0), value, font=f_num)
    b2 = draw.textbbox((0, 0), suffix, font=f_suf)
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
    total = w1 + w2 + 2
    x = (SIZE - total) // 2
    y1 = center_y - h1 // 2 - b1[1]
    y2 = center_y - h2 // 2 - b2[1]
    draw.text((x - b1[0], y1), value, font=f_num, fill=(0, 0, 0))
    draw.text((x + w1 + 2 - b2[0], y2), suffix, font=f_suf, fill=(0, 0, 0))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _p115(value: str, decimal_dot: bool) -> np.ndarray:
    img = _ring_base()
    text = value if decimal_dot else value.replace(".", ",")
    _number_suffix(img, text, "t", 132, 100 if len(text) <= 2 else 88, 50)
    return img


def _axle(img: np.ndarray) -> None:
    cv2.line(img, (72, 190), (184, 190), (20, 20, 20), 8, cv2.LINE_AA)
    cv2.line(img, (72, 174), (72, 206), (20, 20, 20), 8, cv2.LINE_AA)
    cv2.line(img, (184, 174), (184, 206), (20, 20, 20), 8, cv2.LINE_AA)
    cv2.circle(img, (128, 190), 9, (20, 20, 20), -1, cv2.LINE_AA)


def _p116(value: str) -> np.ndarray:
    img = _ring_base()
    _number_suffix(img, value, "t", 96, 88 if len(value) == 1 else 76, 44)
    _axle(img)
    return img


def _p117(value: str) -> np.ndarray:
    img = _ring_base()
    top = np.array([[104, 36], [152, 36], [128, 92]], np.int32)
    bottom = np.array([[104, 220], [152, 220], [128, 164]], np.int32)
    cv2.fillPoly(img, [top, bottom], (20, 20, 20), cv2.LINE_AA)
    text = value.replace(".", ",")
    _number_suffix(img, text, "m", 128, 82 if len(text) <= 3 else 74, 44)
    return img


def _p118(value: str) -> np.ndarray:
    img = _ring_base()
    left = np.array([[40, 88], [40, 168], [76, 128]], np.int32)
    right = np.array([[216, 88], [216, 168], [180, 128]], np.int32)
    cv2.fillPoly(img, [left, right], (20, 20, 20), cv2.LINE_AA)
    text = value.replace(".", ",")
    _number_suffix(img, text, "m", 128, 58, 34)
    return img


def _triangle_base() -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    pts = np.array([[128, 10], [12, 236], [244, 236]], np.int32)
    cv2.fillPoly(img, [pts], (0, 215, 245), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (30, 30, 220), 12, cv2.LINE_AA)
    return img


def _draw_car(img: np.ndarray) -> None:
    cv2.rectangle(img, (96, 128), (170, 176), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.rectangle(img, (110, 108), (156, 136), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (110, 180), 12, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (156, 180), 12, (20, 20, 20), -1, cv2.LINE_AA)
    _text(img, "P", 44, (184, 116), (20, 20, 20))


def _draw_lambretta(img: np.ndarray, center: tuple[int, int], scale: float = 1.0) -> None:
    cx, cy = center
    w, h = int(42 * scale), int(34 * scale)
    x1, y1 = cx - w // 2, cy - h // 2
    cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h // 2), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1 + w // 4, y1 - h // 3), (x1 + 3 * w // 4, y1), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 8, y1 + h), max(3, int(7 * scale)), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + w - 8, y1 + h), max(3, int(7 * scale)), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + w // 2, y1 + h + 2), max(3, int(6 * scale)), (20, 20, 20), -1, cv2.LINE_AA)


def _p113_composite(offset: tuple[int, int], angle: float) -> np.ndarray:
    img = _base("P.113")
    _draw_lambretta(img, offset, 1.15)
    # Thêm gạch chéo đỏ thứ hai để thể hiện biển cấm ghép.
    overlay = img.copy()
    cv2.line(overlay, (30, 30), (226, 226), (30, 30, 220), 14, cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
    if angle:
        m = cv2.getRotationMatrix2D((SIZE // 2, SIZE // 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (SIZE, SIZE), borderValue=(255, 255, 255))
    return img


def _arrow(img: np.ndarray, start: tuple[int, int], end: tuple[int, int], width: int = 14) -> None:
    cv2.line(img, start, end, (255, 255, 255), width, cv2.LINE_AA)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = end
    base = (int(end[0] - ux * 34), int(end[1] - uy * 34))
    left = (int(base[0] + px * 20), int(base[1] + py * 20))
    right = (int(base[0] - px * 20), int(base[1] - py * 20))
    cv2.fillPoly(img, [np.array([tip, left, right], np.int32)], (255, 255, 255), cv2.LINE_AA)


def _r411(variant: str) -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), (170, 80, 0), np.uint8)
    cv2.rectangle(img, (4, 4), (SIZE - 5, SIZE - 5), (255, 255, 255), 8, cv2.LINE_AA)
    if variant == "straight_right":
        _arrow(img, (92, 218), (92, 54))
        _arrow(img, (150, 136), (214, 136))
    elif variant == "straight_left":
        _arrow(img, (164, 218), (164, 54))
        _arrow(img, (106, 136), (42, 136))
    elif variant == "two_lanes":
        cv2.line(img, (128, 24), (128, 232), (255, 255, 255), 6, cv2.LINE_AA)
        _arrow(img, (78, 214), (78, 54))
        _arrow(img, (178, 136), (226, 136))
    else:  # three_lanes
        cv2.line(img, (86, 24), (86, 232), (255, 255, 255), 5, cv2.LINE_AA)
        cv2.line(img, (170, 24), (170, 232), (255, 255, 255), 5, cv2.LINE_AA)
        _arrow(img, (46, 136), (18, 136))
        _arrow(img, (128, 214), (128, 54))
        _arrow(img, (214, 136), (238, 136))
    return img


def _w247() -> np.ndarray:
    img = _triangle_base()
    _draw_car(img)
    return img


def main() -> None:
    VALUES.mkdir(parents=True, exist_ok=True)
    for v in SPEED_VALUES:
        cv2.imwrite(str(VALUES / f"P.127-{v}.png"), _speed(v, False))
        cv2.imwrite(str(VALUES / f"P.127-{v}-kmh.png"), _speed(v, True))
    for v in R306_VALUES:
        cv2.imwrite(str(VALUES / f"R.306-{v}.png"), _r306(v, False))
        cv2.imwrite(str(VALUES / f"R.306-{v}-kmh.png"), _r306(v, True))
    for v in P115_VALUES:
        cv2.imwrite(str(VALUES / f"P.115-{v}t.png"), _p115(v, False))
        if "." in v:
            cv2.imwrite(str(VALUES / f"P.115-{v}t-dot.png"), _p115(v, True))
    for v in P116_VALUES:
        cv2.imwrite(str(VALUES / f"P.116-{v}t.png"), _p116(v))
    for v in P117_VALUES:
        cv2.imwrite(str(VALUES / f"P.117-{v}m.png"), _p117(v))
    for v in P118_VALUES:
        cv2.imwrite(str(VALUES / f"P.118-{v}m.png"), _p118(v))

    cv2.imwrite(str(VALUES / "P.113-combo1.png"), _p113_composite((142, 168), 0))
    cv2.imwrite(str(VALUES / "P.113-combo2.png"), _p113_composite((96, 176), 8))

    cv2.imwrite(str(VALUES / "R.411-straight_right.png"), _r411("straight_right"))
    cv2.imwrite(str(VALUES / "R.411-straight_left.png"), _r411("straight_left"))
    cv2.imwrite(str(VALUES / "R.411-two_lanes.png"), _r411("two_lanes"))
    cv2.imwrite(str(VALUES / "R.411-three_lanes.png"), _r411("three_lanes"))
    shutil.copyfile(VALUES / "R.411-straight_right.png", ASSET / "R.411.png")

    if (ASSET / "W.247.png").exists():
        shutil.copyfile(ASSET / "W.247.png", ASSET / "W.247_empty_original.png")
    cv2.imwrite(str(ASSET / "W.247.png"), _w247())
    print("Generated", len(list(VALUES.glob("*.png"))), "value templates + R.411 + W.247")


if __name__ == "__main__":
    main()
