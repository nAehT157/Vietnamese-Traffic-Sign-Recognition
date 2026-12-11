"""
Đọc giá trị số trên biển: "30t", "4,2m", "50".

Vì sao cần: mã QCVN P.115/P.117/P.118 không chứa giá trị cụ thể (P.115 chỉ
là "hạn chế trọng tải"), còn mẫu QCVN tĩnh chỉ minh họa một giá trị (10t).
Người dùng cần thấy đúng giá trị trên biển thật.

Cách làm (không cần OCR nặng):
  1. Chuẩn hoá crop, cắt sát vòng đỏ, lấy lõi trắng (bỏ 17% mỗi cạnh).
  2. Với P.117/P.118, che 2 tam giác đen ở mép trên-dưới / trái-phải.
  3. Nhị phân Otsu, tách các cụm chữ số (bỏ chữ "t"/"m" nhỏ và dấu phẩy).
  4. So khớp từng chữ số với template 0–9 render từ font bold bằng Dice.
  5. Ghép lại, kiểm tra regex theo nhóm biển.

Trả ``None`` nếu không đủ tự tin — không đoán bừa.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.services.sign_number_refiner import _normalize

FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
)
SIZE = 160
DIGIT_W, DIGIT_H = 40, 60
MIN_DIGIT_SCORE = 0.52
MIN_SEQUENCE_SCORE = 0.55


def _render_digit(ch: str) -> np.ndarray | None:
    best = None
    for path in FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            font = ImageFont.truetype(path, 130)
        except OSError:
            continue
        img = Image.new("L", (140, 180), 255)
        draw = ImageDraw.Draw(img)
        bb = draw.textbbox((0, 0), ch, font=font)
        draw.text(
            (70 - (bb[2] - bb[0]) // 2 - bb[0], 90 - (bb[3] - bb[1]) // 2 - bb[1]),
            ch, font=font, fill=0,
        )
        arr = np.array(img)
        _, th = cv2.threshold(arr, 128, 255, cv2.THRESH_BINARY_INV)
        ys, xs = np.where(th > 0)
        if len(xs) == 0:
            continue
        th = th[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = th.shape
        scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        th = cv2.resize(th, (nw, nh), interpolation=cv2.INTER_AREA)
        pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
        ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
        pad[oy:oy + nh, ox:ox + nw] = th
        best = pad if best is None else np.maximum(best, pad)
    return best


_DIGIT_TEMPLATES: dict[str, np.ndarray] = {}
for _d in "0123456789":
    _tpl = _render_digit(_d)
    if _tpl is not None:
        _DIGIT_TEMPLATES[_d] = _tpl


def _core_black(roi_bgr: np.ndarray, code: str) -> np.ndarray | None:
    img = _normalize(roi_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 20 or h < 20:
        return None
    mx, my = int(0.17 * w), int(0.17 * h)
    core = img[y + my:y + h - my, x + mx:x + w - mx]
    if core.size == 0:
        return None
    core = cv2.resize(core, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    # Che vòng ngoài bằng mask tròn để loại sạch viền đỏ và 4 góc trắng.
    circle_mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(circle_mask, (SIZE // 2, SIZE // 2), int(0.47 * SIZE), 255, -1)
    core[circle_mask == 0] = 255
    if code in ("P.117",):
        core[:int(0.20 * SIZE), :] = 255
        core[int(0.80 * SIZE):, :] = 255
    elif code in ("P.118",):
        core[:, :int(0.20 * SIZE)] = 255
        core[:, int(0.80 * SIZE):] = 255
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return th


def _digit_score(crop: np.ndarray, tpl: np.ndarray) -> float:
    inter = float(np.count_nonzero((crop > 0) & (tpl > 0)))
    total = float(np.count_nonzero(crop > 0) + np.count_nonzero(tpl > 0))
    return 2.0 * inter / max(1.0, total)


def _classify_digit(crop: np.ndarray) -> tuple[str, float]:
    h, w = crop.shape
    scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
    ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
    pad[oy:oy + nh, ox:ox + nw] = crop
    candidates = [
        (digit, tpl) for digit, tpl in _DIGIT_TEMPLATES.items()
    ]
    for digit, templates in _DIGIT_BANK.items():
        for tpl in templates:
            candidates.append((digit, tpl))
    scores = [(_digit_score(pad, tpl), digit) for digit, tpl in candidates]
    scores.sort(reverse=True)
    if not scores:
        return "", 0.0
    return scores[0][1], float(scores[0][0])


def _load_digit_bank() -> dict[str, list[np.ndarray]]:
    """Lấy glyph số từ chính các mẫu QCVN đã biết giá trị.

    Cùng font với biển thật nên khớp tốt hơn font hệ thống. Các mẫu P.127
    phủ đủ chữ số 0–9; P.115/P.117/P.118 bổ sung glyph 1,0,3,5,2.
    """
    index_path = Path(__file__).resolve().parents[1] / "assets" / "qcvn" / "index.json"
    if not index_path.exists():
        return {}
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    known: dict[str, str] = {}
    for value in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        known[f"P.127-{value}"] = str(value)
    known.update({
        "P.127-100": "100", "P.127-110": "110", "P.127-120": "120",
        "P.115": "10", "P.117": "35", "P.118": "32",
    })
    bank: dict[str, list[np.ndarray]] = {}
    for code, digits in known.items():
        entry = index.get(code)
        if not entry:
            continue
        path = index_path.parent / str(entry.get("file", ""))
        if not path.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        th = _core_black(img, code)
        if th is None:
            continue
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(th)
        comps = []
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            comps.append((x, y, w, h, area))
        if not comps:
            continue
        max_h = max(c[3] for c in comps)
        comps = [
            c for c in comps
            if c[3] >= 0.55 * max_h and c[3] >= 0.20 * SIZE and c[4] >= 0.01 * np.count_nonzero(th)
        ]
        comps.sort(key=lambda c: c[0])
        if len(comps) != len(digits):
            continue
        for (x, y, w, h, _area), digit in zip(comps, digits):
            crop = th[y:y + h, x:x + w]
            scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
            ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
            pad[oy:oy + nh, ox:ox + nw] = crop
            bank.setdefault(digit, []).append(pad)
    return bank


_DIGIT_BANK: dict[str, list[np.ndarray]] = _load_digit_bank()


def read_sign_value(roi_bgr: np.ndarray, code: str) -> dict | None:
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    if code.startswith("P.127-"):
        value = code.split("-", 1)[1]
        return {"text": f"{value} km/h", "value": value, "confidence": 1.0}

    th = _core_black(roi_bgr, code)
    if th is None:
        return None
    total = float(np.count_nonzero(th))
    if total < 60:
        return None

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(th)
    comps = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        comps.append((x, y, w, h, area))
    if not comps:
        return None
    max_h = max(c[3] for c in comps)
    # Chữ số chính cao gần bằng nhau; "t"/"m"/dấu phẩy thấp hơn nhiều.
    digits = [
        c for c in comps
        if c[3] >= 0.55 * max_h and c[3] >= 0.20 * SIZE and c[4] >= 0.01 * total
    ]
    digits.sort(key=lambda c: c[0])
    if not digits:
        return None

    # Dấu phẩy: cụm nhỏ nằm giữa các chữ số, sát đáy.
    commas = [
        c for c in comps
        if 0.06 * SIZE <= c[3] <= 0.22 * SIZE
        and c[1] + c[3] >= 0.55 * SIZE
        and c[4] >= 0.002 * total
    ]

    chars: list[str] = []
    scores: list[float] = []
    for x, y, w, h, _area in digits:
        crop = th[y:y + h, x:x + w]
        digit, score = _classify_digit(crop)
        if not digit or score < MIN_DIGIT_SCORE:
            return None
        chars.append(digit)
        scores.append(score)
        # Chèn dấu phẩy nếu có cụm phẩy nằm ngay sau chữ số này.
        for cx, cy, cw, ch, _ca in commas:
            if x < cx < x + w + 0.5 * w and abs((cy + ch) - (y + h)) < 0.25 * SIZE:
                chars.append(".")
                commas.remove((cx, cy, cw, ch, _ca))
                break

    text = "".join(chars).strip(".")
    if not text or not text.replace(".", "").isdigit():
        return None
    confidence = min(scores) if scores else 0.0

    if code in ("P.115", "P.116"):
        suffix = "t"
    elif code in ("P.117", "P.118", "P.119"):
        suffix = "m"
    elif code.startswith("P.127-"):
        suffix = " km/h"
    else:
        return None

    # QCVN P.117/P.118 thường có 1 chữ số phần nguyên + 1 chữ số thập phân.
    if suffix == "m" and "." not in text and len(text) <= 3:
        # Không có dấu phẩy nhưng có 2 chữ số: giữ nguyên (VD 4m).
        pass
    display = text.replace(".", ",") if suffix in ("t", "m") else text
    return {
        "text": f"{display}{suffix}",
        "value": text,
        "confidence": round(confidence, 3),
    }
