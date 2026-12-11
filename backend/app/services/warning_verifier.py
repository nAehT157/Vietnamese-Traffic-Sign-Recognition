"""
Xác minh nhóm biển cảnh báo tam giác bằng mẫu QCVN.

Chỉ dùng cho các biển:
    W.202a, W.202b, W.210, W.211a, W.211b, W.224, W.225

Cách làm:
  1. Kiểm tra vùng cắt có phải biển tam giác (viền đỏ/nền vàng).
  2. Chuẩn hoá về 128×128.
  3. So khớp mask đỏ / vàng / đen / trắng với 7 mẫu.
  4. Chỉ kết luận khi điểm ≥ 0.30 và hơn mẫu kế tiếp ≥ 0.02.

Dùng làm tầng 2 cho các box mà YOLO nhận nhầm (ví dụ W.202b bị đoán
thành "Đường trơn", W.211a bị đoán thành "Cấm xe tải").
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "qcvn"
INDEX = ASSET_DIR / "index.json"
SIZE = 128
MIN_SIDE = 50
MIN_SCORE = 0.30
MIN_MARGIN = 0.02

WARNING_META: dict[str, dict] = {
    "W.202a": {
        "code": "W.202a",
        "name_vi": "Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang trái",
        "name_en": "Series of Dangerous Curves, First to Left",
        "category": "warning",
        "action_vi": "Giảm tốc độ, chú ý các khúc cua liên tiếp, khúc đầu tiên sang trái.",
        "visual_cue": "Tam giác vàng viền đỏ, đường gấp khúc đen, đoạn đầu sang trái",
        "geometry": "triangle",
    },
    "W.202b": {
        "code": "W.202b",
        "name_vi": "Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải",
        "name_en": "Series of Dangerous Curves, First to Right",
        "category": "warning",
        "action_vi": "Giảm tốc độ, chú ý các khúc cua liên tiếp, khúc đầu tiên sang phải.",
        "visual_cue": "Tam giác vàng viền đỏ, đường gấp khúc đen, đoạn đầu sang phải",
        "geometry": "triangle",
    },
    "W.210": {
        "code": "W.210",
        "name_vi": "Giao nhau với đường sắt có rào chắn",
        "name_en": "Railway Crossing with Barriers",
        "category": "warning",
        "action_vi": "Giảm tốc độ, dừng lại quan sát tại đường ngang có rào chắn.",
        "visual_cue": "Tam giác vàng viền đỏ, hình hàng rào chắn đường sắt",
        "geometry": "triangle",
    },
    "W.211a": {
        "code": "W.211a",
        "name_vi": "Giao nhau với đường sắt không có rào chắn",
        "name_en": "Railway Crossing without Barriers",
        "category": "warning",
        "action_vi": "Giảm tốc độ, quan sát tàu và đường ngang; nhường đường cho tàu.",
        "visual_cue": "Tam giác vàng viền đỏ, hình đầu máy xe lửa",
        "geometry": "triangle",
    },
    "W.211b": {
        "code": "W.211b",
        "name_vi": "Giao nhau với đường tàu điện",
        "name_en": "Tramway Crossing",
        "category": "warning",
        "action_vi": "Giảm tốc độ, chú ý đường tàu điện cắt ngang.",
        "visual_cue": "Tam giác vàng viền đỏ, hình tàu điện",
        "geometry": "triangle",
    },
    "W.224": {
        "code": "W.224",
        "name_vi": "Đường người đi bộ cắt ngang",
        "name_en": "Pedestrian Crossing Ahead",
        "category": "warning",
        "action_vi": "Giảm tốc độ, nhường đường cho người đi bộ trên phần vạch kẻ sang đường.",
        "visual_cue": "Tam giác vàng viền đỏ, hình người bước qua vạch sọc",
        "geometry": "triangle",
    },
    "W.225": {
        "code": "W.225",
        "name_vi": "Trẻ em / Khu vực trường học",
        "name_en": "Children / School Zone",
        "category": "warning",
        "action_vi": "Đi chậm và đặc biệt thận trọng qua đoạn đường gần trường học.",
        "visual_cue": "Tam giác vàng viền đỏ, hình hai trẻ em chạy",
        "geometry": "triangle",
    },
}


def _red_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 40), (14, 255, 255)),
        cv2.inRange(hsv, (160, 70, 40), (180, 255, 255)),
    )


def _sign_crop(img: np.ndarray, templ: bool) -> np.ndarray | None:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if templ:
        mask = ((hsv[:, :, 2] < 245) | (hsv[:, :, 1] > 40)).astype(np.uint8) * 255
    else:
        red = _red_mask(hsv)
        yellow = cv2.inRange(hsv, (15, 70, 40), (38, 255, 255))
        mask = cv2.bitwise_or(red, yellow)
        if np.count_nonzero(mask) < 0.015 * mask.size:
            return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if w < 8 or h < 8:
        return None
    pad = int(0.04 * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _is_triangle(img: np.ndarray) -> bool:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(_red_mask(hsv), cv2.inRange(hsv, (15, 70, 40), (38, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    if w < 8 or h < 8:
        return False
    extent = area / max(1.0, float(w * h))
    perimeter = float(cv2.arcLength(contour, True))
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    return len(approx) <= 5 and extent < 0.72


def _feats(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = _red_mask(hsv)
    yellow = cv2.inRange(hsv, (15, 70, 40), (38, 255, 255))
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 95))
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(red))
    white = cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))
    return red, yellow, dark, white


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.count_nonzero((a > 0) & (b > 0)))
    total = float(np.count_nonzero(a > 0) + np.count_nonzero(b > 0))
    return 2.0 * inter / max(1.0, total)


def _best_dice(a: np.ndarray, b: np.ndarray) -> float:
    best = 0.0
    for dx in (-4, -2, 0, 2, 4):
        for dy in (-4, -2, 0, 2, 4):
            shifted = cv2.warpAffine(b, np.float32([[1, 0, dx], [0, 1, dy]]), (SIZE, SIZE))
            best = max(best, _dice(a, shifted))
    return best


class WarningVerifier:
    def __init__(self, asset_dir: Path | None = None):
        self.asset_dir = asset_dir or ASSET_DIR
        self.templates: dict[str, tuple[np.ndarray, ...]] = {}
        self._load()

    def _load(self) -> None:
        if not INDEX.exists():
            return
        try:
            index = json.loads(INDEX.read_text(encoding="utf-8"))
        except Exception:
            return
        for code in WARNING_META:
            entry = index.get(code)
            if not entry:
                continue
            path = self.asset_dir / str(entry.get("file", ""))
            if not path.exists():
                continue
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            crop = _sign_crop(img, templ=True)
            if crop is None:
                continue
            self.templates[code] = _feats(crop)

    def verify(self, roi_bgr: np.ndarray) -> dict | None:
        if not self.templates or roi_bgr is None or roi_bgr.size == 0:
            return None
        if not _is_triangle(roi_bgr):
            return None
        crop = _sign_crop(roi_bgr, templ=False)
        if crop is None:
            return None
        query = _feats(crop)
        scores = {}
        for code, tpl in self.templates.items():
            scores[code] = (
                0.32 * _best_dice(query[0], tpl[0])
                + 0.12 * _best_dice(query[1], tpl[1])
                + 0.36 * _best_dice(query[2], tpl[2])
                + 0.20 * _best_dice(query[3], tpl[3])
            )
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return None
        best_code, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - second
        if best_score < MIN_SCORE or margin < MIN_MARGIN:
            return None
        return {
            "code": best_code,
            "score": round(float(best_score), 3),
            "margin": round(float(margin), 3),
            "runner_up": ranked[1][0] if len(ranked) > 1 else "",
        }
