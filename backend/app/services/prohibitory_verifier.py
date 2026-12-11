"""
Xác minh nhóm biển cấm tròn bằng mẫu QCVN.

Chỉ ghi đè khi:
  - vùng cắt là biển tròn (không phải tam giác),
  - YOLO đang không chắc (< 0.75) hoặc trả về lớp CLS,
  - mẫu khớp thuộc nhóm cấm tròn mục tiêu,
  - điểm ≥ 0.50 và hơn mẫu kế tiếp ≥ 0.005.

Có 12 mẫu tốc độ P.127-10…120 làm đối chứng: nếu mẫu thắng là biển tốc độ
thì không ghi đè.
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
MIN_SCORE = 0.50
MIN_MARGIN = 0.005

TARGET_CODES = [
    "P.102", "P.103a", "P.103c", "P.106a", "P.106b", "P.125",
    "P.130", "P.131a", "P.123a", "P.123b", "P.124a", "P.124b",
]
SPEED_CODES = [f"P.127-{v}" for v in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)]
# Mẫu đối chứng: biển cấm xe đạp / xe máy / mô tô / người đi bộ.
# Không bao giờ ghi đè thành các mã này, nhưng phải có mặt để verifier không
# gán nhầm chúng thành P.106a (đây là lỗi thực tế trên ảnh icon/bảng thông tin).
CONTROL_CODES = ["P.104", "P.110a", "P.111a", "P.112"]

PROHIBITORY_META: dict[str, dict] = {
    "P.102": {"name_vi": "Cấm đi ngược chiều", "action_vi": "Cấm xe đi vào theo chiều đặt biển.", "geometry": "circle"},
    "P.103a": {"name_vi": "Cấm xe ô tô", "action_vi": "Cấm xe ô tô đi vào đoạn đường có đặt biển.", "geometry": "circle"},
    "P.103c": {"name_vi": "Cấm xe ô tô rẽ trái", "action_vi": "Cấm xe ô tô rẽ trái tại nơi đặt biển.", "geometry": "circle"},
    "P.106a": {"name_vi": "Cấm xe ô tô tải", "action_vi": "Cấm xe ô tô tải đi vào đoạn đường có đặt biển.", "geometry": "circle"},
    "P.106b": {"name_vi": "Cấm xe ô tô tải và xe buýt", "action_vi": "Cấm xe tải và xe buýt đi vào đoạn đường có đặt biển.", "geometry": "circle"},
    "P.125": {"name_vi": "Cấm vượt", "action_vi": "Cấm các xe cơ giới vượt nhau trên đoạn đường có đặt biển.", "geometry": "circle"},
    "P.130": {"name_vi": "Cấm dừng xe và đỗ xe", "action_vi": "Cấm dừng và đỗ xe ở phía đường có đặt biển.", "geometry": "circle"},
    "P.131a": {"name_vi": "Cấm đỗ xe", "action_vi": "Cấm đỗ xe ở phía đường có đặt biển (được dừng tạm thời).", "geometry": "circle"},
    "P.123a": {"name_vi": "Cấm rẽ trái", "action_vi": "Cấm các xe rẽ trái tại nơi đường giao nhau.", "geometry": "circle"},
    "P.123b": {"name_vi": "Cấm rẽ phải", "action_vi": "Cấm các xe rẽ phải tại nơi đường giao nhau.", "geometry": "circle"},
    "P.124a": {"name_vi": "Cấm quay đầu xe", "action_vi": "Cấm các loại xe quay đầu tại khu vực đặt biển.", "geometry": "circle"},
    "P.124b": {"name_vi": "Cấm ô tô quay đầu xe", "action_vi": "Cấm xe ô tô quay đầu tại khu vực đặt biển.", "geometry": "circle"},
}
for _meta in PROHIBITORY_META.values():
    _meta.setdefault("category", "prohibitory")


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
        mask = _red_mask(hsv)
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


def _is_circle(img: np.ndarray) -> bool:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = _red_mask(hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter < 40:
        return False
    circularity = 4.0 * np.pi * area / (perimeter * perimeter)
    x, y, w, h = cv2.boundingRect(contour)
    extent = area / max(1.0, float(w * h))
    return circularity >= 0.55 and extent >= 0.55


def _is_cut_sign(img: np.ndarray) -> bool:
    """Biển bị cắt bởi mép ảnh: mảng đỏ lớn và chạm biên.

    Ca thực tế: biển "Cấm xe tải" nằm sát mép trên của ảnh nên vòng tròn bị
    khuyết; ``_is_circle`` trả False nhưng các đặc trưng bên trong vẫn đủ để
    so khớp mẫu.
    """
    h, w = img.shape[:2]
    if min(h, w) < 30:
        return False
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = _red_mask(hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if np.count_nonzero(mask) < 0.15 * mask.size:
        return False
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.25 * w * h:
        return False
    border = 2
    touches = (
        np.count_nonzero(mask[:border, :]) > 0
        or np.count_nonzero(mask[-border:, :]) > 0
        or np.count_nonzero(mask[:, :border]) > 0
        or np.count_nonzero(mask[:, -border:]) > 0
    )
    if not touches:
        return False
    x, y, bw, bh = cv2.boundingRect(contour)
    aspect = bw / float(max(1, bh))
    return 0.55 <= aspect <= 1.80


def _feats(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = _red_mask(hsv)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 95))
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(red))
    white = cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))
    return red, dark, white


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


class ProhibitoryVerifier:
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
        for code in TARGET_CODES + SPEED_CODES + CONTROL_CODES:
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
        if not _is_circle(roi_bgr) and not _is_cut_sign(roi_bgr):
            return None
        crop = _sign_crop(roi_bgr, templ=False)
        if crop is None:
            return None
        query = _feats(crop)
        scores = {}
        for code, tpl in self.templates.items():
            scores[code] = (
                0.40 * _best_dice(query[0], tpl[0])
                + 0.40 * _best_dice(query[1], tpl[1])
                + 0.20 * _best_dice(query[2], tpl[2])
            )
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return None
        best_code, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - second
        if best_code not in TARGET_CODES:
            return None
        if best_score < MIN_SCORE or margin < MIN_MARGIN:
            return None
        return {
            "code": best_code,
            "score": round(float(best_score), 3),
            "margin": round(float(margin), 3),
            "runner_up": ranked[1][0] if len(ranked) > 1 else "",
        }
