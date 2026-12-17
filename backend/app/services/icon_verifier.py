"""
Bộ đối chiếu biểu tượng biển báo với icon QCVN chính thức.

Dùng cho nhóm biển dễ nhầm:
    P.104  — Cấm mô tô và xe máy
    P.110a — Cấm đi xe đạp
    P.111a — Cấm xe gắn máy
    P.112  — Cấm người đi bộ

Cách làm:
  1. Tìm vòng tròn đỏ của biển, warp về ảnh chuẩn 224×224.
  2. Tách phần hình vẽ màu đen (bỏ viền đỏ và gạch chéo đỏ).
  3. So khớp Dice với pictogram của các icon chính thức (có dò dịch ±4 px).
  4. Chỉ kết luận khi điểm đủ cao VÀ hơn mẫu kế tiếp đủ xa; nếu không, trả None.

Đây là bộ phân loại tầng 2, không thay thế YOLO. Nó chỉ chạy trên vùng cắt
đủ lớn và thuộc nhóm biển nghi ngờ.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "sign_icons"
SIZE = 256
RADIUS = int(SIZE * 0.375)
SHIFTS = (-4, 0, 4)
SCORE_MIN = 0.35
MARGIN_MIN = 0.06
MIN_DARK_PIXELS = 60
DILATE = 2

TARGET_META: dict[str, dict] = {
    "P.104": {
        "code": "P.104",
        "name_vi": "Cấm mô tô và xe máy",
        "name_en": "No Motorcycles and Mopeds",
        "category": "prohibitory",
        "action_vi": "Cấm xe mô tô và xe máy đi vào đoạn đường có đặt biển.",
        "visual_cue": "Tròn viền đỏ, hình mô tô có người lái bị gạch chéo",
        "geometry": "circle",
    },
    "P.110a": {
        "code": "P.110a",
        "name_vi": "Cấm đi xe đạp",
        "name_en": "No Bicycles",
        "category": "prohibitory",
        "action_vi": "Cấm người đi xe đạp đi vào đoạn đường có đặt biển.",
        "visual_cue": "Tròn viền đỏ, hình xe đạp bị gạch chéo",
        "geometry": "circle",
    },
    "P.111a": {
        "code": "P.111a",
        "name_vi": "Cấm xe gắn máy",
        "name_en": "No Mopeds",
        "category": "prohibitory",
        "action_vi": "Cấm xe gắn máy đi vào đoạn đường có đặt biển.",
        "visual_cue": "Tròn viền đỏ, hình xe gắn máy bị gạch chéo",
        "geometry": "circle",
    },
    "P.112": {
        "code": "P.112",
        "name_vi": "Cấm người đi bộ",
        "name_en": "No Pedestrians",
        "category": "prohibitory",
        "action_vi": "Cấm người đi bộ đi vào đoạn đường có đặt biển.",
        "visual_cue": "Tròn viền đỏ, hình người đi bộ bị gạch chéo",
        "geometry": "circle",
    },
}

# Các mã dễ nhầm với 4 biển trên — chỉ khi YOLO trả về một trong các mã này
# (hoặc lớp chưa map) mới cho phép bộ đối chiếu ghi đè.
FAMILY_CODES = {
    "P.104", "P.110a", "P.111a", "P.112", "P.111",
    "P.103a", "P.103c", "P.105", "P.106a", "P.106b",
    "P.107", "P.107a", "P.108", "P.108a",
    "P.123a", "P.123b",
    "P.124a", "P.124b", "P.124c", "P.124d", "P.124e", "P.124f",
    "P.125", "P.130", "P.131a",
}

_FILES = {
    "P.104": "P104.png",
    "P.110a": "P110a.png",
    "P.111a": "P111a.png",
    "P.112": "P112.png",
    # Mẫu đối chứng (không bao giờ được ghi đè thành 4 lớp trên)
    "P.106a": "P106a.png",
    "P.123a": "P123a.png",
    "P.102": "P102.png",
    "P.125": "P125.png",
    "P.131a": "P131a.png",
    "P.103a": "P103a.png",
    "P.130": "P130.png",
}


def _jpeg_data_url(bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class IconVerifier:
    def __init__(self, asset_dir: Path | None = None):
        self.asset_dir = asset_dir or ASSET_DIR
        self.pictograms: dict[str, np.ndarray] = {}
        self.thumbs: dict[str, str] = {}
        self._load()

    @staticmethod
    def _red_mask(bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, (0, 70, 40), (14, 255, 255))
        m2 = cv2.inRange(hsv, (160, 70, 40), (180, 255, 255))
        return cv2.bitwise_or(m1, m2)

    def _canonical(self, bgr: np.ndarray) -> np.ndarray | None:
        red = self._red_mask(bgr)
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        h, w = red.shape[:2]
        center = (w / 2.0, h / 2.0)
        # Chọn vòng tròn đỏ gần tâm crop nhất (tránh nuốt biển bên cạnh).
        best = None
        best_score = -1.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 0.02 * w * h:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < 8:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            circularity = (4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
            if circularity < 0.72:
                continue
            dist = math.hypot(cx - center[0], cy - center[1])
            score = area / (1.0 + 2.0 * dist)
            if score > best_score:
                best_score = score
                best = (cx, cy, radius)
        if best is None:
            return None
        cx, cy, radius = best
        radius *= 1.06
        mat = cv2.getRotationMatrix2D((cx, cy), 0, (SIZE / 2.0) / radius)
        mat[0, 2] += SIZE / 2.0 - cx
        mat[1, 2] += SIZE / 2.0 - cy
        return cv2.warpAffine(
            bgr, mat, (SIZE, SIZE),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
        )

    def _pictogram(self, bgr: np.ndarray) -> np.ndarray | None:
        canonical = self._canonical(bgr)
        if canonical is None:
            return None
        hsv = cv2.cvtColor(canonical, cv2.COLOR_BGR2HSV)
        red = self._red_mask(canonical)
        dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 95))
        pic = cv2.bitwise_and(dark, cv2.bitwise_not(red))
        mask = np.zeros_like(pic)
        cv2.circle(mask, (SIZE // 2, SIZE // 2), RADIUS, 255, -1)
        pic = cv2.bitwise_and(pic, mask)
        pic = cv2.morphologyEx(pic, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if DILATE > 0:
            pic = cv2.dilate(pic, np.ones((DILATE, DILATE), np.uint8))
        if int(np.count_nonzero(pic)) < MIN_DARK_PIXELS:
            return None
        return pic

    def _load(self) -> None:
        for code, filename in _FILES.items():
            path = self.asset_dir / filename
            if not path.exists():
                continue
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            pic = self._pictogram(img)
            if pic is not None:
                self.pictograms[code] = pic
            if code in TARGET_META:
                self.thumbs[code] = _jpeg_data_url(img, 90)

    @staticmethod
    def _dice(a: np.ndarray, b: np.ndarray) -> float:
        inter = float(np.count_nonzero((a > 0) & (b > 0)))
        total = float(np.count_nonzero(a > 0) + np.count_nonzero(b > 0))
        return 2.0 * inter / max(1.0, total)

    def _score(self, query: np.ndarray, ref: np.ndarray) -> float:
        best = 0.0
        for dx in SHIFTS:
            for dy in SHIFTS:
                shifted = cv2.warpAffine(
                    ref, np.float32([[1, 0, dx], [0, 1, dy]]), (SIZE, SIZE)
                )
                best = max(best, self._dice(query, shifted))
        return best

    def verify(self, roi_bgr: np.ndarray) -> dict | None:
        """Trả kết quả nếu khớp chắc chắn một trong 4 biển mục tiêu, ngược lại None."""
        if not self.pictograms or roi_bgr is None or roi_bgr.size == 0:
            return None
        query = self._pictogram(roi_bgr)
        if query is None:
            return None

        scores = {code: self._score(query, ref) for code, ref in self.pictograms.items()}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return None
        best_code, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - second_score

        if best_code not in TARGET_META:
            return None
        if best_score < SCORE_MIN or margin < MARGIN_MIN:
            return None

        return {
            "code": best_code,
            "score": round(float(best_score), 3),
            "margin": round(float(margin), 3),
            "runner_up": ranked[1][0] if len(ranked) > 1 else "",
            "scores": {
                str(candidate): round(float(score), 4)
                for candidate, score in ranked
            },
            "template_data_url": self.thumbs.get(best_code, ""),
        }
