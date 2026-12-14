"""
Đối chiếu vùng cắt với **toàn bộ** mẫu QCVN nhóm biển cấm.

Vì sao cần: model YOLO 82 lớp không có P.110a / P.111a / P.112 / P.115 /
P.117 / P.118. Khi gặp các biển này, YOLO vẫn trả một lớp gần nhất (thường
P.106a) với độ tin cậy cao, nên chỉ dựa vào YOLO sẽ hiển thị sai bản chất.

Bộ đối chiếu này:
  1. Chuẩn hoá crop và từng mẫu QCVN về 128×128 (cắt sát viền, CLAHE).
  2. So khớp cấu trúc bằng tương quan grayscale chuẩn hoá (TM_CCOEFF_NORMED,
     tương đương cosine trên vector đã trừ trung bình) + Dice trên mask màu.
  3. Trả điểm cho **mọi** mã cấm, không chỉ 12 mã mục tiêu.

Dùng làm tầng fallback: nếu điểm của nhãn YOLO trên crop quá thấp thì mới
ghi đè; nếu không mẫu nào đủ cao thì tầng gọi trả "chưa xác định".
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.services.face_evidence import inspect_face

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "qcvn"
INDEX = ASSET_DIR / "index.json"
SIZE = 128
PAD = 0.04
MIN_TEMPLATE_SCORE = 0.55


def _red_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )


def _blue_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (92, 70, 45), (132, 255, 255))


def _crop_sign(img: np.ndarray, templ: bool) -> np.ndarray | None:
    """Cắt sát viền biển rồi đưa về SIZE×SIZE."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if templ:
        mask = ((hsv[:, :, 2] < 245) | (hsv[:, :, 1] > 40)).astype(np.uint8) * 255
    else:
        mask = _red_mask(hsv)
        if np.count_nonzero(mask) < 0.01 * mask.size:
            mask = ((hsv[:, :, 2] < 245) | (hsv[:, :, 1] > 60)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if w < 8 or h < 8:
        return None
    pad = int(PAD * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _features(img: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = _red_mask(hsv)
    blue = _blue_mask(hsv)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 95))
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(red))
    white = cv2.inRange(hsv, (0, 0, 195), (180, 45, 255))
    return gray, (red, blue, dark, white)


def template_gray(roi_bgr: np.ndarray, templ: bool = False) -> np.ndarray | None:
    """Ảnh xám 128×128 đã cắt sát viền + CLAHE, dùng để so khớp mẫu."""
    crop = _crop_sign(roi_bgr, templ=templ)
    if crop is None:
        return None
    gray, _ = _features(crop)
    return gray


class ProhibitoryMatcher:
    def __init__(self, asset_dir: Path | None = None):
        self.asset_dir = asset_dir or ASSET_DIR
        self.templates: dict[str, tuple[np.ndarray, tuple[np.ndarray, ...]]] = {}
        self._load()

    def _load(self) -> None:
        if not INDEX.exists():
            return
        try:
            index = json.loads(INDEX.read_text(encoding="utf-8"))
        except Exception:
            return
        for code, entry in index.items():
            if str(entry.get("category")) != "prohibitory":
                continue
            path = self.asset_dir / str(entry.get("file", ""))
            if not path.exists():
                continue
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            crop = _crop_sign(img, templ=True)
            if crop is None:
                continue
            self.templates[code] = _features(crop)

    def match(self, roi_bgr: np.ndarray, topk: int = 5) -> dict | None:
        if not self.templates or roi_bgr is None or roi_bgr.size == 0:
            return None
        crop = _crop_sign(roi_bgr, templ=False)
        if crop is None:
            return None
        query_gray, query_masks = _features(crop)
        q_flat = [m.reshape(-1) > 0 for m in query_masks]
        q_sum = [float(np.count_nonzero(q)) for q in q_flat]

        scores: dict[str, float] = {}
        for code, (tpl_gray, tpl_masks) in self.templates.items():
            corr = float(cv2.matchTemplate(query_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
            corr = max(0.0, (corr + 1.0) * 0.5)
            color = 0.0
            for idx, tpl_mask in enumerate(tpl_masks):
                t_flat = tpl_mask.reshape(-1) > 0
                inter = float(np.count_nonzero(q_flat[idx] & t_flat))
                total = q_sum[idx] + float(np.count_nonzero(t_flat))
                color += (2.0 * inter / max(1.0, total)) * (0.35, 0.20, 0.30, 0.15)[idx]
            scores[code] = 0.55 * corr + 0.45 * color

        # P.136/P.138/P.139 share a nearly identical ring and up-arrow.
        # A horizontal branch detected inside the ring is the only reliable
        # difference; use it to rerank instead of letting corr pick P.136.
        face = inspect_face(roi_bgr)
        if face.symbol in ("P.138", "P.139") and scores:
            best_before_code = max(scores, key=scores.get)
            best_before = scores[best_before_code]
            # Only arbitrate within the straight-arrow family. A left/right
            # diagonal arrow (P.123a, P.124a…) must not be promoted to P.138.
            if best_before_code in ("P.136", "P.138", "P.139") and scores.get(face.symbol, 0.0) >= 0.35:
                scores[face.symbol] = max(scores[face.symbol], best_before + 0.02)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return None
        best_code, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return {
            "best_code": best_code,
            "best_score": round(float(best_score), 3),
            "margin": round(float(best_score - second), 3),
            "top": [(code, round(float(score), 3)) for code, score in ranked[:topk]],
            "scores": {code: round(float(score), 3) for code, score in ranked},
        }
