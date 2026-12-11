"""
Chuẩn hoá vùng biển trước khi phân loại (tầng "nắn phối cảnh" dùng chung).

Toàn bộ thuật toán tìm viền / warp / làm nét nằm trong ``sign_segmentation``.
Module này giữ API cũ (``normalize_sign``) cho các chỗ đang gọi và bổ sung
metadata hình dạng để tầng sau kiểm tra chéo:

    tam giác  → biển cảnh báo
    tròn      → biển cấm / hiệu lệnh
    tứ giác   → biển chỉ dẫn
"""

from __future__ import annotations

import cv2
import numpy as np

from app.services.sign_segmentation import enhance_sign, locate_sign, warp_sign

SIZE = 224
MARGIN = 1.35


def normalize_sign(
    roi_bgr: np.ndarray,
    size: int = SIZE,
    margin: float = MARGIN,
    strength: str = "light",
) -> dict:
    """Trả ``{'image', 'shape', 'found', 'area_ratio', 'method'}``.

    ``margin`` > 1 là hệ số nới quanh viền biển (giữ tương thích API cũ).
    Biển sẽ chiếm ``1 / margin`` khung kết quả.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return {
            "image": np.zeros((size, size, 3), np.uint8),
            "shape": "other",
            "found": False,
            "area_ratio": 0.0,
            "method": "none",
        }

    fill = float(min(0.95, max(0.55, 1.0 / max(1.01, margin))))
    geo = locate_sign(roi_bgr)
    if geo is None:
        fallback = cv2.resize(roi_bgr, (size, size), interpolation=cv2.INTER_AREA)
        return {
            "image": enhance_sign(fallback, strength="light"),
            "shape": "other",
            "found": False,
            "area_ratio": 0.0,
            "method": "fallback",
        }

    warped = warp_sign(roi_bgr, geo["quad"], size=size, fill=fill)
    return {
        "image": enhance_sign(warped, strength=strength),
        "shape": geo["shape"],
        "found": True,
        "area_ratio": round(float(geo.get("coverage", 0.0)), 3),
        "method": geo.get("method", ""),
    }
