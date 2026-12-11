"""
Phân biệt P.124a (Cấm quay đầu) và P.137 (Cấm rẽ trái và rẽ phải).

Hai biển đều tròn, viền đỏ, gạch chéo đỏ. Khác biệt nằm ở lõi đen:

  - P.137: chữ T — thanh ngang rộng ở nửa trên, một cột dọc duy nhất ở dưới.
  - P.124a: chữ U ngược — hai cột dọc ở nửa dưới, nối với nhau ở trên.

Cách làm (chịu được ảnh nhỏ / nhòe):
  1. Đưa lõi trắng về 64×64, xóa viền đỏ + gạch chéo.
  2. Tách nét đen bằng Otsu (không dùng ngưỡng cứng).
  3. Chiếu số pixel đen theo cột ở nửa dưới (y = 45%–80%).
     - P.124a: ≥2 đỉnh tách biệt, có vùng lõm ở giữa.
     - P.137: 1 đỉnh duy nhất ở giữa.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.services.sign_number_refiner import _normalize

SIZE = 200
CORE = 64
INNER = 144


def _symbol_mask(roi_bgr: np.ndarray) -> np.ndarray | None:
    """Mask nét đen của lõi biển, đã chuẩn hóa về 64×64."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    img = cv2.resize(roi_bgr, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    # Nới viền đỏ một chút để xóa cả gạch chéo / răng cưa JPEG.
    red = cv2.dilate(red, np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray[red > 0] = 255

    offset = (SIZE - INNER) // 2
    core = gray[offset:offset + INNER, offset:offset + INNER]
    core = cv2.resize(core, (CORE, CORE), interpolation=cv2.INTER_AREA)

    # Otsu thay vì ngưỡng cứng: ổn định khi biển bạc màu / thiếu sáng.
    _thr, black = cv2.threshold(
        core, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if np.count_nonzero(black) < 20:
        return None
    return black


def _column_runs(proj: np.ndarray, thr: float) -> list[tuple[int, int]]:
    on = proj >= thr
    runs: list[tuple[int, int]] = []
    start = None
    for i, value in enumerate(on):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(on) - 1))
    # Bỏ cụm quá hẹp và gộp cụm bị đứt do nhiễu.
    runs = [r for r in runs if r[1] - r[0] >= 1]
    merged: list[tuple[int, int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)
    return merged


def distinguish_uturn_split(roi_bgr: np.ndarray) -> str | None:
    """Trả ``'P.124a'`` / ``'P.137'`` nếu phân biệt được, ngược lại ``None``."""
    black = _symbol_mask(roi_bgr)
    if black is None:
        return None

    # Nửa dưới lõi: nơi hai cột của U (P.124a) hoặc thân T (P.137) nằm.
    band = black[int(0.45 * CORE):int(0.80 * CORE), :]
    proj = (band > 0).sum(axis=0).astype(np.float64)
    peak = float(proj.max()) if proj.size else 0.0
    if peak < 3.0:
        return None
    proj = np.convolve(proj, np.ones(3, dtype=np.float64) / 3.0, mode="same")

    # Ngưỡng thấp (22% đỉnh) để cột thứ hai không bị mất khi ảnh nhòe.
    runs = _column_runs(proj, max(1.5, 0.22 * peak))
    if not runs:
        return None

    if len(runs) >= 2:
        # P.124a: hai cột tách biệt, mỗi cột đủ rộng, khoảng lõm ≥3 px.
        for left, right in zip(runs, runs[1:]):
            left_w = left[1] - left[0] + 1
            right_w = right[1] - right[0] + 1
            if left_w >= 2 and right_w >= 2 and right[0] - left[1] >= 3:
                return "P.124a"
        return None

    # P.137: một cột duy nhất nằm quanh giữa lõi.
    center = (runs[0][0] + runs[0][1]) / 2.0 / float(CORE)
    if 0.28 <= center <= 0.72:
        return "P.137"
    return None


def _has_car_symbol(roi_bgr: np.ndarray) -> bool:
    """Có khối ô tô nhỏ phía trên cung mũi tên (P.124e/P.124f) không."""
    if roi_bgr is None or roi_bgr.size == 0:
        return False
    img = cv2.resize(roi_bgr, (200, 200), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 95))
    black = cv2.bitwise_and(dark, cv2.bitwise_not(red))
    circle = np.zeros((200, 200), np.uint8)
    cv2.circle(circle, (100, 100), 78, 255, -1)
    black = cv2.bitwise_and(black, circle)
    # Dải trên của lõi, phía trên cung mũi tên.
    band = black[int(0.16 * 200):int(0.36 * 200), int(0.25 * 200):int(0.75 * 200)]
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(band)
    area = 200.0 * 200.0
    for i in range(1, count):
        a = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 0.003 * area <= a <= 0.08 * area and h >= 8 and w >= 8:
            return True
    return False


def distinguish_124_variants(roi_bgr: np.ndarray, code: str) -> str | None:
    """P.124c/P.124e (rẽ trái + quay đầu) và P.124d/P.124f (rẽ phải + quay đầu).

    Biển có xe (P.124e/P.124f) có thêm khối ô tô nhỏ phía trên mũi tên.
    """
    if code in ("P.124c", "P.124e"):
        return "P.124e" if _has_car_symbol(roi_bgr) else "P.124c"
    if code in ("P.124d", "P.124f"):
        return "P.124f" if _has_car_symbol(roi_bgr) else "P.124d"
    return None


def distinguish_123_124(roi_bgr: np.ndarray, code: str) -> str | None:
    """Tách P.123a/b (một mũi tên) khỏi P.124c/d (mũi tên + chữ U).

    Bị nhiễu thực tế: vạch chéo đỏ chia mũi tên P.123a thành nhiều mảnh nên
    classifier dễ nhầm thành P.124c.  Sau khi bỏ đỏ và che vòng ngoài, đếm số
    cụm nét đen đủ lớn: P.124c có 4 cụm (mũi tên trái + chữ U), P.123a chỉ 3.
    """
    if code not in ("P.124c", "P.124d"):
        return None
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    img = _normalize(roi_bgr)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 55, 35), (15, 255, 255)),
        cv2.inRange(hsv, (155, 55, 35), (180, 255, 255)),
    )
    red = cv2.dilate(red, np.ones((3, 3), np.uint8))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 120)
    dark[red > 0] = 0
    circle = np.zeros((h, w), np.uint8)
    cv2.circle(circle, (w // 2, h // 2), int(0.45 * min(h, w)), 255, -1)
    dark = cv2.bitwise_and(dark, circle)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    total = int(np.count_nonzero(dark))
    if total < 120:
        return None
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(dark)
    min_area = max(15, int(0.02 * total))
    blobs = sum(
        1 for i in range(1, count)
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area
    )
    if code == "P.124c" and blobs <= 3:
        return "P.123a"
    if code == "P.124d" and blobs <= 2:
        return "P.123b"
    return None
