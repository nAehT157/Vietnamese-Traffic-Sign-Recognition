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
     - P.137: 1 đỉnh ở giữa và hai nhánh ngang ở nửa trên.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.services.sign_number_refiner import _normalize

SIZE = 200
CORE = 64
INNER = 144


def has_red_diagonal(roi_bgr: np.ndarray) -> bool:
    """Look for a descending slash across the centre, excluding the rim."""
    hsv = cv2.cvtColor(cv2.resize(roi_bgr, (CORE, CORE)), cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    # Four equal quadrants inside the red border, on a 64 x 64 face.
    centre = red[18:46, 18:46] > 0
    diagonal = min(centre[:14, :14].mean(), centre[14:, 14:].mean())
    opposite = max(centre[:14, 14:].mean(), centre[14:, :14].mean())
    return bool(diagonal >= 0.14 and diagonal - opposite >= 0.10)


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


def distinguish_uturn_split_evidence(roi_bgr: np.ndarray) -> tuple[str | None, float]:
    """Trả ``(mã, điểm_cấu_trúc)`` cho P.124a/P.137; điểm 0 khi không đủ căn cứ."""
    black = _symbol_mask(roi_bgr)
    if black is None:
        return None, 0.0

    # Nửa dưới lõi: nơi hai cột của U (P.124a) hoặc thân T (P.137) nằm.
    band = black[int(0.45 * CORE):int(0.80 * CORE), :]
    proj = (band > 0).sum(axis=0).astype(np.float64)
    peak = float(proj.max()) if proj.size else 0.0
    if peak < 3.0:
        return None, 0.0
    proj = np.convolve(proj, np.ones(3, dtype=np.float64) / 3.0, mode="same")

    # Ngưỡng thấp (22% đỉnh) để cột thứ hai không bị mất khi ảnh nhòe.
    runs = _column_runs(proj, max(1.5, 0.22 * peak))
    if not runs:
        return None, 0.0
    strength = min(1.0, peak / float(max(1, int(0.30 * CORE))))

    if len(runs) >= 2:
        # P.124a: hai cột tách biệt, mỗi cột đủ rộng, khoảng lõm ≥3 px.
        for left, right in zip(runs, runs[1:]):
            left_w = left[1] - left[0] + 1
            right_w = right[1] - right[0] + 1
            gap = right[0] - left[1]
            if left_w >= 2 and right_w >= 2 and gap >= 3:
                separation = min(1.0, gap / 8.0)
                score = 0.50 + 0.50 * min(1.0, 0.45 * strength + 0.55 * separation)
                return "P.124a", round(float(score), 3)
        return None, 0.0

    # A pedestrian's torso and a straight arrow also produce a single peak.
    # Require ink on both sides of the T above the stem. Ignore the outer
    # edge, where the rim or a neighbouring sign can survive red removal.
    center = (runs[0][0] + runs[0][1]) / 2.0 / float(CORE)
    if 0.28 <= center <= 0.72:
        upper = black[int(0.18 * CORE):int(0.49 * CORE)]
        left = upper[:, int(0.10 * CORE):int(0.34 * CORE)]
        right = upper[:, int(0.66 * CORE):int(0.90 * CORE)]
        if any(np.count_nonzero(np.count_nonzero(arm, axis=0) >= 2) < 3
               for arm in (left, right)):
            return None, 0.0
        centrality = max(0.0, 1.0 - abs(center - 0.5) / 0.22)
        score = 0.50 + 0.50 * min(1.0, 0.5 * strength + 0.5 * centrality)
        return "P.137", round(float(score), 3)
    return None, 0.0


def distinguish_uturn_split(roi_bgr: np.ndarray) -> str | None:
    """Trả ``'P.124a'`` / ``'P.137'`` nếu phân biệt được, ngược lại ``None``."""
    code, _score = distinguish_uturn_split_evidence(roi_bgr)
    return code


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


def distinguish_124_variants_evidence(roi_bgr: np.ndarray, code: str) -> tuple[str | None, float]:
    """Trả ``(mã, điểm_cấu_trúc)`` cho P.124c/d/e/f."""
    if code in ("P.124c", "P.124e"):
        if _has_car_symbol(roi_bgr):
            return "P.124e", 0.78
        return "P.124c", 0.68
    if code in ("P.124d", "P.124f"):
        if _has_car_symbol(roi_bgr):
            return "P.124f", 0.78
        return "P.124d", 0.68
    return None, 0.0


def distinguish_124_variants(roi_bgr: np.ndarray, code: str) -> str | None:
    """P.124c/P.124e (rẽ trái + quay đầu) và P.124d/P.124f (rẽ phải + quay đầu).

    Biển có xe (P.124e/P.124f) có thêm khối ô tô nhỏ phía trên mũi tên.
    """
    variant, _score = distinguish_124_variants_evidence(roi_bgr, code)
    return variant


def distinguish_123_124_evidence(roi_bgr: np.ndarray, code: str) -> tuple[str | None, float]:
    """Trả ``(mã, điểm_cấu_trúc)`` khi tách P.123a/b khỏi P.124c/d."""
    if code not in ("P.124c", "P.124d"):
        return None, 0.0
    if roi_bgr is None or roi_bgr.size == 0:
        return None, 0.0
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
        return None, 0.0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(dark)
    min_area = max(15, int(0.02 * total))
    blobs = sum(
        1 for i in range(1, count)
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area
    )
    if code == "P.124c" and blobs <= 3:
        score = 0.50 + 0.50 * min(1.0, total / 1200.0) + 0.08 * (3 - blobs)
        return "P.123a", round(float(min(0.95, score)), 3)
    if code == "P.124d" and blobs <= 2:
        score = 0.50 + 0.50 * min(1.0, total / 1200.0) + 0.08 * (2 - blobs)
        return "P.123b", round(float(min(0.95, score)), 3)
    return None, 0.0


def distinguish_123_124(roi_bgr: np.ndarray, code: str) -> str | None:
    """Tách P.123a/b (một mũi tên) khỏi P.124c/d (mũi tên + chữ U).

    Bị nhiễu thực tế: vạch chéo đỏ chia mũi tên P.123a thành nhiều mảnh nên
    classifier dễ nhầm thành P.124c.  Sau khi bỏ đỏ và che vòng ngoài, đếm số
    cụm nét đen đủ lớn: P.124c có 4 cụm (mũi tên trái + chữ U), P.123a chỉ 3.
    """
    variant, _score = distinguish_123_124_evidence(roi_bgr, code)
    return variant


def _p130_diagonal_projection_scores(roi_bgr: np.ndarray) -> dict[int, float]:
    """Red-line support through the sign centre for every 5° direction.

    P.130 has two crossing diagonals (X); P.131a has exactly one diagonal
    slash.  The outer border and background are excluded by a central radial
    mask, and brightness/CLAHE normalization keeps dark crops usable.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return {}
    work = roi_bgr
    try:
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(l_ch)
        work = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        pass
    img = _normalize(work)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b_ch, g_ch, r_ch = cv2.split(img.astype(np.int16))
    red_excess = ((r_ch - g_ch > 25) & (r_ch - b_ch > 15) & (r_ch > 40)).astype(np.uint8) * 255
    hsv_red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 45, 30), (18, 255, 255)),
        cv2.inRange(hsv, (145, 45, 30), (180, 255, 255)),
    )
    red = ((red_excess > 0) | (hsv_red > 0)).astype(np.uint8)
    h, w = red.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    radius = min(h, w) * 0.5
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = red * ((dist <= 0.72 * radius) & (dist >= 0.10 * radius))
    scores: dict[int, float] = {}
    samples = np.linspace(-0.72 * radius, 0.72 * radius, 90)
    offsets = np.linspace(-0.22 * radius, 0.22 * radius, 15)
    for angle in range(0, 180, 5):
        theta = math.radians(angle)
        dx, dy = math.cos(theta), math.sin(theta)
        nx, ny = -dy, dx
        best = 0.0
        for off in offsets:
            hits = 0
            total = 0
            for t in samples:
                x = int(round(cx + t * dx + off * nx))
                y = int(round(cy + t * dy + off * ny))
                if 0 <= x < w and 0 <= y < h:
                    total += 1
                    hits += int(mask[y, x])
            if total:
                best = max(best, hits / float(total))
        scores[angle] = round(float(best), 4)
    return scores


def distinguish_p130_p131a_evidence(roi_bgr: np.ndarray) -> tuple[str | None, float]:
    """Phân biệt P.130 (hai gạch chéo X) với P.131a (một gạch chéo).

    Trả ``(mã, điểm)`` với điểm >= 0.55 khi đủ căn cứ; ``(None, 0.0)`` khi
    ảnh quá tối/mờ/che khuất khiến không thể kết luận (engine phải cần duyệt).
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return None, 0.0
    if min(roi_bgr.shape[:2]) < 16:
        return None, 0.0
    scores = _p130_diagonal_projection_scores(roi_bgr)
    if not scores:
        return None, 0.0
    ordered = sorted(scores, key=lambda a: scores[a], reverse=True)
    if not ordered:
        return None, 0.0
    max_score = scores[ordered[0]]
    if max_score < 0.28:
        return None, 0.0
    # Collect distinct direction peaks (suppress neighbouring 5° bins).
    peaks: list[tuple[int, float]] = []
    for angle in ordered:
        if scores[angle] < max(0.18, 0.52 * max_score):
            continue
        if all(min((angle - p) % 180, (p - angle) % 180) > 30 for p, _ in peaks):
            peaks.append((angle, scores[angle]))
    if not peaks:
        return None, 0.0
    best_angle, best_val = peaks[0]
    perpendicular: tuple[int, float] | None = None
    for angle, value in peaks[1:]:
        diff = abs(angle - best_angle)
        diff = min(diff, 180 - diff)
        if 60 <= diff <= 120 and value >= max(0.18, 0.55 * best_val):
            if perpendicular is None or value > perpendicular[1]:
                perpendicular = (angle, value)
    if perpendicular is not None:
        strength = min(1.0, 0.5 * best_val + 0.5 * perpendicular[1])
        score = 0.55 + 0.40 * min(1.0, strength / 0.85)
        return "P.130", round(float(min(0.97, score)), 3)
    # Single dominant diagonal: ensure the perpendicular direction is actually
    # weak (otherwise noise/X would be classified as a slash).
    perp_angles = [(best_angle + 90) % 180, (best_angle - 90) % 180]
    perp_support = max(
        scores.get(perp_angles[0], 0.0),
        scores.get(perp_angles[1], 0.0),
    )
    if perp_support > 0.48 * best_val and perp_support >= 0.30:
        return None, 0.0
    if best_val < 0.35:
        return None, 0.0
    score = 0.55 + 0.40 * min(1.0, best_val / 0.85)
    return "P.131a", round(float(min(0.97, score)), 3)
