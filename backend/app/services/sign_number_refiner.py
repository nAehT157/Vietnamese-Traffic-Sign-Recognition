"""
Phân biệt biển số: P.127 (tốc độ) vs P.115/P.117/P.118 (tải trọng/chiều cao/ngang).

Vì sao cần: các biển này đều là hình tròn viền đỏ có số ở giữa. Khác biệt chỉ là
ký tự nhỏ "t"/"m" và các tam giác đen định hướng. Khi ảnh nhỏ, YOLO đọc "30t"
thành P.127-30 với độ tin cậy 100%.

Cách làm (không cần OCR nặng):
  1. Chuẩn hoá crop về 160×160, cắt sát vòng đỏ.
  2. Lấy vùng trong (bỏ viền đỏ), tạo mask đen.
  3. Nếu khối đen tập trung ở dải trên+dưới → P.117 (hạn chế chiều cao).
     Nếu tập trung ở dải trái+phải → P.118 (hạn chế chiều ngang).
  4. Nếu có một cụm đen nhỏ, hẹp ở góc trên-phải (chữ "t") → P.115 (tải trọng).
  5. Không có các dấu hiệu trên → giữ P.127.

Chỉ gọi cho nhóm biển số; trả ``None`` nếu không đủ căn cứ để đổi.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 160
NUMBER_PREFIX = "P.127-"
HEIGHT_CODES = {"P.115", "P.116", "P.117", "P.118", "P.119"}


def _normalize(roi_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return cv2.resize(roi_bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if w < 10 or h < 10:
        return cv2.resize(roi_bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    pad = int(0.03 * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(roi_bgr.shape[1], x + w + pad), min(roi_bgr.shape[0], y + h + pad)
    return cv2.resize(roi_bgr[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _has_t_crossbar(component: np.ndarray) -> bool:
    """True when the glyph has an interior horizontal bar of a lowercase 't'.

    Digits 0/5 (and the 'm' suffix of P.117/P.118) do not have a single
    contiguous interior crossbar combined with a narrow stem above/below it.
    """
    if component is None or component.size == 0:
        return False
    h, w = component.shape[:2]
    if h < 4 or w < 3:
        return False
    top_rows = max(1, int(0.12 * h))
    above = component[:top_rows]
    cols = np.where(above.sum(axis=0) > 0)[0]
    if cols.size:
        above_width = (int(cols[-1]) - int(cols[0]) + 1) / float(w)
        if above_width > 0.68:
            return False
    else:
        above_width = 0.0
    for r in range(max(1, int(0.12 * h)), min(h - 1, int(0.68 * h)) + 1):
        row = (component[r] > 0).astype(np.uint8)
        runs: list[tuple[int, int]] = []
        start = None
        for idx, value in enumerate(row):
            if value and start is None:
                start = idx
            elif not value and start is not None:
                runs.append((start, idx - 1))
                start = None
        if start is not None:
            runs.append((start, len(row) - 1))
        if not runs:
            continue
        longest = max(end - begin + 1 for begin, end in runs)
        if longest < max(2, int(0.62 * w)):
            continue
        below_start = min(h, r + max(2, int(0.15 * h)))
        below = component[below_start:]
        bcols = np.where(below.sum(axis=0) > 0)[0]
        below_width = (
            (int(bcols[-1]) - int(bcols[0]) + 1) / float(w) if bcols.size else 0.0
        )
        if below_width <= 0.85:
            return True
    return False


def refine_number_sign(roi_bgr: np.ndarray, code: str) -> dict | None:
    """Trả ``{'code': ..., 'reason': ...}`` nếu đổi được, ngược lại ``None``."""
    if not code or not (code.startswith(NUMBER_PREFIX) or code in HEIGHT_CODES):
        return None
    if roi_bgr is None or roi_bgr.size == 0:
        return None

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
    # Bỏ viền đỏ: lấy vùng trong 72% kích thước.
    mx, my = int(0.15 * w), int(0.15 * h)
    inner = img[y + my:y + h - my, x + mx:x + w - mx]
    if min(inner.shape[:2]) < 16:
        return None

    inner_hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    black = cv2.inRange(inner_hsv, (0, 0, 0), (180, 255, 90))
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if np.count_nonzero(black) < 20:
        return None

    hh, ww = black.shape
    black_total = float(np.count_nonzero(black))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(black)
    if count <= 1:
        return None

    # Che vòng ngoài 0.96R đường kính để loại viền đỏ / biển kế bên trước khi
    # đếm tam giác. Bán kính 0.48·min đủ rộng để tam giác ở sát mép trong vẫn
    # còn chạm biên, nhưng cắt được góc vuông (nơi dính biển bên cạnh).
    circle = np.zeros((hh, ww), np.uint8)
    cv2.circle(circle, (ww // 2, hh // 2), int(0.48 * min(hh, ww)), 255, -1)
    masked = cv2.bitwise_and(black, circle)
    m_count, _m_labels, m_stats, _m_centroids = cv2.connectedComponentsWithStats(masked)
    border = 3
    top = bottom = left = right = 0
    for i in range(1, m_count):
        area = int(m_stats[i, cv2.CC_STAT_AREA])
        if area < 0.02 * black_total:
            continue
        x = int(m_stats[i, cv2.CC_STAT_LEFT])
        y = int(m_stats[i, cv2.CC_STAT_TOP])
        bw = int(m_stats[i, cv2.CC_STAT_WIDTH])
        bh = int(m_stats[i, cv2.CC_STAT_HEIGHT])
        mcx = float(_m_centroids[i][0]) / float(max(1, ww))
        # Tam giác P.117 có thể hơi cao/hẹp trên crop nhỏ (vd 2,2m 52×52);
        # nhận theo vị trí sát mép trên/dưới và tâm ngang thay vì bắt buộc bw>=1.1bh.
        if y <= border and abs(mcx - 0.5) <= 0.24:
            top += 1
        elif y + bh >= hh - border and abs(mcx - 0.5) <= 0.24:
            bottom += 1
        elif x <= border and bh >= 1.1 * bw:
            left += 1
        elif x + bw >= ww - border and bh >= 1.1 * bw:
            right += 1

    # P.117: 2 tam giác đen đối xứng trên/dưới là đặc trưng không thể nhầm với chữ "t"/"m".
    # Kiểm tra trước chữ "t" để tránh chữ "m" nhỏ bên phải trong "3,3m" bị nhận nhầm thành "t" → P.115.
    if top >= 1 and bottom >= 1 and left == 0 and right == 0:
        if code != "P.117":
            return {"code": "P.117", "reason": "2 tam giác đen đối xứng trên/dưới"}
        return {"code": "P.117", "reason": "xác nhận 2 tam giác đen đối xứng trên/dưới", "confirmed": True}

    # Ưu tiên chữ "t" của P.115 trước tam giác trái/phải của P.118: crop hơi rộng
    # có thể dính viền biển bên cạnh và bị nhầm thành tam giác P.118.
    max_h = max(int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, count))
    for i in range(1, count):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        cx, cy = centroids[i]
        if bh < 0.12 * hh or bh > 0.82 * max_h:
            continue
        if not (0.55 * ww <= cx <= 0.90 * ww) or not (0.25 * hh <= cy <= 0.72 * hh):
            continue
        if x + bw >= ww - 1:  # dính mép phải: viền biển bên cạnh, không phải 't'
            continue
        if area < 0.02 * black_total:
            continue
        glyph = ((_labels[y:y + bh, x:x + bw] == i).astype(np.uint8)) * 255
        if _has_t_crossbar(glyph):
            if code != "P.115":
                return {"code": "P.115", "reason": "có chữ 't' nét ngang bên phải chữ số"}
            return {"code": "P.115", "reason": "xác nhận chữ 't' nét ngang bên phải chữ số", "confirmed": True}

    # P.118: đúng 1 tam giác trái + 1 phải, không có tam giác trên/dưới.
    if left >= 1 and right >= 1 and top == 0 and bottom == 0:
        if code != "P.118":
            return {"code": "P.118", "reason": "2 tam giác đen đối xứng trái/phải"}
        return {"code": "P.118", "reason": "xác nhận 2 tam giác đen đối xứng trái/phải", "confirmed": True}

    return None
