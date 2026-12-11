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
    m_count, _m_labels, m_stats, m_centroids = cv2.connectedComponentsWithStats(masked)
    margin_y = max(6, int(0.14 * hh))
    margin_x = max(6, int(0.14 * ww))
    top = bottom = left = right = 0
    for i in range(1, m_count):
        area = int(m_stats[i, cv2.CC_STAT_AREA])
        if area < 0.02 * black_total:
            continue
        bx = int(m_stats[i, cv2.CC_STAT_LEFT])
        by = int(m_stats[i, cv2.CC_STAT_TOP])
        bw = int(m_stats[i, cv2.CC_STAT_WIDTH])
        bh = int(m_stats[i, cv2.CC_STAT_HEIGHT])
        mcx, mcy = m_centroids[i]
        cx_rel = mcx / float(max(1, ww))
        cy_rel = mcy / float(max(1, hh))
        if by <= margin_y and 0.30 <= cx_rel <= 0.70 and bw >= 1.1 * bh and bh <= 0.26 * hh:
            top += 1
        elif by + bh >= hh - margin_y and 0.30 <= cx_rel <= 0.70 and bw >= 1.1 * bh and bh <= 0.26 * hh:
            bottom += 1
        elif bx <= min(5, margin_x) and 0.30 <= cy_rel <= 0.70 and bh >= 1.1 * bw and bw <= 0.26 * ww and bh <= 0.36 * hh:
            left += 1
        elif bx + bw >= ww - min(5, margin_x) and 0.30 <= cy_rel <= 0.70 and bh >= 1.1 * bw and bw <= 0.26 * ww and bh <= 0.36 * hh:
            right += 1

    # P.117: 2 tam giác đen đối xứng trên/dưới là đặc trưng không thể nhầm với chữ "t"/"m".
    # Kiểm tra trước chữ "t" để tránh chữ "m" nhỏ bên phải trong "3,3m" bị nhận nhầm thành "t" → P.115.
    if top >= 1 and bottom >= 1 and left == 0 and right == 0:
        if code != "P.117":
            return {"code": "P.117", "reason": "2 tam giác đen đối xứng trên/dưới"}
        return {"code": "P.117", "reason": "xác nhận 2 tam giác đen đối xứng trên/dưới", "confirmed": True}

    # Ưu tiên chữ "t" của P.115 trước tam giác trái/phải của P.118: crop hơi rộng
    # có thể dính viền biển bên cạnh và bị nhầm thành tam giác P.118.
    # Lưu ý: nếu đã thấy tam giác trên/dưới ở trục giữa thì không ép đổi sang P.115.
    if top == 0 and bottom == 0:
        # Chỉ tính max_h trên các ký tự thực sự bên trong (không dính sát mép trái/phải)
        inner_heights = [
            int(stats[i, cv2.CC_STAT_HEIGHT])
            for i in range(1, count)
            if int(stats[i, cv2.CC_STAT_AREA]) >= 0.02 * black_total
            and int(stats[i, cv2.CC_STAT_LEFT]) > 1
            and int(stats[i, cv2.CC_STAT_LEFT]) + int(stats[i, cv2.CC_STAT_WIDTH]) < ww - 1
        ]
        max_h = max(inner_heights) if inner_heights else max(int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, count))
        for i in range(1, count):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            cx, cy = centroids[i]
            if x + bw >= ww - 2 or x <= 1:  # dính mép: viền biển bên cạnh, không phải 't'
                continue
            if area < 0.02 * black_total:
                continue
            if bh < 0.12 * hh or bh > 0.78 * max_h:
                continue
            if not (0.56 * ww <= cx <= 0.92 * ww) or not (0.10 * hh <= cy <= 0.60 * hh):
                continue
            aspect = bw / float(max(1, bh))
            # Chữ "t" trong "10t" (nhỏ phía trên) có bh <= 0.55*max_h;
            # chữ "t" trong "3t" / "5t" có thể cao tới ~0.75*max_h nhưng rất hẹp (aspect <= 0.48)
            # và KHÔNG bao giờ có lỗ trắng khép kín như chữ số "0" ở biển tốc độ P.127.
            max_aspect = 0.85 if bh <= 0.55 * max_h else 0.48
            if aspect > max_aspect:
                continue
            comp_mask = (_labels == i).astype(np.uint8) * 255
            _, hier = cv2.findContours(comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_hole = bool(hier is not None and np.any(hier[0][:, 3] >= 0))
            if has_hole:
                continue
            if code != "P.115":
                return {"code": "P.115", "reason": "có chữ 't' (hẹp, không lỗ) bên phải chữ số"}
            return {"code": "P.115", "reason": "xác nhận chữ 't' bên phải chữ số", "confirmed": True}

    # P.118: đúng 1 tam giác trái + 1 phải, không có tam giác trên/dưới.
    if left >= 1 and right >= 1 and top == 0 and bottom == 0:
        if code != "P.118":
            return {"code": "P.118", "reason": "2 tam giác đen đối xứng trái/phải"}
        return {"code": "P.118", "reason": "xác nhận 2 tam giác đen đối xứng trái/phải", "confirmed": True}

    return None
