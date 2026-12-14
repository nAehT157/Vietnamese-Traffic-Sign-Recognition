"""
Xác minh biển "Dừng lại" (STOP, QCVN R.122) bằng hình học + chữ.

Cơ sở: QCVN 41:2019 chỉ có duy nhất một biển bát giác — R.122 "Dừng lại".
Đặc trưng phân biệt với biển cấm tròn:

  - Nền đỏ **đặc** (redfill cao), chữ STOP trắng ở giữa.
  - Biển cấm tròn (P.102, P.106a, P.125, …) nền trắng, chỉ có **viền đỏ**,
    nên redfill thấp hơn nhiều.
  - P.102 ("Cấm đi ngược chiều") tuy nền đỏ nhưng chỉ có **một thanh trắng**,
    nên số cụm trắng ở giữa = 1; chữ STOP tạo 2–6 cụm.

Ngưỡng lấy từ đo thực tế:

    ảnh                redfill   cụm trắng giữa
    STOP (duong-sat)     0,66          3
    mẫu R.122            0,73          4
    P.102                0,69          1
    P.106a               0,42          4
    P.125                0,42          1
    P.111a/P.110a/P.104  0,47–0,48     –
    P.127-50             0,30          –

Chỉ ghi đè khi đủ cả hai điều kiện, nên không biến P.102 thành STOP.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_SIDE = 40
MIN_ASPECT = 0.70
MAX_ASPECT = 1.42
MIN_REDFILL = 0.58
MIN_BLOBS = 2
MAX_BLOBS = 6
MIN_SOLIDITY = 0.88
MIN_CONTOUR_RATIO = 0.30

STOP_META: dict[str, str] = {
    "code": "R.122",
    "name_vi": "Dừng lại (STOP)",
    "name_en": "Stop",
    "category": "mandatory",
    "action_vi": (
        "Buộc các xe cơ giới và thô sơ phải dừng lại trước biển "
        "hoặc trước vạch dừng ngang đường."
    ),
    "visual_cue": "Bát giác đều 8 cạnh nền đỏ, viền trắng, chữ STOP trắng ở giữa.",
    "geometry": "octagon",
}


def _red_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 40), (14, 255, 255)),
        cv2.inRange(hsv, (160, 70, 40), (180, 255, 255)),
    )


def _central_white_blobs(img: np.ndarray, contour: np.ndarray) -> tuple[int, float]:
    """Đếm cụm trắng ở vùng giữa biển (bỏ viền), chính là các chữ STOP."""
    x, y, w, h = cv2.boundingRect(contour)
    if w < 20 or h < 20:
        return 0, 0.0
    mx, my = int(0.18 * w), int(0.18 * h)
    core = img[y + my:y + h - my, x + mx:x + w - mx]
    if core.size == 0:
        return 0, 0.0
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (180, 140, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(white)
    min_area = max(6, int(0.03 * core.shape[0] * core.shape[1]))
    blobs = sum(
        1 for i in range(1, count)
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area
    )
    fill = float(np.count_nonzero(white)) / float(white.size or 1)
    return blobs, fill


class StopVerifier:
    def verify(self, roi_bgr: np.ndarray) -> dict | None:
        """Verify STOP, retrying progressively tighter centre crops.

        Tilted STOP boxes often include a barrier bar or painted post touching
        the octagon.  The full crop can then fail the contour test even though
        the sign itself is a textbook STOP.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        best = None
        for margin in (0.0, 0.06, 0.10, 0.14, 0.18):
            h, w = roi_bgr.shape[:2]
            mx, my = int(margin * w), int(margin * h)
            core = roi_bgr[my:h - my, mx:w - mx]
            if core.size == 0 or min(core.shape[:2]) < MIN_SIDE:
                continue
            result = self._verify_once(core)
            if result is None:
                continue
            if best is None or float(result["score"]) > float(best["score"]):
                best = result
            if best is not None and float(best["score"]) >= 0.85:
                break
        return best

    def _verify_once(self, roi_bgr: np.ndarray) -> dict | None:
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        h, w = roi_bgr.shape[:2]
        if min(h, w) < MIN_SIDE:
            return None
        aspect = w / float(max(1, h))
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            return None

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mask = _red_mask(hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < MIN_CONTOUR_RATIO * w * h:
            return None
        # Octagon: 8 cạnh. Logo tròn / biển tròn có rất nhiều đỉnh → loại.
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 1e-3:
            return None
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if not (6 <= len(approx) <= 10):
            return None
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / max(1.0, hull_area)
        if solidity < MIN_SOLIDITY:
            return None
        if not cv2.isContourConvex(cv2.convexHull(contour)):
            return None

        x, y, bw, bh = cv2.boundingRect(contour)
        redfill = float(np.count_nonzero(mask[y:y + bh, x:x + bw])) / float(max(1, bw * bh))
        if redfill < MIN_REDFILL:
            return None

        blobs, white_fill = _central_white_blobs(roi_bgr, contour)
        if not (MIN_BLOBS <= blobs <= MAX_BLOBS):
            return None

        # Điểm tổng hợp: mức đỏ đặc + số cụm chữ.
        red_score = min(1.0, max(0.0, (redfill - 0.55) / 0.20))
        blob_score = min(1.0, blobs / 4.0)
        score = 0.55 * red_score + 0.45 * blob_score
        score = max(0.05, min(0.99, score))
        margin = max(0.0, redfill - MIN_REDFILL)
        return {
            "code": "R.122",
            "score": round(float(score), 3),
            "margin": round(float(margin), 3),
            "runner_up": "",
            "redfill": round(float(redfill), 3),
            "white_blobs": int(blobs),
            "white_fill": round(float(white_fill), 3),
        }
