"""
Phân vùng đúng viền biển báo + chuẩn hoá + làm nét trước khi phân loại.

Vì sao cần tầng này thay vì cắt thẳng theo box YOLO:

  1. Box YOLO hay ôm lệch: cắt mất một phần vòng viền đỏ, hoặc nuốt cả cột biển.
     Cùng một biển mà box mỗi lần một khác → classifier nhận đầu vào không ổn định.
  2. Ảnh đường thật thường nghiêng, phối cảnh, ngược sáng, mờ, nhiễu.
  3. Classifier QCVN được huấn luyện với biển chiếm ~45–88% khung và có nền
     xung quanh. Cắt sát viền 100% sẽ lệch phân phối đó.

Quy trình 4 bước:

  A. Tìm contour viền biển (đỏ/xanh/vàng) trong vùng lân cận box.
  B. Nắn phối cảnh (perspective warp) để viền biển thành hình vuông chuẩn,
     đặt biển chiếm một tỉ lệ cố định ``fill`` của khung.
  C. Làm nét có kiểm soát: khử nhiễu giữ biên, CLAHE trên kênh L, gamma khi
     ảnh tối, unsharp mask và tăng bão hoà nhẹ. Không dùng gray-world vì sẽ
     kéo biển đỏ về xám.
  D. Trả ảnh + metadata (shape, coverage, method) để tầng sau kiểm tra chéo.

Nguyên tắc an toàn: nếu không tìm được viền đủ tin cậy thì trả ``found=False``
và tầng gọi giữ nguyên cách cắt cũ — không bao giờ cắt bừa.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

DEFAULT_SIZE = 224
DEFAULT_FILL = 0.82
MIN_CONTOUR_RATIO = 0.012
MAX_ASPECT = 2.6
MIN_SOLIDITY = 0.48

# Ngưỡng HSV dùng chung cho cả pipeline (đỏ wrap 2 phía).
# Vàng thu hẹp H≤34 để không nuốt lá cây; xanh thu hẹp ≥92 và S≥70 để bỏ bầu trời.
# Xanh lá cao tốc dùng S≥68 để tách biển phản quang khỏi tán cây tối/xỉn màu.
_RED_LO = ((0, 60, 40), (13, 255, 255))
_RED_HI = ((160, 60, 40), (180, 255, 255))
_BLUE = ((92, 70, 45), (132, 255, 255))
_YELLOW = ((15, 75, 55), (34, 255, 255))
_GREEN = ((38, 68, 40), (88, 255, 255))


def _odd(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def letterbox_square(bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize preserving aspect ratio and pad with edge pixels to ``size``."""
    if bgr is None or bgr.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    h, w = bgr.shape[:2]
    scale = min(size / float(max(1, w)), size / float(max(1, h)))
    nw, nh = max(1, min(size, int(round(w * scale)))), max(1, min(size, int(round(h * scale))))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    top, bottom = (size - nh) // 2, size - nh - (size - nh) // 2
    left, right = (size - nw) // 2, size - nw - (size - nw) // 2
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REPLICATE
    )


def color_mask(bgr: np.ndarray) -> np.ndarray:
    """Mask màu đặc trưng biển báo, đã khử hạt nhỏ và vá lỗ nhỏ."""
    if bgr is None or bgr.size == 0:
        return np.zeros((1, 1), np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array(_RED_LO[0]), np.array(_RED_LO[1])),
        cv2.inRange(hsv, np.array(_RED_HI[0]), np.array(_RED_HI[1])),
    )
    blue = cv2.inRange(hsv, np.array(_BLUE[0]), np.array(_BLUE[1]))
    yellow = cv2.inRange(hsv, np.array(_YELLOW[0]), np.array(_YELLOW[1]))
    green = cv2.inRange(hsv, np.array(_GREEN[0]), np.array(_GREEN[1]))
    mask = cv2.bitwise_or(cv2.bitwise_or(red, blue), cv2.bitwise_or(yellow, green))

    h, w = mask.shape[:2]
    k = _odd(max(3, int(round(min(h, w) * 0.02))))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def _order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        rect = cv2.minAreaRect(pts.reshape(-1, 1, 2))
        pts = cv2.boxPoints(rect).astype(np.float32)
    out = np.zeros((4, 2), np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    out[0] = pts[np.argmin(s)]
    out[1] = pts[np.argmin(d)]
    out[2] = pts[np.argmax(s)]
    out[3] = pts[np.argmax(d)]
    return out


def expand_quad(quad: np.ndarray, factor: float) -> np.ndarray:
    """Phóng quad quanh tâm để lấy thêm nền/không cắt mất viền."""
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    center = quad.mean(axis=0, keepdims=True)
    return (center + (quad - center) * float(factor)).astype(np.float32)


def quad_bbox(quad: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    x1 = int(math.floor(q[:, 0].min()))
    y1 = int(math.floor(q[:, 1].min()))
    x2 = int(math.ceil(q[:, 0].max()))
    y2 = int(math.ceil(q[:, 1].max()))
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def _shape_from_contour(contour: np.ndarray) -> str:
    area = float(cv2.contourArea(contour))
    peri = float(cv2.arcLength(contour, True))
    if peri <= 1e-3 or area <= 0:
        return "other"
    hull = cv2.convexHull(contour)
    approx = cv2.approxPolyDP(hull, 0.035 * peri, True)
    vertices = len(approx)
    x, y, w, h = cv2.boundingRect(contour)
    extent = area / max(1.0, float(w * h))
    (_cx, _cy), radius = cv2.minEnclosingCircle(hull)
    circle_fill = area / max(1e-3, math.pi * radius * radius)

    if vertices == 3 and extent < 0.72:
        return "triangle"
    if vertices == 4 and extent >= 0.62:
        return "rectangle" if extent >= 0.78 else "diamond"
    if circle_fill >= 0.94:
        return "circle"
    if 0.80 <= circle_fill < 0.94 and 7 <= vertices <= 10:
        return "octagon"
    return "other"


def _bbox_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, ua + ub - inter)


def _evaluate_contour(
    cnt: np.ndarray,
    local_prior: tuple[float, float, float, float] | None,
    area_img: float,
) -> dict[str, Any] | None:
    area = float(cv2.contourArea(cnt))
    if area < MIN_CONTOUR_RATIO * area_img:
        return None
    x, y, bw, bh = cv2.boundingRect(cnt)
    if bw < 10 or bh < 10:
        return None
    aspect = bw / float(max(1, bh))
    if not (1.0 / MAX_ASPECT <= aspect <= MAX_ASPECT):
        return None
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1e-3:
        return None
    solidity = area / hull_area
    if solidity < MIN_SOLIDITY:
        return None

    m = cv2.moments(cnt)
    if m["m00"] > 1e-3:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = x + bw / 2.0, y + bh / 2.0

    box = (float(x), float(y), float(x + bw), float(y + bh))
    stats = {
        "contour": cnt,
        "area": area,
        "box": box,
        "solidity": solidity,
        "center": (cx, cy),
        "contained": True,
        "overlap": 1.0,
        "ratio": 1.0,
    }
    if local_prior is None:
        stats["score"] = (area / area_img) * solidity
        return stats

    lx1, ly1, lx2, ly2 = local_prior
    Lw, Lh = max(1.0, lx2 - lx1), max(1.0, ly2 - ly1)
    # Tâm contour phải nằm quanh box ưu tiên.
    if not (
        lx1 - 0.30 * Lw <= cx <= lx2 + 0.30 * Lw
        and ly1 - 0.30 * Lh <= cy <= ly2 + 0.30 * Lh
    ):
        return None
    overlap = _bbox_overlap(box, (lx1, ly1, lx2, ly2))
    ratio = (bw * bh) / (Lw * Lh)
    if overlap < 0.10 or ratio < 0.18:
        return None
    # Contour nằm gọn trong box (nới 15%) → viền biển đáng tin.
    contained = not (
        box[0] < lx1 - 0.15 * Lw or box[1] < ly1 - 0.15 * Lh
        or box[2] > lx2 + 0.15 * Lw or box[3] > ly2 + 0.15 * Lh
    )
    stats.update({"contained": contained, "overlap": overlap, "ratio": ratio})
    stats["score"] = (0.6 * overlap + 0.4 * min(2.5, ratio)) * solidity
    return stats


def _pick_color_contour(
    mask: np.ndarray,
    local_prior: tuple[float, float, float, float] | None,
) -> dict[str, Any] | None:
    area_img = float(mask.shape[0] * mask.shape[1])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: dict[str, Any] | None = None
    for cnt in contours:
        stats = _evaluate_contour(cnt, local_prior, area_img)
        if stats is None:
            continue
        # Contour đã nằm gọn trong box được ưu tiên hơn contour tràn ra ngoài.
        weight = 1.0 if stats["contained"] else 0.55
        score = stats["score"] * weight
        if best is None or score > best["score"]:
            stats["score"] = score
            best = stats
    return best


def _grabcut_contour(
    region: np.ndarray,
    local_prior: tuple[int, int, int, int] | None,
) -> np.ndarray | None:
    """Tách viền biển bằng GrabCut, khởi tạo từ mask màu.

    Dùng khi contour màu bị dính cột sơn đỏ / vật thể kế bên: GrabCut tách
    theo mô hình màu − nền nên không bị "chảy" sang vật khác.
    """
    h, w = region.shape[:2]
    if min(h, w) < 24:
        return None
    s = min(1.0, 256.0 / max(h, w))
    work = cv2.resize(region, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else region
    hh, ww = work.shape[:2]
    m = color_mask(work)

    gc = np.full((hh, ww), cv2.GC_PR_BGD, np.uint8)
    band = max(2, int(round(0.05 * min(hh, ww))))
    gc[:band, :] = cv2.GC_BGD
    gc[-band:, :] = cv2.GC_BGD
    gc[:, :band] = cv2.GC_BGD
    gc[:, -band:] = cv2.GC_BGD
    if local_prior is not None:
        # Ngoài box ưu tiên (nới 20%) chắc chắn là nền.
        lx1, ly1, lx2, ly2 = [int(v * s) for v in local_prior]
        ex, ey = int(0.20 * (lx2 - lx1)), int(0.20 * (ly2 - ly1))
        gx1, gy1 = max(0, lx1 - ex), max(0, ly1 - ey)
        gx2, gy2 = min(ww, lx2 + ex), min(hh, ly2 + ey)
        outside = np.ones((hh, ww), np.uint8) * 255
        outside[gy1:gy2, gx1:gx2] = 0
        gc[outside > 0] = cv2.GC_BGD
    if np.count_nonzero(m) > 0:
        gc[m > 0] = cv2.GC_PR_FGD
        core = cv2.erode(m, np.ones((3, 3), np.uint8))
        gc[core > 0] = cv2.GC_FGD
    else:
        # Biển bạc màu / mất màu: lấy vùng giữa box làm hạt giống.
        if local_prior is not None:
            lx1, ly1, lx2, ly2 = [int(v * s) for v in local_prior]
        else:
            lx1, ly1, lx2, ly2 = int(0.2 * ww), int(0.2 * hh), int(0.8 * ww), int(0.8 * hh)
        cx, cy = (lx1 + lx2) // 2, (ly1 + ly2) // 2
        rx, ry = max(3, (lx2 - lx1) // 4), max(3, (ly2 - ly1) // 4)
        gc[max(0, cy - ry):min(hh, cy + ry), max(0, cx - rx):min(ww, cx + rx)] = cv2.GC_PR_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(work, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    if local_prior is None:
        cnt = max(contours, key=cv2.contourArea)
    else:
        lx1, ly1, lx2, ly2 = [v * s for v in local_prior]
        target = ((lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0)
        best = None
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx, cy = x + bw / 2.0, y + bh / 2.0
            d = math.hypot(cx - target[0], cy - target[1])
            if not (lx1 - 0.2 * (lx2 - lx1) <= cx <= lx2 + 0.2 * (lx2 - lx1)):
                continue
            if not (ly1 - 0.2 * (ly2 - ly1) <= cy <= ly2 + 0.2 * (ly2 - ly1)):
                continue
            score = float(cv2.contourArea(cnt)) / (1.0 + d)
            if best is None or score > best[0]:
                best = (score, cnt)
        if best is None:
            return None
        cnt = best[1]

    if s < 1.0:
        cnt = (cnt.astype(np.float32) / s).astype(np.int32)
    return cnt


def _clip_contour_to_prior(
    cnt: np.ndarray,
    prior: tuple[float, float, float, float],
    shape: tuple[int, int],
    pad: float = 0.12,
) -> np.ndarray:
    """Cắt contour theo box ưu tiên rồi chọn mảng chứa tâm box.

    Cần thiết khi hai biển sát nhau: contour màu / GrabCut có thể dính liền.
    """
    h, w = shape
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, [cnt], -1, 255, -1)
    lx1, ly1, lx2, ly2 = prior
    ex, ey = int(round(pad * (lx2 - lx1))), int(round(pad * (ly2 - ly1)))
    window = np.zeros((h, w), np.uint8)
    window[max(0, int(ly1) - ey):min(h, int(ly2) + ey),
           max(0, int(lx1) - ex):min(w, int(lx2) + ex)] = 255
    clipped = cv2.bitwise_and(filled, window)
    contours, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return cnt
    cx, cy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
    best = None
    for cand in contours:
        x, y, bw, bh = cv2.boundingRect(cand)
        ccx, ccy = x + bw / 2.0, y + bh / 2.0
        if not (lx1 <= ccx <= lx2 and ly1 <= ccy <= ly2):
            continue
        area = float(cv2.contourArea(cand))
        if best is None or area > best[0]:
            best = (area, cand)
    return best[1] if best is not None else cnt


def locate_sign(
    bgr: np.ndarray,
    prior_box: tuple[int, int, int, int] | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Tìm viền biển trong ``bgr``, tối ưu cho box YOLO/box nhãn.

    Quy trình:
      1. Chỉ tìm trong cửa sổ quanh ``prior_box`` (nới 22%) để không bắt nhầm
         xe tải xanh / cột sơn đỏ ở xa.
      2. Thử contour màu (đỏ/xanh/vàng). Nếu contour nằm gọn trong box → dùng.
      3. Nếu contour bị dính vật kế bên (tràn ra ngoài box) → chạy GrabCut
         khởi tạo từ mask màu để tách đúng biển.
      4. Không đủ tin cậy → trả ``None``; tầng gọi giữ cách cắt cũ.
    """
    if bgr is None or bgr.size == 0:
        return None
    H, W = bgr.shape[:2]
    if min(H, W) < 16:
        return None

    off_x = off_y = 0
    region = bgr
    local_prior: tuple[int, int, int, int] | None = None
    if prior_box is not None:
        bx1, by1, bx2, by2 = prior_box
        bw, bh = max(4, bx2 - bx1), max(4, by2 - by1)
        pad_x, pad_y = int(round(0.22 * bw)), int(round(0.22 * bh))
        off_x, off_y = max(0, bx1 - pad_x), max(0, by1 - pad_y)
        ex, ey = min(W, bx2 + pad_x), min(H, by2 + pad_y)
        region = bgr[off_y:ey, off_x:ex]
        local_prior = (bx1 - off_x, by1 - off_y, bx2 - off_x, by2 - off_y)
        if region.size == 0:
            return None

    h, w = region.shape[:2]
    scale = 1.0
    work = region
    if min(h, w) < 180:
        scale = min(3.0, 200.0 / max(1, min(h, w)))
        work = cv2.resize(region, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)

    work_mask = mask
    if work_mask is None or work_mask.shape[:2] != work.shape[:2]:
        work_mask = color_mask(work)

    scaled_prior = None
    if local_prior is not None:
        scaled_prior = tuple(v * scale for v in local_prior)

    chosen = _pick_color_contour(work_mask, scaled_prior)
    cnt: np.ndarray | None = None
    method = "color_contour"
    if chosen is not None and chosen["contained"]:
        cnt = chosen["contour"]
    elif local_prior is not None or chosen is None:
        cnt = _grabcut_contour(region, local_prior)
        method = "grabcut"
        if cnt is not None:
            # GrabCut trả toạ độ trên ảnh gốc của region; đưa về hệ work đã scale.
            cnt = (cnt.astype(np.float32) * scale).astype(np.int32)
            stats = _evaluate_contour(cnt, scaled_prior, float(work.shape[0] * work.shape[1]))
            if stats is None:
                cnt = None
    if cnt is None and chosen is not None:
        # Fallback cuối: contour màu dù hơi tràn — nhưng chỉ khi không quá 2 lần box.
        if chosen["ratio"] <= 2.2 and chosen["overlap"] >= 0.25:
            cnt = chosen["contour"]
            method = "color_contour_loose"
    if cnt is None:
        return None

    if scaled_prior is not None:
        cnt = _clip_contour_to_prior(cnt, scaled_prior, work.shape[:2])

    quad, quad_method = _fit_quad(cnt)
    if quad is None:
        return None

    quad = quad / scale
    quad[:, 0] += off_x
    quad[:, 1] += off_y
    bbox = quad_bbox(quad, W, H)
    if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8:
        return None

    area = float(cv2.contourArea(cnt)) / (scale * scale)
    hull_area = float(cv2.contourArea(cv2.convexHull(cnt))) / (scale * scale)
    return {
        "quad": quad.astype(np.float32),
        "bbox": bbox,
        "shape": _shape_from_contour(cnt),
        "mask": work_mask,
        "score": round(float(chosen["score"] if chosen is not None else 1.0), 4),
        "coverage": round(area / float(H * W), 4),
        "solidity": round(area / max(1e-3, hull_area), 4),
        "method": f"{method}+{quad_method}",
        "scale": scale,
    }


def _fit_quad(contour: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Chọn quad 4 điểm để warp.

    - Biển 4 cạnh thật (kể cả phối cảnh) → dùng đa giác 4 đỉnh.
    - Hình tròn / tam giác / bát giác → dùng **bounding box thẳng** của contour.
      Không dùng minAreaRect: với tam giác, hình chữ nhật xoay tối thiểu sẽ
      xoay cả biển khi warp, làm lệch pictogram so với mẫu.
    """
    x, y, w, h = cv2.boundingRect(contour)
    if w < 6 or h < 6:
        return None, "none"
    hull = cv2.convexHull(contour)
    peri = float(cv2.arcLength(hull, True))
    if peri > 1e-3:
        approx = cv2.approxPolyDP(hull, 0.028 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            quad_area = abs(cv2.contourArea(pts))
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 1e-3 and quad_area / hull_area >= 0.90 and _corners_well_spread(pts):
                return _order_points(pts), "perspective"
    bbox_quad = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return bbox_quad, "bbox"


def _corners_well_spread(pts: np.ndarray) -> bool:
    """Loại quad có 2 góc trùng nhau (approxPolyDP dồn điểm trên cạnh cong)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
    pts = pts[order]
    min_edge = min(
        float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)
    )
    diag = float(np.linalg.norm(pts[0] - pts[2]))
    return min_edge >= 0.18 * max(1.0, diag)


def warp_sign(
    bgr: np.ndarray,
    quad: np.ndarray,
    size: int = DEFAULT_SIZE,
    fill: float = DEFAULT_FILL,
) -> np.ndarray:
    """Nắn phối cảnh quad về ảnh vuông, biển chiếm ``fill`` khung."""
    fill = float(min(0.98, max(0.55, fill)))
    src = expand_quad(quad, 1.0 / fill)
    dst = np.float32(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]
    )
    mat = cv2.getPerspectiveTransform(_order_points(src), dst)
    return cv2.warpPerspective(
        bgr, mat, (size, size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _flatten_illumination(bgr: np.ndarray) -> np.ndarray:
    """San phẳng ánh sáng không đều trên kênh L (chia cho nền mờ cỡ lớn)."""
    h, w = bgr.shape[:2]
    if min(h, w) < 40:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    k = _odd(int(round(max(h, w) * 0.32)))
    background = cv2.GaussianBlur(l_ch, (k, k), 0).astype(np.float32)
    background = np.maximum(background, 8.0)
    target = float(np.mean(l_ch))
    flat = np.clip(l_ch.astype(np.float32) / background * target, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((flat, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _gamma_for(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    if mean < 1e-3:
        return 1.0
    # Kéo độ chói trung bình về ~125 nhưng không lật tương phản.
    target = 125.0
    gamma = math.log(target / 255.0) / math.log(max(1e-3, mean / 255.0))
    return float(min(1.55, max(0.70, gamma)))


def enhance_sign(bgr: np.ndarray, strength: str = "balanced") -> np.ndarray:
    """Làm nét ảnh số cho vùng biển.

    Lưu ý quan trọng: KHÔNG cân bằng trắng kiểu gray-world trên ROI biển.
    Một biển đỏ chiếm phần lớn khung sẽ bị gray-world kéo về xám, làm mất
    đúng đặc trưng màu mà cả classifier lẫn verifier đều dựa vào. Tương tự,
    chỉ san phẳng ánh sáng khi ảnh thật sự tối/không đều.

    ``strength``:
        ``none``     chỉ warp, không đổi phổ màu
        ``light``    CLAHE rất nhẹ trên kênh L
        ``balanced`` khử nhiễu nhẹ + CLAHE + unsharp vừa + bão hoà nhẹ
        ``strong``   thêm gamma + san phẳng ánh sáng (dùng cho ảnh tối/mờ)
    """
    if bgr is None or bgr.size == 0:
        return bgr
    if strength == "none":
        return bgr.copy()

    img = bgr
    h, w = img.shape[:2]
    small = min(h, w) < 48

    if strength in ("balanced", "strong") and not small:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=36, sigmaSpace=36)

    if strength == "strong":
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        if gray_mean < 95:  # chỉ khi ảnh tối mới san phẳng ánh sáng
            img = _flatten_illumination(img)

    # CLAHE trên kênh L (không đổi hue đỏ/xanh).
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clip = {"light": 1.4, "balanced": 2.0, "strong": 2.8}.get(strength, 1.6)
    grid = 6 if small else 8
    l_eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l_ch)
    img = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    if strength in ("balanced", "strong"):
        if strength == "strong":
            gamma = _gamma_for(img)
            if abs(gamma - 1.0) > 0.06:
                lut = np.array(
                    [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32
                )
                img = cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))

        amount = 0.35 if strength == "balanced" else 0.65
        blur = cv2.GaussianBlur(img, (0, 0), 1.2)
        img = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        boost = 1.04 if strength == "balanced" else 1.08
        s_ch = np.clip(s_ch.astype(np.float32) * boost, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(cv2.merge((h_ch, s_ch, v_ch)), cv2.COLOR_HSV2BGR)

    return img


def segment_and_enhance(
    bgr: np.ndarray,
    size: int = DEFAULT_SIZE,
    fill: float = DEFAULT_FILL,
    strength: str = "balanced",
    prior_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """API chính: tìm viền biển → warp chuẩn → làm nét.

    Trả dict:
        image       ảnh đã chuẩn hoá/làm nét (size×size)
        found       có tìm được viền không
        shape       triangle / circle / rectangle / diamond / octagon / other
        bbox        box của viền trong ảnh gốc (nếu found)
        coverage    tỉ lệ diện tích contour / ảnh gốc
        method      color_contour|grabcut + perspective|bbox
    """
    if bgr is None or bgr.size == 0:
        return {
            "image": np.zeros((size, size, 3), np.uint8),
            "found": False,
            "shape": "other",
            "bbox": (0, 0, 0, 0),
            "coverage": 0.0,
            "method": "none",
        }

    geo = locate_sign(bgr, prior_box=prior_box)
    if geo is None:
        fallback = letterbox_square(bgr, size)
        return {
            "image": enhance_sign(fallback, strength="light"),
            "found": False,
            "shape": "other",
            "bbox": (0, 0, bgr.shape[1], bgr.shape[0]),
            "coverage": 0.0,
            "method": "fallback",
            "usable": False,
            "quality": {"usable": False, "coverage": 0.0, "solidity": 0.0},
        }

    warped = warp_sign(bgr, geo["quad"], size=size, fill=fill)
    bh, bw = bgr.shape[:2]
    bx1, by1, bx2, by2 = geo["bbox"]
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    center_offset = math.hypot(
        (cx - bw / 2.0) / max(1.0, bw / 2.0),
        (cy - bh / 2.0) / max(1.0, bh / 2.0),
    )
    edge_touch = sum(
        1 for v, limit in ((bx1, 2), (by1, 2), (bw - bx2, 2), (bh - by2, 2))
        if v <= limit
    )
    coverage = float(geo["coverage"])
    solidity = float(geo["solidity"])
    usable = bool(
        coverage >= 0.08
        and coverage <= 0.95
        and solidity >= 0.55
        and (bx2 - bx1) >= 12
        and (by2 - by1) >= 12
        and float(warped.std()) >= 4.0
    )
    return {
        "image": enhance_sign(warped, strength=strength),
        "found": True,
        "shape": geo["shape"],
        "bbox": geo["bbox"],
        "coverage": geo["coverage"],
        "method": geo["method"],
        "score": geo["score"],
        "solidity": geo["solidity"],
        "quad": geo["quad"].tolist(),
        "mask": geo["mask"],
        "usable": usable,
        "quality": {
            "center_offset": round(float(center_offset), 3),
            "edge_touch": edge_touch,
            "coverage": round(coverage, 4),
            "solidity": round(solidity, 4),
            "sharpness": round(float(cv2.Laplacian(warped, cv2.CV_64F).var()), 1),
            "usable": usable,
        },
    }
