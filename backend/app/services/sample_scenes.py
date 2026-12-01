"""
OpenCV geometric renderer for QCVN 41:2019/BGTVT traffic sign templates
and realistic synthetic road scenes (960x540) + dashcam frame generator.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

# BGR colors matching QCVN 41:2019 retroreflective inks
BGR_RED = (36, 34, 214)        # #D62224
BGR_BLUE = (184, 87, 0)        # #0057B8
BGR_YELLOW = (18, 186, 245)    # #F5BA12
BGR_WHITE = (248, 250, 250)
BGR_BLACK = (24, 26, 28)


def render_sign_template(code: str, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (bgr_patch, alpha_mask) of size x size for a QCVN 41:2019 sign code.
    alpha_mask is uint8 0..255.
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    r = int(size * 0.45)

    def draw_prohibitory_base(fill_bgr=BGR_WHITE):
        cv2.circle(mask, (c, c), r, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r, BGR_WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(r * 0.96), BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(r * 0.72), fill_bgr, -1, cv2.LINE_AA)

    def draw_slash(both: bool = False):
        d = int(r * 0.56)
        thickness = max(4, int(size * 0.085))
        cv2.line(img, (c - d, c - d), (c + d, c + d), BGR_RED, thickness, cv2.LINE_AA)
        if both:
            cv2.line(img, (c + d, c - d), (c - d, c + d), BGR_RED, thickness, cv2.LINE_AA)

    def draw_warning_base():
        pts = np.array([
            [c, int(size * 0.08)],
            [int(size * 0.93), int(size * 0.88)],
            [int(size * 0.07), int(size * 0.88)],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        cv2.fillPoly(img, [pts], BGR_RED, cv2.LINE_AA)
        inner = np.array([
            [c, int(size * 0.22)],
            [int(size * 0.81), int(size * 0.82)],
            [int(size * 0.19), int(size * 0.82)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [inner], BGR_YELLOW, cv2.LINE_AA)

    def draw_mandatory_base():
        cv2.circle(mask, (c, c), r, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r, BGR_WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(r * 0.93), BGR_BLUE, -1, cv2.LINE_AA)

    def draw_informatory_base():
        pad = int(size * 0.08)
        cv2.rectangle(mask, (pad, pad), (size - pad, size - pad), 255, -1)
        cv2.rectangle(img, (pad, pad), (size - pad, size - pad), BGR_WHITE, -1)
        inner = int(size * 0.12)
        cv2.rectangle(img, (inner, inner), (size - inner, size - inner), BGR_BLUE, -1)

    t_thick = max(3, int(size * 0.075))

    if code == "P.102":
        cv2.circle(mask, (c, c), r, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r, BGR_WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(r * 0.93), BGR_RED, -1, cv2.LINE_AA)
        bw, bh = int(r * 0.68), int(r * 0.22)
        cv2.rectangle(img, (c - bw, c - bh), (c + bw, c + bh), BGR_WHITE, -1, cv2.LINE_AA)

    elif code == "P.122":
        pts = []
        for i in range(8):
            ang = math.radians(22.5 + i * 45)
            pts.append([int(c + r * math.cos(ang)), int(c + r * math.sin(ang))])
        pts_arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(mask, [pts_arr], 255, cv2.LINE_AA)
        cv2.fillPoly(img, [pts_arr], BGR_WHITE, cv2.LINE_AA)
        pts_in = []
        for i in range(8):
            ang = math.radians(22.5 + i * 45)
            pts_in.append([int(c + r * 0.90 * math.cos(ang)), int(c + r * 0.90 * math.sin(ang))])
        cv2.fillPoly(img, [np.array(pts_in, dtype=np.int32)], BGR_RED, cv2.LINE_AA)
        scale = size / 128.0 * 0.92
        (tw, th), _ = cv2.getTextSize("STOP", cv2.FONT_HERSHEY_SIMPLEX, scale, max(2, int(size * 0.045)))
        cv2.putText(
            img, "STOP", (c - tw // 2, c + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, scale, BGR_WHITE, max(2, int(size * 0.045)), cv2.LINE_AA
        )

    elif code in ("P.123a", "P.123b"):
        draw_prohibitory_base(BGR_WHITE)
        dir_sign = -1 if code == "P.123a" else 1
        stem_x = c - dir_sign * int(r * 0.16)
        cv2.line(img, (stem_x, c + int(r * 0.42)), (stem_x, c - int(r * 0.12)), BGR_BLACK, t_thick, cv2.LINE_AA)
        tip_x = c + dir_sign * int(r * 0.36)
        cv2.line(img, (stem_x, c - int(r * 0.12)), (tip_x, c - int(r * 0.12)), BGR_BLACK, t_thick, cv2.LINE_AA)
        head = np.array([
            [tip_x + dir_sign * int(r * 0.12), c - int(r * 0.12)],
            [tip_x - dir_sign * int(r * 0.12), c - int(r * 0.30)],
            [tip_x - dir_sign * int(r * 0.12), c + int(r * 0.06)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [head], BGR_BLACK, cv2.LINE_AA)
        draw_slash(False)

    elif code == "P.124a":
        draw_prohibitory_base(BGR_WHITE)
        ux = int(r * 0.24)
        cv2.line(img, (c + ux, c + int(r * 0.38)), (c + ux, c - int(r * 0.10)), BGR_BLACK, t_thick, cv2.LINE_AA)
        cv2.ellipse(img, (c, c - int(r * 0.10)), (ux, ux), 0, 180, 360, BGR_BLACK, t_thick, cv2.LINE_AA)
        cv2.line(img, (c - ux, c - int(r * 0.10)), (c - ux, c + int(r * 0.22)), BGR_BLACK, t_thick, cv2.LINE_AA)
        head = np.array([
            [c - ux, c + int(r * 0.38)],
            [c - ux - int(r * 0.16), c + int(r * 0.14)],
            [c - ux + int(r * 0.16), c + int(r * 0.14)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [head], BGR_BLACK, cv2.LINE_AA)
        draw_slash(False)

    elif code in ("P.127-50", "P.127-60"):
        draw_prohibitory_base(BGR_WHITE)
        txt = "50" if code.endswith("50") else "60"
        scale = size / 128.0 * 1.18
        thick = max(3, int(size * 0.065))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(img, txt, (c - tw // 2, c + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, BGR_BLACK, thick, cv2.LINE_AA)

    elif code == "P.130":
        draw_prohibitory_base(BGR_BLUE)
        draw_slash(True)

    elif code == "P.131a":
        draw_prohibitory_base(BGR_BLUE)
        draw_slash(False)

    elif code == "W.201a":
        draw_warning_base()
        y_bot = int(size * 0.76)
        y_mid = int(size * 0.56)
        cv2.line(img, (c + int(size * 0.08), y_bot), (c + int(size * 0.08), y_mid), BGR_BLACK, t_thick, cv2.LINE_AA)
        cv2.line(img, (c + int(size * 0.08), y_mid), (c - int(size * 0.14), y_mid - int(size * 0.08)), BGR_BLACK, t_thick, cv2.LINE_AA)

    elif code == "W.205a":
        draw_warning_base()
        cy = int(size * 0.62)
        arm = int(size * 0.15)
        cv2.line(img, (c - arm, cy), (c + arm, cy), BGR_BLACK, t_thick, cv2.LINE_AA)
        cv2.line(img, (c, cy - arm), (c, cy + arm), BGR_BLACK, t_thick, cv2.LINE_AA)

    elif code in ("W.224", "W.225"):
        draw_warning_base()
        cy = int(size * 0.64)
        cv2.circle(img, (c, cy - int(size * 0.13)), max(3, int(size * 0.045)), BGR_BLACK, -1, cv2.LINE_AA)
        cv2.line(img, (c, cy - int(size * 0.08)), (c, cy + int(size * 0.06)), BGR_BLACK, max(2, t_thick - 2), cv2.LINE_AA)
        cv2.line(img, (c, cy + int(size * 0.06)), (c - int(size * 0.08), cy + int(size * 0.15)), BGR_BLACK, max(2, t_thick - 2), cv2.LINE_AA)
        cv2.line(img, (c, cy + int(size * 0.06)), (c + int(size * 0.08), cy + int(size * 0.15)), BGR_BLACK, max(2, t_thick - 2), cv2.LINE_AA)
        if code == "W.224":
            for dx in (-18, -6, 6, 18):
                sx = c + int(dx * size / 128.0)
                cv2.line(img, (sx, int(size * 0.79)), (sx, int(size * 0.81)), BGR_BLACK, max(2, int(size * 0.025)), cv2.LINE_AA)
        else:
            c2 = c + int(size * 0.11)
            cv2.circle(img, (c2, cy - int(size * 0.08)), max(2, int(size * 0.035)), BGR_BLACK, -1, cv2.LINE_AA)
            cv2.line(img, (c2, cy - int(size * 0.04)), (c2, cy + int(size * 0.12)), BGR_BLACK, max(2, t_thick - 3), cv2.LINE_AA)

    elif code in ("R.301d", "R.301e"):
        draw_mandatory_base()
        dir_sign = 1 if code == "R.301d" else -1
        stem_x = c - dir_sign * int(r * 0.18)
        cv2.line(img, (stem_x, c + int(r * 0.45)), (stem_x, c - int(r * 0.12)), BGR_WHITE, t_thick, cv2.LINE_AA)
        tip_x = c + dir_sign * int(r * 0.36)
        cv2.line(img, (stem_x, c - int(r * 0.12)), (tip_x, c - int(r * 0.12)), BGR_WHITE, t_thick, cv2.LINE_AA)
        head = np.array([
            [tip_x + dir_sign * int(r * 0.15), c - int(r * 0.12)],
            [tip_x - dir_sign * int(r * 0.12), c - int(r * 0.32)],
            [tip_x - dir_sign * int(r * 0.12), c + int(r * 0.08)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [head], BGR_WHITE, cv2.LINE_AA)

    elif code == "R.303":
        draw_mandatory_base()
        rr = int(r * 0.50)
        for base_ang in (0, 120, 240):
            cv2.ellipse(img, (c, c), (rr, rr), 0, base_ang + 15, base_ang + 95, BGR_WHITE, max(3, t_thick - 2), cv2.LINE_AA)
            tip_a = math.radians(base_ang + 98)
            tx = int(c + rr * math.cos(tip_a))
            ty = int(c + rr * math.sin(tip_a))
            cv2.circle(img, (tx, ty), max(4, int(size * 0.045)), BGR_WHITE, -1, cv2.LINE_AA)

    elif code == "I.423a":
        draw_informatory_base()
        tri = np.array([
            [c, int(size * 0.20)],
            [int(size * 0.82), int(size * 0.82)],
            [int(size * 0.18), int(size * 0.82)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [tri], BGR_WHITE, cv2.LINE_AA)
        cy = int(size * 0.60)
        cv2.circle(img, (c, cy - int(size * 0.10)), max(3, int(size * 0.04)), BGR_BLACK, -1, cv2.LINE_AA)
        cv2.line(img, (c, cy - int(size * 0.05)), (c, cy + int(size * 0.12)), BGR_BLACK, max(2, t_thick - 2), cv2.LINE_AA)

    elif code == "I.408":
        draw_informatory_base()
        scale = size / 128.0 * 1.85
        thick = max(4, int(size * 0.08))
        (tw, th), _ = cv2.getTextSize("P", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(img, "P", (c - tw // 2, c + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, BGR_WHITE, thick, cv2.LINE_AA)

    else:
        draw_prohibitory_base(BGR_WHITE)

    return img, mask


def _blend_sign(canvas: np.ndarray, sign_bgr: np.ndarray, sign_mask: np.ndarray, x: int, y: int):
    h, w = sign_bgr.shape[:2]
    ch, cw = canvas.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(cw, x + w), min(ch, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    fg = sign_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    alpha = (sign_mask[sy1:sy2, sx1:sx2].astype(np.float32) / 255.0)[..., None]
    canvas[y1:y2, x1:x2] = np.clip(fg * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)


def _draw_street_backdrop(w: int = 960, h: int = 540, variant: str = "day") -> np.ndarray:
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.52)

    palettes = {
        "day": ((235, 198, 152), (242, 228, 212), (82, 84, 86), 1.0),
        "glare": ((242, 232, 215), (250, 246, 238), (98, 98, 100), 1.08),
        "dusk": ((128, 108, 96), (168, 142, 126), (56, 58, 62), 0.76),
        "overcast": ((196, 194, 188), (212, 210, 206), (72, 74, 76), 0.90),
    }
    sky_top, sky_bot, road_col, light_gain = palettes.get(variant, palettes["day"])

    # Sky gradient
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        col = [int(sky_top[i] * (1 - t) + sky_bot[i] * t) for i in range(3)]
        canvas[y, :] = col

    # Distant urban skyline & foliage (neutral tones so HSV sign segmentation is clean)
    rng = np.random.default_rng(104 + len(variant))
    bx = 0
    while bx < w:
        bw = int(rng.integers(55, 115))
        bh = int(rng.integers(45, 135))
        shade = int(rng.integers(132, 168) * light_gain)
        bcol = (min(255, shade + 6), min(255, shade + 2), min(255, shade - 4))
        cv2.rectangle(canvas, (bx, horizon - bh), (min(w, bx + bw - 4), horizon), bcol, -1)
        bx += bw

    # Roadside trees
    for tx in range(30, w, 110):
        tr = int(rng.integers(24, 40))
        g_val = int(min(220, 96 * light_gain))
        cv2.circle(canvas, (tx, horizon - 10), tr, (58, g_val, 62), -1, cv2.LINE_AA)

    # Asphalt road surface with subtle texture
    canvas[horizon:, :] = road_col
    road_poly = np.array([
        [int(w * 0.36), horizon],
        [int(w * 0.64), horizon],
        [int(w * 0.96), h],
        [int(w * 0.04), h],
    ], dtype=np.int32)
    darker_road = tuple(max(25, c - 14) for c in road_col)
    cv2.fillPoly(canvas, [road_poly], darker_road, cv2.LINE_AA)

    # Sidewalk curbs & dashed center line
    cv2.line(canvas, (int(w * 0.36), horizon), (int(w * 0.04), h), (175, 178, 180), 3, cv2.LINE_AA)
    cv2.line(canvas, (int(w * 0.64), horizon), (int(w * 0.96), h), (175, 178, 180), 3, cv2.LINE_AA)
    for seg_y in range(horizon + 18, h - 10, 48):
        y2 = min(h - 4, seg_y + 24)
        w1 = max(2, int(2 + (seg_y - horizon) * 0.02))
        cv2.line(canvas, (w // 2, seg_y), (w // 2, y2), (222, 224, 224), w1, cv2.LINE_AA)

    # Add realistic sensor grain
    noise = rng.normal(0, 3.2, canvas.shape).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return canvas


SAMPLE_SCENES = [
    {
        "id": "urban_no_entry_speed",
        "title": "Phố đô thị: Cấm ngược chiều & Tốc độ 50",
        "condition": "Ban ngày, độ phân giải chuẩn 960×540",
        "variant": "day",
        "signs": [
            {"code": "P.102", "x": 706, "y": 134, "size": 116},
            {"code": "P.127-50", "x": 202, "y": 158, "size": 106},
        ],
    },
    {
        "id": "intersection_turn_stop",
        "title": "Nút giao: Dừng lại (STOP) & Rẽ phải",
        "condition": "Nắng gắt ngược sáng nhẹ",
        "variant": "glare",
        "signs": [
            {"code": "P.122", "x": 690, "y": 128, "size": 122},
            {"code": "R.301d", "x": 698, "y": 258, "size": 106},
        ],
    },
    {
        "id": "school_pedestrian",
        "title": "Khu trường học: Trẻ em & Sang đường",
        "condition": "Trời âm u nhiều mây",
        "variant": "overcast",
        "signs": [
            {"code": "W.225", "x": 686, "y": 136, "size": 124},
            {"code": "I.423a", "x": 195, "y": 162, "size": 108},
        ],
    },
    {
        "id": "dusk_no_stopping_left",
        "title": "Chiều tối: Cấm dừng đỗ & Cấm rẽ trái",
        "condition": "Thiếu sáng chiều muộn (minh họa rõ hiệu quả CLAHE)",
        "variant": "dusk",
        "signs": [
            {"code": "P.130", "x": 704, "y": 140, "size": 116},
            {"code": "P.123a", "x": 212, "y": 156, "size": 110},
        ],
    },
    {
        "id": "highway_speed60_curve",
        "title": "Quốc lộ: Tốc độ 60 & Khúc cua trái",
        "condition": "Ban ngày quang đãng",
        "variant": "day",
        "signs": [
            {"code": "P.127-60", "x": 198, "y": 146, "size": 114},
            {"code": "W.201a", "x": 694, "y": 142, "size": 122},
        ],
    },
    {
        "id": "roundabout_parking",
        "title": "Trung tâm: Vòng xuyến & Bãi đỗ xe",
        "condition": "Ánh sáng tiêu chuẩn",
        "variant": "overcast",
        "signs": [
            {"code": "R.303", "x": 696, "y": 142, "size": 118},
            {"code": "I.408", "x": 204, "y": 158, "size": 108},
        ],
    },
]


def render_sample_scene(scene_id: str) -> tuple[np.ndarray, dict]:
    scene = next((s for s in SAMPLE_SCENES if s["id"] == scene_id), SAMPLE_SCENES[0])
    canvas = _draw_street_backdrop(960, 540, scene["variant"])

    for item in scene["signs"]:
        sx, sy, sz = item["x"], item["y"], item["size"]
        pole_x = sx + sz // 2
        # Steel striped traffic pole (white/gray)
        cv2.rectangle(canvas, (pole_x - 4, sy + int(sz * 0.78)), (pole_x + 4, 485), (195, 198, 202), -1)
        cv2.rectangle(canvas, (pole_x - 4, sy + int(sz * 0.78)), (pole_x + 4, 485), (110, 114, 118), 1)

    for item in scene["signs"]:
        patch, mask = render_sign_template(item["code"], item["size"])
        if scene["variant"] == "dusk":
            patch = np.clip(patch.astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
        elif scene["variant"] == "glare":
            patch = np.clip(patch.astype(np.float32) * 1.06 + 10, 0, 255).astype(np.uint8)
        _blend_sign(canvas, patch, mask, item["x"], item["y"])

    return canvas, scene


def render_dashcam_frame(step: int = 0) -> tuple[np.ndarray, dict]:
    """
    Generates an approaching simulated motorcycle/car dashcam frame (step 0..23)
    so students can demonstrate continuous video/dashcam recognition live.
    """
    sequences = [
        ("P.127-50", "W.224", "Đoạn đường đô thị — Giảm tốc 50 km/h, nhường người đi bộ"),
        ("P.123a", "R.301d", "Ngã tư phía trước — Cấm rẽ trái, bắt buộc rẽ phải"),
        ("P.122", "P.130", "Trạm kiểm soát giao thông — Dừng lại quan sát, cấm dừng đỗ"),
    ]
    seq_idx = (step // 8) % len(sequences)
    local_t = (step % 8) / 7.0  # 0.0 (far) -> 1.0 (near)
    code_right, code_left, route_note = sequences[seq_idx]

    canvas = _draw_street_backdrop(960, 540, "day" if seq_idx != 2 else "overcast")

    # Animate dashed road center lines shifting downward with vehicle motion
    offset = int(local_t * 48)
    cv2.fillPoly(
        canvas,
        [np.array([[346, 280], [614, 280], [920, 540], [40, 540]], dtype=np.int32)],
        (68, 70, 72),
        cv2.LINE_AA,
    )
    for seg_y in range(280 + (offset % 48), 530, 48):
        y2 = min(536, seg_y + 24)
        cv2.line(canvas, (480, seg_y), (480, y2), (226, 228, 228), 3, cv2.LINE_AA)

    # Right-side sign grows and moves outward as vehicle approaches
    sz_r = int(68 + local_t * 68)
    xr = int(615 + local_t * 135)
    yr = int(208 - local_t * 72)
    px_r = xr + sz_r // 2
    cv2.rectangle(canvas, (px_r - 3, yr + sz_r - 8), (px_r + 3, min(535, yr + sz_r * 3)), (192, 196, 200), -1)
    patch_r, mask_r = render_sign_template(code_right, sz_r)
    _blend_sign(canvas, patch_r, mask_r, xr, yr)

    # Left-side sign slightly staggered
    sz_l = int(58 + local_t * 58)
    xl = int(300 - local_t * 135) - sz_l // 2
    yl = int(218 - local_t * 62)
    px_l = xl + sz_l // 2
    cv2.rectangle(canvas, (px_l - 3, yl + sz_l - 8), (px_l + 3, min(535, yl + sz_l * 3)), (192, 196, 200), -1)
    patch_l, mask_l = render_sign_template(code_left, sz_l)
    _blend_sign(canvas, patch_l, mask_l, xl, yl)

    # Subtle dashboard hood silhouette at bottom edge
    hood = np.array([[120, 540], [230, 508], [730, 508], [840, 540]], dtype=np.int32)
    cv2.fillPoly(canvas, [hood], (28, 32, 34), cv2.LINE_AA)

    meta = {
        "step": step,
        "speed_kmh": int(42 - local_t * 8),
        "route_note": route_note,
    }
    return canvas, meta
