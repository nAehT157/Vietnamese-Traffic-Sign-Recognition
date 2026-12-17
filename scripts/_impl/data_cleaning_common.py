"""Shared helpers for VN-TSR data cleaning v3 (read-only source utilities).

The functions here are used by:
  * scripts/_impl/data_audit_v3.py
  * scripts/_impl/build_clean_holdout_split.py (--content-dhash)
  * scripts/_impl/build_clean_det_v3.py
  * scripts/_impl/validate_dataset_v3.py
  * backend/tests/test_data_cleaning_v3.py

Nothing in this module writes to source datasets.  In particular,
``detect_letterbox_content`` detects *solid, uniform near-black bars attached
to the image edge* (letterbox / pillarbox padding) and refuses to crop real
night photographs whose dark regions contain texture/noise/bright pixels.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NON_SIGN_IDS_DEFAULT = (54, 55)

# Letterbox geometry defaults (geometric, not tied to 140 px / 640x640).
LETTERBOX_MEAN_MAX = 3.0
LETTERBOX_PIXEL_MAX = 16
LETTERBOX_DARK_PIXEL = 8
LETTERBOX_DARK_FRACTION = 0.98
LETTERBOX_MIN_CONTENT_FRACTION = 0.15
LETTERBOX_MIN_CONTENT_SIDE = 16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_from_gray(gray: np.ndarray | None) -> int | None:
    if gray is None or gray.size == 0:
        return None
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = np.packbits(resized[:, 1:] > resized[:, :-1])
    return int.from_bytes(bits.tobytes(), "big")


def _band_length(mask: np.ndarray) -> int:
    """Number of leading True values in a 1-D boolean mask."""
    n = int(mask.size)
    if n == 0 or not bool(mask[0]):
        return 0
    false_idx = np.flatnonzero(~mask)
    if false_idx.size == 0:
        return n
    return int(false_idx[0])


def _line_is_solid_black(
    line: np.ndarray,
    *,
    mean_max: float,
    pixel_max: int,
    dark_pixel: int,
    dark_fraction: float,
) -> bool:
    """A row/column is a letterbox bar when it is uniform near-black.

    Pure black padding is ~0-3 with JPEG ringing up to ~11.  A real dark night
    sky contains texture/noise (mean > 3, pixels > 8 across a meaningful
    fraction, or isolated bright lights) and fails these strict tests.
    """
    if line.size == 0:
        return False
    if float(line.mean()) > float(mean_max):
        return False
    if int(line.max()) > int(pixel_max):
        return False
    return float((line <= int(dark_pixel)).mean()) >= float(dark_fraction)


def detect_letterbox_content(
    image: np.ndarray,
    *,
    mean_max: float = LETTERBOX_MEAN_MAX,
    pixel_max: int = LETTERBOX_PIXEL_MAX,
    dark_pixel: int = LETTERBOX_DARK_PIXEL,
    dark_fraction: float = LETTERBOX_DARK_FRACTION,
    min_content_fraction: float = LETTERBOX_MIN_CONTENT_FRACTION,
    min_content_side: int = LETTERBOX_MIN_CONTENT_SIDE,
) -> dict[str, Any]:
    """Detect solid black letterbox/pillarbox bars attached to image edges.

    ``image`` may be grayscale (H, W) or colour (H, W, 3).  The detection is
    purely geometric: contiguous edge rows/columns that are uniformly
    near-black are removed.  It never hardcodes a 140 px bar and never strips
    a dark real photograph (whose rows/columns are textured or brighter).
    """
    if image is None:
        return {
            "has_letterbox": False,
            "content_bbox": [0, 0, 0, 0],
            "bars": {"top": 0, "bottom": 0, "left": 0, "right": 0},
            "has_top_bottom_bars": False,
            "has_left_right_bars": False,
            "removed_area_fraction": 0.0,
            "image_width": 0,
            "image_height": 0,
            "content_width": 0,
            "content_height": 0,
            "detection_rejected": True,
        }
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    h, w = int(gray.shape[0]), int(gray.shape[1])
    base = {
        "has_letterbox": False,
        "content_bbox": [0, 0, w, h],
        "bars": {"top": 0, "bottom": 0, "left": 0, "right": 0},
        "has_top_bottom_bars": False,
        "has_left_right_bars": False,
        "removed_area_fraction": 0.0,
        "image_width": w,
        "image_height": h,
        "content_width": w,
        "content_height": h,
        "detection_rejected": False,
    }
    if h < 2 or w < 2:
        return base

    kwargs = dict(
        mean_max=mean_max,
        pixel_max=pixel_max,
        dark_pixel=dark_pixel,
        dark_fraction=dark_fraction,
    )
    g8 = gray
    f = g8.astype(np.float32, copy=False)
    # Vectorised row/column statistics once per image.
    row_mean = f.mean(axis=1)
    row_max = g8.max(axis=1)
    row_frac = (g8 <= int(dark_pixel)).mean(axis=1)
    row_bar = (
        (row_mean <= float(mean_max))
        & (row_max <= int(pixel_max))
        & (row_frac >= float(dark_fraction))
    )
    col_mean = f.mean(axis=0)
    col_max = g8.max(axis=0)
    col_frac = (g8 <= int(dark_pixel)).mean(axis=0)
    col_bar = (
        (col_mean <= float(mean_max))
        & (col_max <= int(pixel_max))
        & (col_frac >= float(dark_fraction))
    )
    top = _band_length(row_bar)
    bottom = _band_length(row_bar[::-1])
    left = _band_length(col_bar)
    right = _band_length(col_bar[::-1])

    # Entire image / nearly black frame: do not crop to an empty region.
    if top + bottom >= h or left + right >= w:
        base["detection_rejected"] = True
        return base
    cw = w - left - right
    ch = h - top - bottom
    if (
        cw < int(min_content_side)
        or ch < int(min_content_side)
        or (cw * ch) < float(min_content_fraction) * (w * h)
    ):
        base["detection_rejected"] = True
        return base
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return base
    removed = 1.0 - (cw * ch) / float(w * h)
    out = {
        **base,
        "has_letterbox": True,
        "content_bbox": [int(left), int(top), int(cw), int(ch)],
        "bars": {
            "top": int(top),
            "bottom": int(bottom),
            "left": int(left),
            "right": int(right),
        },
        "has_top_bottom_bars": bool(top > 0 or bottom > 0),
        "has_left_right_bars": bool(left > 0 or right > 0),
        "removed_area_fraction": round(float(removed), 6),
        "content_width": int(cw),
        "content_height": int(ch),
    }
    return out


def analyze_image_hashes_v3(path: Path) -> dict[str, Any] | None:
    """Return full-image and letterbox-free content hashes for one image.

    Full hashes (``dhash_original`` / ``dhash_reduced8``) match the historical
    Fix 04 algorithm and are kept for before/after comparison.  Content hashes
    crop the detected content_bbox first (letterbox-free) and are used to
    cluster near duplicates in ``--content-dhash`` mode.
    """
    try:
        # Decode in colour then convert with cvtColor so that a lossless PNG
        # crop of the same BGR pixels produces byte-identical grayscale and
        # therefore identical dHash bits between source and clean_det_v3.
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = int(gray.shape[0]), int(gray.shape[1])
        lb = detect_letterbox_content(gray)
        x, y, cw, ch = lb["content_bbox"]
        content = gray[y : y + ch, x : x + cw] if (0 <= x < w and 0 <= y < h) else gray
        if content is None or content.size == 0:
            content = gray
            cw, ch = w, h

        dh_orig = dhash_from_gray(gray)
        gray8 = cv2.resize(
            gray,
            (max(1, w // 8), max(1, h // 8)),
            interpolation=cv2.INTER_AREA,
        )
        dh_red8 = dhash_from_gray(gray8)
        cdh_orig = dhash_from_gray(content)
        content8 = cv2.resize(
            content,
            (max(1, cw // 8), max(1, ch // 8)),
            interpolation=cv2.INTER_AREA,
        )
        cdh_red8 = dhash_from_gray(content8)
        if None in (dh_orig, dh_red8, cdh_orig, cdh_red8):
            return None
        return {
            "width": int(w),
            "height": int(h),
            "dhash_original": int(dh_orig),
            "dhash_reduced8": int(dh_red8),
            "content_dhash_original": int(cdh_orig),
            "content_dhash_reduced8": int(cdh_red8),
            "content_bbox": [int(x), int(y), int(cw), int(ch)],
            "letterbox": lb,
        }
    except Exception:
        return None


def parse_label_file_strict(
    label_path: Path,
    *,
    max_class_id: int = 81,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strict 5-field YOLO detect parser; never guesses/truncates."""
    boxes: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not label_path.exists():
        return [], [{"reason": "missing_label_file"}]
    try:
        text = label_path.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - defensive
        return [], [{"reason": f"unreadable_label: {exc}"}]
    for lineno, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            errors.append(
                {
                    "line": lineno,
                    "reason": "expected_5_fields",
                    "fields": len(parts),
                    "text": raw,
                }
            )
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append({"line": lineno, "reason": "non_numeric", "text": raw})
            continue
        if not (0 <= cid <= max_class_id):
            errors.append(
                {"line": lineno, "reason": "class_out_of_range", "class_id": cid}
            )
            continue
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            errors.append({"line": lineno, "reason": "non_finite", "text": raw})
            continue
        if bw <= 0 or bh <= 0:
            errors.append({"line": lineno, "reason": "non_positive_size", "text": raw})
            continue
        x1, y1 = cx - bw / 2.0, cy - bh / 2.0
        x2, y2 = cx + bw / 2.0, cy + bh / 2.0
        if x1 < -0.01 or y1 < -0.01 or x2 > 1.01 or y2 > 1.01:
            errors.append(
                {
                    "line": lineno,
                    "reason": "box_outside_image",
                    "box": [cx, cy, bw, bh],
                }
            )
            continue
        boxes.append(
            {
                "class_id": int(cid),
                "cx": float(cx),
                "cy": float(cy),
                "w": float(bw),
                "h": float(bh),
            }
        )
    return boxes, errors


def remap_box_to_content(
    box: dict[str, Any] | Sequence[float],
    image_width: int,
    image_height: int,
    content_bbox: Sequence[int],
) -> tuple[dict[str, float | int], dict[str, Any]]:
    """Convert a YOLO box in full-image coordinates to content coordinates.

    Returns ``(new_box, info)`` where ``info`` records clipping/geometry.
    New coordinates are clipped safely into the content rectangle and then
    normalised to ``[0, 1]`` relative to the cropped content image.
    """
    if isinstance(box, dict):
        cid = int(box["class_id"])
        cx, cy, bw, bh = (
            float(box["cx"]),
            float(box["cy"]),
            float(box["w"]),
            float(box["h"]),
        )
    else:
        cid = int(box[0])
        cx, cy, bw, bh = (float(v) for v in box[1:5])
    x0, y0, cw, ch = (int(v) for v in content_bbox)
    # Pixel box in original image.
    px1 = (cx - bw / 2.0) * image_width
    py1 = (cy - bh / 2.0) * image_height
    px2 = (cx + bw / 2.0) * image_width
    py2 = (cy + bh / 2.0) * image_height
    # Clip to image then to content rectangle.
    cx1 = min(max(px1, float(x0)), float(x0 + cw))
    cy1 = min(max(py1, float(y0)), float(y0 + ch))
    cx2 = min(max(px2, float(x0)), float(x0 + cw))
    cy2 = min(max(py2, float(y0)), float(y0 + ch))
    clipped = bool(
        abs(cx1 - px1) > 1e-9
        or abs(cy1 - py1) > 1e-9
        or abs(cx2 - px2) > 1e-9
        or abs(cy2 - py2) > 1e-9
    )
    lost = bool(cx2 - cx1 <= 1e-9 or cy2 - cy1 <= 1e-9)
    ncx1 = (cx1 - x0) / float(cw)
    ncy1 = (cy1 - y0) / float(ch)
    ncx2 = (cx2 - x0) / float(cw)
    ncy2 = (cy2 - y0) / float(ch)
    ncx1 = min(max(ncx1, 0.0), 1.0)
    ncy1 = min(max(ncy1, 0.0), 1.0)
    ncx2 = min(max(ncx2, 0.0), 1.0)
    ncy2 = min(max(ncy2, 0.0), 1.0)
    nw = max(0.0, ncx2 - ncx1)
    nh = max(0.0, ncy2 - ncy1)
    new_box: dict[str, float | int] = {
        "class_id": cid,
        "cx": (ncx1 + ncx2) / 2.0,
        "cy": (ncy1 + ncy2) / 2.0,
        "w": nw,
        "h": nh,
    }
    info = {
        "clipped": clipped,
        "lost": lost,
        "orig_px": [round(px1, 4), round(py1, 4), round(px2, 4), round(py2, 4)],
        "content_px": [round(cx1 - x0, 4), round(cy1 - y0, 4), round(cx2 - x0, 4), round(cy2 - y0, 4)],
    }
    return new_box, info


def inverse_box_error_px(
    orig_box: dict[str, Any] | Sequence[float],
    new_box: dict[str, Any] | Sequence[float],
    image_width: int,
    image_height: int,
    content_bbox: Sequence[int],
) -> float:
    """Project a new content-space box back to original pixels.

    Returns the maximum absolute coordinate error in pixels against the
    original clip-to-content box (which equals the original box when it lies
    inside content_bbox, as required for clean_det_v3).
    """
    if isinstance(orig_box, dict):
        ocx, ocy, ow, oh = (
            float(orig_box["cx"]),
            float(orig_box["cy"]),
            float(orig_box["w"]),
            float(orig_box["h"]),
        )
    else:
        ocx, ocy, ow, oh = (float(v) for v in orig_box[1:5])
    if isinstance(new_box, dict):
        ncx, ncy, nw, nh = (
            float(new_box["cx"]),
            float(new_box["cy"]),
            float(new_box["w"]),
            float(new_box["h"]),
        )
    else:
        ncx, ncy, nw, nh = (float(v) for v in new_box[1:5])
    x0, y0, cw, ch = (int(v) for v in content_bbox)
    # Ground truth pixel box clipped to content bbox.
    opx1 = min(max((ocx - ow / 2.0) * image_width, float(x0)), float(x0 + cw))
    opy1 = min(max((ocy - oh / 2.0) * image_height, float(y0)), float(y0 + ch))
    opx2 = min(max((ocx + ow / 2.0) * image_width, float(x0)), float(x0 + cw))
    opy2 = min(max((ocy + oh / 2.0) * image_height, float(y0)), float(y0 + ch))
    # Project new box back.
    rpx1 = x0 + (ncx - nw / 2.0) * cw
    rpy1 = y0 + (ncy - nh / 2.0) * ch
    rpx2 = x0 + (ncx + nw / 2.0) * cw
    rpy2 = y0 + (ncy + nh / 2.0) * ch
    return float(
        max(
            abs(rpx1 - opx1),
            abs(rpy1 - opy1),
            abs(rpx2 - opx2),
            abs(rpy2 - opy2),
        )
    )


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU for two boxes given as (cx, cy, w, h) normalised or pixel."""
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def format_label_line(box: dict[str, Any]) -> str:
    return (
        f"{int(box['class_id'])} "
        f"{float(box['cx']):.6f} {float(box['cy']):.6f} "
        f"{float(box['w']):.6f} {float(box['h']):.6f}"
    )


def load_class_names() -> list[str]:
    import yaml

    project = Path(__file__).resolve().parents[2]
    data = yaml.safe_load(
        (project / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8")
    )
    names = [str(n) for n in (data.get("names") or [])]
    if len(names) != 82:
        raise RuntimeError(f"data_82.yaml must contain 82 class names, got {len(names)}")
    return names


def iter_images(root: Path, *, recursive: bool = True) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
