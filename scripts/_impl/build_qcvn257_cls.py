"""
Dựng dataset phân loại QCVN mở rộng cho classifier tầng 2.

Thành phần:
  - 257 mã trong backend/app/assets/qcvn/index.json
  - 6 mã có thật trong bộ 82 lớp nhưng ngoài index:
      P.122, I.434a, I.426, R.301i, P.123c, W.239b
  - 1 lớp `background` (~2.000 crop nền đường/cây/xe/cột, không giao GT box)

Mỗi lớp biển:
  - crop thật từ official82/{train,val} + hard_cases_84 (nếu khớp mã)
  - ảnh synthetic từ template, có nhiều biến thể số cho P.115/P.117
  - background thật làm nền

Kết quả: preprocessing_output/qcvn257_cls/{train,val}/<code>/*.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.domain.value_classes import VALUE_CLASSES, VALUE_CLASS_CODES  # noqa: E402

ASSET = PROJECT / "backend" / "app" / "assets" / "qcvn"
ASSET_VALUES = PROJECT / "backend" / "app" / "assets" / "qcvn_values"
INDEX = ASSET / "index.json"
INDEX_CODES = set(json.loads(INDEX.read_text(encoding="utf-8")))
EXTRA_CODES = ("P.122", "I.434a", "I.426", "R.301i", "P.123c", "W.239b")
CLASS_CODES = sorted(INDEX_CODES | set(EXTRA_CODES) | set(VALUE_CLASS_CODES))
BACKGROUND = "background"
OFFICIAL = PROJECT / "preprocessing_output" / "official82"
EXTERNAL = PROJECT / "dataset" / "external_train" / "dataset"
HARD = PROJECT / "dataset" / "hard_cases_84"
OUT = PROJECT / "preprocessing_output" / "qcvn257_cls"
SIZE = 224
SYN_TRAIN = 25
SYN_VAL = 6
REAL_TRAIN_CAP = 150
REAL_VAL_CAP = 60
EXTERNAL_TRAIN_CAP = 70
EXTERNAL_CAPS = {
    "W.201b": 130,
    "W.201a": 110,
    "P.124a": 110,
    "P.124b": 80,
    "P.124d": 110,
}
BG_TRAIN = 1600
BG_VAL = 400
BG_SIZE = 256
DEGRADE_RATIO = 0.55
SYN_OVERRIDES = {"W.201b": 70, "W.201a": 40, "P.124b": 50}
for _value_code in VALUE_CLASS_CODES:
    SYN_OVERRIDES[_value_code] = 45
SYN_OVERRIDES.update({
    "IE.451": 60,
    "IE.465": 80,
    "I.452": 60,
    "I.463a": 60,
    "I.440": 50,
    "IE.450": 40,
    "IE.454": 40,
})

TEMPLATE_ALIASES = {
    "P.122": "R.122.png",
    "P.123c": "P.137.png",
}

VALUE_VARIANTS = {
    "P.115": ("5t", "8t", "10t", "12t", "15t"),
    "P.117": ("2,8m", "3,2m", "3,3m", "3,5m", "4,2m"),
}

FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_extra_template(code: str) -> np.ndarray | None:
    """Vẽ template đơn giản cho 4 mã không có PNG trong thư viện."""
    canvas = np.full((128, 128, 3), 255, np.uint8)
    if code == "I.434a":
        cv2.rectangle(canvas, (6, 6), (121, 121), (180, 80, 20), -1)
        cv2.putText(canvas, "BUS", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.rectangle(canvas, (34, 82), (94, 108), (255, 255, 255), 3)
    elif code == "I.426":
        cv2.rectangle(canvas, (6, 6), (121, 121), (180, 80, 20), -1)
        cv2.rectangle(canvas, (56, 20), (72, 108), (255, 255, 255), -1)
        cv2.rectangle(canvas, (24, 52), (104, 68), (255, 255, 255), -1)
    elif code == "R.301i":
        cv2.circle(canvas, (64, 64), 60, (180, 80, 20), -1)
        pts = np.array([[92, 40], [92, 58], [52, 58], [52, 88], [92, 88], [92, 106], [30, 73]], np.int32)
        cv2.fillPoly(canvas, [pts], (255, 255, 255))
    elif code == "W.239b":
        pts = np.array([[64, 8], [8, 116], [120, 116]], np.int32)
        cv2.fillPoly(canvas, [pts], (0, 215, 245))
        cv2.polylines(canvas, [pts], True, (30, 30, 210), 8)
        cv2.putText(canvas, "4,5m", (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        return None
    return canvas


def _load_png(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def load_template(code: str) -> np.ndarray | None:
    for candidate in (ASSET / f"{code}.png", ASSET_VALUES / f"{code}.png"):
        img = _load_png(candidate)
        if img is not None:
            return img
    if code in TEMPLATE_ALIASES:
        img = _load_png(ASSET / TEMPLATE_ALIASES[code])
        if img is not None:
            return img
    return draw_extra_template(code)


def make_value_variant(template: np.ndarray, code: str, value: str) -> np.ndarray:
    """Xoá số cũ trong lõi và vẽ giá trị mới, giữ viền/tam giác."""
    img = cv2.resize(template, (256, 256), interpolation=cv2.INTER_CUBIC)
    if code == "P.115":
        # Chữ gốc "10t" chiếm y≈80..175; xoá rộng hơn để không còn vệt số cũ.
        cv2.rectangle(img, (32, 72), (224, 184), (255, 255, 255), -1)
        center_y = 132
        font_size = 78
    else:
        # P.117: chữ gốc nằm giữa hai tam giác đen, y≈85..170.
        cv2.rectangle(img, (34, 78), (222, 176), (255, 255, 255), -1)
        center_y = 132
        font_size = 70
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(font_size)
    bbox = draw.textbbox((0, 0), value, font=font)
    x = (256 - (bbox[2] - bbox[0])) // 2 - bbox[0]
    y = center_y - (bbox[3] - bbox[1]) // 2 - bbox[1]
    draw.text((x, y), value, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def value_variants(code: str) -> list[np.ndarray]:
    if code in VALUE_CLASSES:
        base = load_template(code)
        if base is None:
            return []
        variants = [base]
        names: list[str] = []
        if code.startswith(("P.127-", "R.306-")):
            names.append(f"{code}-kmh.png")
        if code.startswith("P.115-") and "." in code:
            names.append(f"{code}-dot.png")
        if code == "R.411":
            names += ["R.411-straight_left.png", "R.411-two_lanes.png", "R.411-three_lanes.png"]
        if code == "P.113":
            names += ["P.113-combo1.png", "P.113-combo2.png"]
        for name in names:
            extra = _load_png(ASSET_VALUES / name)
            if extra is not None:
                variants.append(extra)
        if code in ("IE.451", "IE.465", "I.440", "I.452", "I.463a"):
            for path in sorted(ASSET.glob(f"{code}-var*.png")):
                extra = _load_png(path)
                if extra is not None:
                    variants.append(extra)
        return variants

    template = load_template(code)
    if template is None:
        return []
    values = VALUE_VARIANTS.get(code)
    if not values:
        return [template]
    return [make_value_variant(template, code, value) for value in values]


def sign_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Tách biển khỏi nền trắng của mẫu: mask đặc từ contour màu/tối lớn nhất."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    dark = (hsv[:, :, 2] < 90).astype(np.uint8) * 255
    mask = cv2.bitwise_or(colored, dark)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.04 * img.shape[0] * img.shape[1]:
        return None
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, -1)
    x, y, w, h = cv2.boundingRect(contour)
    pad = int(0.04 * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return img[y1:y2, x1:x2], filled[y1:y2, x1:x2]


def _read_detect_rows(
    label_path: Path, w: int, h: int
) -> list[tuple[int, float, float, float, float]] | None:
    """Strict 5-field YOLO labels; returns None if any line is invalid."""
    if not label_path.exists():
        return None
    rows: list[tuple[int, float, float, float, float]] = []
    tol_x, tol_y = max(1.0 / max(1, w), 0.002), max(1.0 / max(1, h), 0.002)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            return None
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            return None
        if not (0 <= cid <= 81 and bw > 0 and bh > 0):
            return None
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            return None
        if (
            cx - bw / 2 < -tol_x
            or cy - bh / 2 < -tol_y
            or cx + bw / 2 > 1 + tol_x
            or cy + bh / 2 > 1 + tol_y
        ):
            return None
        rows.append((cid, cx, cy, bw, bh))
    return rows


def _read_boxes(label_path: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    rows = _read_detect_rows(label_path, w, h)
    if rows is None:
        return []
    return [
        (
            int((cx - bw / 2) * w), int((cy - bh / 2) * h),
            int((cx + bw / 2) * w), int((cy + bh / 2) * h),
        )
        for _cid, cx, cy, bw, bh in rows
    ]


def _intersects(box: tuple[int, int, int, int], boxes: list[tuple[int, int, int, int]]) -> bool:
    x1, y1, x2, y2 = box
    for bx1, by1, bx2, by2 in boxes:
        if min(x2, bx2) - max(x1, bx1) > 0 and min(y2, by2) - max(y1, by1) > 0:
            return True
    return False


def load_backgrounds(split: str, target: int) -> list[np.ndarray]:
    """Cắt background 256×256 không giao bất kỳ GT box nào."""
    rng = random.Random(17 if split == "train" else 23)
    img_dir = OFFICIAL / split / "images"
    lbl_dir = OFFICIAL / split / "labels"
    images = [p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    rng.shuffle(images)
    out: list[np.ndarray] = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < BG_SIZE:
            continue
        boxes_rows = _read_detect_rows(lbl_dir / f"{path.stem}.txt", w, h)
        if boxes_rows is None:
            continue
        boxes = _read_boxes(lbl_dir / f"{path.stem}.txt", w, h)
        for _ in range(4):
            x = rng.randint(0, w - BG_SIZE)
            y = rng.randint(0, h - BG_SIZE)
            box = (x, y, x + BG_SIZE, y + BG_SIZE)
            if _intersects(box, boxes):
                continue
            crop = img[y:y + BG_SIZE, x:x + BG_SIZE]
            if float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) < 4.0:
                continue
            out.append(crop.copy())
            if len(out) >= target:
                return out
    return out


def _crop_from_box(img: np.ndarray, box: list[float], pad_ratio: float = 0.12) -> np.ndarray | None:
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
    x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
    pad_x, pad_y = int(pad_ratio * (x2 - x1)), int(pad_ratio * (y2 - y1))
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    scale = min(SIZE / float(cw), SIZE / float(ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    top, bottom = (SIZE - nh) // 2, SIZE - nh - (SIZE - nh) // 2
    left, right = (SIZE - nw) // 2, SIZE - nw - (SIZE - nw) // 2
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REPLICATE
    )


def real_crops(
    split: str,
    names: list[str],
    root: Path = OFFICIAL,
    exclude_stems: set[str] | None = None,
    cap: int | None = None,
) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    if cap is None:
        cap = REAL_TRAIN_CAP if split == "train" else REAL_VAL_CAP
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    for label_path in sorted(lbl_dir.glob("*.txt")):
        if exclude_stems and label_path.stem in exclude_stems:
            continue
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = img_dir / (label_path.stem + ext)
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            continue
        for cls_id, cx, cy, bw, bh in rows:
            if cls_id >= len(names):
                continue
            meta = resolve_class(names[cls_id], cls_id)
            if meta.get("non_sign") or meta.get("unconfirmed_mapping"):
                continue
            code = meta["code"]
            if code not in CLASS_CODES or code == BACKGROUND:
                continue
            if len(out[code]) >= cap:
                continue
            crop = _crop_from_box(img, [cx, cy, bw, bh])
            if crop is not None:
                out[code].append(crop)
    return out


def add_hard_case_crops(out: dict[str, list[np.ndarray]], names: list[str]) -> None:
    """Bổ sung crop thật từ hard_cases_84 nếu khớp mã."""
    labeled_img = HARD / "labeled" / "images" / "pole_4signs.jpg"
    labeled_lbl = HARD / "labeled" / "labels" / "pole_4signs.txt"
    if labeled_img.exists() and labeled_lbl.exists():
        img = cv2.imread(str(labeled_img))
        if img is not None:
            id_to_code = {82: "P.110a", 83: "P.111a", 84: "P.112"}
            for line in labeled_lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                code = id_to_code.get(cls_id)
                if code is None and cls_id < len(names):
                    code = resolve_class(names[cls_id], cls_id)["code"]
                if not code or code not in CLASS_CODES:
                    continue
                crop = _crop_from_box(img, [float(v) for v in parts[1:5]])
                if crop is not None:
                    out[code].append(crop)

    mapping = {"w202b": "W.202b", "w211a": "W.211a"}
    for path in sorted((HARD / "real_crops").glob("*.jpg")):
        code = None
        low = path.stem.lower()
        for key, value in mapping.items():
            if key in low:
                code = value
                break
        if code is None:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        side = min(h, w)
        x = max(0, (w - side) // 2)
        y = max(0, (h - side) // 2)
        crop = cv2.resize(img[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out[code].append(crop)


def compose(
    sign: np.ndarray,
    mask: np.ndarray,
    bg: np.ndarray,
    rng: random.Random,
    numeric: bool = False,
) -> np.ndarray:
    canvas = bg.copy()
    sh, sw = sign.shape[:2]
    scale = rng.uniform(0.45, 0.88) * SIZE / max(sh, sw)
    nw, nh = max(8, int(sw * scale)), max(8, int(sh * scale))
    sign_r = cv2.resize(sign, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    if rng.random() < 0.5:
        j = rng.uniform(0.02, 0.08)
        src = np.float32([[0, 0], [nw, 0], [nw, nh], [0, nh]])
        dst = np.float32([
            [nw * rng.uniform(0, j), nh * rng.uniform(0, j)],
            [nw * (1 - rng.uniform(0, j)), nh * rng.uniform(0, j)],
            [nw * (1 - rng.uniform(0, j)), nh * (1 - rng.uniform(0, j))],
            [nw * rng.uniform(0, j), nh * (1 - rng.uniform(0, j))],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        sign_r = cv2.warpPerspective(sign_r, M, (nw, nh), borderValue=(0, 0, 0))
        mask_r = cv2.warpPerspective(mask_r, M, (nw, nh), borderValue=0)

    angle = rng.uniform(-22, 22)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    bw, bh = int(nh * sin + nw * cos), int(nh * cos + nw * sin)
    M[0, 2] += bw / 2 - nw / 2
    M[1, 2] += bh / 2 - nh / 2
    sign_r = cv2.warpAffine(sign_r, M, (bw, bh), borderValue=(0, 0, 0))
    mask_r = cv2.warpAffine(mask_r, M, (bw, bh), borderValue=0)

    if bw >= SIZE or bh >= SIZE:
        s = 0.92 * SIZE / max(bw, bh)
        bw, bh = int(bw * s), int(bh * s)
        sign_r = cv2.resize(sign_r, (bw, bh), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask_r, (bw, bh), interpolation=cv2.INTER_NEAREST)

    ox = rng.randint(0, canvas.shape[1] - bw)
    oy = rng.randint(0, canvas.shape[0] - bh)
    roi = canvas[oy:oy + bh, ox:ox + bw]
    roi[mask_r > 0] = sign_r[mask_r > 0]

    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-35, 35)
    canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < (0.70 if numeric else 0.35):
        k = 5 if numeric and rng.random() < 0.5 else 3
        canvas = cv2.GaussianBlur(canvas, (k, k), 0)
    if numeric and rng.random() < 0.45:
        k = rng.choice((5, 7, 9))
        kernel = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        canvas = cv2.filter2D(canvas, -1, kernel)
    if rng.random() < (0.45 if numeric else 0.25):
        noise = np.random.normal(0, rng.uniform(3, 14), canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < (0.85 if numeric else 0.40):
        # Mô phỏng biển nhỏ/xa: hạ độ phân giải rồi phóng lại 224.
        small = rng.randint(24, 44) if numeric else rng.randint(28, 96)
        canvas = cv2.resize(canvas, (small, small), interpolation=cv2.INTER_AREA)
        canvas = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def degrade(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Bản mờ/giảm độ phân giải của crop thật để học domain biển nhỏ."""
    small = rng.randint(24, 72)
    out = cv2.resize(crop, (small, small), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.7:
        sigma = rng.uniform(0.4, 1.4)
        out = cv2.GaussianBlur(out, (3, 3), sigma)
    if rng.random() < 0.5:
        noise = np.random.normal(0, rng.uniform(2, 8), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def save(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def deduplicate_crops(train, val) -> dict[str, int]:
    """Keep validation separate and discard label conflicts before augmentation."""
    groups = defaultdict(list)
    for split, by_class in (("val", val), ("train", train)):
        for code, crops in by_class.items():
            for crop in crops:
                key = (crop.shape, hashlib.sha256(crop.tobytes()).digest())
                groups[key].append((split, code, crop))
            crops.clear()
    counts = {"conflicts": 0, "duplicates": 0}
    for entries in groups.values():
        if len({item[1] for item in entries}) > 1:
            counts["conflicts"] += len(entries)
            continue
        split, code, crop = entries[0]
        (val if split == "val" else train)[code].append(crop)
        counts["duplicates"] += len(entries) - 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    names = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]

    print(f"[INFO] {len(CLASS_CODES)} lớp biển + 1 background = {len(CLASS_CODES) + 1} lớp")
    bg_train = load_backgrounds("train", BG_TRAIN)
    bg_val = load_backgrounds("val", BG_VAL)
    print(f"[BG] train {len(bg_train)} · val {len(bg_val)} crop không giao GT")

    real_train = real_crops("train", names)
    real_val = real_crops("val", names)
    add_hard_case_crops(real_train, names)

    # Bổ sung crop thật từ external_train (đủ 82 lớp nhãn → 78 mã QCVN).
    # Loại mọi ảnh trùng stem với official82 val/test để không rò rỉ đánh giá.
    holdout = {p.stem for p in (OFFICIAL / "val" / "images").glob("*") if p.is_file()}
    holdout |= {p.stem for p in (OFFICIAL / "test" / "images").glob("*") if p.is_file()}
    ext_train = real_crops(
        "train",
        names,
        root=EXTERNAL,
        exclude_stems=holdout,
        cap=max(EXTERNAL_CAPS.values(), default=EXTERNAL_TRAIN_CAP),
    )
    added = 0
    for code, crops in ext_train.items():
        room = max(0, REAL_TRAIN_CAP - len(real_train.get(code, [])))
        limit = min(room, EXTERNAL_CAPS.get(code, EXTERNAL_TRAIN_CAP))
        take = crops[:limit]
        if take:
            real_train.setdefault(code, []).extend(take)
            added += len(take)
    print(f"[EXT] +{added} crop thật từ external_train (đã loại {len(holdout)} stem holdout)")

    print("[REAL] Removed before augmentation:", deduplicate_crops(real_train, real_val))
    real_codes = {code for group in (real_train, real_val) for code, crops in group.items() if crops}
    print(f"[REAL] train {sum(len(v) for v in real_train.values())} crop · "
          f"val {sum(len(v) for v in real_val.values())} crop · "
          f"{len(real_codes)} mã có ảnh thật")

    if out.exists():
        shutil.rmtree(out)

    for split, crops in (("train", bg_train), ("val", bg_val)):
        for i, crop in enumerate(crops):
            save(out / split / BACKGROUND / f"bg_{i:05d}.jpg", crop, 88)

    rng = random.Random(args.seed)
    made = Counter()
    missing_templates = []
    for code in CLASS_CODES:
        variants = []
        for template in value_variants(code):
            extracted = sign_mask(template)
            if extracted is not None:
                variants.append(extracted)
        if not variants:
            missing_templates.append(code)
            continue

        train_dir = out / "train" / code
        val_dir = out / "val" / code
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        syn_train = SYN_OVERRIDES.get(code, SYN_TRAIN)
        numeric_group = code in VALUE_CLASSES or code in ("P.115", "P.116", "P.117", "P.118", "R.306")
        for i in range(syn_train):
            sign, mask = variants[rng.randrange(len(variants))]
            bg = bg_train[rng.randrange(len(bg_train))] if bg_train else np.full((BG_SIZE, BG_SIZE, 3), 180, np.uint8)
            save(train_dir / f"{code}_s{i:03d}.jpg", compose(sign, mask, bg, rng, numeric=numeric_group), rng.randint(70, 95))
            made["train"] += 1
        for i in range(SYN_VAL):
            sign, mask = variants[rng.randrange(len(variants))]
            bg = bg_val[rng.randrange(len(bg_val))] if bg_val else np.full((BG_SIZE, BG_SIZE, 3), 180, np.uint8)
            save(val_dir / f"{code}_s{i:03d}.jpg", compose(sign, mask, bg, rng, numeric=numeric_group), rng.randint(70, 95))
            made["val"] += 1

        for i, crop in enumerate(real_train.get(code, [])):
            save(train_dir / f"{code}_r{i:03d}.jpg", crop, 92)
            made["train"] += 1
            if rng.random() < DEGRADE_RATIO:
                save(train_dir / f"{code}_d{i:03d}.jpg", degrade(crop, rng), rng.randint(60, 88))
                made["train"] += 1
        for i, crop in enumerate(real_val.get(code, [])):
            save(val_dir / f"{code}_r{i:03d}.jpg", crop, 92)
            made["val"] += 1

    print(f"[DONE] train {made['train']} · val {made['val']} · "
          f"{len(CLASS_CODES) - len(missing_templates)} lớp biển + background")
    if missing_templates:
        print(f"[WARN] không tạo được template: {missing_templates}")


if __name__ == "__main__":
    main()
