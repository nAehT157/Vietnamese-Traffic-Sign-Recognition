"""
Dựng dataset phân loại 257 lớp QCVN.

Nguồn:
  - 257 mẫu PNG: backend/app/assets/qcvn/
  - ảnh thật: preprocessing_output/official82/{train,val} (82 lớp, split chính thức)

Mỗi lớp nhận:
  - crop thật (nếu lớp có trong 82 lớp), tối đa 150 ảnh train / 60 val
  - ảnh sinh từ mẫu QCVN: 50 train + 12 val (nền đường thật + hình học/biến đổi)

Kết quả: preprocessing_output/qcvn257_cls/{train,val}/<code>/*.jpg
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402

ASSET = PROJECT / "backend" / "app" / "assets" / "qcvn"
INDEX = ASSET / "index.json"
INDEX_CODES = set(json.loads(INDEX.read_text(encoding="utf-8")))
OFFICIAL = PROJECT / "preprocessing_output" / "official82"
OUT = PROJECT / "preprocessing_output" / "qcvn257_cls"
SIZE = 224
SYN_TRAIN = 50
SYN_VAL = 12
REAL_TRAIN_CAP = 150
REAL_VAL_CAP = 60
BACKGROUND_CROPS = 300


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


def load_backgrounds() -> list[np.ndarray]:
    rng = random.Random(7)
    images = [p for p in (OFFICIAL / "train" / "images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    rng.shuffle(images)
    backgrounds = []
    for path in images[:BACKGROUND_CROPS]:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < 256:
            img = cv2.resize(img, (max(256, w), max(256, h)))
            h, w = img.shape[:2]
        for _ in range(2):
            x = rng.randint(0, w - 256)
            y = rng.randint(0, h - 256)
            backgrounds.append(img[y:y + 256, x:x + 256].copy())
    return backgrounds


def compose(sign: np.ndarray, mask: np.ndarray, bg: np.ndarray, rng: random.Random) -> np.ndarray:
    canvas = bg.copy()
    sh, sw = sign.shape[:2]
    scale = rng.uniform(0.45, 0.88) * SIZE / max(sh, sw)
    nw, nh = max(8, int(sw * scale)), max(8, int(sh * scale))
    sign_r = cv2.resize(sign, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    # phối cảnh nhẹ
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

    # ánh sáng / nhiễu / mờ
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-35, 35)
    canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    if rng.random() < 0.25:
        noise = np.random.normal(0, rng.uniform(3, 12), canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, rng_quality()])


def rng_quality() -> int:
    return random.randint(70, 95)


def real_crops(split: str, names: list[str]) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    img_dir = OFFICIAL / split / "images"
    lbl_dir = OFFICIAL / split / "labels"
    cap = REAL_TRAIN_CAP if split == "train" else REAL_VAL_CAP
    for label_path in sorted(lbl_dir.glob("*.txt")):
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
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id >= len(names):
                continue
            code = resolve_class(names[cls_id], cls_id)["code"]
            if code not in INDEX_CODES:
                continue
            if len(out[code]) >= cap:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            pad_x, pad_y = int(0.12 * (x2 - x1)), int(0.12 * (y2 - y1))
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            crop = cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            out[code].append(crop)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    codes = sorted(index)
    names = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]
    print(f"[INFO] {len(codes)} lớp QCVN")

    backgrounds = load_backgrounds()
    print(f"[INFO] {len(backgrounds)} nền cắt từ ảnh đường thật")

    real_train = real_crops("train", names)
    real_val = real_crops("val", names)
    print(f"[REAL] train {sum(len(v) for v in real_train.values())} crop · "
          f"val {sum(len(v) for v in real_val.values())} crop · "
          f"{len(real_train)} lớp có ảnh thật")

    if out.exists():
        shutil.rmtree(out)

    rng = random.Random(args.seed)
    made = Counter()
    missing_templates = []
    for code in codes:
        entry = index[code]
        path = ASSET / str(entry.get("file", ""))
        template = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
        extracted = sign_mask(template) if template is not None else None
        if extracted is None:
            missing_templates.append(code)
            continue
        sign, mask = extracted

        train_dir = out / "train" / code
        val_dir = out / "val" / code
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        for i in range(SYN_TRAIN):
            bg = backgrounds[rng.randrange(len(backgrounds))] if backgrounds else np.full((256, 256, 3), 180, np.uint8)
            img = compose(sign, mask, bg, rng)
            cv2.imwrite(str(train_dir / f"{code}_s{i:03d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
            made["train"] += 1
        for i in range(SYN_VAL):
            bg = backgrounds[rng.randrange(len(backgrounds))] if backgrounds else np.full((256, 256, 3), 180, np.uint8)
            img = compose(sign, mask, bg, rng)
            cv2.imwrite(str(val_dir / f"{code}_s{i:03d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
            made["val"] += 1

        for i, crop in enumerate(real_train.get(code, [])):
            cv2.imwrite(str(train_dir / f"{code}_r{i:03d}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            made["train"] += 1
        for i, crop in enumerate(real_val.get(code, [])):
            cv2.imwrite(str(val_dir / f"{code}_r{i:03d}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            made["val"] += 1

    print(f"[DONE] train {made['train']} · val {made['val']} · {len(codes) - len(missing_templates)} lớp")
    if missing_templates:
        print(f"[WARN] không tách được biển: {missing_templates}")


if __name__ == "__main__":
    main()
