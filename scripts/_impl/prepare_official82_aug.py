"""
Chuẩn bị train theo phương pháp notebook mAP 0.98 (đã điều chỉnh):

1. pHash dedup trong train — bỏ ảnh gần trùng, trừ ảnh chứa lớp hiếm.
2. Augment mạnh cho ảnh chứa lớp hiếm (<200 box), 3 bản/ảnh.
3. Giữ nguyên ảnh gốc; KHÔNG lật ngang vì sẽ đổi nghĩa biển rẽ trái/phải.

Kết quả: preprocessing_output/official82/train_aug + data_official82_aug.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "preprocessing_output" / "official82"
RARE_THRESH = 200
PHASH_THRESH = 5
RARE_COPIES = 3


def phash(path: Path, hash_size: int = 8, factor: int = 4) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((hash_size, hash_size), dtype=bool)
    img = cv2.resize(img, (hash_size * factor, hash_size * factor), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(img))
    low = dct[:hash_size, :hash_size]
    med = np.median(low[1:, 1:])
    return low > med


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def load_yolo(label_path: Path) -> tuple[list[list[float]], list[int]]:
    boxes, classes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        classes.append(int(parts[0]))
        boxes.append([float(v) for v in parts[1:5]])
    return boxes, classes


def write_yolo(label_path: Path, boxes: list[list[float]], classes: list[int]) -> None:
    with open(label_path, "w", encoding="utf-8") as f:
        for c, b in zip(classes, boxes):
            f.write(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--dedup", action="store_true", default=True)
    parser.add_argument("--no-dedup", dest="dedup", action="store_false")
    args = parser.parse_args()
    root = Path(args.root)
    train_img = root / "train" / "images"
    train_lbl = root / "train" / "labels"

    images = sorted(train_img.glob("*"))
    print(f"[INFO] train gốc: {len(images)} ảnh")

    class_counts: Counter[int] = Counter()
    image_classes: dict[Path, set[int]] = {}
    for img in images:
        boxes, classes = load_yolo(train_lbl / (img.stem + ".txt"))
        image_classes[img] = set(classes)
        class_counts.update(classes)
    rare = {c for c, n in class_counts.items() if n < RARE_THRESH}
    print(f"[INFO] lớp hiếm (<{RARE_THRESH} box): {len(rare)}")

    kept: list[Path] = []
    if args.dedup:
        hashes: list[tuple[Path, np.ndarray]] = []
        removed = 0
        for img in images:
            if image_classes[img] & rare:
                kept.append(img)  # không dedup ảnh chứa lớp hiếm
                continue
            h = phash(img)
            duplicate = any(hamming(h, other) <= PHASH_THRESH for _, other in hashes)
            if duplicate:
                removed += 1
                continue
            hashes.append((img, h))
            kept.append(img)
        print(f"[DEDUP] giữ {len(kept)} · bỏ {removed} ảnh gần trùng")
    else:
        kept = images

    aug_root = root / "train_aug"
    if aug_root.exists():
        shutil.rmtree(aug_root)
    (aug_root / "images").mkdir(parents=True, exist_ok=True)
    (aug_root / "labels").mkdir(parents=True, exist_ok=True)

    strong_tf = A.Compose(
        [
            A.Rotate(limit=12, p=0.5),
            A.RandomBrightnessContrast(p=0.4),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=0, p=0.4),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], clip=True, min_visibility=0.3),
    )

    copied = augmented = 0
    for img in kept:
        label = train_lbl / (img.stem + ".txt")
        boxes, classes = load_yolo(label)
        shutil.copy2(img, aug_root / "images" / img.name)
        shutil.copy2(label, aug_root / "labels" / label.name)
        copied += 1
        if not (image_classes[img] & rare):
            continue
        image = cv2.imread(str(img))
        if image is None:
            continue
        for k in range(RARE_COPIES):
            try:
                out = strong_tf(image=image, bboxes=boxes, class_labels=classes)
            except Exception:
                continue
            if not out["bboxes"]:
                continue
            name = f"{img.stem}_r{k}{img.suffix}"
            cv2.imwrite(str(aug_root / "images" / name), out["image"])
            write_yolo(aug_root / "labels" / (Path(name).stem + ".txt"), out["bboxes"], out["class_labels"])
            augmented += 1

    print(f"[AUG] ảnh gốc {copied} + augment lớp hiếm {augmented} = {copied + augmented}")

    names = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]
    payload = {
        "path": str(root.resolve()),
        "train": "train_aug/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    yaml_path = PROJECT / "preprocessing_output" / "data_official82_aug.yaml"
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[DONE] {yaml_path}")


if __name__ == "__main__":
    main()
