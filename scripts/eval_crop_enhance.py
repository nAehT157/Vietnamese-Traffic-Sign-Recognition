"""
Đo ảnh hưởng của cách CẮT + LÀM NÉT vùng biển lên độ chính xác phân loại.

Thí nghiệm tách riêng khỏi detector: dùng box nhãn (GT) của official82/val,
rồi cố tình làm box lệch/thu nhỏ/phóng to để mô phỏng box YOLO không hoàn hảo.

So sánh:
  raw      cắt box + pad 12% rồi resize 224  (cách cũ)
  tight    cắt sát box rồi resize 224
  seg      tìm viền biển → nắp phối cảnh 224 (fill 0.82), KHÔNG làm nét
  seg_enh  như seg + chuỗi làm nét đầy đủ
  seg_lite như seg + CLAHE nhẹ

Chạy:
    .venv\\Scripts\\python.exe scripts\\eval_crop_enhance.py --max-images 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.services.sign_segmentation import (  # noqa: E402
    DEFAULT_SIZE,
    warp_sign,
    locate_sign,
)

OFFICIAL = PROJECT / "preprocessing_output" / "official82"
DATA_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"


def load_names() -> list[str]:
    return yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))["names"]


def read_labels(path: Path, w: int, h: int) -> list[tuple[int, int, int, int, int]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1 = int(round((cx - bw / 2) * w))
        y1 = int(round((cy - bh / 2) * h))
        x2 = int(round((cx + bw / 2) * w))
        y2 = int(round((cy + bh / 2) * h))
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        out.append((cls_id, x1, y1, x2, y2))
    return out


def jitter_box(
    box: tuple[int, int, int, int],
    w: int,
    h: int,
    rng: random.Random,
    level: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    scale = 1.0 + rng.uniform(-level, level)
    bw *= scale
    bh *= scale
    cx += rng.uniform(-level, level) * bw
    cy += rng.uniform(-level, level) * bh
    nx1 = int(round(cx - bw / 2))
    ny1 = int(round(cy - bh / 2))
    nx2 = int(round(cx + bw / 2))
    ny2 = int(round(cy + bh / 2))
    return max(0, nx1), max(0, ny1), min(w, nx2), min(h, ny2)


def crop_with_pad(img: np.ndarray, box: tuple[int, int, int, int], pad: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad), int(bh * pad)
    h, w = img.shape[:2]
    return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def variant_images(img: np.ndarray, box: tuple[int, int, int, int]) -> dict[str, tuple[np.ndarray, bool]]:
    S = DEFAULT_SIZE
    raw = crop_with_pad(img, box, 0.12)
    tight = crop_with_pad(img, box, 0.0)

    geo = locate_sign(img, prior_box=box)
    seg_raw_img = warp_sign(img, geo["quad"], size=S, fill=0.82) if geo is not None else None
    found = seg_raw_img is not None

    def resize(x: np.ndarray) -> np.ndarray:
        return cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA) if x.size else np.zeros((S, S, 3), np.uint8)

    fallback = resize(raw) if raw.size else np.zeros((S, S, 3), np.uint8)
    seg_raw = resize(seg_raw_img) if found else fallback
    from app.services.sign_segmentation import enhance_sign

    return {
        "raw": (resize(raw) if raw.size else fallback, True),
        "tight": (resize(tight) if tight.size else fallback, True),
        "seg": (seg_raw, found),
        "seg_light": (enhance_sign(seg_raw, "light") if found else fallback, found),
        "seg_bal": (enhance_sign(seg_raw, "balanced") if found else fallback, found),
        "seg_strong": (enhance_sign(seg_raw, "strong") if found else fallback, found),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--max-boxes", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best_cls257.pt"))
    parser.add_argument("--out", default=str(PROJECT / "preprocessing_output" / "crop_enhance_eval.json"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    names = load_names()
    model = YOLO(str(args.model))
    cls_names = {int(k): str(v) for k, v in dict(model.names).items()}
    valid_codes = set(cls_names.values())
    print(f"[INFO] classifier {len(cls_names)} lớp · dataset {len(names)} lớp")

    img_dir = OFFICIAL / args.split / "images"
    lbl_dir = OFFICIAL / args.split / "labels"
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    rng.shuffle(images)

    # (variant, jitter_level) -> list[(image, truth_code)]
    samples: dict[tuple[str, float], list[tuple[np.ndarray, str]]] = defaultdict(list)
    seg_stats = {"boxes": 0, "found": 0, "iou_sum": 0.0, "shape": Counter()}
    used_images = 0

    def iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        ub = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1, ua + ub - inter)

    total_boxes = 0
    for p in images:
        if used_images >= args.max_images or total_boxes >= args.max_boxes:
            break
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = read_labels(lbl_dir / (p.stem + ".txt"), w, h)
        if not boxes:
            continue
        used_images += 1
        for cls_id, x1, y1, x2, y2 in boxes:
            if total_boxes >= args.max_boxes:
                break
            if cls_id >= len(names):
                continue
            code = resolve_class(names[cls_id], cls_id)["code"]
            if code not in valid_codes:
                continue
            box = (x1, y1, x2, y2)

            geo = locate_sign(img, prior_box=box)
            seg_stats["boxes"] += 1
            if geo is not None:
                seg_stats["found"] += 1
                seg_stats["iou_sum"] += iou(geo["bbox"], box)
                seg_stats["shape"][geo["shape"]] += 1

            for level in (0.0, 0.10, 0.20):
                jb = box if level == 0 else jitter_box(box, w, h, rng, level)
                if jb[2] - jb[0] < 12 or jb[3] - jb[1] < 12:
                    jb = box
                for name, (arr, found) in variant_images(img, jb).items():
                    samples[(name, level)].append((arr, code, found))
            total_boxes += 1

    print(f"[INFO] {used_images} ảnh · {total_boxes} box · biển tìm được "
          f"{seg_stats['found']}/{seg_stats['boxes']} "
          f"({100.0 * seg_stats['found'] / max(1, seg_stats['boxes']):.1f}%)")

    results: dict[str, dict] = {}
    for (name, level), items in sorted(samples.items()):
        correct = top5 = 0
        found_correct = found_n = 0
        batch_size = 64
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            arrs = [x[0] for x in chunk]
            res = model.predict(source=arrs, imgsz=DEFAULT_SIZE, batch=batch_size, verbose=False)
            for r, (_, truth, found) in zip(res, chunk):
                probs = r.probs
                top = [cls_names[int(i)] for i in probs.top5]
                if top and top[0] == truth:
                    correct += 1
                    if found:
                        found_correct += 1
                if found:
                    found_n += 1
                if truth in top:
                    top5 += 1
        n = max(1, len(items))
        results[f"{name}@jitter{level:.2f}"] = {
            "variant": name,
            "jitter": level,
            "n": len(items),
            "top1": round(correct / n, 4),
            "top5": round(top5 / n, 4),
            "found_n": found_n,
            "top1_on_found": round(found_correct / max(1, found_n), 4),
        }
        print(f"  {name:<10} jitter {level:.2f}: top1 {correct / n:.3f}  top5 {top5 / n:.3f}"
              f"  | found {found_n}/{len(items)} top1 {found_correct / max(1, found_n):.3f}")

    payload = {
        "split": args.split,
        "images": used_images,
        "boxes": total_boxes,
        "segmentation": {
            "found_rate": round(seg_stats["found"] / max(1, seg_stats["boxes"]), 4),
            "mean_bbox_iou_vs_gt": round(seg_stats["iou_sum"] / max(1, seg_stats["found"]), 4),
            "shapes": dict(seg_stats["shape"]),
        },
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] {args.out}")


if __name__ == "__main__":
    main()
