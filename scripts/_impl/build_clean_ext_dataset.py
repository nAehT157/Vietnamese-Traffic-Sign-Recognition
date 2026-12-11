"""Dựng tập train detector sạch mở rộng từ external_train.

Quy tắc chống rò rỉ:
  - Loại toàn bộ stem số <= 3216 (official82 được tách từ dải này).
  - Loại ảnh có dHash gần trùng với bất kỳ ảnh official82 val/test nào.
  - Chỉ giữ ảnh external >3216 có ít nhất 1 box hợp lệ (class 0..81).
  - Cộng thêm toàn bộ official82/train (đã là split train sạch).

Kết quả:
  - preprocessing_output/clean_ext_train.txt
  - preprocessing_output/data_official82_clean_ext.yaml
  - preprocessing_output/clean_ext_report.json
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
EXTERNAL = PROJECT / "dataset" / "external_train" / "dataset"
OFFICIAL = PROJECT / "preprocessing_output" / "official82"
OUT = PROJECT / "preprocessing_output"
MAX_LEAK_STEM = 3216
DHASH_MIN = 6


def _num(stem: str) -> int:
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else 0


def _dhash(path: Path) -> int | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return None
    img = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = np.packbits(img[:, 1:] > img[:, :-1])
    return int.from_bytes(bits.tobytes(), "big")


def _valid_boxes(label_path: Path) -> list[tuple[int, list[str]]]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(parts[0])
        except ValueError:
            continue
        if 0 <= cid <= 81:
            out.append((cid, parts[1:5]))
    return out


def main() -> None:
    names = yaml.safe_load((OUT / "data_82.yaml").read_text(encoding="utf-8"))["names"]

    holdout_paths = []
    for split in ("val", "test"):
        holdout_paths += [p for p in (OFFICIAL / split / "images").glob("*") if p.is_file()]
    holdout_hashes = [h for p in holdout_paths if (h := _dhash(p)) is not None]
    print(f"[HOLDOUT] {len(holdout_paths)} ảnh, {len(holdout_hashes)} dHash", flush=True)

    candidates: list[tuple[Path, Path, str]] = []
    excluded_range = excluded_near = excluded_empty = 0
    for split in ("train", "val"):
        img_dir = EXTERNAL / split / "images"
        lbl_dir = EXTERNAL / split / "labels"
        for img in sorted(img_dir.glob("*")):
            if not img.is_file():
                continue
            stem = img.stem
            if _num(stem) <= MAX_LEAK_STEM:
                excluded_range += 1
                continue
            boxes = _valid_boxes(lbl_dir / f"{stem}.txt")
            if not boxes:
                excluded_empty += 1
                continue
            h = _dhash(img)
            if h is None:
                excluded_empty += 1
                continue
            if any((h ^ hh).bit_count() <= DHASH_MIN for hh in holdout_hashes):
                excluded_near += 1
                continue
            candidates.append((img, lbl_dir / f"{stem}.txt", stem))
    print(
        f"[EXT] giữ {len(candidates)} · loại dải<={MAX_LEAK_STEM}: {excluded_range} · "
        f"gần trùng: {excluded_near} · rỗng/lỗi: {excluded_empty}",
        flush=True,
    )

    official_train = sorted((OFFICIAL / "train" / "images").glob("*"))
    official_train = [p for p in official_train if p.is_file()]
    print(f"[OFFICIAL] +{len(official_train)} ảnh train", flush=True)

    all_images = [p for p, _, _ in candidates] + official_train
    OUT.mkdir(parents=True, exist_ok=True)
    train_list = OUT / "clean_ext_train.txt"
    train_list.write_text("\n".join(str(p.resolve()) for p in all_images) + "\n", encoding="utf-8")

    yaml_path = OUT / "data_official82_clean_ext.yaml"
    payload = {
        "path": str(PROJECT),
        "train": str(train_list.relative_to(PROJECT)).replace("\\", "/"),
        "val": str((OFFICIAL / "val" / "images").relative_to(PROJECT)).replace("\\", "/"),
        "nc": 82,
        "names": names,
    }
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    class_boxes: Counter[int] = Counter()
    for _, lbl, _ in candidates:
        for cid, _ in _valid_boxes(lbl):
            class_boxes[cid] += 1
    for lbl in (OFFICIAL / "train" / "labels").glob("*.txt"):
        for cid, _ in _valid_boxes(lbl):
            class_boxes[cid] += 1

    report = {
        "max_leak_stem": MAX_LEAK_STEM,
        "dhash_min_distance": DHASH_MIN,
        "holdout_images": len(holdout_paths),
        "external_kept": len(candidates),
        "official_train": len(official_train),
        "train_images": len(all_images),
        "train_boxes": int(sum(class_boxes.values())),
        "classes_with_boxes": len(class_boxes),
        "excluded_range": excluded_range,
        "excluded_near_duplicate": excluded_near,
        "excluded_empty": excluded_empty,
        "per_class": {names[c]: n for c, n in sorted(class_boxes.items())},
        "train_list": str(train_list),
        "data_yaml": str(yaml_path),
    }
    (OUT / "clean_ext_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in (
        "external_kept", "official_train", "train_images", "train_boxes",
        "classes_with_boxes", "excluded_range", "excluded_near_duplicate",
        "excluded_empty",
    )}, ensure_ascii=False, indent=2), flush=True)
    print("[DONE]", yaml_path, flush=True)


if __name__ == "__main__":
    main()
