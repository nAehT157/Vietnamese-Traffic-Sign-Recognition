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

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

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


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return None


def _valid_boxes(
    label_path: Path,
    image_size: tuple[int, int] | None = None,
) -> tuple[list[tuple[int, list[str]]], list[dict]]:
    """Parse YOLO detect labels strictly.

    Exactly five fields are required.  Extra columns are never guessed or
    truncated: the whole label file is quarantined so a bad box can never be
    silently dropped and turn a sign into background.
    """
    boxes: list[tuple[int, list[str]]] = []
    errors: list[dict] = []
    if not label_path.exists():
        return boxes, [{"line": 0, "reason": "missing_label_file"}]
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        return boxes, [{"line": 0, "reason": f"unreadable_label: {exc}"}]

    width = height = 0
    if image_size is not None:
        width, height = image_size
    tol_x = max(1.0 / width, 0.002) if width else 0.01
    tol_y = max(1.0 / height, 0.002) if height else 0.01

    for lineno, line in enumerate(lines, 1):
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            errors.append({
                "line": lineno,
                "reason": "expected_5_fields",
                "fields": len(parts),
                "text": raw,
            })
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append({"line": lineno, "reason": "non_numeric", "text": raw})
            continue
        if not (0 <= cid <= 81):
            errors.append({"line": lineno, "reason": "class_out_of_range", "class_id": cid})
            continue
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            errors.append({"line": lineno, "reason": "non_finite"})
            continue
        if bw <= 0 or bh <= 0:
            errors.append({"line": lineno, "reason": "non_positive_size"})
            continue
        x1, y1 = cx - bw / 2.0, cy - bh / 2.0
        x2, y2 = cx + bw / 2.0, cy + bh / 2.0
        if (
            x1 < -tol_x or y1 < -tol_y or x2 > 1.0 + tol_x or y2 > 1.0 + tol_y
        ):
            errors.append({
                "line": lineno,
                "reason": "box_outside_image",
                "bbox": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)],
            })
            continue
        boxes.append((cid, parts[1:5]))
    return boxes, errors


def main() -> None:
    names = yaml.safe_load((OUT / "data_82.yaml").read_text(encoding="utf-8"))["names"]

    holdout_paths = []
    for split in ("val", "test"):
        holdout_paths += [p for p in (OFFICIAL / split / "images").glob("*") if p.is_file()]
    holdout_hashes = [h for p in holdout_paths if (h := _dhash(p)) is not None]
    print(f"[HOLDOUT] {len(holdout_paths)} ảnh, {len(holdout_hashes)} dHash", flush=True)

    candidates: list[tuple[Path, Path, str]] = []
    quarantine: list[dict] = []
    raw_candidates: list[dict] = []
    excluded_range = excluded_near = excluded_empty = excluded_duplicate = 0
    excluded_conflict = 0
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
            label_path = lbl_dir / f"{stem}.txt"
            size = _image_size(img)
            if size is None:
                excluded_empty += 1
                quarantine.append({"image": str(img), "reason": "unreadable_image"})
                continue
            boxes, errors = _valid_boxes(label_path, size)
            if errors or not boxes:
                excluded_empty += 1
                quarantine.append({
                    "image": str(img),
                    "label": str(label_path),
                    "reason": "invalid_labels" if errors else "empty_labels",
                    "errors": errors,
                })
                continue
            md5 = _md5(img)
            h = _dhash(img)
            if h is None:
                excluded_empty += 1
                quarantine.append({"image": str(img), "reason": "unreadable_image"})
                continue
            if any((hh ^ h).bit_count() <= DHASH_MIN for hh in holdout_hashes):
                excluded_near += 1
                continue
            raw_candidates.append({
                "image": img,
                "label": label_path,
                "stem": stem,
                "md5": md5,
                "annotation": tuple(sorted(
                    (cid, *(round(float(v), 6) for v in vals)) for cid, vals in boxes
                )),
            })

    # Check duplicate hashes and label conflicts BEFORE deduplicating.  A
    # duplicate group with different classes OR box coordinates is ambiguous.
    groups: dict[str, list[dict]] = {}
    for rec in raw_candidates:
        groups.setdefault(rec["md5"], []).append(rec)
    candidates: list[tuple[Path, Path, str]] = []
    for md5, recs in groups.items():
        annotations = {rec["annotation"] for rec in recs}
        if len(annotations) > 1:
            excluded_conflict += len(recs)
            for rec in recs:
                quarantine.append({
                    "image": str(rec["image"]),
                    "reason": "conflicting_labels_same_md5",
                    "md5": md5,
                    "annotations": sorted(annotations),
                })
            continue
        candidates.append((recs[0]["image"], recs[0]["label"], recs[0]["stem"]))
        for rec in recs[1:]:
            excluded_duplicate += 1
            quarantine.append({
                "image": str(rec["image"]),
                "reason": "duplicate_md5",
                "md5": md5,
            })
    kept_images = {cand[0] for cand in candidates}
    seen_md5 = {rec["md5"] for rec in raw_candidates if rec["image"] in kept_images}
    print(
        f"[EXT] giữ {len(candidates)} · loại dải<={MAX_LEAK_STEM}: {excluded_range} · "
        f"gần trùng: {excluded_near} · trùng MD5: {excluded_duplicate} · "
        f"xung đột nhãn: {excluded_conflict} · rỗng/lỗi: {excluded_empty}",
        flush=True,
    )

    official_train: list[Path] = []
    official_spool = sorted((OFFICIAL / "train" / "images").glob("*"))
    for p in official_spool:
        if not p.is_file():
            continue
        size = _image_size(p)
        boxes, errors = _valid_boxes(OFFICIAL / "train" / "labels" / f"{p.stem}.txt", size)
        if errors or not boxes:
            quarantine.append({
                "image": str(p),
                "label": str(OFFICIAL / "train" / "labels" / f"{p.stem}.txt"),
                "reason": "invalid_official_labels" if errors else "empty_official_labels",
                "errors": errors,
            })
            continue
        md5 = _md5(p)
        if md5 in seen_md5:
            excluded_duplicate += 1
            quarantine.append({"image": str(p), "reason": "duplicate_md5_official", "md5": md5})
            continue
        seen_md5.add(md5)
        official_train.append(p)
    print(f"[OFFICIAL] +{len(official_train)} ảnh train hợp lệ", flush=True)

    all_images = [p for p, _, _ in candidates] + official_train
    OUT.mkdir(parents=True, exist_ok=True)
    train_list = OUT / "clean_ext_train_verified.txt"
    train_list.write_text("\n".join(str(p.resolve()) for p in all_images) + "\n", encoding="utf-8")

    yaml_path = OUT / "data_official82_clean_ext_verified.yaml"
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
        boxes, _errors = _valid_boxes(lbl)
        for cid, _ in boxes:
            class_boxes[cid] += 1
    for p in official_train:
        boxes, _errors = _valid_boxes(
            OFFICIAL / "train" / "labels" / f"{p.stem}.txt"
        )
        for cid, _ in boxes:
            class_boxes[cid] += 1

    quarantine_path = OUT / "clean_ext_quarantine.json"
    quarantine_path.write_text(
        json.dumps(quarantine, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = OUT / "clean_ext_report_verified.json"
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
        "excluded_duplicate_md5": excluded_duplicate,
        "excluded_conflicting_labels": excluded_conflict,
        "excluded_empty_or_invalid": excluded_empty,
        "quarantine_samples": len(quarantine),
        "quarantine_file": str(quarantine_path),
        "per_class": {names[c]: n for c, n in sorted(class_boxes.items())},
        "train_list": str(train_list),
        "data_yaml": str(yaml_path),
        "note": (
            "Bản verified chỉ dùng file nhãn đúng 5 trường, box hữu hạn/nằm trong ảnh "
            "và loại trùng MD5; file lỗi được cách ly, không cắt bớt box."
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in (
        "external_kept", "official_train", "train_images", "train_boxes",
        "classes_with_boxes", "excluded_range", "excluded_near_duplicate",
        "excluded_duplicate_md5", "excluded_conflicting_labels",
        "excluded_empty_or_invalid", "quarantine_samples",
    )}, ensure_ascii=False, indent=2), flush=True)
    print("[DONE]", yaml_path, "|", report_path, "|", quarantine_path, flush=True)


if __name__ == "__main__":
    main()
