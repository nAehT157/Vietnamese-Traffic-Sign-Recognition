"""Audit class support, duplicates, near-duplicates and box conflicts.

Outputs review_v2 reports only; never modifies images/labels/splits.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.build_clean_ext_dataset import _dhash, _image_size, _md5, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for  # noqa: E402

OFFICIAL = PROJECT / "preprocessing_output" / "official82"
OUT = PROJECT / "preprocessing_output"
NAMES = yaml.safe_load((OUT / "data_82.yaml").read_text(encoding="utf-8"))["names"]


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, ua + ub - inter)


def _boxes_for(img: Path) -> tuple[list[tuple[int, list[float]]], list[str]]:
    size = _image_size(img)
    if size is None:
        return [], ["unreadable_image"]
    raw, errors = _valid_boxes(_label_for(img), size)
    boxes = []
    for cid, vals in raw:
        cx, cy, bw, bh = (float(v) for v in vals)
        boxes.append((cid, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return boxes, [e.get("reason", "") for e in errors]


def _split_stats(split: str, image_paths: list[Path] | None = None) -> dict:
    img_dir = OFFICIAL / split / "images"
    images = image_paths if image_paths is not None else sorted(p for p in img_dir.glob("*") if p.is_file())
    counts: Counter[int] = Counter()
    md5s: dict[str, list[str]] = defaultdict(list)
    hashes: list[tuple[str, str, int]] = []
    invalid = []
    box_sets: dict[str, list[tuple[int, list[float]]]] = {}
    for img in images:
        boxes, errors = _boxes_for(img)
        if errors:
            invalid.append({"image": str(img), "errors": errors[:4]})
        for cid, _box in boxes:
            counts[cid] += 1
        md5 = _md5(img)
        md5s[md5].append(str(img))
        h = _dhash(img)
        if h is not None:
            hashes.append((str(img), md5, h))
        box_sets[str(img)] = boxes
    return {
        "images": len(images),
        "labels": len(images) - len(invalid),
        "boxes": int(sum(counts.values())),
        "classes_with_support": len(counts),
        "support": {NAMES[c]: n for c, n in sorted(counts.items())},
        "support_full": {NAMES[c]: int(counts.get(c, 0)) for c in range(len(NAMES))},
        "duplicate_md5_groups": sum(1 for v in md5s.values() if len(v) > 1),
        "duplicate_md5_images": sum(len(v) - 1 for v in md5s.values() if len(v) > 1),
        "invalid_labels": invalid,
        "_md5s": md5s,
        "_hashes": hashes,
        "_box_sets": box_sets,
    }


def _conflicts(md5s: dict[str, list[str]], box_sets: dict[str, list[tuple[int, list[float]]]]) -> dict:
    class_conflict = 0
    same_class_conflict = 0
    samples = []
    for md5, files in md5s.items():
        if len(files) < 2:
            continue
        class_sets = [set(cid for cid, _ in box_sets.get(f, [])) for f in files]
        if len({tuple(sorted(s)) for s in class_sets}) > 1:
            class_conflict += 1
        same = False
        for cid in set.intersection(*class_sets) if class_sets else set():
            boxes_per_file = [
                [b for c, b in box_sets.get(f, []) if c == cid] for f in files
            ]
            if len({len(b) for b in boxes_per_file}) > 1:
                same = True
                break
            for i in range(len(boxes_per_file[0])):
                for j in range(1, len(boxes_per_file)):
                    if _iou(boxes_per_file[0][i], boxes_per_file[j][i]) < 0.5:
                        same = True
                        break
                if same:
                    break
            if same:
                break
        if same:
            same_class_conflict += 1
        if (class_conflict or same) and len(samples) < 10:
            samples.append({"md5": md5, "files": files})
    return {
        "class_conflict_groups": class_conflict,
        "same_class_box_conflict_groups": same_class_conflict,
        "samples": samples,
    }


def _near_duplicates(splits: dict[str, dict]) -> dict:
    out = {}
    keys = list(splits)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            count = 0
            for _pa, _ma, ha in splits[a]["_hashes"]:
                for _pb, _mb, hb in splits[b]["_hashes"]:
                    if ha != hb and (ha ^ hb).bit_count() <= 6:
                        count += 1
            out[f"{a}-{b}"] = count
    return out


def main() -> None:
    official = {}
    for split in ("train", "val", "test"):
        official[split] = _split_stats(split)
    clean_train_paths = [
        Path(line.strip()) for line in (OUT / "clean_ext_train_verified.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_train = _split_stats("train", clean_train_paths)
    clean_val = official["val"]
    clean_test = official["test"]

    # Cross-split conflicts use all official splits.
    all_md5: dict[str, list[str]] = defaultdict(list)
    all_boxes: dict[str, list[tuple[int, list[float]]]] = {}
    for split in ("train", "val", "test"):
        for md5, files in official[split]["_md5s"].items():
            all_md5[md5].extend(files)
        all_boxes.update(official[split]["_box_sets"])
    cross_conflicts = _conflicts(all_md5, all_boxes)
    near = _near_duplicates(official)

    for split in ("train", "val", "test"):
        for k in ("_md5s", "_hashes", "_box_sets"):
            official[split].pop(k, None)
    for k in ("_md5s", "_hashes", "_box_sets"):
        clean_train.pop(k, None)

    low = sorted(clean_train["support"].items(), key=lambda kv: kv[1])[:20]
    missing_test = sorted(set(NAMES) - set(clean_test["support"]))
    missing_val = sorted(set(NAMES) - set(clean_val["support"]))
    report = {
        "names": NAMES,
        "official82": official,
        "clean_ext_verified": {
            "train": clean_train,
            "val": clean_val,
            "test": clean_test,
            "classes_train": len(clean_train["support"]),
            "classes_val": len(clean_val["support"]),
            "classes_test": len(clean_test["support"]),
        },
        "duplicates": {
            "official_md5_groups": sum(official[s]["duplicate_md5_groups"] for s in official),
            "official_md5_redundant": sum(official[s]["duplicate_md5_images"] for s in official),
            "cross_split_conflicts": cross_conflicts,
            "near_duplicate_pairs": near,
        },
        "missing_classes": {"val": missing_val, "test": missing_test},
        "lowest_support_train": low,
        "recommendations": [
            "Giữ holdout official82 val/test gốc; không tạo ảnh test bằng augmentation.",
            "Bổ sung ảnh thật cho lớp có support thấp và các lớp vắng ở val/test trước khi chia lại.",
            "Chia train/val theo ảnh nguồn/cảnh, không chia theo từng crop augmentation.",
            "Cân bằng lớp bằng lấy mẫu có kiểm soát hoặc trọng số, không lặp ảnh test.",
            "Kiểm tra box cùng class ID trên ảnh trùng trước khi gộp; cách ly nhóm mâu thuẫn.",
        ],
    }
    out_json = OUT / "split_audit_final_review_v2.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Audit split/support — final review_v2",
        "",
        f"- JSON: `{out_json}`",
        "",
        "## Official82",
        "",
        "| Split | Ảnh | Box | Lớp có support | MD5 trùng |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, row in official.items():
        lines.append(
            f"| {split} | {row['images']} | {row['boxes']} | {row['classes_with_support']} | "
            f"{row['duplicate_md5_groups']} |"
        )
    lines += [
        "",
        "## Clean-ext verified",
        "",
        f"- Train: **{clean_train['images']}** ảnh / **{clean_train['boxes']}** box / "
        f"**{clean_train['classes_with_support']}** lớp.",
        f"- Val: **{clean_val['images']}** ảnh / **{clean_val['boxes']}** box / "
        f"**{clean_val['classes_with_support']}** lớp.",
        f"- Test: **{clean_test['images']}** ảnh / **{clean_test['boxes']}** box / "
        f"**{clean_test['classes_with_support']}** lớp.",
        f"- Lớp vắng val ({len(missing_val)}): `{missing_val}`",
        f"- Lớp vắng test ({len(missing_test)}): `{missing_test}`",
        "",
        "## Bảng support đầy đủ 82 lớp",
        "",
        "`0` = không có box trong split đó. Cột train dùng clean-ext verified; val/test dùng official82.",
        "",
        "| # | Lớp | train | val | test |",
        "|---:|---|---:|---:|---:|",
    ]
    for idx, name in enumerate(NAMES):
        lines.append(
            f"| {idx} | {name} | {clean_train['support_full'][name]} | "
            f"{clean_val['support_full'][name]} | {clean_test['support_full'][name]} |"
        )
    lines += [
        "",
        "## Duplicate / conflict",
        "",
        f"- MD5 groups/redundant official: **{report['duplicates']['official_md5_groups']} / "
        f"{report['duplicates']['official_md5_redundant']}**.",
        f"- Class-conflict groups: **{cross_conflicts['class_conflict_groups']}**; "
        f"same-class box-conflict groups: **{cross_conflicts['same_class_box_conflict_groups']}**.",
        f"- Near-duplicate pairs ≤6 bits: `{json.dumps(near, ensure_ascii=False)}`.",
        "",
        "## Ưu tiên bổ sung",
        "",
        f"- Lowest support train: `{low}`.",
        "",
        "## Khuyến nghị",
        "",
        *[f"- {r}" for r in report["recommendations"]],
    ]
    out_md = PROJECT / "docs" / "SPLIT_AUDIT_FINAL_REVIEW_V2.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE]", out_json, "|", out_md)


if __name__ == "__main__":
    main()
