"""Audit dataset integrity without modifying images, labels or checkpoints.

Outputs:
    preprocessing_output/dataset_audit_task.json
    docs/DATASET_AUDIT_TASK.md
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.build_clean_ext_dataset import (  # noqa: E402
    OFFICIAL,
    _dhash,
    _image_size,
    _md5,
    _valid_boxes,
)
from scripts._impl.real_eval_common import IMAGES_DIR, LABELS_DIR, list_images, load_labels  # noqa: E402

EXTERNAL = PROJECT / "dataset" / "external_train" / "dataset"
OUT = PROJECT / "preprocessing_output"
QCVN_CLS = OUT / "qcvn257_cls"


def _box_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def audit_external() -> dict:
    names = yaml.safe_load((OUT / "data_82.yaml").read_text(encoding="utf-8"))["names"]
    report: dict = {"splits": {}, "issues": [], "duplicates": {}, "class_counts": {}}
    md5_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    md5_labels: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    md5_classes: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    dhash_map: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    all_counts: Counter[int] = Counter()
    small_boxes = 0
    total_boxes = 0
    for split in ("train", "val", "test"):
        img_dir = EXTERNAL / split / "images"
        lbl_dir = EXTERNAL / split / "labels"
        images = [p for p in img_dir.glob("*") if p.is_file()]
        labels = [p for p in lbl_dir.glob("*.txt") if p.is_file()]
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        missing_labels = sorted(image_stems - label_stems)
        missing_images = sorted(label_stems - image_stems)
        corrupt = []
        invalid_files = []
        split_counts: Counter[int] = Counter()
        for img in images:
            size = _image_size(img)
            if size is None:
                corrupt.append(img.name)
                continue
            boxes, errors = _valid_boxes(lbl_dir / f"{img.stem}.txt", size)
            if errors:
                invalid_files.append({
                    "label": f"{img.stem}.txt",
                    "errors": errors[:6],
                })
            for cid, _ in boxes:
                split_counts[cid] += 1
                all_counts[cid] += 1
                total_boxes += 1
            w, h = size
            for _cid, cx, cy, bw, bh in [
                (cid, *[float(v) for v in vals]) for cid, vals in boxes
            ]:
                if (bw * w) * (bh * h) < 0.001 * w * h:
                    small_boxes += 1
            md5 = _md5(img)
            md5_map[md5].append((split, img.name))
            md5_labels[md5].add(tuple(
                (cid, *[round(float(v), 4) for v in vals]) for cid, vals in boxes
            ))
            md5_classes[md5].add(tuple(sorted(cid for cid, _vals in boxes)))
            hsh = _dhash(img)
            if hsh is not None:
                dhash_map[split].append((img.name, md5, hsh))
        report["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "missing_labels": len(missing_labels),
            "missing_label_samples": missing_labels[:10],
            "missing_images": len(missing_images),
            "missing_image_samples": missing_images[:10],
            "corrupt_images": len(corrupt),
            "corrupt_samples": corrupt[:10],
            "invalid_label_files": len(invalid_files),
            "invalid_samples": invalid_files[:6],
            "boxes": int(sum(split_counts.values())),
        }
        report["class_counts"][split] = {names[c]: n for c, n in sorted(split_counts.items())}

    duplicate_groups = {h: rows for h, rows in md5_map.items() if len(rows) > 1}
    cross_split = defaultdict(list)
    for h, rows in duplicate_groups.items():
        splits = {r[0] for r in rows}
        if len(splits) > 1:
            cross_split["-".join(sorted(splits))].append({"md5": h, "files": rows})
    report["duplicates"] = {
        "groups": len(duplicate_groups),
        "duplicate_images": sum(len(v) - 1 for v in duplicate_groups.values()),
        "label_conflicts": sum(1 for h in duplicate_groups if len(md5_labels.get(h, set())) > 1),
        "class_conflicts": sum(1 for h in duplicate_groups if len(md5_classes.get(h, set())) > 1),
        "cross_split": {k: {"groups": len(v), "samples": v[:3]} for k, v in cross_split.items()},
    }
    # dHash near duplicates across splits only (<=6 bits).
    near = Counter()
    near_samples = []
    split_items = list(dhash_map.items())
    for i, (sa, rows_a) in enumerate(split_items):
        for sb, rows_b in split_items[i + 1:]:
            for name_a, md5_a, ha in rows_a:
                for name_b, md5_b, hb in rows_b:
                    if md5_a == md5_b:
                        continue
                    if (ha ^ hb).bit_count() <= 6:
                        key = "-".join(sorted((sa, sb)))
                        near[key] += 1
                        if len(near_samples) < 20:
                            near_samples.append({"a": [sa, name_a], "b": [sb, name_b]})
    report["near_duplicates_cross_split"] = dict(near)
    report["near_duplicate_samples"] = near_samples
    report["total_boxes"] = total_boxes
    report["classes_with_boxes"] = len(all_counts)
    counts = sorted(all_counts.values())
    report["class_boxes"] = {
        "min": counts[0] if counts else 0,
        "max": counts[-1] if counts else 0,
        "small_boxes_lt_0.1pct": small_boxes,
        "per_class": {names[c]: n for c, n in sorted(all_counts.items())},
    }
    sample = EXTERNAL / "train" / "labels" / "8380.txt"
    if sample.exists():
        lines = sample.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 4:
            parts = lines[3].split()
            report["known_extra_field"] = {
                "file": str(sample),
                "line": 4,
                "fields": len(parts),
                "text": lines[3],
            }
    return report


def audit_clean_ext() -> dict:
    path = OUT / "clean_ext_train.txt"
    out: dict = {"file": str(path)}
    if not path.exists():
        return {**out, "exists": False}
    paths = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = [p for p in paths if p.exists()]
    hashes = Counter()
    hash_to_paths = defaultdict(list)
    for p in existing:
        h = _md5(p)
        hashes[h] += 1
        hash_to_paths[h].append(str(p))
    holdout_md5 = set()
    for split in ("val", "test"):
        for p in (OFFICIAL / split / "images").glob("*"):
            if p.is_file():
                holdout_md5.add(_md5(p))
    overlap = [h for h in hashes if h in holdout_md5]
    out.update({
        "exists": True,
        "paths": len(paths),
        "missing_paths": len(paths) - len(existing),
        "unique_md5": len(hashes),
        "duplicate_paths": len(existing) - len(hashes),
        "largest_duplicate_groups": [
            {"count": c, "samples": hash_to_paths[h][:4]}
            for h, c in hashes.most_common(5) if c > 1
        ],
        "official_val_test_md5_overlap": len(overlap),
    })
    verified_report = OUT / "clean_ext_report_verified.json"
    if verified_report.exists():
        payload = json.loads(verified_report.read_text(encoding="utf-8"))
        counts = sorted(payload.get("per_class", {}).values())
        out["verified_report"] = {
            "train_images": payload.get("train_images"),
            "train_boxes": payload.get("train_boxes"),
            "min_class_boxes": counts[0] if counts else 0,
            "max_class_boxes": counts[-1] if counts else 0,
            "quarantine_samples": payload.get("quarantine_samples"),
        }
    return out


def audit_qcvn257() -> dict:
    names = yaml.safe_load((OUT / "data_82.yaml").read_text(encoding="utf-8"))["names"]
    report: dict = {"splits": {}, "known_codes": []}
    for split in ("train", "val"):
        root = QCVN_CLS / split
        dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        real = Counter()
        total_real = total_files = 0
        for d in dirs:
            for f in d.glob("*_r*.jpg"):
                if "_r" in f.stem and not f.stem.startswith("bg_"):
                    real[d.name] += 1
                    total_real += 1
            total_files += sum(1 for _ in d.glob("*"))
        report["splits"][split] = {
            "class_dirs": len(dirs),
            "files": total_files,
            "real_crops": total_real,
            "classes_with_real": len(real),
            "real_per_class": dict(sorted(real.items())),
        }
    low = sorted(report["splits"]["train"]["real_per_class"].items(), key=lambda kv: kv[1])
    report["lowest_real_train"] = low[:20]
    key_codes = ("R.122", "P.125", "DP.133", "R.303", "W.245a", "W.202b", "P.106a", "W.211a")
    report["key_codes_real_train"] = {c: report["splits"]["train"]["real_per_class"].get(c, 0) for c in key_codes}
    report["key_codes_real_val"] = {c: report["splits"]["val"]["real_per_class"].get(c, 0) for c in key_codes}
    return report


def audit_real_eval() -> dict:
    images = list_images(IMAGES_DIR)
    labels = load_labels(LABELS_DIR)
    confirmed = {n: l for n, l in labels.items() if l.get("confirmed")}
    boxes = sum(len(l.get("labels", [])) for l in confirmed.values())
    seen = [n for n, l in labels.items() if l.get("seen")]
    missing = [p.name for p in images if p.name not in labels]
    unconfirmed = [n for n in labels if n not in confirmed]
    r303 = confirmed.get("Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG")
    r303_label = r303["labels"][0]["bbox"] if r303 and r303.get("labels") else None
    return {
        "images": len(images),
        "labels_files": len(labels),
        "confirmed_images": len(confirmed),
        "confirmed_boxes": boxes,
        "seen_images": len(seen),
        "seen_names": seen,
        "unconfirmed_images": len(unconfirmed),
        "missing_label_images": len(missing),
        "missing_label_samples": missing[:10],
        "r303_gt_bbox": r303_label,
        "notes": [
            "R.303 GT [92,100,132,140] is wider/offset than the visible sign face; keep as review item, do not auto-replace with a prediction.",
            "Right-hand blue direction board in the R.303 image is not labelled; keep old labels and add it only after human review.",
            "15/21 images have no confirmed labels; overlays/proposals are not ground truth.",
        ],
    }


def main() -> None:
    report = {
        "external_train": audit_external(),
        "clean_ext": audit_clean_ext(),
        "qcvn257_cls": audit_qcvn257(),
        "real_eval": audit_real_eval(),
    }
    out_json = OUT / "dataset_audit_task.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    ext = report["external_train"]
    ce = report["clean_ext"]
    qc = report["qcvn257_cls"]
    rev = report["real_eval"]
    lines = [
        "# Dataset audit — reproducible report",
        "",
        f"- JSON: `{out_json}`",
        "",
        "## 1. external_train labels",
        "",
        "| Split | Images | Labels | Missing labels | Corrupt | Invalid label files | Boxes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, row in ext["splits"].items():
        lines.append(
            f"| {split} | {row['images']} | {row['labels']} | {row['missing_labels']} | "
            f"{row['corrupt_images']} | {row['invalid_label_files']} | {row['boxes']} |"
        )
    known = ext.get("known_extra_field")
    if known:
        lines += [
            "",
            f"- Known invalid sample: `{known['file']}` line {known['line']} has "
            f"**{known['fields']} fields**: `{known['text']}`. It is quarantined whole; "
            "the builder never truncates extra columns or drops only the bad box.",
        ]
    lines += [
        f"- Classes with boxes: **{ext['classes_with_boxes']}**, box count min/max = "
        f"**{ext['class_boxes']['min']} / {ext['class_boxes']['max']}**.",
        f"- Boxes smaller than 0.1% image area: **{ext['class_boxes']['small_boxes_lt_0.1pct']}**.",
        f"- Byte-duplicate groups: **{ext['duplicates']['groups']}** "
        f"({ext['duplicates']['duplicate_images']} redundant images), "
        f"label-conflict groups: **{ext['duplicates'].get('label_conflicts', 0)}** "
        f"(semantic class conflicts: **{ext['duplicates'].get('class_conflicts', 0)}**).",
        f"- Cross-split duplicate groups: `{json.dumps({k: v['groups'] for k, v in ext['duplicates']['cross_split'].items()}, ensure_ascii=False)}`.",
        f"- Cross-split dHash near-duplicates (≤6 bits): `{json.dumps(ext['near_duplicates_cross_split'], ensure_ascii=False)}`.",
        "",
        "## 2. clean_ext_train.txt",
        "",
        f"- Paths: **{ce.get('paths', 0)}**, missing: **{ce.get('missing_paths', 0)}**, "
        f"unique MD5: **{ce.get('unique_md5', 0)}**, duplicate paths: **{ce.get('duplicate_paths', 0)}**.",
        f"- MD5 overlap with official82 val/test: **{ce.get('official_val_test_md5_overlap', 0)}**.",
        f"- Verified rebuild: **{ce.get('verified_report', {}).get('train_images', 0)}** images / "
        f"**{ce.get('verified_report', {}).get('train_boxes', 0)}** boxes, "
        f"class box min/max = **{ce.get('verified_report', {}).get('min_class_boxes', 0)} / "
        f"{ce.get('verified_report', {}).get('max_class_boxes', 0)}**, "
        f"quarantined **{ce.get('verified_report', {}).get('quarantine_samples', 0)}** samples.",
        "",
        "## 3. qcvn257_cls",
        "",
        "| Split | Class dirs | Files | Real crops (`*_r*`) | Classes with real |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, row in qc["splits"].items():
        lines.append(
            f"| {split} | {row['class_dirs']} | {row['files']} | {row['real_crops']} | {row['classes_with_real']} |"
        )
    lines += [
        "",
        f"- Key codes real train: `{json.dumps(qc['key_codes_real_train'], ensure_ascii=False)}`.",
        f"- Key codes real val: `{json.dumps(qc['key_codes_real_val'], ensure_ascii=False)}`.",
        f"- Lowest real train classes: `{json.dumps(qc['lowest_real_train'], ensure_ascii=False)}`.",
        "",
        "**Ưu tiên bổ sung ảnh thật (trước augmentation, tách theo ảnh nguồn):**",
        "",
        "1. STOP nghiêng / R.122 (0 crop real train và val).",
        "2. P.125 / DP.133 (P.125 có 70 train nhưng 0 val; DP.133 = 0).",
        "3. R.303 nền cây (86 train / 14 val; vẫn cần thêm ca nền phức tạp).",
        "4. W.211a (2 train / 0 val), P.110a/P.111a/P.112 (1 crop train mỗi lớp).",
        "5. Biển nhỏ, cụm nhiều biển, bảng chỉ hướng xanh lá/xanh dương thật.",
        "",
        "## 4. real_eval",
        "",
        f"- Images: **{rev['images']}**, label files: **{rev['labels_files']}**, "
        f"confirmed: **{rev['confirmed_images']}** / **{rev['confirmed_boxes']}** boxes, "
        f"seen: **{rev['seen_images']}**, no labels: **{rev['missing_label_images']}**.",
        f"- R.303 GT bbox: `{rev['r303_gt_bbox']}`.",
        "",
        "### Review notes",
        "",
    ]
    lines += [f"- {note}" for note in rev["notes"]]
    lines += [
        "",
        "## 5. Limitations",
        "",
        "- This audit does not modify images, labels, reports or checkpoints.",
        "- Missing labels in real_eval are not predictions; do not convert proposals to GT automatically.",
        "- Absolute real_eval scores are from a hard-case pilot (6 confirmed images), not a random sample.",
    ]
    out_md = PROJECT / "docs" / "DATASET_AUDIT_TASK.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE]", out_json, "|", out_md)


if __name__ == "__main__":
    main()
