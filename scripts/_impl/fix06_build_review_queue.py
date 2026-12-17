"""Fix 06 manual-review queue: original image, crop, label, split membership.

Covers requested cases (0241, 0602, 1121, Da Lat, 0388-0395) and unresolved
conflict groups from the Fix 04 manifest/template.  Predictions are never
written as ground truth; labels come from source label files / manifest boxes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "backend"))
from app.domain.sign_registry import resolve_class  # noqa: E402


def crop_from_norm_box(img, box, pad_ratio=0.12, min_side=8):
    h, w = img.shape[:2]
    cx, cy, bw, bh = map(float, box)
    x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
    x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
    px, py = int(pad_ratio * (x2 - x1)), int(pad_ratio * (y2 - y1))
    X1, Y1 = max(0, x1 - px), max(0, y1 - py)
    X2, Y2 = min(w, x2 + px), min(h, y2 + py)
    if X2 - X1 < min_side or Y2 - Y1 < min_side:
        return None
    return img[Y1:Y2, X1:X2].copy()


def crop_from_pixel_box(img, box, pad_ratio=0.12, min_side=8):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    px, py = int(pad_ratio * (x2 - x1)), int(pad_ratio * (y2 - y1))
    X1, Y1 = max(0, x1 - px), max(0, y1 - py)
    X2, Y2 = min(w, x2 + px), min(h, y2 + py)
    if X2 - X1 < min_side or Y2 - Y1 < min_side:
        return None
    return img[Y1:Y2, X1:X2].copy()


def decode_label_lines(text: str, names: list[str]):
    codes, boxes = [], []
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        box = [float(v) for v in parts[1:]]
        boxes.append(box)
        raw_name = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        meta = resolve_class(raw_name, cid)
        code = meta.get("code") or raw_name
        codes.append(f"ID{cid}:{code} ({raw_name})")
    return codes, boxes


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    queue_dir = out_dir / "review_queue"
    crop_dir = queue_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((PROJECT / "preprocessing_output/fix_04_mapping_and_clean_split/proposal/clean_split_manifest.json").read_text(encoding="utf-8"))
    template = json.loads((PROJECT / "preprocessing_output/fix_04_mapping_and_clean_split/review_decisions_template.json").read_text(encoding="utf-8"))
    names = [str(x) for x in yaml.safe_load((PROJECT / "preprocessing_output/data_82.yaml").read_text(encoding="utf-8"))["names"]]

    # Map name -> manifest rows, sha -> split membership
    by_name = defaultdict(list)
    by_sha_splits = defaultdict(set)
    for split, sdata in manifest["splits"].items():
        for row in sdata["images_list"]:
            by_name[row["image"]].append({**row, "_split": split})
            by_sha_splits[row["sha256"]].add(split)
    # clean_det_v2 membership by filename (actual deduped splits)
    clean_splits_by_name = defaultdict(list)
    for split in ("train", "val", "test"):
        for p in (PROJECT / "preprocessing_output/clean_det_v2" / split / "images").iterdir():
            if p.is_file():
                clean_splits_by_name[p.name].append(split)

    rows = []

    def add_row(case_type, image, note, source_row=None, label_codes=None, boxes=None):
        row_rec = source_row or {}
        image_path = row_rec.get("path") or ""
        label_path = row_rec.get("label_path") or ""
        # fallback path from clean_det if needed
        if not image_path or not Path(image_path).is_file():
            for split in ("val", "train", "test"):
                cand = PROJECT / "preprocessing_output/clean_det_v2" / split / "images" / image
                if cand.is_file():
                    image_path = str(cand)
                    label_path = str(cand.parent.parent / "labels" / (Path(image).stem + ".txt"))
                    break
        split_memberships = []
        if row_rec.get("sha256"):
            split_memberships = sorted(by_sha_splits.get(row_rec["sha256"], set()))
        codes = label_codes
        box_list = boxes
        if (codes is None or box_list is None) and label_path and Path(label_path).is_file():
            codes, box_list = decode_label_lines(
                Path(label_path).read_text(encoding="utf-8-sig"), names
            )
        crop_paths = []
        if image_path and Path(image_path).is_file() and box_list:
            img = cv2.imread(str(image_path))
            if img is not None:
                for idx, box in enumerate(box_list[:4]):
                    crop = crop_from_norm_box(img, box)
                    if crop is None:
                        continue
                    cp = crop_dir / f"{Path(image).stem}_box{idx}.jpg"
                    cv2.imwrite(str(cp), crop)
                    crop_paths.append(str(cp))
        rows.append({
            "case_type": case_type,
            "image": image,
            "image_path": image_path,
            "label_path": label_path,
            "gt_codes_from_source_labels": codes or [],
            "gt_boxes_norm": box_list or [],
            "crop_paths": crop_paths,
            "split_memberships_fix04": split_memberships,
            "split_memberships_clean_det_v2": sorted(clean_splits_by_name.get(image, [])),
            "sources_fix04": sorted({r.get("source", "") for r in by_name.get(image, [])}),
            "cluster_ids": sorted({r.get("cluster_id") for r in by_name.get(image, []) if r.get("cluster_id")}),
            "gt_autofilled_from_prediction": False,
            "status": "pending_manual_review",
            "note": note,
        })

    # Requested single/small cases
    requested = {
        "0241.jpg": "Nhãn nguồn ID20/P.124c; mặt biển vuông xanh, YOLO+classifier cùng I.409. Cần duyệt GT trước khi kết luận lỗi model.",
        "0602.jpg": "Biển sau lan can, nhãn P.124d; YOLO P.117 + class ID37 (nay CLS-37 review). Cần duyệt che khuất/mã.",
        "1121.jpg": "Bảng chữ camera bị cắt, nhãn ID11/CLS-11 chưa xác nhận; không tự gán QCVN/template.",
    }
    for name, note in requested.items():
        cand_rows = [r for r in by_name.get(name, []) if Path(r.get("path", "")).is_file()]
        add_row("requested_single", name, note, cand_rows[0] if cand_rows else None)
    # Da Lat real_eval image (not part of Fix04 source splits)
    dalat_name = "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG"
    dalat_path = PROJECT / "dataset/real_eval/images" / dalat_name
    dalat_bundle_path = PROJECT / "dataset/real_eval/labels/labels_bundle.json"
    if dalat_path.is_file():
        dalat_codes, dalat_pixel_boxes, dalat_crops = [], [], []
        if dalat_bundle_path.is_file():
            bundle = json.loads(dalat_bundle_path.read_text(encoding="utf-8-sig"))
            entry = (bundle.get("images") or {}).get(dalat_name) or {}
            for lab in entry.get("labels") or []:
                dalat_codes.append(str(lab.get("code") or ""))
                box = lab.get("bbox")
                if box:
                    dalat_pixel_boxes.append(box)
            img = cv2.imread(str(dalat_path))
            if img is not None:
                for idx, box in enumerate(dalat_pixel_boxes):
                    crop = crop_from_pixel_box(img, box)
                    if crop is None:
                        continue
                    cp = crop_dir / f"dalat_box{idx}.jpg"
                    cv2.imwrite(str(cp), crop)
                    dalat_crops.append(str(cp))
        rows.append({
            "case_type": "requested_real_eval_da_lat",
            "image": dalat_name,
            "image_path": str(dalat_path),
            "label_path": str(dalat_bundle_path),
            "gt_codes_from_source_labels": dalat_codes,
            "gt_boxes_pixel": dalat_pixel_boxes,
            "gt_boxes_norm": [],
            "crop_paths": dalat_crops,
            "split_memberships_fix04": ["not_in_clean_split_sources"],
            "split_memberships_clean_det_v2": [],
            "sources_fix04": ["dataset/real_eval"],
            "cluster_ids": [],
            "gt_autofilled_from_prediction": False,
            "status": "pending_manual_review",
            "note": (
                "Ảnh real_eval Đà Lạt; nhãn nguồn ở dataset/real_eval/labels/labels_bundle.json "
                "(R.303 confirmed, nhưng usage_manifest_review_v2 ghi đã dùng cho logic/test nên không phải ca độc lập); "
                "không sửa nguồn; cần duyệt riêng."
            ),
        })
    # Focus cluster 0388-0395 (all eight images present in source/clean splits)
    for idx in range(388, 396):
        name = f"{idx:04d}.jpg"
        cand_rows = [r for r in by_name.get(name, []) if Path(r.get("path", "")).is_file()]
        add_row(
            "focus_0388_0395", name,
            "Ảnh focus hồi quy cũ (0388–0395); kiểm tra nhãn/split, không dùng để chọn ngưỡng mới.",
            cand_rows[0] if cand_rows else None,
        )
    # Conflict groups from manifest (89 groups of identical-SHA images with conflicting labels)
    conflict_rows = []
    split_counts = Counter()
    for group in manifest.get("conflict_groups", []):
        gid = str(group.get("id") or "")
        paths = group.get("images") or []
        label_map = group.get("labels") or {}
        split_set = set()
        path_split_set = set()
        sources = set()
        images_names = []
        crop_paths = []
        label_entries = []
        for p in paths:
            pp = Path(p)
            images_names.append(pp.name)
            for part in pp.parts:
                if part in ("train", "val", "test"):
                    path_split_set.add(part)
            for r in by_name.get(pp.name, []):
                if not group.get("sha256") or r.get("sha256") == group.get("sha256"):
                    split_set.add(r.get("_split"))
                    sources.add(r.get("source"))
            raw_label = str(label_map.get(p) or label_map.get(str(p)) or "")
            codes, boxes = decode_label_lines(raw_label, names)
            entry_crops = []
            if pp.is_file() and boxes:
                img = cv2.imread(str(pp))
                if img is not None:
                    for idx, box in enumerate(boxes[:4]):
                        crop = crop_from_norm_box(img, box)
                        if crop is None:
                            continue
                        cp = crop_dir / f"conflict_{gid}_{pp.stem}_box{idx}.jpg"
                        cv2.imwrite(str(cp), crop)
                        entry_crops.append(str(cp))
                        crop_paths.append(str(cp))
            label_entries.append({
                "path": str(p),
                "image": pp.name,
                "raw_label": raw_label,
                "source_label_codes": codes,
                "crop_paths": entry_crops,
            })
        conflict_rows.append({
            "case_type": "conflict_group",
            "group_id": gid,
            "images": sorted(set(images_names)),
            "original_paths": [str(p) for p in paths],
            "labels": label_map,
            "label_entries": label_entries,
            "crop_paths": crop_paths,
            "split_memberships_fix04": sorted(s for s in split_set if s),
            "split_memberships_from_source_paths": sorted(path_split_set),
            "sources_fix04": sorted(s for s in sources if s),
            "status": "pending_manual_review",
            "note": "Nhóm trùng SHA256 khác nhãn, bị loại khỏi clean split; không tự lấy prediction làm GT.",
        })
        split_counts["+".join(sorted(path_split_set)) or "unknown"] += 1
    conflict_rows.sort(key=lambda r: r["group_id"])
    payload = {
        "schema": "fix06-review-queue-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "requested_items": rows,
        "conflict_groups": conflict_rows,
        "summary": {
            "requested_count": len(rows),
            "conflict_groups_count": len(conflict_rows),
            "conflict_group_source_split_counts": dict(sorted(split_counts.items())),
            "source_template_pending_count": sum(1 for it in template.get("items", []) if "pending" in str(it.get("status"))),
            "note": "Predictions are never used as GT; original images/labels untouched.",
        },
    }
    (queue_dir / "review_queue_fix06.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (queue_dir / "review_queue_fix06.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "case_type", "image_or_group", "split_memberships_fix04", "split_memberships_from_source_paths",
            "clean_det_v2_splits", "sources_fix04", "cluster_ids", "gt_codes_or_images", "crop_paths", "note",
        ])
        for r in rows:
            w.writerow([
                r["case_type"], r["image"], ";".join(r["split_memberships_fix04"]), "",
                ";".join(r["split_memberships_clean_det_v2"]), ";".join(r["sources_fix04"]),
                ";".join(r["cluster_ids"]), " | ".join(r["gt_codes_from_source_labels"]),
                " | ".join(r["crop_paths"]), r["note"],
            ])
        for r in conflict_rows:
            label_summary = " | ".join(
                f"{e['image']}: " + ", ".join(e["source_label_codes"])
                for e in r["label_entries"]
            )
            w.writerow([
                "conflict_group", r["group_id"], ";".join(r["split_memberships_fix04"]),
                ";".join(r["split_memberships_from_source_paths"]), "",
                ";".join(r["sources_fix04"]), "", label_summary,
                " | ".join(r["crop_paths"]), r["note"],
            ])
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
