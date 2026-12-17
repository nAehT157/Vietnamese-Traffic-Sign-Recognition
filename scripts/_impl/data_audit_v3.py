"""Raw-data audit for VN-TSR data cleaning v3 (read-only).

Scans the six main source folders
  dataset/external_train/dataset/{train,val,test}
  preprocessing_output/official82/{train,val,test}
plus auxiliary folders dataset/hard_cases_84 and dataset/real_eval.

Writes only into preprocessing_output/data_cleaning_v3/:
  * raw_data_audit.json
  * raw_data_audit.md

Key measurements
  * corrupt / undecodable / 0-byte images, EXIF orientation != 1
  * real image sizes and letterbox/pillarbox bars detected geometrically by
    ``detect_letterbox_content`` (no hardcoded 140 px, never crops real night
    photos)
  * boxes inside / touching / outside content_bbox, including boxes on
    letterboxed images
  * strict label validation: field count, NaN/Inf, class id 0..81, bounds
    outside [0,1], internal duplicate boxes IoU >= 0.80
  * box-size bins (<6, 6-<8, 8-<12, 12-<20, 20-<30, >=30 px) and aspect bins
  * blank/background image ratio per source
  * traffic-light ID 54/55 and unconfirmed ID 11/31/37 counts
  * SHA256 duplicate groups with conflicting labels (89 groups on raw data)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.data_cleaning_common import (  # noqa: E402
    IMG_EXTS,
    box_iou,
    detect_letterbox_content,
    iter_images,
    load_class_names,
    sha256_file,
)

DEFAULT_OUT = PROJECT / "preprocessing_output" / "data_cleaning_v3"
MAIN_SOURCE_SPECS: list[tuple[str, Path, Path]] = [
    (
        "external_train/train",
        PROJECT / "dataset" / "external_train" / "dataset" / "train" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "train" / "labels",
    ),
    (
        "external_train/val",
        PROJECT / "dataset" / "external_train" / "dataset" / "val" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "val" / "labels",
    ),
    (
        "external_train/test",
        PROJECT / "dataset" / "external_train" / "dataset" / "test" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "test" / "labels",
    ),
    (
        "official82/train",
        PROJECT / "preprocessing_output" / "official82" / "train" / "images",
        PROJECT / "preprocessing_output" / "official82" / "train" / "labels",
    ),
    (
        "official82/val",
        PROJECT / "preprocessing_output" / "official82" / "val" / "images",
        PROJECT / "preprocessing_output" / "official82" / "val" / "labels",
    ),
    (
        "official82/test",
        PROJECT / "preprocessing_output" / "official82" / "test" / "images",
        PROJECT / "preprocessing_output" / "official82" / "test" / "labels",
    ),
]

SIZE_BINS = (
    ("<6", 0.0, 6.0),
    ("6-<8", 6.0, 8.0),
    ("8-<12", 8.0, 12.0),
    ("12-<20", 12.0, 20.0),
    ("20-<30", 20.0, 30.0),
    (">=30", 30.0, float("inf")),
)
ASPECT_BINS = (
    ("<0.25", 0.0, 0.25),
    ("0.25-<0.5", 0.25, 0.5),
    ("0.5-<0.8", 0.5, 0.8),
    ("0.8-<1.25", 0.8, 1.25),
    ("1.25-<2", 1.25, 2.0),
    ("2-<4", 2.0, 4.0),
    (">=4", 4.0, float("inf")),
)
CONTENT_TOL_PX = 1.0


def _size_bin(short_side: float) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= short_side < hi:
            return name
    return ">=30"


def _aspect_bin(aspect: float) -> str:
    for name, lo, hi in ASPECT_BINS:
        if lo <= aspect < hi:
            return name
    return ">=4"


def _read_exif_orientation(path: Path) -> int:
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get(274, 1) if exif else 1
            return int(value or 1)
    except Exception:
        return 1


def _parse_label_for_audit(
    label_path: Path,
    image_width: int,
    image_height: int,
    content_bbox: list[int],
) -> dict[str, Any]:
    """Parse YOLO label with detailed error accounting (never guesses)."""
    out: dict[str, Any] = {
        "exists": label_path.exists(),
        "lines": 0,
        "boxes": [],
        "errors": [],
        "boxes_outside_0_1": 0,
        "max_bound_overshoot_px": 0.0,
        "internal_dup_pairs_iou80": 0,
        "missing_label": False,
    }
    if not label_path.exists():
        out["missing_label"] = True
        return out
    try:
        text = label_path.read_text(encoding="utf-8")
    except Exception as exc:
        out["errors"].append({"line": 0, "reason": f"unreadable_label: {exc}"})
        return out
    x0, y0, cw, ch = content_bbox
    for lineno, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw:
            continue
        out["lines"] += 1
        parts = raw.split()
        if len(parts) != 5:
            out["errors"].append(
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
            out["errors"].append({"line": lineno, "reason": "non_numeric", "text": raw})
            continue
        if not (0 <= cid <= 81):
            out["errors"].append(
                {"line": lineno, "reason": "class_out_of_range", "class_id": cid, "text": raw}
            )
            continue
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            out["errors"].append({"line": lineno, "reason": "non_finite", "text": raw})
            continue
        if bw <= 0 or bh <= 0:
            out["errors"].append({"line": lineno, "reason": "non_positive_size", "text": raw})
            continue
        x1 = (cx - bw / 2.0) * image_width
        y1 = (cy - bh / 2.0) * image_height
        x2 = (cx + bw / 2.0) * image_width
        y2 = (cy + bh / 2.0) * image_height
        nx1, ny1 = cx - bw / 2.0, cy - bh / 2.0
        nx2, ny2 = cx + bw / 2.0, cy + bh / 2.0
        if nx1 < -1e-9 or ny1 < -1e-9 or nx2 > 1.0 + 1e-9 or ny2 > 1.0 + 1e-9:
            out["boxes_outside_0_1"] += 1
            overshoot = max(-nx1, -ny1, nx2 - 1.0, ny2 - 1.0, 0.0)
            out["max_bound_overshoot_px"] = max(
                out["max_bound_overshoot_px"],
                overshoot * max(image_width, image_height),
            )
        w_px, h_px = x2 - x1, y2 - y1
        # Geometry against content_bbox.
        inside = (
            x1 >= x0 - 1e-6
            and y1 >= y0 - 1e-6
            and x2 <= x0 + cw + 1e-6
            and y2 <= y0 + ch + 1e-6
        )
        outside = (
            x1 < x0 - CONTENT_TOL_PX
            or y1 < y0 - CONTENT_TOL_PX
            or x2 > x0 + cw + CONTENT_TOL_PX
            or y2 > y0 + ch + CONTENT_TOL_PX
        )
        touching = bool(
            inside
            and (
                abs(x1 - x0) <= CONTENT_TOL_PX
                or abs(y1 - y0) <= CONTENT_TOL_PX
                or abs(x2 - (x0 + cw)) <= CONTENT_TOL_PX
                or abs(y2 - (y0 + ch)) <= CONTENT_TOL_PX
            )
        )
        out["boxes"].append(
            {
                "class_id": int(cid),
                "cx": float(cx),
                "cy": float(cy),
                "w": float(bw),
                "h": float(bh),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "w_px": float(w_px),
                "h_px": float(h_px),
                "short_side_px": float(min(w_px, h_px)),
                "aspect": float(w_px / h_px) if h_px > 0 else 0.0,
                "inside_content": bool(inside),
                "outside_content": bool(outside),
                "touching_content_edge": touching,
            }
        )
    # Internal duplicate boxes IoU >= 0.80.
    boxes = out["boxes"]
    dup_pairs = 0
    for i in range(len(boxes)):
        a = (boxes[i]["cx"], boxes[i]["cy"], boxes[i]["w"], boxes[i]["h"])
        for j in range(i + 1, len(boxes)):
            b = (boxes[j]["cx"], boxes[j]["cy"], boxes[j]["w"], boxes[j]["h"])
            if box_iou(a, b) >= 0.80:
                dup_pairs += 1
    out["internal_dup_pairs_iou80"] = dup_pairs
    return out


def _scan_main_source(
    name: str,
    image_dir: Path,
    label_dir: Path,
    *,
    max_workers: int = 8,
) -> dict[str, Any]:
    images = iter_images(image_dir, recursive=False)
    image_paths = [p for p in images if p.is_file()]
    label_paths = sorted(p for p in label_dir.iterdir() if p.is_file() and p.suffix == ".txt") if label_dir.is_dir() else []
    image_stems = {p.stem for p in image_paths}
    summary: dict[str, Any] = {
        "name": name,
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "images": len(image_paths),
        "label_files": len(label_paths),
        "orphan_label_files": len([p for p in label_paths if p.stem not in image_stems]),
        "zero_byte_images": 0,
        "corrupt_or_undecodable_images": 0,
        "exif_orientation_counts": {},
        "exif_orientation_non1": 0,
        "image_sizes": {},
        "letterbox": {
            "has_letterbox_images": 0,
            "top_bottom_bar_images": 0,
            "left_right_bar_images": 0,
            "both_top_bottom_and_left_right_images": 0,
            "top_bottom_bar_patterns": {},
            "left_right_bar_patterns": {},
            "bar_geometry_patterns": {},
            "removed_area_fraction_sum": 0.0,
            "mean_removed_area_fraction_all": 0.0,
            "mean_removed_area_fraction_letterboxed": 0.0,
        },
        "missing_label_images": 0,
        "labels": {
            "images_with_label_errors": 0,
            "error_counts": {},
            "error_examples": [],
            "lines_total": 0,
            "boxes_valid": 0,
            "boxes_outside_0_1": 0,
            "max_bound_overshoot_px": 0.0,
            "images_with_internal_duplicate_iou80": 0,
            "internal_dup_pairs_iou80": 0,
        },
        "background_images": 0,
        "background_ratio": 0.0,
        "boxes": {
            "total": 0,
            "short_side_bins": {},
            "aspect_bins": {},
            "aspect_extreme_lt_025": 0,
            "aspect_extreme_ge_4": 0,
            "id_counts": {},
            "id54": 0,
            "id55": 0,
            "id11": 0,
            "id31": 0,
            "id37": 0,
            "in_content": 0,
            "touching_content_edge": 0,
            "outside_content": 0,
            "letterboxed_image_boxes": 0,
            "letterboxed_boxes_in_content": 0,
            "letterboxed_boxes_touching_content_edge": 0,
            "letterboxed_boxes_outside_content": 0,
            "outside_content_examples": [],
        },
        "per_class_boxes": {},
        "per_class_images": {},
    }
    size_bins = Counter()
    aspect_bins = Counter()
    id_counts = Counter()
    per_class_boxes = Counter()
    per_class_images = Counter()
    error_counts = Counter()
    exif_counts = Counter()
    size_counts = Counter()
    tb_patterns = Counter()
    lr_patterns = Counter()
    geom_patterns = Counter()
    outside_examples: list[dict[str, Any]] = []
    error_examples: list[dict[str, Any]] = []

    def _process(path: Path) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "path": str(path),
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "exif": 1,
            "decode_ok": False,
            "width": 0,
            "height": 0,
            "letterbox": None,
            "label": None,
        }
        if rec["size_bytes"] == 0:
            rec["label"] = {"missing_label": True}
            return rec
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            rec["label"] = {"missing_label": True}
            return rec
        h, w = int(img.shape[0]), int(img.shape[1])
        rec["decode_ok"] = True
        rec["width"] = w
        rec["height"] = h
        lb = detect_letterbox_content(img)
        rec["letterbox"] = lb
        rec["exif"] = _read_exif_orientation(path)
        label_path = label_dir / f"{path.stem}.txt"
        rec["label_path"] = str(label_path)
        rec["label"] = _parse_label_for_audit(label_path, w, h, lb["content_bbox"])
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_process, image_paths))

    sha_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["size_bytes"] == 0:
            summary["zero_byte_images"] += 1
        if not rec["decode_ok"]:
            summary["corrupt_or_undecodable_images"] += 1
            continue
        exif_counts[int(rec["exif"])] += 1
        if int(rec["exif"]) != 1:
            summary["exif_orientation_non1"] += 1
        w, h = int(rec["width"]), int(rec["height"])
        size_counts[f"{w}x{h}"] += 1
        lb = rec["letterbox"]
        if lb["has_letterbox"]:
            summary["letterbox"]["has_letterbox_images"] += 1
            summary["letterbox"]["removed_area_fraction_sum"] += float(lb["removed_area_fraction"])
            if lb["has_top_bottom_bars"]:
                summary["letterbox"]["top_bottom_bar_images"] += 1
                bars = lb["bars"]
                tb_patterns[f"{bars['top']}/{bars['bottom']}"] += 1
            if lb["has_left_right_bars"]:
                summary["letterbox"]["left_right_bar_images"] += 1
                bars = lb["bars"]
                lr_patterns[f"{bars['left']}/{bars['right']}"] += 1
            if lb["has_top_bottom_bars"] and lb["has_left_right_bars"]:
                summary["letterbox"]["both_top_bottom_and_left_right_images"] += 1
            bars = lb["bars"]
            geom_patterns[
                f"t{bars['top']}_b{bars['bottom']}_l{bars['left']}_r{bars['right']}"
            ] += 1
        label = rec["label"] or {"missing_label": True}
        label_path = Path(rec.get("label_path", str(label_dir / f"{Path(rec['name']).stem}.txt")))
        if label.get("missing_label") or not label_path.exists():
            summary["missing_label_images"] += 1
        labels_summary = summary["labels"]
        labels_summary["lines_total"] += int(label.get("lines", 0))
        if label.get("errors"):
            labels_summary["images_with_label_errors"] += 1
            for err in label["errors"]:
                reason = str(err.get("reason"))
                error_counts[reason] += 1
                if len(error_examples) < 50:
                    error_examples.append(
                        {
                            "image": rec["path"],
                            "label": str(label_path),
                            **err,
                        }
                    )
        labels_summary["boxes_outside_0_1"] += int(label.get("boxes_outside_0_1", 0))
        labels_summary["max_bound_overshoot_px"] = max(
            labels_summary["max_bound_overshoot_px"],
            float(label.get("max_bound_overshoot_px", 0.0)),
        )
        if int(label.get("internal_dup_pairs_iou80", 0)) > 0:
            labels_summary["images_with_internal_duplicate_iou80"] += 1
            labels_summary["internal_dup_pairs_iou80"] += int(
                label.get("internal_dup_pairs_iou80", 0)
            )
        boxes = label.get("boxes", [])
        if len(boxes) == 0:
            summary["background_images"] += 1
        labels_summary["boxes_valid"] += len(boxes)
        summary["boxes"]["total"] += len(boxes)
        is_letterboxed = bool(lb["has_letterbox"])
        for b in boxes:
            cid = int(b["class_id"])
            id_counts[cid] += 1
            per_class_boxes[cid] += 1
            cl_image_key = (int(cid),)
            size_bins[_size_bin(float(b["short_side_px"]))] += 1
            aspect_bins[_aspect_bin(float(b["aspect"]))] += 1
            if float(b["aspect"]) < 0.25:
                summary["boxes"]["aspect_extreme_lt_025"] += 1
            if float(b["aspect"]) >= 4.0:
                summary["boxes"]["aspect_extreme_ge_4"] += 1
            if bool(b["inside_content"]):
                summary["boxes"]["in_content"] += 1
            if bool(b["touching_content_edge"]):
                summary["boxes"]["touching_content_edge"] += 1
            if bool(b["outside_content"]):
                summary["boxes"]["outside_content"] += 1
                if len(outside_examples) < 50:
                    outside_examples.append(
                        {
                            "image": rec["path"],
                            "class_id": cid,
                            "box_px": [round(float(b["x1"]), 2), round(float(b["y1"]), 2), round(float(b["x2"]), 2), round(float(b["y2"]), 2)],
                            "content_bbox": lb["content_bbox"],
                            "has_letterbox": is_letterboxed,
                        }
                    )
            if is_letterboxed:
                summary["boxes"]["letterboxed_image_boxes"] += 1
                if bool(b["inside_content"]):
                    summary["boxes"]["letterboxed_boxes_in_content"] += 1
                if bool(b["touching_content_edge"]):
                    summary["boxes"]["letterboxed_boxes_touching_content_edge"] += 1
                if bool(b["outside_content"]):
                    summary["boxes"]["letterboxed_boxes_outside_content"] += 1
            _ = cl_image_key
        for cid in sorted({int(b["class_id"]) for b in boxes}):
            per_class_images[cid] += 1
        sha_rows[sha256_file(rec["path"])].append(
            {
                "path": rec["path"],
                "source": name,
                "label_sig": tuple(
                    sorted(
                        (
                            int(b["class_id"]),
                            round(float(b["cx"]), 6),
                            round(float(b["cy"]), 6),
                            round(float(b["w"]), 6),
                            round(float(b["h"]), 6),
                        )
                        for b in boxes
                    )
                ),
                "valid_label": not bool(label.get("errors")) and not bool(label.get("missing_label", False)),
                "width": int(w),
                "height": int(h),
                "has_letterbox": bool(lb["has_letterbox"]),
                "has_tb_bars": bool(lb["has_top_bottom_bars"]),
                "has_lr_bars": bool(lb["has_left_right_bars"]),
                "removed_area_fraction": float(lb["removed_area_fraction"]),
                "background": len(boxes) == 0,
                "boxes_summary": [
                    (
                        int(b["class_id"]),
                        float(b["short_side_px"]),
                        float(b["aspect"]),
                        bool(b["inside_content"]),
                        bool(b["touching_content_edge"]),
                        bool(b["outside_content"]),
                    )
                    for b in boxes
                ],
                "boxes_outside_0_1": int(label.get("boxes_outside_0_1", 0)),
            }
        )

    total_imgs = max(1, len(records))
    summary["exif_orientation_counts"] = {str(k): v for k, v in sorted(exif_counts.items())}
    summary["image_sizes"] = dict(size_counts.most_common(20))
    lb_sum = summary["letterbox"]
    lb_sum["top_bottom_bar_patterns"] = dict(tb_patterns.most_common(20))
    lb_sum["left_right_bar_patterns"] = dict(lr_patterns.most_common(20))
    lb_sum["bar_geometry_patterns"] = dict(geom_patterns.most_common(20))
    lb_sum["mean_removed_area_fraction_all"] = round(
        lb_sum["removed_area_fraction_sum"] / total_imgs, 6
    )
    if lb_sum["has_letterbox_images"] > 0:
        lb_sum["mean_removed_area_fraction_letterboxed"] = round(
            lb_sum["removed_area_fraction_sum"] / lb_sum["has_letterbox_images"], 6
        )
    summary["background_ratio"] = round(summary["background_images"] / total_imgs, 6)
    summary["labels"]["error_counts"] = dict(error_counts)
    summary["labels"]["error_examples"] = error_examples
    summary["boxes"]["short_side_bins"] = {name: size_bins[name] for name, _, _ in SIZE_BINS}
    summary["boxes"]["aspect_bins"] = {name: aspect_bins[name] for name, _, _ in ASPECT_BINS}
    summary["boxes"]["id_counts"] = {str(k): int(v) for k, v in sorted(id_counts.items())}
    summary["boxes"]["id54"] = int(id_counts.get(54, 0))
    summary["boxes"]["id55"] = int(id_counts.get(55, 0))
    summary["boxes"]["id11"] = int(id_counts.get(11, 0))
    summary["boxes"]["id31"] = int(id_counts.get(31, 0))
    summary["boxes"]["id37"] = int(id_counts.get(37, 0))
    summary["boxes"]["outside_content_examples"] = outside_examples
    summary["per_class_boxes"] = {str(k): int(v) for k, v in sorted(per_class_boxes.items())}
    summary["per_class_images"] = {str(k): int(v) for k, v in sorted(per_class_images.items())}
    summary["_sha_rows"] = sha_rows
    return summary


def _audit_auxiliary_folder(name: str, root: Path, *, max_workers: int = 8) -> dict[str, Any]:
    """Scan an auxiliary folder tree for image health and letterbox stats."""
    if not root.exists():
        return {"name": name, "root": str(root), "exists": False}
    images = iter_images(root, recursive=True)
    by_dir: dict[str, int] = Counter()
    for p in images:
        by_dir[str(p.parent.relative_to(root))] += 1

    def _check(path: Path) -> dict[str, Any]:
        size = path.stat().st_size
        rec = {
            "path": str(path),
            "size_bytes": size,
            "decode_ok": False,
            "width": 0,
            "height": 0,
            "letterbox": False,
            "bars": None,
            "exif": 1,
        }
        if size == 0:
            return rec
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return rec
        h, w = int(img.shape[0]), int(img.shape[1])
        lb = detect_letterbox_content(img)
        rec.update(
            {
                "decode_ok": True,
                "width": w,
                "height": h,
                "letterbox": bool(lb["has_letterbox"]),
                "bars": lb["bars"],
                "exif": _read_exif_orientation(path),
            }
        )
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        recs = list(pool.map(_check, images))
    sizes = Counter(
        f"{r['width']}x{r['height']}" for r in recs if r["decode_ok"]
    )
    out: dict[str, Any] = {
        "name": name,
        "root": str(root),
        "exists": True,
        "images_total": len(recs),
        "images_by_dir": dict(sorted(by_dir.items())),
        "zero_byte_images": sum(1 for r in recs if r["size_bytes"] == 0),
        "corrupt_or_undecodable_images": sum(1 for r in recs if r["size_bytes"] > 0 and not r["decode_ok"]),
        "exif_orientation_non1": sum(1 for r in recs if r["decode_ok"] and r["exif"] != 1),
        "image_sizes": dict(sizes.most_common(20)),
        "letterbox_images": sum(1 for r in recs if r["letterbox"]),
        "letterbox_examples": [
            {"path": r["path"], "size": [r["width"], r["height"]], "bars": r["bars"]}
            for r in recs if r["letterbox"]
        ][:20],
        "corrupt_examples": [
            r["path"] for r in recs if r["size_bytes"] > 0 and not r["decode_ok"]
        ][:20],
    }
    if name == "real_eval":
        bundle_path = root / "labels" / "labels_bundle.json"
        if bundle_path.is_file():
            try:
                bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                bundle_images = (bundle.get("images") or {})
                out["labels_bundle"] = {
                    "path": str(bundle_path),
                    "images_in_bundle": len(bundle_images),
                    "images_on_disk": len(images),
                    "bundle_missing_on_disk": sorted(
                        n for n in bundle_images if (root / "images" / n) and not (root / "images" / n).is_file()
                    ),
                    "images_without_bundle_entry": sorted(
                        p.name for p in images
                        if p.parent.name == "images" and p.name not in bundle_images
                    ),
                    "total_label_boxes": int(
                        sum(len(v.get("labels") or []) for v in bundle_images.values() if isinstance(v, dict))
                    ),
                    "confirmed_images": int(sum(1 for v in bundle_images.values() if isinstance(v, dict) and v.get("confirmed"))),
                }
            except Exception as exc:
                out["labels_bundle_error"] = str(exc)
    return out


def run_audit(
    *,
    out_dir: Path | None = None,
    max_workers: int = 8,
    source_specs: list[tuple[str, Path, Path]] | None = None,
) -> dict[str, Any]:
    started = time.time()
    out_path = Path(out_dir) if out_dir else DEFAULT_OUT
    out_path.mkdir(parents=True, exist_ok=True)
    specs = list(source_specs) if source_specs is not None else list(MAIN_SOURCE_SPECS)
    names = load_class_names()

    sources: dict[str, Any] = {}
    all_sha_rows: dict[str, list[dict[str, Any]]] = {}
    for source_name, img_dir, lbl_dir in specs:
        info = _scan_main_source(source_name, img_dir, lbl_dir, max_workers=max_workers)
        rows = info.pop("_sha_rows")
        for sha, entries in rows.items():
            all_sha_rows.setdefault(sha, []).extend(entries)
        sources[source_name] = info
        print(
            f"[AUDIT] {source_name}: images={info['images']} boxes={info['boxes']['total']} "
            f"letterbox={info['letterbox']['has_letterbox_images']} bg={info['background_images']}",
            flush=True,
        )

    conflict_list: list[dict[str, Any]] = []
    conflict_shas: set[str] = set()
    same_sha_same_label_groups = 0
    for sha, entries in sorted(all_sha_rows.items()):
        if len(entries) < 2:
            continue
        signatures = {e["label_sig"] for e in entries}
        if len(signatures) > 1:
            conflict_shas.add(sha)
            conflict_list.append(
                {
                    "sha256": sha,
                    "image_count": len(entries),
                    "distinct_labels": len(signatures),
                    "images": [
                        {
                            "path": e["path"],
                            "source": e["source"],
                            "valid_label": e["valid_label"],
                            "label_sig": [
                                [int(x) if i == 0 else round(float(x), 6) for i, x in enumerate(box)]
                                for box in e["label_sig"]
                            ],
                        }
                        for e in entries
                    ],
                }
            )
        else:
            same_sha_same_label_groups += 1

    # Unique-SHA active source statistics: canonical one copy per SHA, after
    # dropping conflicting-label SHA groups and structurally invalid labels
    # (this matches the 9,978-image / 19,509-box clean source baseline).
    unique_active: dict[str, Any] = {
        "unique_sha256_total": len(all_sha_rows),
        "unique_sha256_active": 0,
        "conflict_sha_groups_excluded": len(conflict_shas),
        "invalid_label_sha_excluded": 0,
        "letterbox_images": 0,
        "top_bottom_bar_images": 0,
        "left_right_bar_images": 0,
        "both_bars_images": 0,
        "removed_area_fraction_sum": 0.0,
        "background_images": 0,
        "boxes_total": 0,
        "boxes_outside_0_1": 0,
        "boxes_in_content": 0,
        "boxes_touching_content_edge": 0,
        "boxes_outside_content": 0,
        "letterboxed_image_boxes": 0,
        "letterboxed_boxes_outside_content": 0,
        "boxes_id54": 0,
        "boxes_id55": 0,
        "boxes_id11": 0,
        "boxes_id31": 0,
        "boxes_id37": 0,
        "size_bins": {name: 0 for name, _, _ in SIZE_BINS},
        "aspect_bins": {name: 0 for name, _, _ in ASPECT_BINS},
        "aspect_extreme_lt025": 0,
        "per_class_boxes": {},
    }
    unique_class_boxes: Counter[int] = Counter()
    for sha, entries in sorted(all_sha_rows.items()):
        if sha in conflict_shas:
            continue
        valid = [e for e in entries if e["valid_label"]]
        if not valid:
            unique_active["invalid_label_sha_excluded"] += 1
            continue
        rec = valid[0]
        unique_active["unique_sha256_active"] += 1
        if rec["has_letterbox"]:
            unique_active["letterbox_images"] += 1
            unique_active["removed_area_fraction_sum"] += float(rec["removed_area_fraction"])
        if rec["has_tb_bars"]:
            unique_active["top_bottom_bar_images"] += 1
        if rec["has_lr_bars"]:
            unique_active["left_right_bar_images"] += 1
        if rec["has_tb_bars"] and rec["has_lr_bars"]:
            unique_active["both_bars_images"] += 1
        if rec["background"]:
            unique_active["background_images"] += 1
        unique_active["boxes_outside_0_1"] += int(rec["boxes_outside_0_1"])
        for cid, short_side, aspect, inside, touching, outside in rec["boxes_summary"]:
            unique_active["boxes_total"] += 1
            unique_class_boxes[int(cid)] += 1
            unique_active["size_bins"][_size_bin(float(short_side))] += 1
            unique_active["aspect_bins"][_aspect_bin(float(aspect))] += 1
            if float(aspect) < 0.25:
                unique_active["aspect_extreme_lt025"] += 1
            if inside:
                unique_active["boxes_in_content"] += 1
            if touching:
                unique_active["boxes_touching_content_edge"] += 1
            if outside:
                unique_active["boxes_outside_content"] += 1
            if rec["has_letterbox"]:
                unique_active["letterboxed_image_boxes"] += 1
                if outside:
                    unique_active["letterboxed_boxes_outside_content"] += 1
        # IDs counted from boxes_summary (copies deduped).
        for cid, *_rest in rec["boxes_summary"]:
            if int(cid) == 54:
                unique_active["boxes_id54"] += 1
            elif int(cid) == 55:
                unique_active["boxes_id55"] += 1
            elif int(cid) == 11:
                unique_active["boxes_id11"] += 1
            elif int(cid) == 31:
                unique_active["boxes_id31"] += 1
            elif int(cid) == 37:
                unique_active["boxes_id37"] += 1
    n_active = max(1, int(unique_active["unique_sha256_active"]))
    unique_active["background_ratio"] = round(
        unique_active["background_images"] / n_active, 6
    )
    unique_active["letterbox_ratio"] = round(
        unique_active["letterbox_images"] / n_active, 6
    )
    unique_active["mean_removed_area_fraction_letterboxed"] = round(
        unique_active["removed_area_fraction_sum"] / max(1, unique_active["letterbox_images"]), 6
    )
    unique_active.pop("removed_area_fraction_sum", None)
    unique_active["per_class_boxes"] = {
        str(cid): int(unique_class_boxes[cid]) for cid in sorted(unique_class_boxes)
    }
    unique_active["boxes_id54_55"] = unique_active["boxes_id54"] + unique_active["boxes_id55"]
    unique_active["boxes_short_side_lt6"] = unique_active["size_bins"].get("<6", 0)
    unique_active["boxes_short_side_lt8"] = (
        unique_active["size_bins"].get("<6", 0) + unique_active["size_bins"].get("6-<8", 0)
    )
    unique_active["boxes_id11_31_37"] = (
        unique_active["boxes_id11"] + unique_active["boxes_id31"] + unique_active["boxes_id37"]
    )

    aux = {
        "hard_cases_84": _audit_auxiliary_folder(
            "hard_cases_84", PROJECT / "dataset" / "hard_cases_84", max_workers=max_workers
        ),
        "real_eval": _audit_auxiliary_folder(
            "real_eval", PROJECT / "dataset" / "real_eval", max_workers=max_workers
        ),
    }

    # ---- Aggregate summary across the six main sources -------------------
    def _sum_path(d: dict[str, Any], path: list[str]) -> float:
        cur: Any = d
        for key in path:
            cur = cur[key]
        return cur

    total = {
        "source_folders": len(sources),
        "images": sum(s["images"] for s in sources.values()),
        "decodable_images": sum(s["images"] - s["zero_byte_images"] - s["corrupt_or_undecodable_images"] for s in sources.values()),
        "zero_byte_images": sum(s["zero_byte_images"] for s in sources.values()),
        "corrupt_or_undecodable_images": sum(s["corrupt_or_undecodable_images"] for s in sources.values()),
        "exif_orientation_non1": sum(s["exif_orientation_non1"] for s in sources.values()),
        "label_files": sum(s["label_files"] for s in sources.values()),
        "orphan_label_files": sum(s["orphan_label_files"] for s in sources.values()),
        "missing_label_images": sum(s["missing_label_images"] for s in sources.values()),
        "images_with_label_errors": sum(s["labels"]["images_with_label_errors"] for s in sources.values()),
        "boxes_valid": sum(s["labels"]["boxes_valid"] for s in sources.values()),
        "boxes_outside_0_1": sum(s["labels"]["boxes_outside_0_1"] for s in sources.values()),
        "images_with_internal_duplicate_iou80": sum(s["labels"]["images_with_internal_duplicate_iou80"] for s in sources.values()),
        "internal_dup_pairs_iou80": sum(s["labels"]["internal_dup_pairs_iou80"] for s in sources.values()),
        "background_images": sum(s["background_images"] for s in sources.values()),
        "letterbox_images": sum(s["letterbox"]["has_letterbox_images"] for s in sources.values()),
        "letterbox_top_bottom_images": sum(s["letterbox"]["top_bottom_bar_images"] for s in sources.values()),
        "letterbox_left_right_images": sum(s["letterbox"]["left_right_bar_images"] for s in sources.values()),
        "letterbox_both_images": sum(s["letterbox"]["both_top_bottom_and_left_right_images"] for s in sources.values()),
        "boxes_in_content": sum(s["boxes"]["in_content"] for s in sources.values()),
        "boxes_touching_content_edge": sum(s["boxes"]["touching_content_edge"] for s in sources.values()),
        "boxes_outside_content": sum(s["boxes"]["outside_content"] for s in sources.values()),
        "letterboxed_image_boxes": sum(s["boxes"]["letterboxed_image_boxes"] for s in sources.values()),
        "letterboxed_boxes_in_content": sum(s["boxes"]["letterboxed_boxes_in_content"] for s in sources.values()),
        "letterboxed_boxes_touching_content_edge": sum(s["boxes"]["letterboxed_boxes_touching_content_edge"] for s in sources.values()),
        "letterboxed_boxes_outside_content": sum(s["boxes"]["letterboxed_boxes_outside_content"] for s in sources.values()),
        "boxes_id54": sum(s["boxes"]["id54"] for s in sources.values()),
        "boxes_id55": sum(s["boxes"]["id55"] for s in sources.values()),
        "boxes_id54_55": sum(s["boxes"]["id54"] + s["boxes"]["id55"] for s in sources.values()),
        "boxes_id11": sum(s["boxes"]["id11"] for s in sources.values()),
        "boxes_id31": sum(s["boxes"]["id31"] for s in sources.values()),
        "boxes_id37": sum(s["boxes"]["id37"] for s in sources.values()),
        "boxes_short_side_lt6": sum(s["boxes"]["short_side_bins"].get("<6", 0) for s in sources.values()),
        "boxes_short_side_6_to8": sum(s["boxes"]["short_side_bins"].get("6-<8", 0) for s in sources.values()),
        "boxes_short_side_8_to12": sum(s["boxes"]["short_side_bins"].get("8-<12", 0) for s in sources.values()),
        "boxes_aspect_lt025": sum(s["boxes"]["aspect_extreme_lt_025"] for s in sources.values()),
        "boxes_aspect_ge4": sum(s["boxes"]["aspect_extreme_ge_4"] for s in sources.values()),
        "sha_duplicate_conflict_groups": len(conflict_list),
        "sha_duplicate_conflict_images": sum(g["image_count"] for g in conflict_list),
        "sha_duplicate_same_label_groups": int(same_sha_same_label_groups),
        "hard_cases_84_images": aux["hard_cases_84"].get("images_total", 0),
        "real_eval_images": aux["real_eval"].get("images_total", 0),
    }
    total["background_ratio"] = round(
        total["background_images"] / max(1, total["decodable_images"]), 6
    )
    total["letterbox_ratio"] = round(
        total["letterbox_images"] / max(1, total["decodable_images"]), 6
    )
    total["letterbox_removed_area_fraction_sum"] = round(
        sum(s["letterbox"]["removed_area_fraction_sum"] for s in sources.values()), 6
    )
    total["mean_letterbox_removed_area_fraction_all"] = round(
        total["letterbox_removed_area_fraction_sum"] / max(1, total["decodable_images"]), 6
    )
    total["mean_letterbox_removed_area_fraction_letterboxed"] = round(
        total["letterbox_removed_area_fraction_sum"] / max(1, total["letterbox_images"]), 6
    )

    # Global per-class box counts and size/aspect bins.
    global_class_boxes: Counter[int] = Counter()
    global_class_images: Counter[int] = Counter()
    global_size_bins: Counter[str] = Counter()
    global_aspect_bins: Counter[str] = Counter()
    for s in sources.values():
        for k, v in s["per_class_boxes"].items():
            global_class_boxes[int(k)] += int(v)
        for k, v in s["per_class_images"].items():
            global_class_images[int(k)] += int(v)
        for k, v in s["boxes"]["short_side_bins"].items():
            global_size_bins[k] += int(v)
        for k, v in s["boxes"]["aspect_bins"].items():
            global_aspect_bins[k] += int(v)
    total["size_bins"] = {name: int(global_size_bins[name]) for name, _, _ in SIZE_BINS}
    total["aspect_bins"] = {name: int(global_aspect_bins[name]) for name, _, _ in ASPECT_BINS}
    total["per_class_boxes"] = {
        str(cid): {"class_id": cid, "name": names[cid], "boxes": int(global_class_boxes[cid]), "images": int(global_class_images[cid])}
        for cid in sorted(global_class_boxes)
    }

    payload = {
        "schema": "data-cleaning-v3-raw-audit-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/data_audit_v3.py",
        "note": "Read-only audit of raw sources; no source image/label modified. Letterbox content_bbox detected geometrically by detect_letterbox_content().",
        "elapsed_s": round(time.time() - started, 2),
        "summary": total,
        "unique_active_source_stats": unique_active,
        "sources": sources,
        "sha_duplicate_conflict_groups": {
            "count": len(conflict_list),
            "image_count": int(total["sha_duplicate_conflict_images"]),
            "groups": conflict_list,
        },
        "auxiliary": aux,
    }
    # Remove bulky per-source outside examples? keep top 50 each; fine.
    json_path = out_path / "raw_data_audit.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_path / "raw_data_audit.md"
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[AUDIT] wrote {json_path} and {md_path} in {payload['elapsed_s']}s", flush=True)
    return payload


def _render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines: list[str] = []
    lines.append("# Raw data audit v3 (pre-cleaning source scan)")
    lines.append("")
    lines.append(f"- Generated: {payload['generated_at']} — script `{payload['script']}`")
    lines.append("- Read-only scan; source files untouched.")
    lines.append("")
    lines.append("## 1. Headline numbers (6 main source folders)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for key in (
        "images",
        "decodable_images",
        "zero_byte_images",
        "corrupt_or_undecodable_images",
        "exif_orientation_non1",
        "label_files",
        "orphan_label_files",
        "missing_label_images",
        "images_with_label_errors",
        "images_with_internal_duplicate_iou80",
        "internal_dup_pairs_iou80",
        "background_images",
        "letterbox_images",
        "letterbox_top_bottom_images",
        "letterbox_left_right_images",
        "letterbox_both_images",
        "boxes_valid",
        "boxes_outside_0_1",
        "boxes_in_content",
        "boxes_touching_content_edge",
        "boxes_outside_content",
        "letterboxed_image_boxes",
        "letterboxed_boxes_in_content",
        "letterboxed_boxes_touching_content_edge",
        "letterboxed_boxes_outside_content",
        "boxes_id54",
        "boxes_id55",
        "boxes_id54_55",
        "boxes_id11",
        "boxes_id31",
        "boxes_id37",
        "boxes_short_side_lt6",
        "boxes_short_side_6_to8",
        "boxes_short_side_8_to12",
        "boxes_aspect_lt025",
        "boxes_aspect_ge4",
        "sha_duplicate_conflict_groups",
        "sha_duplicate_conflict_images",
        "boxes_aspect_lt025",
        "hard_cases_84_images",
        "real_eval_images",
    ):
        lines.append(f"| `{key}` | {s.get(key)} |")
    lines.append("")
    lines.append(
        f"- Letterbox ratio: **{s['letterbox_ratio']*100:.2f}%** ({s['letterbox_images']}/{s['decodable_images']} images); "
        f"mean removed area: **{s['mean_letterbox_removed_area_fraction_letterboxed']*100:.2f}%** among letterboxed images."
    )
    lines.append(
        f"- Background/blank ratio: **{s['background_ratio']*100:.3f}%** ({s['background_images']}/{s['decodable_images']} images)."
    )
    u = payload.get("unique_active_source_stats") or {}
    if u:
        lines.append("")
        lines.append("### Unique-SHA active source baseline (canonical 1 copy per SHA; conflicts + invalid labels excluded)")
        lines.append("")
        lines.append(
            f"- Unique active images: **{u['unique_sha256_active']}** / {u['unique_sha256_total']} unique SHA "
            f"(excluded conflict SHA groups: {u['conflict_sha_groups_excluded']}, invalid-label SHA: {u['invalid_label_sha_excluded']})."
        )
        lines.append(
            f"- Boxes: **{u['boxes_total']}**; ID54/55: **{u['boxes_id54_55']}** ({u['boxes_id54']}+{u['boxes_id55']}); "
            f"ID11/31/37: **{u['boxes_id11_31_37']}** ({u['boxes_id11']}+{u['boxes_id31']}+{u['boxes_id37']}); "
            f"short side <6 px: **{u['boxes_short_side_lt6']}**, <8 px: **{u['boxes_short_side_lt8']}**; "
            f"aspect <0.25: **{u['aspect_extreme_lt025']}**."
        )
        lines.append(
            f"- Letterbox: **{u['letterbox_images']}** ({u['letterbox_ratio']*100:.2f}%), top-bottom **{u['top_bottom_bar_images']}**, "
            f"left-right **{u['left_right_bar_images']}**, both **{u['both_bars_images']}**; mean removed area **{u['mean_removed_area_fraction_letterboxed']*100:.2f}%**."
        )
        lines.append(
            f"- Background/blank: **{u['background_images']}** ({u['background_ratio']*100:.3f}%); "
            f"boxes outside content_bbox: **{u['boxes_outside_content']}** (letterboxed images: {u['letterboxed_boxes_outside_content']}); "
            f"boxes touching content edge: **{u['boxes_touching_content_edge']}**; boxes outside [0,1]: **{u['boxes_outside_0_1']}**."
        )
    lines.append("")
    lines.append("### Box short-side distribution")
    lines.append("")
    lines.append("| Bin (px) | Boxes |")
    lines.append("|---|---:|")
    for k, v in s["size_bins"].items():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    lines.append("### Box aspect ratio distribution (w_px / h_px)")
    lines.append("")
    lines.append("| Bin | Boxes |")
    lines.append("|---|---:|")
    for k, v in s["aspect_bins"].items():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    lines.append("## 2. Per source")
    lines.append("")
    lines.append(
        "| Source | Images | Boxes | BG (blank) | Letterbox | L/R bars | Box <6px | Box 6-<8 | ID54/55 | ID11/31/37 | Label errors | Outside [0,1] | Box outside content |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for name, info in payload["sources"].items():
        b = info["boxes"]
        l = info["labels"]
        lines.append(
            f"| `{name}` | {info['images']} | {b['total']} | {info['background_images']} | "
            f"{info['letterbox']['has_letterbox_images']} | {info['letterbox']['left_right_bar_images']} | "
            f"{b['short_side_bins'].get('<6', 0)} | {b['short_side_bins'].get('6-<8', 0)} | "
            f"{b['id54'] + b['id55']} | {b['id11']}/{b['id31']}/{b['id37']} | "
            f"{l['images_with_label_errors']} | {l['boxes_outside_0_1']} | {b['outside_content']} |"
        )
    lines.append("")
    lines.append("### Letterbox patterns (top)")
    for name, info in payload["sources"].items():
        lb = info["letterbox"]
        lines.append(
            f"- `{name}`: {lb['has_letterbox_images']}/{info['images']} letterboxed; "
            f"top/bottom patterns `{lb['top_bottom_bar_patterns']}`; "
            f"left/right patterns `{lb['left_right_bar_patterns']}`"
        )
    lines.append("")
    lines.append("### Label errors and geometry notes")
    for name, info in payload["sources"].items():
        l = info["labels"]
        if l["images_with_label_errors"] or l["boxes_outside_0_1"]:
            lines.append(
                f"- `{name}`: errors `{l['error_counts']}`, boxes outside [0,1] = {l['boxes_outside_0_1']} "
                f"(max overshoot {l['max_bound_overshoot_px']:.4f} px)"
            )
    lines.append("")
    lines.append(
        f"- SHA256 duplicate groups with conflicting labels: **{s['sha_duplicate_conflict_groups']} groups / "
        f"{s['sha_duplicate_conflict_images']} images**; same-label duplicate groups: {s['sha_duplicate_same_label_groups']}."
    )
    lines.append("")
    lines.append("## 3. Auxiliary folders")
    for key, aux in payload["auxiliary"].items():
        lines.append(
            f"- `{key}`: exists={aux.get('exists')} images={aux.get('images_total')} "
            f"corrupt={aux.get('corrupt_or_undecodable_images')} zero_byte={aux.get('zero_byte_images')} "
            f"exif_non1={aux.get('exif_orientation_non1')} letterbox={aux.get('letterbox_images')} "
            f"sizes={aux.get('image_sizes')}"
        )
        if aux.get("labels_bundle"):
            lines.append(f"  - labels_bundle: `{aux['labels_bundle']}`")
        if aux.get("labels_bundle_error"):
            lines.append(f"  - labels_bundle_error: `{aux['labels_bundle_error']}`")
    lines.append("")
    lines.append(
        "Full machine-readable detail: `raw_data_audit.json` (includes per-class box/image counts, error examples, conflict groups)."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-only raw dataset audit for VN-TSR cleaning v3")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    run_audit(out_dir=Path(args.out_dir), max_workers=args.max_workers)


if __name__ == "__main__":
    main()
