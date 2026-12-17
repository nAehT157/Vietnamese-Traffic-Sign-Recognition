"""Fix 05/06 classifier A/B on real crops of the independent clean holdout.

Fix 06 accounting contract
--------------------------
Every source GT box has exactly one outcome:
  * evaluated (valid crop + both model predictions),
  * out_of_scope_non_sign_or_unconfirmed (ID 11 / 54 / 55 etc.),
  * out_of_scope_code_not_in_classifier,
  * crop_none_below8 (the exact padded crop would be < min_side=8 px),
  * crop_none_other,
  * missing_prediction / batch_error / image_read_error / invalid_label.

The accounting is balanced and emitted per split.  Size grouping always uses
the real source-box short side (before padding).  Legacy artifacts are never
rewritten; output paths are caller-selected.

Usage (accounting only, CPU, no model load):
    .venv\\Scripts\\python.exe scripts/_impl/eval_cls_clean_holdout.py ^
      --accounting-only --out-json preprocessing_output/fix_06/.../accounting.json

Usage (full A/B):
    .venv\\Scripts\\python.exe scripts/_impl/eval_cls_clean_holdout.py ^
      --old-model backend/models/best_cls257.pt ^
      --new-model runs/vn_qcvn257_cls_v8/weights/best.pt ^
      --out-json <new_path>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import yaml
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.domain.value_classes import VALUE_CLASSES  # noqa: E402
from scripts._impl.build_qcvn257_cls import (  # noqa: E402
    _crop_from_box,
    _read_detect_rows,
)

CLEAN_DET = PROJECT / "preprocessing_output" / "clean_det_v2"
DATA_82 = PROJECT / "preprocessing_output" / "data_82.yaml"
NEW_CLASSES = ("P.115-3t", "P.115-4t")
PAD_RATIO = 0.12
MIN_CROP_SIDE = 8
BIN_LABELS = ("<12", "12-<20", "20-<30", ">=30")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def match_code(truth: str, pred: str) -> bool:
    if truth in VALUE_CLASSES:
        return pred == truth
    return pred == truth or pred.startswith(f"{truth}-")


def model_names(model: "YOLO") -> dict[int, str]:
    raw = model.names
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {i: str(v) for i, v in enumerate(raw or [])}


def classify_padded_side(padded_short_side_px: float, min_side: float = float(MIN_CROP_SIDE)) -> str:
    """Boundary helper used by tests (7.99 / 8.0 / 8.01 px)."""
    return "below_min_side" if float(padded_short_side_px) < float(min_side) else "ok"


def padded_crop_geometry(
    box: list[float] | tuple[float, ...],
    w: int,
    h: int,
    *,
    pad_ratio: float = PAD_RATIO,
    min_side: int = MIN_CROP_SIDE,
) -> dict:
    """Exact integer geometry of build_qcvn257_cls._crop_from_box().

    Must stay byte-for-byte compatible with the crop builder: real source box
    short side (grouping) is kept separately from the padded crop side.
    """
    cx, cy, bw, bh = (float(v) for v in box)
    source_short_side_px = float(min(bw * float(w), bh * float(h)))
    x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
    x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
    pad_x, pad_y = int(pad_ratio * (x2 - x1)), int(pad_ratio * (y2 - y1))
    X1, Y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    X2, Y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    padded_w, padded_h = max(0, X2 - X1), max(0, Y2 - Y1)
    padded_short_side_px = int(min(padded_w, padded_h))
    crop_none = bool(
        padded_w < max(1, int(min_side)) or padded_h < max(1, int(min_side))
    )
    below8 = bool(crop_none and padded_short_side_px < int(min_side))
    return {
        "source_box_int": [x1, y1, x2, y2],
        "padded_box_int": [X1, Y1, X2, Y2],
        "padded_size_px": [padded_w, padded_h],
        "padded_short_side_px": padded_short_side_px,
        "source_short_side_px": round(source_short_side_px, 3),
        "source_short_side_pre_pad_px": round(source_short_side_px, 3),
        "crop_none": crop_none,
        "crop_none_below8": below8,
        "reason": "" if not crop_none else ("crop_none_below8" if below8 else "crop_none_other"),
    }


def _size_group(short_px: float) -> str:
    return "<20" if float(short_px) < 20.0 else ">=20"


def _size_bin4(short_px: float) -> str:
    if short_px < 12:
        return "<12"
    if short_px < 20:
        return "12-<20"
    if short_px < 30:
        return "20-<30"
    return ">=30"


def _empty_skip_list() -> list[dict]:
    return []


def extract_specs(
    split: str,
    names: list[str],
    allowed: set[str],
    clean_det: Path = CLEAN_DET,
    *,
    legacy_fix05_code_map: bool = False,
) -> tuple[list[dict], dict]:
    """Extract eligible crops and complete box accounting for one split.

    Uses PIL header dimensions (no pixel decode) so accounting-only is fast and
    does not disturb GPU training.  Each GT label row produces exactly one
    outcome in `accounting.skipped_boxes` or in the returned specs.
    """
    specs: list[dict] = []
    skipped: list[dict] = []
    counts: Counter[str] = Counter()
    images_missing_label = 0
    images_unreadable = 0
    img_dir = clean_det / split / "images"
    lbl_dir = clean_det / split / "labels"
    image_files = sorted(p for p in img_dir.iterdir() if p.is_file())
    total_boxes = 0
    eligible_boxes = 0
    for img_path in image_files:
        label_path = lbl_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            images_missing_label += 1
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            images_unreadable += 1
            continue
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            skipped.append({
                "split": split, "image": img_path.name, "box_index": None,
                "reason": "invalid_label",
            })
            counts["invalid_label"] += 1
            continue
        for box_idx, (cid, cx, cy, bw, bh) in enumerate(rows):
            total_boxes += 1
            base = {
                "split": split, "image": img_path.name, "box_index": box_idx,
                "source_class_id": int(cid), "box_norm": [cx, cy, bw, bh],
            }
            if cid >= len(names):
                skipped.append({**base, "reason": "class_out_of_range"})
                counts["class_out_of_range"] += 1
                continue
            meta = resolve_class(names[cid], cid)
            legacy_unresolved = bool(legacy_fix05_code_map and int(cid) in (31, 37))
            if meta.get("non_sign") or (meta.get("unconfirmed_mapping") and not legacy_unresolved):
                skipped.append({
                    **base,
                    "truth_code": str(meta.get("code") or f"CLS-{cid:02d}"),
                    "reason": "out_of_scope_non_sign_or_unconfirmed",
                })
                counts["out_of_scope_non_sign_or_unconfirmed"] += 1
                continue
            code = str(meta.get("code") or "")
            if legacy_fix05_code_map:
                # Reproduce Fix05 artifact accounting (before Fix06 separated
                # unresolved ID 37/31 from P.104/P.123b).
                if int(cid) == 37:
                    code = "P.104"
                elif int(cid) == 31:
                    code = "P.123b"
            if code not in allowed:
                skipped.append({
                    **base, "truth_code": code or f"CLS-{cid:02d}",
                    "reason": "out_of_scope_code_not_in_classifier",
                })
                counts["out_of_scope_code_not_in_classifier"] += 1
                continue
            eligible_boxes += 1
            geom = padded_crop_geometry([cx, cy, bw, bh], w, h)
            if geom["crop_none"]:
                skipped.append({
                    **base, "truth_code": code, **geom,
                    "truth_group": "new_2" if code in NEW_CLASSES else "common_344",
                })
                counts[geom["reason"]] += 1
                continue
            short_px = float(geom["source_short_side_px"])
            specs.append({
                "split": split,
                "image": img_path.name,
                "source_image": str(img_path),
                "box_index": box_idx,
                "class_id": int(cid),
                "truth": code,
                "box": [cx, cy, bw, bh],
                "bbox_px": [
                    round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                    round((cx + bw / 2) * w, 2), round((cy + bh / 2) * h, 2),
                ],
                "source_short_side_px": round(short_px, 3),
                "source_short_side_pre_pad_px": round(short_px, 3),
                "padded_box_int": geom["padded_box_int"],
                "padded_short_side_px": geom["padded_short_side_px"],
                "size_group": _size_group(short_px),
                "size_bin4": _size_bin4(short_px),
                "truth_group": "new_2" if code in NEW_CLASSES else "common_344",
            })
    specs.sort(key=lambda r: (r["image"], r["box_index"]))
    accounting = {
        "split": split,
        "images": len(image_files),
        "images_missing_label": images_missing_label,
        "images_unreadable": images_unreadable,
        "total_boxes": total_boxes,
        "eligible_boxes": eligible_boxes,
        "out_of_scope_boxes": total_boxes - eligible_boxes,
        "extracted_valid_crops": len(specs),
        "skipped_by_reason": dict(sorted(counts.items())),
        "skipped_boxes": skipped,
        "balanced_at_extract": len(specs) + len(skipped) == total_boxes,
    }
    return specs, accounting


def predict_chunk(model: "YOLO", crops: list, names: dict[int, str], device: str, batch: int) -> list[dict]:
    results = model.predict(
        source=crops, imgsz=224, batch=batch, verbose=False, device=device, stream=False
    )
    out: list[dict] = []
    for res in results:
        probs = getattr(res, "probs", None)
        if probs is None:
            out.append({"top1": None, "top5": []})
            continue
        idxs = [int(i) for i in probs.top5]
        codes = [names.get(i, f"class_{i}") for i in idxs]
        out.append({"top1": codes[0] if codes else None, "top5": codes})
    return out


def summarize(rows: list[dict], prefix: str) -> dict:
    def calc(subset: list[dict]) -> dict:
        n = len(subset)
        if not n:
            return {"images": 0, "top1": None, "top1_exact": None, "top5": None}
        t1 = sum(1 for r in subset if match_code(r["truth"], r[f"{prefix}_top1"] or ""))
        t1e = sum(1 for r in subset if r["truth"] == r[f"{prefix}_top1"])
        t5 = sum(
            1 for r in subset
            if any(match_code(r["truth"], p) for p in (r[f"{prefix}_top5"] or []))
        )
        return {
            "images": n,
            "top1": round(t1 / n, 6),
            "top1_exact": round(t1e / n, 6),
            "top5": round(t5 / n, 6),
        }

    out = {}
    for split in ("val", "test", "all"):
        split_rows = rows if split == "all" else [r for r in rows if r["split"] == split]
        out[split] = {}
        for group in ("common_344", "new_2", "all"):
            gr = split_rows if group == "all" else [
                r for r in split_rows if r.get("truth_group") == group
            ]
            out[split][group] = {
                "all_sizes": calc(gr),
                "<20": calc([r for r in gr if r.get("size_group") == "<20"]),
                ">=20": calc([r for r in gr if r.get("size_group") == ">=20"]),
                "<12": calc([r for r in gr if r.get("size_bin4") == "<12"]),
                "12-<20": calc([r for r in gr if r.get("size_bin4") == "12-<20"]),
                "20-<30": calc([r for r in gr if r.get("size_bin4") == "20-<30"]),
                ">=30": calc([r for r in gr if r.get("size_bin4") == ">=30"]),
            }
    return out


def _coverage_for_split(split: str, rows: list[dict], accounting: dict, eligible_groups: Counter) -> dict:
    src_rows = rows if split == "all" else [r for r in rows if r["split"] == split]
    scored = len(src_rows)
    eligible = int(accounting["eligible_boxes"])
    unassessed = max(0, eligible - scored)
    out: dict = {
        "eligible_boxes": eligible,
        "scored_boxes": scored,
        "unassessed_boxes": unassessed,
        "coverage_scored_over_eligible": round(scored / eligible, 6) if eligible else None,
        "coverage_scored_over_total": round(scored / accounting["total_boxes"], 6) if accounting["total_boxes"] else None,
        "by_group_eligible": dict(sorted(eligible_groups.items())),
    }
    for prefix, label in (("v7", "v7"), ("v8", "v8")):
        top1_hits = sum(1 for r in src_rows if match_code(r["truth"], r[f"{prefix}_top1"] or ""))
        exact_hits = sum(1 for r in src_rows if r["truth"] == r[f"{prefix}_top1"])
        top5_hits = sum(
            1 for r in src_rows
            if any(match_code(r["truth"], p) for p in (r[f"{prefix}_top5"] or []))
        )
        out[label] = {
            "top1_scored": round(top1_hits / scored, 6) if scored else None,
            "top5_scored": round(top5_hits / scored, 6) if scored else None,
            "top1_exact_scored": round(exact_hits / scored, 6) if scored else None,
            "top1_all_eligible": round(top1_hits / eligible, 6) if eligible else None,
            "top5_all_eligible": round(top5_hits / eligible, 6) if eligible else None,
            "top1_exact_all_eligible": round(exact_hits / eligible, 6) if eligible else None,
            "hits_top1": top1_hits,
            "unassessed_treated_not_correct": unassessed,
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classifier v7 vs v8 clean-holdout A/B")
    parser.add_argument("--old-model", default=str(PROJECT / "backend" / "models" / "best_cls257.pt"))
    parser.add_argument("--new-model", default=str(PROJECT / "runs" / "vn_qcvn257_cls_v8" / "weights" / "best.pt"))
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--clean-det", default=str(CLEAN_DET))
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--accounting-only", action="store_true", help="Only count all boxes/outcomes; no model load/inference")
    parser.add_argument(
        "--legacy-fix05-code-map",
        action="store_true",
        help="Map unresolved ID37/31 to legacy P.104/P.123b to reproduce Fix05 artifact accounting",
    )
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)

    clean_det = Path(args.clean_det)
    names82 = [str(n) for n in yaml.safe_load(DATA_82.read_text(encoding="utf-8"))["names"]]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    if args.accounting_only:
        # Classifier vocabulary from the 346-class taxonomy already frozen in
        # the clean v8 builder manifest (no torch/model load required).
        manifest = json.loads((PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json").read_text(encoding="utf-8"))
        taxes = manifest.get("taxonomy") or {}
        allowed = set()
        if isinstance(taxes, dict):
            for key in ("compatible_346_runtime", "class_names", "names", "classes"):
                val = taxes.get(key)
                if isinstance(val, list):
                    allowed = {str(x) for x in val}
                    break
        if not allowed:
            # fallback from dataset class dirs
            allowed = {p.name for p in (PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "train").iterdir() if p.is_dir()}
        allowed |= set(NEW_CLASSES)
        accounting_out = {}
        for split in splits:
            specs, acc = extract_specs(
                split, names82, allowed, clean_det,
                legacy_fix05_code_map=bool(args.legacy_fix05_code_map),
            )
            eligible_groups = Counter(s["truth_group"] for s in specs)
            acc["eligible_groups"] = dict(sorted(eligible_groups.items()))
            acc["balanced"] = bool(acc["balanced_at_extract"])
            accounting_out[split] = acc
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "classifier-clean-holdout-accounting-only",
            "clean_det_dir": str(clean_det),
            "classifier_classes_allowed": len(allowed),
            "legacy_fix05_code_map": bool(args.legacy_fix05_code_map),
            "box_accounting": accounting_out,
        }
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            split: {k: v for k, v in acc.items() if k not in ("skipped_boxes",)} for split, acc in accounting_out.items()
        }, ensure_ascii=False, indent=2))
        return

    old_path = Path(args.old_model)
    new_path = Path(args.new_model)
    for p in (old_path, new_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    from ultralytics import YOLO
    old_model = YOLO(str(old_path))
    new_model = YOLO(str(new_path))
    old_names = model_names(old_model)
    new_names = model_names(new_model)
    old_set = set(old_names.values())
    new_set = set(new_names.values())
    common_344 = sorted((old_set & new_set) - set(NEW_CLASSES))
    new_2 = sorted([c for c in NEW_CLASSES if c in (old_set | new_set)])
    allowed = set(common_344) | set(new_2)
    print(
        f"[INFO] old classes={len(old_set)} new classes={len(new_set)} "
        f"common_344={len(common_344)} new_2={len(new_2)}",
        flush=True,
    )

    all_specs: list[dict] = []
    accounting_by_split: dict[str, dict] = {}
    skipped_all: dict[str, dict] = {}
    eligible_groups: dict[str, Counter] = {}
    for split in splits:
        specs, acc = extract_specs(
            split, names82, allowed, clean_det,
            legacy_fix05_code_map=bool(args.legacy_fix05_code_map),
        )
        if args.limit_per_split > 0 and len(specs) > args.limit_per_split:
            specs = specs[: args.limit_per_split]
            acc["limited_to"] = args.limit_per_split
        all_specs.extend(specs)
        accounting_by_split[split] = acc
        skipped_all[split] = dict(acc["skipped_by_reason"])
        eligible_groups[split] = Counter(s["truth_group"] for s in specs)
        n_pos_skip = sum(1 for b in acc["skipped_boxes"] if b.get("split") == split)
        print(
            f"[EXTRACT] {split}: total_boxes={acc['total_boxes']} eligible={acc['eligible_boxes']} "
            f"crops={len(specs)} skipped_boxes={n_pos_skip} skipped={acc['skipped_by_reason']}",
            flush=True,
        )

    rows: list[dict] = []
    chunk_meta: list[dict] = []
    chunk_crops: list = []
    cur_path = None
    cur_img = None
    cur_img_failed = False

    def record_runtime_skip(meta: dict, reason: str, **details) -> None:
        split = meta.get("split")
        if split not in accounting_by_split:
            return
        acc = accounting_by_split[split]
        skipped_boxes = acc.setdefault("skipped_boxes", [])
        skipped_boxes.append({
            "split": split, "image": meta.get("image"), "box_index": meta.get("box_index"),
            "truth_code": meta.get("truth"), "reason": reason, **details,
        })
        acc["skipped_by_reason"][reason] = int(acc["skipped_by_reason"].get(reason, 0)) + 1

    def process_chunk() -> None:
        nonlocal chunk_meta, chunk_crops
        if not chunk_crops:
            return
        metas = chunk_meta
        crops = chunk_crops
        chunk_meta = []
        chunk_crops = []
        if len(metas) != len(crops):
            for meta in metas:
                record_runtime_skip(meta, "batch_error", detail="internal_len_mismatch")
            return
        try:
            old_preds = predict_chunk(old_model, crops, old_names, args.device, args.batch)
            new_preds = predict_chunk(new_model, crops, new_names, args.device, args.batch)
        except Exception as exc:
            for meta in metas:
                record_runtime_skip(meta, "batch_error", detail=str(exc)[:300])
            return
        if len(old_preds) != len(crops) or len(new_preds) != len(crops):
            for meta in metas:
                record_runtime_skip(
                    meta, "batch_error",
                    detail=f"len_mismatch old={len(old_preds)} new={len(new_preds)} crops={len(crops)}",
                )
            return
        # Explicit length check BEFORE zip (never zip silently truncating).
        for meta, op, np_ in zip(metas, old_preds, new_preds):
            if op is None or np_ is None or op.get("top1") is None or np_.get("top1") is None:
                record_runtime_skip(meta, "missing_prediction")
                continue
            row = dict(meta)
            row["truth_group"] = "new_2" if row["truth"] in new_2 else "common_344"
            row["v7_top1"] = op["top1"]
            row["v7_top5"] = op["top5"]
            row["v8_top1"] = np_["top1"]
            row["v8_top5"] = np_["top5"]
            row["v7_top1_match"] = bool(op["top1"] and match_code(row["truth"], op["top1"]))
            row["v8_top1_match"] = bool(np_["top1"] and match_code(row["truth"], np_["top1"]))
            rows.append(row)

    total = len(all_specs)
    for idx, spec in enumerate(all_specs, 1):
        src = spec["source_image"]
        if src != cur_path:
            cur_path = src
            cur_img = cv2.imread(src)
            cur_img_failed = cur_img is None
        if cur_img_failed or cur_img is None:
            record_runtime_skip(spec, "image_read_error")
            continue
        crop = _crop_from_box(cur_img, spec["box"], pad_ratio=PAD_RATIO, min_side=MIN_CROP_SIDE)
        if crop is None:
            geom = padded_crop_geometry(spec["box"], cur_img.shape[1], cur_img.shape[0])
            reason = "crop_none_below8" if geom["crop_none_below8"] else "crop_none_other"
            record_runtime_skip(spec, reason, detail="crop_from_box_returned_none")
            continue
        meta = {k: v for k, v in spec.items() if k not in ("box", "source_image")}
        chunk_meta.append(meta)
        chunk_crops.append(crop)
        if len(chunk_crops) >= 128:
            process_chunk()
            if idx % 512 == 0:
                print(f"[PRED] {idx}/{total} crops", flush=True)
    process_chunk()

    old_summary = summarize(rows, "v7")
    new_summary = summarize(rows, "v8")

    # Finalize complete accounting per split.
    for split in splits:
        acc = accounting_by_split[split]
        evaluated = sum(1 for r in rows if r["split"] == split)
        runtime_skips = sum(
            1 for b in acc.get("skipped_boxes", [])
            if b.get("reason") in (
                "crop_none_below8", "crop_none_other", "missing_prediction",
                "batch_error", "image_read_error", "invalid_label",
            )
        )
        # extraction already counted crop_none_below8/crop_none_other in skipped boxes;
        # recompute balance directly from the final outcomes list.
        total_outcomes = evaluated + len(acc.get("skipped_boxes", []))
        acc["evaluated_boxes"] = evaluated
        acc["unassessed_eligible_boxes"] = max(0, int(acc["eligible_boxes"]) - evaluated)
        acc["final_total_outcomes"] = total_outcomes
        acc["balanced"] = bool(total_outcomes == int(acc["total_boxes"]))
        acc["coverage_scored_over_total"] = (
            round(evaluated / acc["total_boxes"], 6) if acc["total_boxes"] else None
        )
        acc["coverage_scored_over_eligible"] = (
            round(evaluated / acc["eligible_boxes"], 6) if acc["eligible_boxes"] else None
        )
        acc["eligible_groups"] = dict(sorted(eligible_groups[split].items()))
        if not acc["balanced"]:
            raise RuntimeError(
                f"Unbalanced box accounting for {split}: outcomes={total_outcomes} total_boxes={acc['total_boxes']}"
            )

    coverage = {
        split: _coverage_for_split(split, rows, accounting_by_split[split], eligible_groups[split])
        for split in splits
    }
    # combined all-splits coverage when both splits are present
    if set(("val", "test")).issubset(set(splits)):
        acc_all = {
            "total_boxes": sum(accounting_by_split[s]["total_boxes"] for s in splits),
            "eligible_boxes": sum(accounting_by_split[s]["eligible_boxes"] for s in splits),
            "skipped_by_reason": {},
        }
        coverage["all"] = _coverage_for_split("all", rows, acc_all, Counter())

    def delta_for(group: str, size: str, metric: str):
        a = old_summary["all"][group][size][metric]
        b = new_summary["all"][group][size][metric]
        if a is None or b is None:
            return None
        return round(b - a, 6)

    deltas = {
        split: {
            group: {
                size: {
                    metric: (
                        None if old_summary[split][group][size].get(metric) is None
                        or new_summary[split][group][size].get(metric) is None
                        else round(
                            new_summary[split][group][size][metric]
                            - old_summary[split][group][size][metric], 6
                        )
                    )
                    for metric in ("top1", "top1_exact", "top5")
                }
                for size in ("all_sizes", "<20", ">=20", "<12", "12-<20", "20-<30", ">=30")
            }
            for group in ("common_344", "new_2", "all")
        }
        for split in ("val", "test", "all")
    }

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "classifier-clean-holdout-ab",
        "accounting_version": "fix06-box-accounting-v1",
        "protocol": {
            "clean_det_dir": str(clean_det),
            "splits": splits,
            "common_classes": len(common_344),
            "common_class_list": common_344,
            "new_classes": new_2,
            "pad_ratio": PAD_RATIO,
            "min_crop_side": MIN_CROP_SIDE,
            "size_grouping": "real source-box short side BEFORE padding",
            "note": (
                "Same crop list evaluated for both models, mapped by class name; "
                "344 common classes (346 total minus P.115-3t/P.115-4t) and 2 new classes separate. "
                "Every GT box has one outcome in box_accounting; coverage + unconditional eligible accuracy reported."
            ),
        },
        "models": {
            "v7": {"path": str(old_path), "sha256": sha256_file(old_path), "classes": len(old_set)},
            "v8": {"path": str(new_path), "sha256": sha256_file(new_path), "classes": len(new_set)},
        },
        "samples": {
            "total": len(rows),
            "by_split": dict(Counter(r["split"] for r in rows)),
            "by_group": dict(Counter(r["truth_group"] for r in rows)),
            "by_size": dict(Counter(r["size_group"] for r in rows)),
            "by_split_group_size": {
                split: {
                    group: {
                        size: sum(
                            1 for r in rows
                            if r["split"] == split and r["truth_group"] == group and r["size_group"] == size
                        )
                        for size in ("<20", ">=20")
                    }
                    for group in ("common_344", "new_2")
                }
                for split in splits
            },
            "skipped": skipped_all,
        },
        "box_accounting": accounting_by_split,
        "coverage": coverage,
        "metrics": {"v7": old_summary, "v8": new_summary, "delta_v8_minus_v7": deltas},
        "per_crop": rows,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "samples": payload["samples"]["total"],
        "old": old_summary["all"]["common_344"]["all_sizes"],
        "new": new_summary["all"]["common_344"]["all_sizes"],
        "box_accounting": {
            s: {k: accounting_by_split[s].get(k) for k in (
                "total_boxes", "eligible_boxes", "skipped_by_reason",
                "evaluated_boxes", "balanced",
            )} for s in splits
        },
        "out_json": str(out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
