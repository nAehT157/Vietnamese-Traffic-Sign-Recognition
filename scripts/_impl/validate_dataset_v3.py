"""Automatic Data Quality Gate for clean_det_v3 (exit 0 only if 100% PASS).

Checks (all mandatory):
  1. Image & label integrity:
     - 0 zero-byte / corrupt / undecodable images
     - 0 label syntax errors (strict 5 fields, finite, class 0..81, box inside [0,1])
     - 0 internal duplicate boxes IoU >= 0.85
     - 0 remaining letterbox images in clean_det_v3 (unless intentionally kept)
  2. Absolute anti-leakage:
     - 0 SHA256 intersection train-val / train-test / val-test
     - 0 content_dHash<=6 pairs (original & 8x-reduced) across train-val / train-test / val-test
     - 0 SHA256 and 0 dHash<=6 pairs between train background images and
       negatives100, negatives_extra_50, qcvn257_cls/val/background
  3. Distribution quality:
     - no giant letterbox-induced cluster (max cluster unique SHA after << 2,243 before)
     - train blank/background ratio in target range (or clearly declared pool shortfall)
     - 82-class coverage table train/val/test; exact list of classes <30 boxes in train
       with quantitative addition recommendations for weak classes & multi-sign boards
  4. Classifier cross-check (qcvn257_cls_v9_prep/classifier_data_audit.json):
     - 77 real-image classes vs 268 synthetic-only classes (v8 baseline)
     - v9 planned rebuild from clean_det_v3/train has 0 leakage vs clean_det_v3 val+test
     - ID31/37 (CLS-31/CLS-37) and alias P.122/R.122, P.123c/P.137 impacts documented

Usage:
    python scripts/_impl/validate_dataset_v3.py
Exit code 0 = PASS 100%; non-zero otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.build_clean_holdout_split import _count_cross_near_pairs  # noqa: E402
from scripts._impl.data_cleaning_common import (  # noqa: E402
    IMG_EXTS,
    analyze_image_hashes_v3,
    box_iou,
    detect_letterbox_content,
    load_class_names,
    parse_label_file_strict,
    sha256_file,
)

DEFAULT_DATASET = PROJECT / "preprocessing_output" / "clean_det_v3"
DEFAULT_REPORT_DIR = PROJECT / "preprocessing_output" / "data_cleaning_v3"
DEFAULT_CLS_AUDIT = PROJECT / "preprocessing_output" / "qcvn257_cls_v9_prep" / "classifier_data_audit.json"
DEFAULT_CONTENT_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "content_split" / "clean_split_manifest.json"
DEFAULT_QCVN_VAL_BG = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
DEFAULT_NEG100_MANIFEST = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json"
DEFAULT_NEG_EXTRA_MANIFEST = PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
BEFORE_MAX_CLUSTER_UNIQUE_SHA = 2243
WEAK_CLASS_CODES = (
    "W.201b", "W.224", "W.202b", "W.205a", "W.203c",
    "P.127-80", "P.128", "DP.135", "ID77", "ID11", "ID31",
)
EPS = 1e-6


def _load_package_class_codes(names: list[str]) -> dict[str, dict[str, Any]]:
    """Map code -> {class_id,name,...} for the 82-class detector."""
    out: dict[str, dict[str, Any]] = {}
    try:
        from app.domain.sign_registry import resolve_class

        for cid, name in enumerate(names):
            meta = resolve_class(name, cid) or {}
            code = str(meta.get("code") or f"ID{cid}")
            info = {
                "class_id": cid,
                "name": name,
                "code": code,
                "non_sign": bool(meta.get("non_sign")),
                "unconfirmed_mapping": bool(meta.get("unconfirmed_mapping")),
                "verified": bool(meta.get("verified")),
            }
            out[code] = info
            out[f"ID{cid}"] = info
    except Exception:
        for cid, name in enumerate(names):
            out[f"ID{cid}"] = {"class_id": cid, "name": name, "code": f"ID{cid}"}
    return out


def _load_negatives100(manifest_path: Path, bg_dir: Path) -> list[Path]:
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            names = [str(x) for x in (m.get("forbidden_negative_eval_names") or [])]
            paths = [bg_dir / n for n in names]
            paths = [p for p in paths if p.is_file()]
            if paths:
                return sorted(set(paths))
        except Exception:
            pass
    return []


def _load_negatives_extra(manifest_path: Path, bg_dir: Path) -> list[Path]:
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            paths = []
            for it in m.get("items") or []:
                p = Path(str(it.get("path") or ""))
                if p.is_file():
                    paths.append(p)
                else:
                    alt = bg_dir / str(it.get("image") or "")
                    if alt.is_file():
                        paths.append(alt)
            if paths:
                return sorted(set(paths))
        except Exception:
            pass
    return []


def _analyze_ref_set(paths: list[Path], max_workers: int = 8) -> dict[str, Any]:
    def _one(p: Path) -> tuple[str, dict[str, Any] | None, str]:
        info = analyze_image_hashes_v3(p)
        try:
            sha = sha256_file(p)
        except Exception:
            sha = ""
        return str(p), info, sha

    infos: list[tuple[str, dict[str, Any] | None, str]] = []
    if paths:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            infos = list(pool.map(_one, paths))
    return {
        "count": len(paths),
        "sha256": [sha for _, _, sha in infos if sha],
        "dhash_original": [int(info["dhash_original"]) for _, info, _ in infos if info],
        "dhash_reduced8": [int(info["dhash_reduced8"]) for _, info, _ in infos if info],
        "content_dhash_original": [int(info["content_dhash_original"]) for _, info, _ in infos if info],
        "content_dhash_reduced8": [int(info["content_dhash_reduced8"]) for _, info, _ in infos if info],
        "names": {p.name.lower() for p in paths},
        "stems": {p.stem.lower() for p in paths},
    }


def validate_dataset_v3(
    *,
    dataset_dir: Path | str = DEFAULT_DATASET,
    report_dir: Path | str = DEFAULT_REPORT_DIR,
    cls_audit_path: Path | str = DEFAULT_CLS_AUDIT,
    content_manifest_path: Path | str = DEFAULT_CONTENT_MANIFEST,
    negatives100_manifest: Path | str = DEFAULT_NEG100_MANIFEST,
    negatives_extra_manifest: Path | str = DEFAULT_NEG_EXTRA_MANIFEST,
    qcvn_val_bg_dir: Path | str = DEFAULT_QCVN_VAL_BG,
    extra_forbidden_sets: dict[str, list[Path]] | None = None,
    expected_class_ids: list[int] | None = None,
    drop_train_class_ids: tuple[int, ...] = (54, 55),
    min_background_ratio: float = 0.05,
    max_background_ratio: float = 0.10,
    max_after_cluster_unique_sha: int = 500,
    require_cls_audit: bool = True,
    max_workers: int = 8,
    write_report: bool = True,
) -> dict[str, Any]:
    started = time.time()
    ds = Path(dataset_dir).resolve()
    rep = Path(report_dir).resolve()
    names = load_class_names()
    expected_ids = list(range(82)) if expected_class_ids is None else sorted(int(x) for x in expected_class_ids)
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # ---- 0. Structure ----------------------------------------------------
    structure_ok = ds.is_dir() and all((ds / s / "images").is_dir() and (ds / s / "labels").is_dir() for s in ("train", "val", "test"))
    add_check("dataset_structure_train_val_test", structure_ok, str(ds))
    if not structure_ok:
        payload = {
            "schema": "data-cleaning-v3-validation-gate-v1",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "passed": False,
            "checks": checks,
        }
        return payload

    # ---- 1. Image & label integrity + hashes -----------------------------
    split_images: dict[str, list[Path]] = {}
    split_shas: dict[str, list[str]] = {}
    split_hashes: dict[str, dict[str, list[int]]] = {}
    split_labels: dict[str, list[dict[str, Any]]] = {}
    integrity = {
        "images_total": 0,
        "zero_byte": 0,
        "corrupt_or_undecodable": 0,
        "letterbox_remaining": 0,
        "labels_missing": 0,
        "label_syntax_errors": 0,
        "class_out_of_range": 0,
        "coords_outside_0_1": 0,
        "internal_dup_pairs_iou85": 0,
        "background_images": 0,
        "boxes_total": 0,
    }
    by_split_integrity: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        img_dir = ds / split / "images"
        lbl_dir = ds / split / "labels"
        images = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
        ) if img_dir.is_dir() else []
        split_images[split] = images
        labels_found = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix == ".txt") if lbl_dir.is_dir() else []
        img_stems = {p.stem for p in images}
        stats = {
            "images": len(images),
            "orphan_label_files": len([p for p in labels_found if p.stem not in img_stems]),
            "zero_byte": 0,
            "corrupt_or_undecodable": 0,
            "letterbox_remaining": 0,
            "labels_missing": 0,
            "label_syntax_errors": 0,
            "class_out_of_range": 0,
            "coords_outside_0_1": 0,
            "internal_dup_pairs_iou85": 0,
            "background_images": 0,
            "boxes_total": 0,
        }

        def _proc(path: Path) -> tuple[str, str, dict[str, Any] | None, bool]:
            size0 = path.stat().st_size == 0
            info = None if size0 else analyze_image_hashes_v3(path)
            sha = "" if size0 else (sha256_file(path) if info is not None else "")
            return str(path), sha, info, size0

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            proc = list(pool.map(_proc, images))
        shas: list[str] = []
        d_orig: list[int] = []
        d_red8: list[int] = []
        c_orig: list[int] = []
        c_red8: list[int] = []
        label_rows: list[dict[str, Any]] = []
        for p_str, sha, info, size0 in proc:
            path = Path(p_str)
            if size0:
                stats["zero_byte"] += 1
                integrity["zero_byte"] += 1
                continue
            if info is None:
                stats["corrupt_or_undecodable"] += 1
                integrity["corrupt_or_undecodable"] += 1
                continue
            if info["letterbox"]["has_letterbox"]:
                stats["letterbox_remaining"] += 1
                integrity["letterbox_remaining"] += 1
            shas.append(sha)
            d_orig.append(int(info["dhash_original"]))
            d_red8.append(int(info["dhash_reduced8"]))
            c_orig.append(int(info["content_dhash_original"]))
            c_red8.append(int(info["content_dhash_reduced8"]))
            lbl = lbl_dir / f"{path.stem}.txt"
            if not lbl.is_file():
                stats["labels_missing"] += 1
                integrity["labels_missing"] += 1
                continue
            boxes, errors = parse_label_file_strict(lbl)
            if errors:
                # Distinguish out-of-bounds vs structural errors accurately.
                for e in errors:
                    reason = str(e.get("reason") or "")
                    if reason in ("expected_5_fields", "non_numeric", "non_finite", "non_positive_size", "unreadable_label", "class_out_of_range", "box_outside_image"):
                        if reason == "class_out_of_range":
                            stats["class_out_of_range"] += 1
                            integrity["class_out_of_range"] += 1
                        elif reason == "box_outside_image":
                            stats["coords_outside_0_1"] += 1
                            integrity["coords_outside_0_1"] += 1
                        else:
                            stats["label_syntax_errors"] += 1
                            integrity["label_syntax_errors"] += 1
                label_rows.append({"image": str(path), "boxes": boxes, "errors": errors})
                continue
            # Also strict coordinate bounds check on parsed valid boxes.
            bad_bounds = 0
            for b in boxes:
                x1 = b["cx"] - b["w"] / 2.0
                y1 = b["cy"] - b["h"] / 2.0
                x2 = b["cx"] + b["w"] / 2.0
                y2 = b["cy"] + b["h"] / 2.0
                if x1 < -EPS or y1 < -EPS or x2 > 1.0 + EPS or y2 > 1.0 + EPS:
                    bad_bounds += 1
            if bad_bounds:
                stats["coords_outside_0_1"] += bad_bounds
                integrity["coords_outside_0_1"] += bad_bounds
            dup_pairs = 0
            for i in range(len(boxes)):
                a = (boxes[i]["cx"], boxes[i]["cy"], boxes[i]["w"], boxes[i]["h"])
                for j in range(i + 1, len(boxes)):
                    b = (boxes[j]["cx"], boxes[j]["cy"], boxes[j]["w"], boxes[j]["h"])
                    if box_iou(a, b) >= 0.85:
                        dup_pairs += 1
            if dup_pairs:
                stats["internal_dup_pairs_iou85"] += dup_pairs
                integrity["internal_dup_pairs_iou85"] += dup_pairs
            if len(boxes) == 0:
                stats["background_images"] += 1
                integrity["background_images"] += 1
            stats["boxes_total"] += len(boxes)
            integrity["boxes_total"] += len(boxes)
            label_rows.append({"image": str(path), "boxes": boxes, "errors": []})
        split_shas[split] = shas
        split_hashes[split] = {
            "dhash_original": d_orig,
            "dhash_reduced8": d_red8,
            "content_dhash_original": c_orig,
            "content_dhash_reduced8": c_red8,
        }
        split_labels[split] = label_rows
        integrity["images_total"] += stats["images"]
        by_split_integrity[split] = stats

    add_check("zero_byte_and_corrupt_images", integrity["zero_byte"] == 0 and integrity["corrupt_or_undecodable"] == 0,
              {"zero_byte": integrity["zero_byte"], "corrupt_or_undecodable": integrity["corrupt_or_undecodable"], "total_images": integrity["images_total"]})
    add_check("label_syntax_and_bounds_schema", integrity["labels_missing"] == 0 and integrity["label_syntax_errors"] == 0 and integrity["class_out_of_range"] == 0 and integrity["coords_outside_0_1"] == 0,
              {k: integrity[k] for k in ("labels_missing", "label_syntax_errors", "class_out_of_range", "coords_outside_0_1")})
    add_check("no_internal_duplicate_boxes_iou85", integrity["internal_dup_pairs_iou85"] == 0,
              {"internal_dup_pairs_iou85": integrity["internal_dup_pairs_iou85"]})
    add_check("letterbox_removed_from_dataset_images", integrity["letterbox_remaining"] == 0,
              {"letterbox_remaining": integrity["letterbox_remaining"]})

    # ---- 2. Anti-leakage: splits SHA + content_dHash ----------------------
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    sha_overlap = {}
    content_orig_overlap = {}
    content_red8_overlap = {}
    full_orig_overlap = {}
    full_red8_overlap = {}
    for a, b in pairs:
        sha_overlap[f"{a}-{b}"] = len(set(split_shas[a]) & set(split_shas[b]))
        content_orig_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            split_hashes[a]["content_dhash_original"], split_hashes[b]["content_dhash_original"], 6
        )
        content_red8_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            split_hashes[a]["content_dhash_reduced8"], split_hashes[b]["content_dhash_reduced8"], 6
        )
        full_orig_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            split_hashes[a]["dhash_original"], split_hashes[b]["dhash_original"], 6
        )
        full_red8_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            split_hashes[a]["dhash_reduced8"], split_hashes[b]["dhash_reduced8"], 6
        )
    split_leak_zero = bool(
        all(v == 0 for v in sha_overlap.values())
        and all(v == 0 for v in content_orig_overlap.values())
        and all(v == 0 for v in content_red8_overlap.values())
    )
    add_check("split_sha256_overlap_zero", all(v == 0 for v in sha_overlap.values()), sha_overlap)
    add_check("split_content_dhash_le6_zero_both_resolutions", split_leak_zero, {
        "content_dhash_original_le6": content_orig_overlap,
        "content_dhash_reduced8_le6": content_red8_overlap,
        "threshold": 6,
    })

    # ---- 3. Background anti-leakage --------------------------------------
    train_bg_paths = []
    for row in split_labels["train"]:
        if len(row["boxes"]) == 0 and not row["errors"]:
            train_bg_paths.append(Path(row["image"]))
    bg_dir = Path(qcvn_val_bg_dir)
    neg100_paths = _load_negatives100(Path(negatives100_manifest), bg_dir)
    neg_extra_paths = _load_negatives_extra(Path(negatives_extra_manifest), bg_dir)
    val_bg_paths = sorted(
        p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    ) if bg_dir.is_dir() else []
    bg_sets: dict[str, list[Path]] = {
        "negatives100": neg100_paths,
        "negatives_extra_50": neg_extra_paths,
        "qcvn257_cls_val_background": val_bg_paths,
    }
    if extra_forbidden_sets:
        bg_sets.update(extra_forbidden_sets)
    train_bg_analysis = _analyze_ref_set(train_bg_paths, max_workers=max_workers)
    bg_leak_report: dict[str, Any] = {}
    bg_leak_zero = True
    for set_name, paths in bg_sets.items():
        ref = _analyze_ref_set(paths, max_workers=max_workers)
        sha_ov = len(set(train_bg_analysis["sha256"]) & set(ref["sha256"]))
        # name-level overlap is not required for subsets but reported for transparency
        name_ov = len((train_bg_analysis["names"] | train_bg_analysis["stems"]) & (ref["names"] | ref["stems"]))
        dh_orig = _count_cross_near_pairs(train_bg_analysis["dhash_original"], ref["dhash_original"], 6)
        dh_red8 = _count_cross_near_pairs(train_bg_analysis["dhash_reduced8"], ref["dhash_reduced8"], 6)
        cdh_orig = _count_cross_near_pairs(train_bg_analysis["content_dhash_original"], ref["content_dhash_original"], 6)
        cdh_red8 = _count_cross_near_pairs(train_bg_analysis["content_dhash_reduced8"], ref["content_dhash_reduced8"], 6)
        zero = bool(sha_ov == 0 and dh_orig == 0 and dh_red8 == 0 and cdh_orig == 0 and cdh_red8 == 0 and name_ov == 0)
        if not zero:
            bg_leak_zero = False
        bg_leak_report[set_name] = {
            "reference_images": ref["count"],
            "sha256_overlap": sha_ov,
            "name_or_stem_overlap": name_ov,
            "dhash_original_le6_pairs": int(dh_orig),
            "dhash_reduced8_le6_pairs": int(dh_red8),
            "content_dhash_original_le6_pairs": int(cdh_orig),
            "content_dhash_reduced8_le6_pairs": int(cdh_red8),
            "zero_leak": zero,
        }
    add_check("background_train_vs_negatives_sha_and_dhash_le6_zero", bg_leak_zero, {
        "train_background_images": len(train_bg_paths),
        "sets": bg_leak_report,
    })

    # ---- 4. Distribution: cluster size / background ratio / coverage ------
    # Note: added backgrounds (256x256) have no cluster_id; use cleaning manifest
    # records with cluster_id, or content split manifest if absent.
    cluster_max_after = 0
    cluster_count_after = 0
    clean_manifest_path = ds / "_cleaning_manifest.json"
    clean_manifest = json.loads(clean_manifest_path.read_text(encoding="utf-8")) if clean_manifest_path.is_file() else {}
    cluster_shas: dict[str, set[str]] = defaultdict(set)
    images_payload = clean_manifest.get("images") or []
    if isinstance(images_payload, dict):
        manifest_images_iter = [
            rec
            for split_name in ("train", "val", "test")
            for rec in (images_payload.get(split_name) or [])
            if isinstance(rec, dict)
        ]
    else:
        manifest_images_iter = [rec for rec in images_payload if isinstance(rec, dict)]
    for rec in manifest_images_iter:
        cid = rec.get("cluster_id")
        if cid is None:
            continue
        cluster_shas[str(cid)].add(str(rec.get("sha256_source") or rec.get("sha256_output")))
    if cluster_shas:
        cluster_max_after = max(len(v) for v in cluster_shas.values())
        cluster_count_after = len(cluster_shas)
    elif Path(content_manifest_path).is_file():
        cm = json.loads(Path(content_manifest_path).read_text(encoding="utf-8"))
        for split in ("train", "val", "test"):
            for row in (cm.get("splits") or {}).get(split, {}).get("images_list") or []:
                cluster_shas[str(row["cluster_id"])].add(str(row["sha256"]))
        if cluster_shas:
            cluster_max_after = max(len(v) for v in cluster_shas.values())
            cluster_count_after = len(cluster_shas)
    cluster_ok = bool(
        cluster_max_after > 0
        and cluster_max_after < BEFORE_MAX_CLUSTER_UNIQUE_SHA
        and cluster_max_after <= int(max_after_cluster_unique_sha)
    )
    add_check("no_giant_letterbox_cluster_after_content_dhash", cluster_ok, {
        "before_fix04_max_cluster_unique_sha": BEFORE_MAX_CLUSTER_UNIQUE_SHA,
        "after_content_dhash_max_cluster_unique_sha": cluster_max_after,
        "after_cluster_count": cluster_count_after,
        "after_limit": int(max_after_cluster_unique_sha),
    })

    train_total = max(1, len(split_images["train"]))
    train_bg_count = len(train_bg_paths)
    bg_ratio = round(train_bg_count / train_total, 6)
    bg_manifest = clean_manifest.get("background") or {}
    pool_shortfall = bool(
        isinstance(bg_manifest, dict)
        and (
            int(bg_manifest.get("shortfall_vs_target") or 0) > 0
            or int((bg_manifest.get("candidate_pool") or {}).get("eligible_after_exclusion") or 999999)
            < int(bg_manifest.get("added_backgrounds") or 0) + 1
        )
    )
    bg_ratio_ok = bool(min_background_ratio <= bg_ratio <= max_background_ratio)
    add_check(
        "train_background_ratio_in_target_range",
        bg_ratio_ok or (pool_shortfall and bg_ratio < max_background_ratio),
        {
            "train_images": train_total,
            "train_background_images": train_bg_count,
            "train_background_ratio": bg_ratio,
            "target_range": [min_background_ratio, max_background_ratio],
            "within_7_8_percent_recommended": bool(0.07 <= bg_ratio <= 0.08),
            "pool_shortfall_declared": pool_shortfall,
            "background_manifest_summary": {
                k: bg_manifest.get(k)
                for k in ("added_backgrounds", "existing_train_blank_images", "total_train_backgrounds", "achieved_background_ratio", "shortfall_vs_target", "candidate_pool", "forbidden_sets")
            } if isinstance(bg_manifest, dict) else None,
        },
    )

    # Coverage table 82 classes
    coverage_rows: list[dict[str, Any]] = []
    class_ids_all = expected_ids
    per_class_split: dict[str, dict[int, dict[str, int]]] = {
        s: {cid: {"boxes": 0, "images": 0} for cid in class_ids_all} for s in ("train", "val", "test")
    }
    for split in ("train", "val", "test"):
        for row in split_labels[split]:
            seen: set[int] = set()
            for b in row["boxes"]:
                cid = int(b["class_id"])
                if cid not in per_class_split[split]:
                    continue
                per_class_split[split][cid]["boxes"] += 1
                seen.add(cid)
            for cid in seen:
                per_class_split[split][cid]["images"] += 1
    code_map = _load_package_class_codes(names)
    weak_targets = []
    for cid in class_ids_all:
        name = names[cid] if cid < len(names) else f"class_{cid}"
        tr = per_class_split["train"][cid]
        va = per_class_split["val"][cid]
        te = per_class_split["test"][cid]
        row = {
            "class_id": cid,
            "name": name,
            "train_boxes": tr["boxes"],
            "train_images": tr["images"],
            "val_boxes": va["boxes"],
            "val_images": va["images"],
            "test_boxes": te["boxes"],
            "test_images": te["images"],
            "low_train_lt30": tr["boxes"] < 30,
        }
        coverage_rows.append(row)
    # exact list of classes with <30 boxes in train
    weak_lt30 = [
        {"class_id": r["class_id"], "name": r["name"], "train_boxes": r["train_boxes"], "train_images": r["train_images"],
         "val_boxes": r["val_boxes"], "test_boxes": r["test_boxes"],
         "intentionally_dropped_from_train": bool(r["class_id"] in set(drop_train_class_ids)),
         "deficit_to_30_boxes": max(0, 30 - r["train_boxes"]),
         "suggested_additional_real_images": (
             int(math.ceil(max(0, 30 - r["train_boxes"]) / max(1.0, r["train_boxes"] / max(1, r["train_images"]))))
             if r["train_boxes"] > 0 else 30
         )}
        for r in coverage_rows if r["low_train_lt30"]
    ]
    weak_lt30_signal = [
        r for r in weak_lt30 if not r["intentionally_dropped_from_train"]
    ]
    weak_lt30_val = [
        {"class_id": r["class_id"], "name": r["name"], "val_boxes": r["val_boxes"],
         "deficit_to_30_boxes": max(0, 30 - r["val_boxes"])}
        for r in coverage_rows if r["val_boxes"] < 30
    ]
    weak_lt30_test = [
        {"class_id": r["class_id"], "name": r["name"], "test_boxes": r["test_boxes"],
         "deficit_to_30_boxes": max(0, 30 - r["test_boxes"])}
        for r in coverage_rows if r["test_boxes"] < 30
    ]
    # Coverage counts vs expected; train may miss exactly drop_train_class_ids
    covered = {s: sum(1 for cid in class_ids_all if per_class_split[s][cid]["boxes"] > 0) for s in ("train", "val", "test")}
    missing = {
        s: [cid for cid in class_ids_all if per_class_split[s][cid]["boxes"] == 0]
        for s in ("train", "val", "test")
    }
    expected_train_missing = sorted(set(drop_train_class_ids) & set(class_ids_all))
    train_cov_ok = bool(set(missing["train"]) <= set(expected_train_missing))
    val_cov_ok = len(missing["val"]) == 0
    test_cov_ok = len(missing["test"]) == 0
    add_check("class_coverage_val_test_all_train_all_except_dropped_nonsign", bool(train_cov_ok and val_cov_ok and test_cov_ok), {
        "expected_classes": len(class_ids_all),
        "covered_train": covered["train"],
        "covered_val": covered["val"],
        "covered_test": covered["test"],
        "missing_train": missing["train"],
        "missing_val": missing["val"],
        "missing_test": missing["test"],
        "intentional_drop_train_ids": list(drop_train_class_ids),
    })

    # Named weak-class quantitative recommendations
    named_codes = list(WEAK_CLASS_CODES)
    weak_named: list[dict[str, Any]] = []
    for code_key in named_codes:
        info = code_map.get(code_key)
        if info is None:
            # accept codes directly from runtime map
            found = next((v for v in code_map.values() if v.get("code") == code_key), None)
            info = found
        if info is None:
            continue
        cid = int(info["class_id"])
        if cid not in per_class_split["train"]:
            continue
        tr = per_class_split["train"][cid]
        va = per_class_split["val"][cid]
        te = per_class_split["test"][cid]
        avg_per_img = tr["boxes"] / max(1, tr["images"])
        val_avg = va["boxes"] / max(1, va["images"])
        test_avg = te["boxes"] / max(1, te["images"])
        deficit_tr = max(0, 30 - tr["boxes"])
        deficit_va = max(0, 30 - va["boxes"])
        deficit_te = max(0, 30 - te["boxes"])
        sug_tr = int(math.ceil(deficit_tr / max(1.0, avg_per_img))) if deficit_tr > 0 else 0
        sug_va = int(math.ceil(deficit_va / max(1.0, val_avg))) if deficit_va > 0 else 0
        sug_te = int(math.ceil(deficit_te / max(1.0, test_avg))) if deficit_te > 0 else 0
        weak_named.append({
            "requested_key": code_key,
            "class_id": cid,
            "code": info.get("code"),
            "name": info.get("name") or (names[cid] if cid < len(names) else ""),
            "train_boxes": tr["boxes"],
            "train_images": tr["images"],
            "val_boxes": va["boxes"],
            "val_images": va["images"],
            "test_boxes": te["boxes"],
            "test_images": te["images"],
            "target_min_boxes_per_split": 30,
            "deficit_boxes_to_30": deficit_tr,
            "deficit_train_to_30": deficit_tr,
            "deficit_val_to_30": deficit_va,
            "deficit_test_to_30": deficit_te,
            "avg_boxes_per_image": round(avg_per_img, 3),
            "suggested_additional_real_images": sug_tr,
            "suggested_additional_real_images_train": sug_tr,
            "suggested_additional_real_images_val": sug_va,
            "suggested_additional_real_images_test": sug_te,
            "suggested_additional_real_images_total": int(sug_tr + sug_va + sug_te),
        })
    # Multi-sign image stats (>=2 boxes)
    multi_sign = {}
    multi_class_counts: Counter[int] = Counter()
    for split in ("train", "val", "test"):
        rows = split_labels[split]
        imgs2 = [r for r in rows if len(r["boxes"]) >= 2 and not r["errors"]]
        hist = Counter(min(len(r["boxes"]), 6) for r in imgs2)
        multi_sign[split] = {
            "images_with_ge2_boxes": len(imgs2),
            "boxes_in_multi_sign_images": sum(len(r["boxes"]) for r in imgs2),
            "box_count_histogram_2_3_4_5_6plus": {str(k): int(hist.get(k, 0)) for k in range(2, 7)},
        }
        if split == "train":
            for r in imgs2:
                for cid in sorted({int(b["class_id"]) for b in r["boxes"]}):
                    multi_class_counts[cid] += 1
    add_check("weak_class_and_multisign_recommendations_generated", len(weak_named) > 0, {
        "named_weak_classes": weak_named,
        "multi_sign_board_stats": multi_sign,
        "top_classes_in_multisign_train": [
            {"class_id": cid, "name": names[cid] if cid < len(names) else f"class_{cid}", "images_with_class_in_multi_sign": int(cnt)}
            for cid, cnt in multi_class_counts.most_common(15)
        ],
        "multisign_recommendation": "Add real street images containing 2-4 distinct signs per frame (also covering W.201b, W.224, W.202b, W.205a, W.203c, P.127-80, P.128, DP.135, ID77, ID11, ID31) so the detector learns co-occurrence/occlusion; current multi-sign coverage reported above.",
    })


    # ---- 6. v3.1 per-class stratification & background provenance --------
    # Check #14 data: clusters per class from clean_split_manifest + actual
    # boxes per class already parsed from clean_det_v3/{train,val,test}.
    strat_clusters_by_split: dict[str, dict[int, set[str]]] = {
        s: defaultdict(set) for s in ("train", "val", "test")
    }
    content_manifest_obj: dict[str, Any] = {}
    if Path(content_manifest_path).is_file():
        try:
            content_manifest_obj = json.loads(Path(content_manifest_path).read_text(encoding="utf-8"))
        except Exception:
            content_manifest_obj = {}
    def _manifest_rows_for_split(manifest_obj: dict[str, Any], split_name: str) -> list[dict[str, Any]]:
        entry = (manifest_obj.get("splits") or {}).get(split_name)
        if isinstance(entry, dict):
            rows = entry.get("images_list") or []
        elif isinstance(entry, list):
            rows = entry
        else:
            rows = []
        return [r for r in rows if isinstance(r, dict)]
    for split_name in ("train", "val", "test"):
        for row in _manifest_rows_for_split(content_manifest_obj, split_name):
            cid_cluster = str(row.get("cluster_id"))
            class_ids_row = {int(c) for c in (row.get("classes") or [])}
            if not class_ids_row:
                class_ids_row = {int(b[0]) for b in (row.get("boxes") or []) if b}
            for cid in class_ids_row:
                strat_clusters_by_split[split_name][cid].add(cid_cluster)
    total_clusters_by_class: dict[int, int] = {}
    for cid in expected_ids:
        union_ids: set[str] = set()
        for split_name in ("train", "val", "test"):
            union_ids |= strat_clusters_by_split[split_name].get(cid, set())
        total_clusters_by_class[cid] = len(union_ids)
    sign_class_ids: list[int] = []
    for cid in expected_ids:
        info = code_map.get(f"ID{cid}") if isinstance(code_map, dict) else None
        if not (info and info.get("non_sign")):
            sign_class_ids.append(cid)
    min10_violations = []
    min30_violations = []
    for cid in expected_ids:
        total_cl = total_clusters_by_class.get(cid, 0)
        for split_name in ("val", "test"):
            cnt_cl = len(strat_clusters_by_split[split_name].get(cid, set()))
            if total_cl >= 10 and cnt_cl < 2:
                min10_violations.append({"class_id": cid, "split": split_name, "clusters": cnt_cl, "total_clusters": total_cl})
            if total_cl >= 30 and cnt_cl < 4:
                min30_violations.append({"class_id": cid, "split": split_name, "clusters": cnt_cl, "total_clusters": total_cl})
    cls_eq1_box = {
        s: sorted(cid for cid in expected_ids if per_class_split[s][cid]["boxes"] == 1)
        for s in ("train", "val", "test")
    }
    cls_lt5_box = {
        s: sorted(cid for cid in expected_ids if per_class_split[s][cid]["boxes"] < 5)
        for s in ("train", "val", "test")
    }
    box_stats_per_class = {}
    for s in ("train", "val", "test"):
        vals = sorted(per_class_split[s][cid]["boxes"] for cid in expected_ids)
        if vals:
            box_stats_per_class[s] = {
                "min": int(vals[0]),
                "median": float(statistics.median(vals)),
                "max": int(vals[-1]),
            }
        else:
            box_stats_per_class[s] = {"min": 0, "median": 0.0, "max": 0}
    eq1_box_sign_violations = [
        {"class_id": cid, "split": s, "boxes": per_class_split[s][cid]["boxes"],
         "total_clusters": total_clusters_by_class.get(cid, 0)}
        for cid in sign_class_ids
        if total_clusters_by_class.get(cid, 0) >= 10
        for s in ("val", "test")
        if per_class_split[s][cid]["boxes"] == 1
    ]
    reversal_val_gt_train = [
        {"class_id": cid, "train_boxes": per_class_split["train"][cid]["boxes"],
         "val_boxes": per_class_split["val"][cid]["boxes"]}
        for cid in sign_class_ids
        if per_class_split["val"][cid]["boxes"] > per_class_split["train"][cid]["boxes"]
    ]
    reversal_test_gt_train = [
        {"class_id": cid, "train_boxes": per_class_split["train"][cid]["boxes"],
         "test_boxes": per_class_split["test"][cid]["boxes"]}
        for cid in sign_class_ids
        if per_class_split["test"][cid]["boxes"] > per_class_split["train"][cid]["boxes"]
    ]
    strat_ok = bool(
        not min10_violations
        and not min30_violations
        and not eq1_box_sign_violations
        and not reversal_val_gt_train
        and not reversal_test_gt_train
    )
    strat_detail = {
        "passed": strat_ok,
        "cls_eq1_box": cls_eq1_box,
        "cls_eq1_box_counts": {s: len(v) for s, v in cls_eq1_box.items()},
        "cls_lt5_box": cls_lt5_box,
        "cls_lt5_box_counts": {s: len(v) for s, v in cls_lt5_box.items()},
        "box_stats_per_class": box_stats_per_class,
        "min_clusters_val_test_for_ge10_total_violations": min10_violations,
        "min_clusters_val_test_for_ge30_total_violations": min30_violations,
        "eq1_box_sign_violations": eq1_box_sign_violations,
        "reversal_val_boxes_gt_train_boxes": reversal_val_gt_train,
        "reversal_test_boxes_gt_train_boxes": reversal_test_gt_train,
        "sign_class_ids_count": len(sign_class_ids),
        "cluster_counts_by_split": {
            s: {str(cid): len(strat_clusters_by_split[s].get(cid, set())) for cid in expected_ids}
            for s in ("train", "val", "test")
        },
        "total_clusters_by_class": {str(cid): total_clusters_by_class.get(cid, 0) for cid in expected_ids},
    }

    # Check #15 data: background parent provenance strictly train-only.
    bg_sel_file = ds / "background_selection.json"
    if not bg_sel_file.is_file():
        bg_sel_file = rep / "background_selection_v3.json"
    bg_payload: dict[str, Any] = {}
    bg_load_error = ""
    if bg_sel_file.is_file():
        try:
            bg_payload = json.loads(bg_sel_file.read_text(encoding="utf-8"))
        except Exception as exc:
            bg_load_error = str(exc)
    selected_bg = bg_payload.get("selected") or []
    valtest_shas: set[str] = set(split_shas.get("val", []) + split_shas.get("test", []))
    valtest_clusters: set[str] = set()
    for split_name in ("val", "test"):
        for row in _manifest_rows_for_split(content_manifest_obj, split_name):
            if row.get("sha256"):
                valtest_shas.add(str(row["sha256"]))
            if row.get("cluster_id"):
                valtest_clusters.add(str(row["cluster_id"]))
    clean_images_payload = clean_manifest.get("images") or []
    if isinstance(clean_images_payload, dict):
        clean_images_iter = [
            (split_name, rec)
            for split_name in ("train", "val", "test")
            for rec in (clean_images_payload.get(split_name) or [])
            if isinstance(rec, dict)
        ]
    else:
        clean_images_iter = [
            (str(rec.get("output_image", "")).split("/", 1)[0], rec)
            for rec in clean_images_payload if isinstance(rec, dict)
        ]
    for split_name, rec in clean_images_iter:
        if split_name not in ("val", "test"):
            continue
        for k in ("sha256_source", "sha256_output", "sha256"):
            if rec.get(k):
                valtest_shas.add(str(rec[k]))
        if rec.get("cluster_id"):
            valtest_clusters.add(str(rec["cluster_id"]))
    old_source_markers = ("qcvn257_cls/train/background", "qcvn257_cls_v8/train/background")
    old_source_violations = []
    parent_valtest_leaks = []
    sources_seen: Counter[str] = Counter()
    parent_splits_seen: Counter[str] = Counter()
    selected_outputs_present = 0
    for rec in selected_bg:
        if not isinstance(rec, dict):
            continue
        src = str(rec.get("source") or "")
        sources_seen[src] += 1
        parent_splits_seen[str(rec.get("parent_split") or "")] += 1
        blob = " ".join(str(rec.get(k) or "") for k in ("source", "parent_image", "parent_source_image", "source_path", "parent_source")).replace("\\", "/").lower()
        if any(marker in blob for marker in old_source_markers) or src not in ("clean_det_v3/train_gt_free_crop", "dataset/background_pool"):
            old_source_violations.append({"output_image": rec.get("output_image"), "source": src, "parent_image": rec.get("parent_image")})
        reasons = []
        psha = str(rec.get("parent_sha256") or "")
        pout = str(rec.get("parent_output_sha256") or "")
        pcid = str(rec.get("parent_cluster_id") or "")
        pimg = str(rec.get("parent_image") or "").replace("\\", "/")
        if psha and psha in valtest_shas:
            reasons.append("parent_sha256_in_val_test")
        if pout and pout in valtest_shas:
            reasons.append("parent_output_sha256_in_val_test")
        if pcid and pcid in valtest_clusters:
            reasons.append("parent_cluster_id_in_val_test")
        if pimg and ("/clean_det_v3/val/" in pimg or "/clean_det_v3/test/" in pimg or pimg.startswith("val/") or pimg.startswith("test/")):
            reasons.append("parent_image_in_val_test")
        if src == "clean_det_v3/train_gt_free_crop" and str(rec.get("parent_split") or "") != "train":
            reasons.append("parent_split_not_train")
        if reasons:
            parent_valtest_leaks.append({"output_image": rec.get("output_image"), "reasons": reasons})
        oi = str(rec.get("output_image") or "")
        ol = str(rec.get("output_label") or "")
        if oi and ol and (ds / oi).is_file() and (ds / ol).is_file():
            selected_outputs_present += 1
    verify_sheet_candidates = [
        rep / "background_v3_verify_sheet.jpg",
        ds.parent / "data_cleaning_v3" / "background_v3_verify_sheet.jpg",
    ]
    if isinstance(bg_payload.get("verify_sheet"), dict) and bg_payload["verify_sheet"].get("path"):
        verify_sheet_candidates.append(Path(str(bg_payload["verify_sheet"]["path"])))
    verify_sheet_existing = next(
        (p for p in verify_sheet_candidates if p.is_file() and p.stat().st_size > 0), None
    )
    payload_parent_in_val_test = None
    if isinstance(bg_payload.get("parent_provenance"), dict):
        payload_parent_in_val_test = bg_payload["parent_provenance"].get("parent_in_val_test")
    prov_ok = bool(
        bg_sel_file.is_file()
        and not bg_load_error
        and len(selected_bg) > 0
        and not old_source_violations
        and not parent_valtest_leaks
        and verify_sheet_existing is not None
        and selected_outputs_present == len(selected_bg)
        and (payload_parent_in_val_test in (None, 0))
    )
    prov_detail = {
        "passed": prov_ok,
        "background_selection_path": str(bg_sel_file),
        "selected_new_backgrounds": len(selected_bg),
        "sources_seen": dict(sources_seen),
        "parent_splits_seen": dict(parent_splits_seen),
        "old_qcvn_background_source_violations": old_source_violations[:20],
        "old_qcvn_background_source_violation_count": len(old_source_violations),
        "parent_in_val_test_count": len(parent_valtest_leaks),
        "parent_valtest_leaks": parent_valtest_leaks[:20],
        "payload_parent_in_val_test": payload_parent_in_val_test,
        "verify_sheet_path": str(verify_sheet_existing) if verify_sheet_existing else str(rep / "background_v3_verify_sheet.jpg"),
        "verify_sheet_exists": verify_sheet_existing is not None,
        "selected_outputs_present": selected_outputs_present,
        "background_load_error": bg_load_error,
    }

    # ---- 5. Classifier audit cross-check ---------------------------------
    cls_audit_file = Path(cls_audit_path)
    cls_ok = False
    cls_detail: dict[str, Any] = {"path": str(cls_audit_file), "exists": cls_audit_file.is_file()}
    if cls_audit_file.is_file():
        try:
            ca = json.loads(cls_audit_file.read_text(encoding="utf-8"))
            v8 = ca.get("classifier_v8_stats") or {}
            leak = (ca.get("leakage_audit") or {}).get("v9_planned_rebuild_from_clean_det_v3_train") or {}
            impact = ca.get("mapping_31_37_alias_audit") or {}
            cls_detail.update(
                {
                    "classes_with_real_train_images": v8.get("classes_with_real_train_images"),
                    "classes_synthetic_only": v8.get("classes_synthetic_only"),
                    "sign_classes": v8.get("sign_classes"),
                    "v8_leakage_zero": ((ca.get("leakage_audit") or {}).get("v8_real_crop_source_pool") or {}).get("leakage_zero"),
                    "v8_leakage_status": ((ca.get("leakage_audit") or {}).get("v8_real_crop_source_pool") or {}).get("status"),
                    "v9_planned_leakage_zero": leak.get("leakage_zero"),
                    "v9_planned_sha_overlap": leak.get("sha256_overlap_count"),
                    "v9_planned_content_dhash_orig_pairs": leak.get("content_dhash_original_le_6_cross_pairs"),
                    "v9_planned_content_dhash_red8_pairs": leak.get("content_dhash_reduced8_le_6_cross_pairs"),
                    "id31_id37_documented": bool((impact.get("id31_id37_impact") or {}).get("impact_note")),
                    "cls31_in_taxonomy": (impact.get("id31_id37_impact") or {}).get("classifier_taxonomy_has_CLS_31"),
                    "cls37_in_taxonomy": (impact.get("id31_id37_impact") or {}).get("classifier_taxonomy_has_CLS_37"),
                    "alias_documented": bool((impact.get("alias_classes_impact") or {}).get("impact_note")),
                }
            )
            cls_ok = bool(
                v8.get("classes_with_real_train_images") == 77
                and v8.get("classes_synthetic_only") == 268
                and v8.get("sign_classes") == 345
                and leak.get("leakage_zero") is True
                and leak.get("sha256_overlap_count") == 0
                and leak.get("content_dhash_original_le_6_cross_pairs") == 0
                and leak.get("content_dhash_reduced8_le_6_cross_pairs") == 0
                and cls_detail["id31_id37_documented"]
                and cls_detail["alias_documented"]
            )
        except Exception as exc:
            cls_detail["error"] = str(exc)
    cls_check_ok = (not require_cls_audit) or cls_ok
    add_check("classifier_data_audit_v9_prep", cls_check_ok, cls_detail)
    add_check("per_class_stratification_balanced", strat_ok, strat_detail)
    add_check("background_parent_provenance_strictly_train_only", prov_ok, prov_detail)

    passed = all(bool(c["passed"]) for c in checks)
    payload = {
        "schema": "data-cleaning-v3-validation-gate-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/validate_dataset_v3.py",
        "dataset_dir": str(ds),
        "passed": bool(passed),
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
        "overlap_table": {
            "sha256_overlap": sha_overlap,
            "content_dhash_original_le6": content_orig_overlap,
            "content_dhash_reduced8_le6": content_red8_overlap,
            "full_image_dhash_original_le6_info": full_orig_overlap,
            "full_image_dhash_reduced8_le6_info": full_red8_overlap,
        },
        "integrity": integrity,
        "by_split_integrity": by_split_integrity,
        "background_leakage": {
            "train_background_images": len(train_bg_paths),
            "train_background_ratio": bg_ratio,
            "sets": bg_leak_report,
        },
        "coverage_82_classes": {
            "table": coverage_rows,
            "classes_lt30_boxes_train": weak_lt30,
            "signal_classes_lt30_boxes_train_excluding_intentional_drop": weak_lt30_signal,
            "classes_lt30_boxes_val": weak_lt30_val,
            "classes_lt30_boxes_test": weak_lt30_test,
            "named_weak_class_recommendations": weak_named,
            "multi_sign_board_stats": multi_sign,
        },
        "stratification_balanced": strat_detail,
        "background_parent_provenance": prov_detail,
        "elapsed_s": round(time.time() - started, 2),
    }
    if write_report:
        rep.mkdir(parents=True, exist_ok=True)
        (rep / "validation_report_v3.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (rep / "validation_report_v3.md").write_text(_render_md(payload), encoding="utf-8")
    return payload


def _render_md(payload: dict[str, Any]) -> str:
    lines = []
    lines.append("# Clean_det_v3 Data Quality Gate — validation report")
    lines.append("")
    lines.append(f"- Generated: {payload['generated_at']}")
    lines.append(f"- Dataset: `{payload['dataset_dir']}`")
    lines.append(f"- Result: **{'PASS 100%' if payload['passed'] else 'FAIL'}** ({payload['checks_passed']}/{payload['checks_total']} checks)")
    lines.append("")
    lines.append("| Check | Result | Detail |")
    lines.append("|---|---|---|")
    for c in payload["checks"]:
        detail = json.dumps(c["detail"], ensure_ascii=False)
        if len(detail) > 700:
            detail = detail[:700] + "…"
        lines.append(f"| `{c['name']}` | {'PASS' if c['passed'] else '**FAIL**'} | `{detail.replace('|', '/')}` |")
    lines.append("")
    lines.append("## Overlap table (required all zero)")
    lines.append("")
    lines.append("| Pair | SHA256 overlap | content_dHash orig <=6 | content_dHash red8 <=6 |")
    lines.append("|---|---:|---:|---:|")
    ot = payload["overlap_table"]
    for pair in ("train-val", "train-test", "val-test"):
        lines.append(
            f"| {pair} | {ot['sha256_overlap'][pair]} | {ot['content_dhash_original_le6'][pair]} | {ot['content_dhash_reduced8_le6'][pair]} |"
        )
    lines.append("")
    lines.append("## Class coverage (82 classes)")
    lines.append("")
    lines.append("| ID | Name | Train boxes | Train images | Val boxes | Val images | Test boxes | Test images |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in payload["coverage_82_classes"]["table"]:
        lines.append(
            f"| {r['class_id']} | {str(r['name']).replace('|', '/')} | {r['train_boxes']} | {r['train_images']} | "
            f"{r['val_boxes']} | {r['val_images']} | {r['test_boxes']} | {r['test_images']} |"
        )
    lines.append("")
    lines.append("## Classes < 30 boxes in train (exact list)")
    lines.append("")
    lines.append("| ID | Name | Train boxes | Deficit to 30 | Suggested additional real images | Note |")
    lines.append("|---:|---|---:|---:|---:|---|")
    for r in payload["coverage_82_classes"]["classes_lt30_boxes_train"]:
        note = "intentionally dropped non-sign ID from train (kept on val/test)" if r.get("intentionally_dropped_from_train") else "needs real additions"
        lines.append(
            f"| {r['class_id']} | {str(r['name']).replace('|', '/')} | {r['train_boxes']} | {r['deficit_to_30_boxes']} | {r['suggested_additional_real_images']} | {note} |"
        )
    lines.append("")
    lines.append(
        f"- Signal classes <30 boxes in train (excluding intentional non-sign drop): "
        f"**{len(payload['coverage_82_classes']['signal_classes_lt30_boxes_train_excluding_intentional_drop'])}**; "
        f"val classes <30 boxes: **{len(payload['coverage_82_classes']['classes_lt30_boxes_val'])}**; "
        f"test classes <30 boxes: **{len(payload['coverage_82_classes']['classes_lt30_boxes_test'])}**."
    )
    lines.append("")
    lines.append("## Named weak-class quantitative recommendations")
    lines.append("")
    lines.append("| Requested | ID | Code | Name | Train boxes | Val boxes | Test boxes | Deficit train/val/test to 30 | Suggested new real images train/val/test (total) |")
    lines.append("|---|---:|---|---|---:|---:|---:|---|---|")
    for r in payload["coverage_82_classes"]["named_weak_class_recommendations"]:
        lines.append(
            f"| {r['requested_key']} | {r['class_id']} | {r['code']} | {str(r['name']).replace('|', '/')} | "
            f"{r['train_boxes']} | {r['val_boxes']} | {r['test_boxes']} | "
            f"{r['deficit_train_to_30']}/{r['deficit_val_to_30']}/{r['deficit_test_to_30']} | "
            f"{r['suggested_additional_real_images_train']}/{r['suggested_additional_real_images_val']}/{r['suggested_additional_real_images_test']} "
            f"({r['suggested_additional_real_images_total']}) |"
        )
    lines.append("")
    lines.append("Multi-sign board stats: `" + json.dumps(payload["coverage_82_classes"]["multi_sign_board_stats"], ensure_ascii=False) + "`")
    lines.append("")
    lines.append("## Per-class stratification (v3.1)")
    lines.append("")
    sd = payload.get("stratification_balanced") or {}
    if sd:
        lines.append(f"- `cls_eq1_box`: `{json.dumps(sd.get('cls_eq1_box'), ensure_ascii=False)}`")
        lines.append(f"- `cls_lt5_box`: `{json.dumps(sd.get('cls_lt5_box'), ensure_ascii=False)}`")
        lines.append(f"- `box_stats_per_class`: `{json.dumps(sd.get('box_stats_per_class'), ensure_ascii=False)}`")
        lines.append(f"- violations ge10 total: {len(sd.get('min_clusters_val_test_for_ge10_total_violations') or [])}; ge30 total: {len(sd.get('min_clusters_val_test_for_ge30_total_violations') or [])}; eq1 box sign: {len(sd.get('eq1_box_sign_violations') or [])}; reversal val/test > train: {len(sd.get('reversal_val_boxes_gt_train_boxes') or [])}/{len(sd.get('reversal_test_boxes_gt_train_boxes') or [])}")
    lines.append("")
    lines.append("## Background parent provenance (v3.1)")
    lines.append("")
    pd = payload.get("background_parent_provenance") or {}
    if pd:
        lines.append(f"- selected new backgrounds: {pd.get('selected_new_backgrounds')}; sources: `{json.dumps(pd.get('sources_seen'), ensure_ascii=False)}`")
        lines.append(f"- old qcvn background source violations: {pd.get('old_qcvn_background_source_violation_count')}; parent_in_val_test: {pd.get('parent_in_val_test_count')}")
        lines.append(f"- verify sheet: `{pd.get('verify_sheet_path')}` exists={pd.get('verify_sheet_exists')}")
    lines.append("")
    lines.append("Full structured report: `validation_report_v3.json`.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Data Quality Gate for clean_det_v3")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--cls-audit", default=str(DEFAULT_CLS_AUDIT))
    parser.add_argument("--content-manifest", default=str(DEFAULT_CONTENT_MANIFEST))
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    payload = validate_dataset_v3(
        dataset_dir=args.dataset_dir,
        report_dir=args.report_dir,
        cls_audit_path=args.cls_audit,
        content_manifest_path=args.content_manifest,
        max_workers=args.max_workers,
    )
    print(json.dumps({
        "passed": payload["passed"],
        "checks_passed": payload.get("checks_passed"),
        "checks_total": payload.get("checks_total"),
        "failed_checks": [c["name"] for c in payload.get("checks", []) if not c["passed"]],
        "elapsed_s": payload.get("elapsed_s"),
    }, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
