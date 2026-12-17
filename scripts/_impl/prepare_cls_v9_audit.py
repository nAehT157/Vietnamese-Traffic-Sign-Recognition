"""Audit classifier data and prepare the clean v3 (v9_prep) manifest.

Reads (read-only):
  * preprocessing_output/qcvn257_cls_v8/ (manifest, train/val class folders)
  * preprocessing_output/qcvn257_cls/ (v7 reference)
  * preprocessing_output/clean_det_v3/ (built clean detector v3 + manifest)
  * preprocessing_output/clean_det_v2/ (old classifier real-crop source pool)
  * preprocessing_output/data_cleaning_v3/content_split_reviewed/clean_split_manifest.json
Writes only into preprocessing_output/qcvn257_cls_v9_prep/:
  * classifier_data_audit.json   (required by validate_dataset_v3.py)
  * classifier_v9_plan.json      (clean rebuild manifest/spec, not a 50k copy)
  * README.md

No classifier crops are copied and no source/checkpoint file is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.build_clean_holdout_split import _count_cross_near_pairs  # noqa: E402
from scripts._impl.data_cleaning_common import load_class_names, parse_label_file_strict, sha256_file  # noqa: E402

QCVN_V8 = PROJECT / "preprocessing_output" / "qcvn257_cls_v8"
QCVN_V7 = PROJECT / "preprocessing_output" / "qcvn257_cls"
CLEAN_DET_V3 = PROJECT / "preprocessing_output" / "clean_det_v3"
CLEAN_DET_V2 = PROJECT / "preprocessing_output" / "clean_det_v2"
CONTENT_SPLIT_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "content_split_reviewed" / "clean_split_manifest.json"
OLD_FIX04_MANIFEST = PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split" / "proposal" / "clean_split_manifest.json"
DEFAULT_OUT = PROJECT / "preprocessing_output" / "qcvn257_cls_v9_prep"
DATA_82_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"


def _hash_files(paths: list[Path], max_workers: int = 8) -> dict[str, str]:
    def _one(p: Path) -> tuple[str, str]:
        try:
            return str(p), sha256_file(p)
        except Exception:
            return str(p), ""

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(_one, paths))


def _count_class_files(root: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if not root.is_dir():
        return out
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        counts = {"total": 0, "real_r": 0, "syn_s": 0, "degraded_d": 0, "other": 0}
        for f in cls_dir.iterdir():
            if not f.is_file():
                continue
            counts["total"] += 1
            stem = f.stem
            # suffix after last underscore: r000 / s000 / d000
            suf = stem.rsplit("_", 1)[-1] if "_" in stem else ""
            if suf.startswith("r") and suf[1:].isdigit():
                counts["real_r"] += 1
            elif suf.startswith("s") and suf[1:].isdigit():
                counts["syn_s"] += 1
            elif suf.startswith("d") and suf[1:].isdigit():
                counts["degraded_d"] += 1
            else:
                counts["other"] += 1
        out[cls_dir.name] = counts
    return out


def _resolve_code_map() -> dict[int, dict[str, Any]]:
    from app.domain.sign_registry import resolve_class

    names = load_class_names()
    out: dict[int, dict[str, Any]] = {}
    for cid, name in enumerate(names):
        try:
            meta = resolve_class(name, cid) or {}
        except Exception:
            meta = {}
        out[cid] = {
            "class_id": cid,
            "name": name,
            "code": str(meta.get("code") or ""),
            "template_code": meta.get("template_code"),
            "non_sign": bool(meta.get("non_sign")),
            "unconfirmed_mapping": bool(meta.get("unconfirmed_mapping")),
            "verified": bool(meta.get("verified")),
            "mapped": bool(meta.get("mapped")),
            "model_class_id": meta.get("model_class_id", cid),
        }
    return out


def build_cls_audit(
    *,
    out_dir: Path | str = DEFAULT_OUT,
    max_workers: int = 8,
) -> dict[str, Any]:
    started = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    v8_manifest_path = QCVN_V8 / "_build_manifest.json"
    v8_manifest = json.loads(v8_manifest_path.read_text(encoding="utf-8"))
    taxonomy = v8_manifest.get("taxonomy") or {}
    class_names = [str(x) for x in (taxonomy.get("class_names") or [])]
    sign_classes = [c for c in class_names if c != "background"]
    background = "background"

    # ---- 1. Count files per class in v8 train / val ----------------------
    train_counts = _count_class_files(QCVN_V8 / "train")
    val_counts = _count_class_files(QCVN_V8 / "val")
    v7_train_counts = _count_class_files(QCVN_V7 / "train")
    real_classes = sorted(
        c for c in sign_classes if (train_counts.get(c, {}).get("real_r", 0) > 0)
    )
    synthetic_only_classes = sorted(c for c in sign_classes if c not in set(real_classes))
    if len(sign_classes) != 345 or len(real_classes) != 77 or len(synthetic_only_classes) != 268:
        # Keep counting factual even if future data differs; validator asserts
        # this exact known baseline for v8.
        pass
    classes_table = {}
    for c in class_names:
        tc = train_counts.get(c, {})
        vc = val_counts.get(c, {})
        classes_table[c] = {
            "train_total": int(tc.get("total", 0)),
            "train_real_r": int(tc.get("real_r", 0)),
            "train_syn_s": int(tc.get("syn_s", 0)),
            "train_degraded_d": int(tc.get("degraded_d", 0)),
            "val_total": int(vc.get("total", 0)),
            "val_real_r": int(vc.get("real_r", 0)),
            "has_real_train": bool(tc.get("real_r", 0) > 0),
        }

    # ---- 2. Source image SHA sets ----------------------------------------
    def _imgs(folder: Path) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts) if folder.is_dir() else []

    v2_train_imgs = _imgs(CLEAN_DET_V2 / "train" / "images")
    v2_val_imgs = _imgs(CLEAN_DET_V2 / "val" / "images")
    v2_train_sha_map = _hash_files(v2_train_imgs, max_workers=max_workers)
    v2_val_sha_map = _hash_files(v2_val_imgs, max_workers=max_workers)
    v2_train_shas = set(v2_train_sha_map.values())
    v2_val_shas = set(v2_val_sha_map.values())

    # Content-split manifest maps sha256 -> content hashes for active rows.
    content_manifest = json.loads(CONTENT_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    sha_to_chash: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        for row in (content_manifest.get("splits") or {}).get(split, {}).get("images_list") or []:
            s = str(row["sha256"])
            if s not in sha_to_chash and row.get("content_dhash_original") is not None:
                sha_to_chash[s] = {
                    "content_dhash_original": int(row["content_dhash_original"]),
                    "content_dhash_reduced8": int(row["content_dhash_reduced8"]),
                }

    # clean_det_v3 manifest: source SHA per output split.
    v3_manifest_path = CLEAN_DET_V3 / "_cleaning_manifest.json"
    v3_manifest = json.loads(v3_manifest_path.read_text(encoding="utf-8"))
    v3_split_source_shas: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    v3_split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in ("train", "val", "test")}
    images_payload = v3_manifest.get("images") or []
    if isinstance(images_payload, dict):
        v3_records_iter = [
            rec
            for split_name in ("train", "val", "test")
            for rec in (images_payload.get(split_name) or [])
            if isinstance(rec, dict)
        ]
    else:
        v3_records_iter = [rec for rec in images_payload if isinstance(rec, dict)]
    for rec in v3_records_iter:
        split = str(rec.get("output_image", "")).split("/", 1)[0]
        if split in v3_split_source_shas:
            v3_split_source_shas[split].add(str(rec.get("sha256_source")))
            v3_split_records[split].append(rec)
    v3_valtest_shas = v3_split_source_shas["val"] | v3_split_source_shas["test"]

    # ---- 3. Leakage audit of current v8 source pool vs v3 val/test --------
    old_source_pool = v2_train_shas  # qcvn257_cls_v8 real_source train = clean_det_v2/train
    sha_overlap = sorted(old_source_pool & v3_valtest_shas)
    # content_dhash<=6 pairs between v8 source pool and v3 val/test sources
    pool_hashes_orig = [sha_to_chash[s]["content_dhash_original"] for s in old_source_pool if s in sha_to_chash]
    pool_hashes_red8 = [sha_to_chash[s]["content_dhash_reduced8"] for s in old_source_pool if s in sha_to_chash]
    vt_hashes_orig = [sha_to_chash[s]["content_dhash_original"] for s in v3_valtest_shas if s in sha_to_chash]
    vt_hashes_red8 = [sha_to_chash[s]["content_dhash_reduced8"] for s in v3_valtest_shas if s in sha_to_chash]
    neardup_orig_count = _count_cross_near_pairs(pool_hashes_orig, vt_hashes_orig, 6)
    neardup_red8_count = _count_cross_near_pairs(pool_hashes_red8, vt_hashes_red8, 6)
    v8_leakage_zero = bool(sha_overlap == [] and neardup_orig_count == 0 and neardup_red8_count == 0)

    # Also check v8 manifest old clean_det_v2 val source vs v3 (informational).
    v2val_overlap = sorted(v2_val_shas & v3_valtest_shas)
    # Map source SHA overlap to classes using old clean_det_v2 train labels (for impact estimate).
    code_map = _resolve_code_map()
    v2_train_name_to_sha = {Path(p).name: sha for p, sha in v2_train_sha_map.items()}
    overlap_shas = set(sha_overlap)
    overlap_labels_by_class: Counter[str] = Counter()
    if (CLEAN_DET_V2 / "train" / "labels").is_dir():
        # We only have SHA per copied image; copy name = source file name and label is sibling.
        # Build sha -> image stem map from v2_train_sha_map.
        sha_to_v2stem = {sha: Path(p).stem for p, sha in v2_train_sha_map.items()}
        for lp in (CLEAN_DET_V2 / "train" / "labels").glob("*.txt"):
            sha = v2_train_name_to_sha.get(f"{lp.stem}.jpg")
            if sha is None:
                # try other extensions via prefix
                for cand in v2_train_imgs:
                    if cand.stem == lp.stem:
                        sha = v2_train_sha_map.get(str(cand))
                        break
            if sha not in overlap_shas:
                continue
            boxes, errors = parse_label_file_strict(lp)
            if errors:
                continue
            for cid in {int(b["class_id"]) for b in boxes}:
                meta = code_map.get(cid, {})
                code = str(meta.get("code") or f"ID{cid}")
                overlap_labels_by_class[code] += 1

    # ---- 4. Planned v9 rebuild from clean_det_v3 (leak-free by design) ----
    # Real crop availability per classifier code from clean_det_v3/train labels,
    # using the same eligibility rule as build_qcvn257_cls real sampling.
    class_codes = set(sign_classes)
    v3_train_real_by_code: Counter[str] = Counter()
    v3_train_real_by_id: Counter[str] = Counter()
    v3_classid_counts = {s: Counter() for s in ("train", "val", "test")}
    for split in ("train", "val", "test"):
        for rec in v3_split_records[split]:
            # output label path in clean_det_v3
            lbl_rel = str(rec.get("output_label") or "")
            lbl = CLEAN_DET_V3 / lbl_rel
            if not lbl.is_file():
                continue
            boxes, errors = parse_label_file_strict(lbl)
            if errors:
                continue
            for b in boxes:
                cid = int(b["class_id"])
                v3_classid_counts[split][cid] += 1
            if split == "train":
                for cid in sorted({int(b["class_id"]) for b in boxes}):
                    v3_train_real_by_id[str(cid)] += 1
                    meta = code_map.get(cid, {})
                    if meta.get("non_sign") or meta.get("unconfirmed_mapping"):
                        continue
                    code = str(meta.get("code") or "")
                    if code in class_codes:
                        v3_train_real_by_code[code] += 1
    planned_real_classes = sorted(c for c in class_codes if v3_train_real_by_code.get(c, 0) > 0)
    planned_synthetic_only = sorted(c for c in class_codes if c not in set(planned_real_classes))

    # Planned leakage verification: source = actual v3 train records, target = v3 val+test.
    v3_train_shas_used = v3_split_source_shas["train"]
    planned_sha_overlap = sorted(v3_train_shas_used & v3_valtest_shas)
    tr_orig = [sha_to_chash[s]["content_dhash_original"] for s in v3_train_shas_used if s in sha_to_chash]
    tr_red8 = [sha_to_chash[s]["content_dhash_reduced8"] for s in v3_train_shas_used if s in sha_to_chash]
    vt_orig = [sha_to_chash[s]["content_dhash_original"] for s in v3_valtest_shas if s in sha_to_chash]
    vt_red8 = [sha_to_chash[s]["content_dhash_reduced8"] for s in v3_valtest_shas if s in sha_to_chash]
    planned_near_orig = _count_cross_near_pairs(tr_orig, vt_orig, 6)
    planned_near_red8 = _count_cross_near_pairs(tr_red8, vt_red8, 6)
    planned_leakage_zero = bool(
        planned_sha_overlap == []
        and planned_near_orig == 0
        and planned_near_red8 == 0
        and len(v3_train_shas_used & v3_valtest_shas) == 0
    )

    # ---- 5. Alias / taxonomy / ID 31-37 impact ----------------------------
    alias_info = {
        "runtime_alias_classes_documented": v8_manifest.get("runtime_alias_classes_documented") or {
            "R.122": "P.122",
            "P.123c": "P.137",
        },
        "template_duplicate_groups": v8_manifest.get("template_duplicate_groups") or [],
        "duplicate_hash_groups": v8_manifest.get("duplicate_hash_groups") or [],
        "kept_alias_duplicate_groups": v8_manifest.get("kept_alias_duplicate_groups") or [],
        "classes": {},
    }
    for pair in (("P.122", "R.122"), ("P.123c", "P.137"), ("I.452", "I.463a")):
        alias_info["classes"][f"{pair[0]}/{pair[1]}"] = {
            c: {
                "train_total": classes_table.get(c, {}).get("train_total", 0),
                "train_real_r": classes_table.get(c, {}).get("train_real_r", 0),
                "val_total": classes_table.get(c, {}).get("val_total", 0),
                "has_real_train": classes_table.get(c, {}).get("has_real_train", False),
            }
            for c in pair
        }
    alias_info["impact_note"] = (
        "Runtime 346-class vocabulary keeps both aliases (P.122/R.122 and P.123c/P.137) for checkpoint compatibility. "
        "v8 manifest kept these alias duplicate-template groups separately; both variants share identical template pixels "
        "for P.122/R.122 and P.123c/P.137, so training duplicates capacity and can split predictions between aliases. "
        "Runtime documents R.122->P.122 and P.123c->P.137 mapping; v9 prep keeps runtime order unchanged and records canonical alias mapping; "
        "only reconcile aliases in a future vocabulary/checkpoint change, never by silently reordering current 346 classes."
    )
    id31_37_impact = {
        "runtime_id31": code_map.get(31),
        "runtime_id37": code_map.get(37),
        "runtime_id11": code_map.get(11),
        "classifier_taxonomy_has_CLS_31": "CLS-31" in class_names,
        "classifier_taxonomy_has_CLS_37": "CLS-37" in class_names,
        "clean_det_v3_box_counts": {
            split: {
                "id11": int(v3_classid_counts[split].get(11, 0)),
                "id31": int(v3_classid_counts[split].get(31, 0)),
                "id37": int(v3_classid_counts[split].get(37, 0)),
                "id54": int(v3_classid_counts[split].get(54, 0)),
                "id55": int(v3_classid_counts[split].get(55, 0)),
            }
            for split in ("train", "val", "test")
        },
        "v8_real_crops_by_code_train": {
            k: (v8_manifest.get("real_crops_by_code_train") or {}).get(k)
            for k in ("P.104", "P.123b")
        },
        "impact_note": (
            "ID 31 (CLS-31, Cấm xe máy rẽ phải) and ID 37 (CLS-37, Cấm xe hai và ba bánh) have no dedicated classifier classes "
            "in the 345-sign-class taxonomy (v8 has P.123b/P.104 instead). Because runtime catalog now resolves ID31/37 to "
            "unconfirmed CLS-31/CLS-37 (template_code=''), v9 real-crop sampler will skip them as unconfirmed_mapping; they cannot be "
            "verified by the classifier and remain review-only until CLS-31/CLS-37 are added to classifier vocabulary/checkpoint in a "
            "separate approved change. Do not remap their labels silently to P.123b/P.104."
        ),
    }

    payload = {
        "schema": "classifier-data-audit-v3-v9-prep-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/prepare_cls_v9_audit.py",
        "note": "Read-only audit of qcvn257_cls_v8 + clean_det_v3. v9_prep contains manifest/spec only; no 50k crops copied, no model trained.",
        "elapsed_s": round(time.time() - started, 2),
        "taxonomy": {
            "num_classes": len(class_names),
            "sign_classes": len(sign_classes),
            "background_classes": 1 if background in class_names else 0,
            "compatible_346_runtime": len(class_names) == 346 and len(sign_classes) == 345,
            "sign_class_codes_sample": sign_classes[:10],
            "runtime_class_order_note": "346-class order untouched; classifier_data_audit only reads this order.",
        },
        "classifier_v8_stats": {
            "dataset_dir": str(QCVN_V8),
            "manifest": str(v8_manifest_path),
            "manifest_sha256": sha256_file(v8_manifest_path),
            "classes_total": len(class_names),
            "sign_classes": len(sign_classes),
            "classes_with_real_train_images": len(real_classes),
            "classes_synthetic_only": len(synthetic_only_classes),
            "background_train_files": train_counts.get(background, {}).get("total", 0),
            "background_val_files": val_counts.get(background, {}).get("total", 0),
            "train_files_total": sum(v["total"] for v in train_counts.values()),
            "val_files_total": sum(v["total"] for v in val_counts.values()),
            "real_train_files_total": int(sum(v["real_r"] for v in train_counts.values())),
            "syn_train_files_total": int(sum(v["syn_s"] for v in train_counts.values())),
            "degraded_train_files_total": int(sum(v["degraded_d"] for v in train_counts.values())),
            "real_class_list_77": real_classes,
            "synthetic_only_class_list": synthetic_only_classes,
            "classes": classes_table,
            "v8_manifest_declared_real_crops_train": v8_manifest.get("real_crops_train"),
            "v8_manifest_declared_real_crops_val": v8_manifest.get("real_crops_val"),
        },
        "classifier_v7_reference": {
            "dataset_dir": str(QCVN_V7),
            "train_files_total": sum(v["total"] for v in v7_train_counts.values()),
            "real_train_files_total": int(sum(v["real_r"] for v in v7_train_counts.values())),
            "classes_with_real_train_images": int(sum(1 for k, v in v7_train_counts.items() if k != background and v.get("real_r", 0) > 0)),
        },
        "leakage_audit": {
            "v8_real_crop_source_pool": {
                "source": "preprocessing_output/clean_det_v2/train (real_source for qcvn257_cls_v8)",
                "source_images": len(v2_train_imgs),
                "source_unique_sha256": len(v2_train_shas),
                "clean_det_v3_val_test_source_unique_sha": len(v3_valtest_shas),
                "sha256_overlap_count": len(sha_overlap),
                "sha256_overlap_examples": sha_overlap[:20],
                "content_dhash_original_le_6_cross_pairs": int(neardup_orig_count),
                "content_dhash_reduced8_le_6_cross_pairs": int(neardup_red8_count),
                "leakage_zero": bool(v8_leakage_zero),
                "status": "PASS_ZERO_LEAK" if v8_leakage_zero else "LEAK_DETECTED_V8_NOT_SAFE_FOR_V3_VAL_TEST",
                "overlap_source_images_by_class_estimate": dict(overlap_labels_by_class.most_common()),
                "note": (
                    "v8 real crops came from the old Fix04 split (clean_det_v2/train), which put the old giant letterbox cluster c00004 "
                    "entirely into train. The new content-dHash v3 split redistributes those images across train/val/test, so v8's old "
                    "source pool overlaps clean_det_v3 val/test. v9_prep must rebuild classifier real crops from clean_det_v3/train only."
                ),
            },
            "v9_planned_rebuild_from_clean_det_v3_train": {
                "source": "preprocessing_output/clean_det_v3/train",
                "source_images": len(v3_split_records["train"]),
                "source_unique_sha256": len(v3_train_shas_used),
                "val_test_source_unique_sha": len(v3_valtest_shas),
                "sha256_overlap_count": len(planned_sha_overlap),
                "content_dhash_original_le_6_cross_pairs": int(planned_near_orig),
                "content_dhash_reduced8_le_6_cross_pairs": int(planned_near_red8),
                "leakage_zero": bool(planned_leakage_zero),
                "status": "PASS_ZERO_LEAK" if planned_leakage_zero else "FAIL_LEAK",
                "note": "Clean_det_v3 train/val/test are split by content-dHash clusters with verified 0 SHA and 0 content_dHash<=6 pairs; sourcing v9 classifier real crops only from v3 train is leak-free by construction (verified above).",
            },
            "v8_val_vs_v3_valtest_informational": {
                "v2_val_source_unique_sha": len(v2_val_shas),
                "sha256_overlap_with_v3_val_test": len(v2val_overlap),
            },
        },
        "mapping_31_37_alias_audit": {
            "id31_id37_impact": id31_37_impact,
            "alias_classes_impact": alias_info,
        },
        "planned_v9_rebuild": {
            "mode": "manifest_and_spec_only_no_50k_copy",
            "runtime_vocab_kept": 346,
            "real_crops_source": "preprocessing_output/clean_det_v3/train (letterbox-free, v3 clean labels)",
            "real_crop_eligibility": "same as build_qcvn257_cls: skip non_sign, unconfirmed_mapping, codes outside classifier taxonomy; min crop side >=8px",
            "planned_real_classes_count": len(planned_real_classes),
            "planned_real_classes": planned_real_classes,
            "planned_real_classes_lost_vs_v8": sorted(set(real_classes) - set(planned_real_classes)),
            "planned_real_classes_gained_vs_v8": sorted(set(planned_real_classes) - set(real_classes)),
            "planned_synthetic_only_count": len(planned_synthetic_only),
            "planned_real_crops_by_code_train": dict(sorted(v3_train_real_by_code.items())),
            "planned_real_images_by_detector_class_id_train": dict(sorted(v3_train_real_by_id.items(), key=lambda kv: int(kv[0]))),
            "planned_leakage_zero": bool(planned_leakage_zero),
            "synthetic_policy": "Keep 345 sign taxonomy/variant plan from v8 for comparison OR regenerate later with same templates; v9_prep only records plan; alias class handling documented, no silent reorder.",
            "background_plan": "Use clean_det_v3 train backgrounds excluding negatives100/extra50/val background/official val-test/real_eval (same anti-leak policy as detector v3); do not reuse v8 backgrounds that came from old val/test-overlapping sources without SHA/dHash filter.",
            "blocking_notes": [
                "v8 classifier train is NOT leak-free against clean_det_v3 val+test; a full v9 rebuild must regenerate real crops from clean_det_v3/train (plan verified 0 leakage).",
                "CLS-31/CLS-37 are not in the 346-class classifier taxonomy; either keep them review-only/unverified or add them in a separate approved classifier vocabulary/checkpoint change.",
                "P.122/R.122 and P.123c/P.137 alias pairs share duplicate templates; keep runtime order for now and record canonical mapping.",
            ],
        },
    }
    (out_path / "classifier_data_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plan = {
        "schema": "classifier-v9-prep-manifest-v1",
        "generated_at": payload["generated_at"],
        "source_detector_dataset": str(CLEAN_DET_V3),
        "source_detector_manifest": str(v3_manifest_path),
        "runtime_vocab_size": 346,
        "sign_classes": 345,
        "background_classes": 1,
        "class_names": class_names,
        "real_crop_source": "clean_det_v3/train",
        "real_crops_by_code_train_planned": dict(sorted(v3_train_real_by_code.items())),
        "real_classes_planned": planned_real_classes,
        "synthetic_only_planned": planned_synthetic_only,
        "leakage_checks": {
            "train_source_vs_valtest_sha_overlap": len(v3_train_shas_used & v3_valtest_shas),
            "train_source_vs_valtest_content_dhash_original_le6_pairs": int(planned_near_orig),
            "train_source_vs_valtest_content_dhash_reduced8_le6_pairs": int(planned_near_red8),
            "leakage_zero": bool(planned_leakage_zero),
        },
        "alias_handling": {
            "runtime_alias_classes_documented": alias_info["runtime_alias_classes_documented"],
            "template_duplicate_groups": alias_info["template_duplicate_groups"],
            "note": "Keep runtime 346-class order; alias consolidation deferred to approved vocabulary/checkpoint change.",
        },
        "cls31_cls37": {
            "in_vocab": False,
            "treatment": "unconfirmed/review-only; excluded from classifier real-crop sampling until separate approved vocab update",
        },
        "status": "PREP_ONLY_MANIFEST_READY",
    }
    (out_path / "classifier_v9_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    readme = f"""# qcvn257_cls_v9_prep — kiểm định classifier & manifest v9

Chỉ chuẩn bị **manifest/audit** (không copy 50k crop, không train, không đổi checkpoint/thứ tự lớp runtime).

## Kết quả kiểm định chính
- Taxonomy v8: **{len(class_names)} lớp** = **{len(sign_classes)} lớp biển** + 1 `background` (tương thích runtime 346).
- **{len(real_classes)} lớp có ảnh thật** (`_r`) trong train; **{len(synthetic_only_classes)} lớp chỉ tổng hợp**.
- Tổng file train v8: {payload['classifier_v8_stats']['train_files_total']} (real {payload['classifier_v8_stats']['real_train_files_total']}, synthetic {payload['classifier_v8_stats']['syn_train_files_total']}, degraded {payload['classifier_v8_stats']['degraded_train_files_total']}); val: {payload['classifier_v8_stats']['val_files_total']}.

## Rò rỉ với clean_det_v3/val+test
- Nguồn crop thật của v8 = `clean_det_v2/train` ({len(v2_train_imgs)} ảnh).
- Giao SHA256 với nguồn clean_det_v3/val+test: **{len(sha_overlap)} ảnh**; cặp content_dHash<=6: **{neardup_orig_count}** (gốc), **{neardup_red8_count}** (giảm 8×).
- Trạng thái v8: **{'PASS' if v8_leakage_zero else 'KHÔNG AN TOÀN — cần rebuild v9'}**.
- Kế hoạch v9 lấy crop thật **chỉ từ `clean_det_v3/train`** → kiểm chứng **{len(planned_sha_overlap)}** giao SHA, **{planned_near_orig}** cặp content_dHash<=6 → **{'PASS 0 rò rỉ' if planned_leakage_zero else 'FAIL'}**.
- Số lớp có ảnh thật dự kiến ở v9: **{len(planned_real_classes)}** / 345; lớp mất nguồn thật so với v8: `{sorted(set(real_classes) - set(planned_real_classes))}`.

## ID 31/37 và alias P.122/R.122, P.123c/P.137
- `CLS-31`/`CLS-37` **không có** trong taxonomy classifier 346 lớp; runtime hiện ánh xạ ID31/37 thành `CLS-31`/`CLS-37` (unconfirmed, template rỗng). Real-crop sampler v9 bỏ qua các box này (unconfirmed) → chỉ review/unverified cho tới khi cập nhật vocabulary/checkpoint riêng; không tự gộp sang P.123b/P.104.
- `P.122/R.122` và `P.123c/P.137` là alias dùng chung template trùng pixel; runtime đã ghi chú ánh xạ `R.122→P.122`, `P.123c→P.137`. Giữ nguyên thứ tự 346 lớp; ghi rõ canonical alias trong manifest; chỉ hợp nhất khi có thay đổi vocabulary/checkpoint được duyệt.

## File
- `classifier_data_audit.json` — audit đầy đủ (bắt buộc cho `validate_dataset_v3.py`).
- `classifier_v9_plan.json` — manifest/spec rebuild v9 (chỉ chuẩn bị, chưa build).
- Script tạo: `scripts/_impl/prepare_cls_v9_audit.py`.
"""
    (out_path / "README.md").write_text(readme, encoding="utf-8")
    print(
        f"[CLS AUDIT] real={len(real_classes)} synthetic_only={len(synthetic_only_classes)} "
        f"v8_leak={not v8_leakage_zero} sha_overlap={len(sha_overlap)} near_orig={neardup_orig_count} "
        f"planned_leak_zero={planned_leakage_zero} elapsed={payload['elapsed_s']}s",
        flush=True,
    )
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit classifier dataset & prepare v9 clean manifest")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    build_cls_audit(out_dir=args.out_dir, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
