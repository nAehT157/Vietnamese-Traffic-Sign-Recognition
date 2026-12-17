"""Independent Data Quality Gate for classifier dataset qcvn257_cls_v9.

Checks (must all PASS; exit code 0 only if 100%):
  1. 346-class schema in train and val, exact class-name match with
     preprocessing_output/qcvn257_cls/train.
  2. File integrity: every train/val file decodes, 0 zero-byte/corrupt files.
  3. Real-image coverage: 77 real-image classes in train (none lost vs v8),
     0 classes with zero images in train or val.
  4. Anti-leakage:
     - 0 SHA256 overlap between cls_v9/train and cls_v9/val.
     - 0 source/parent images of cls_v9/train (real crops + backgrounds)
       appear in clean_det_v3/val or clean_det_v3/test.
     - 0 source/parent images of cls_v9/val appear in clean_det_v3/train or
       clean_det_v3/test.
     - 0 SHA256 overlap and 0 dHash/content_dHash<=6 pairs between
       cls_v9/train/background and negatives100, negatives_extra_50,
       qcvn257_cls/val/background, cls_v9/val/background.
  5. Visual verify sheet: 16 random real crops + 16 random train backgrounds
     on a 4x8 grid -> preprocessing_output/data_cleaning_v3/cls_v9_verify_sheet.jpg

Writes:
  * preprocessing_output/data_cleaning_v3/cls_v9_validation.json
  * preprocessing_output/data_cleaning_v3/cls_v9_validation.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.data_cleaning_common import analyze_image_hashes_v3, sha256_file  # noqa: E402

DEFAULT_CLS_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls_v9"
DEFAULT_V8_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls_v8"
DEFAULT_REF_CLS_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls"
DEFAULT_CLEAN_DET = PROJECT / "preprocessing_output" / "clean_det_v3"
DEFAULT_CLEAN_SPLIT = (
    PROJECT / "preprocessing_output" / "data_cleaning_v3"
    / "content_split_reviewed" / "clean_split_manifest.json"
)
DEFAULT_REPORT_DIR = PROJECT / "preprocessing_output" / "data_cleaning_v3"
NEG_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
V8_MANIFEST = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json"
NEG_EXTRA_MANIFEST = (
    PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit"
    / "negatives_extra_50.json"
)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
HASH_KEYS = (
    "dhash_original",
    "dhash_reduced8",
    "content_dhash_original",
    "content_dhash_reduced8",
)
REAL_RE = re.compile(r"_r\d+$", re.IGNORECASE)
SYN_RE = re.compile(r"_s\d+$", re.IGNORECASE)
DEG_RE = re.compile(r"_d\d+$", re.IGNORECASE)


def _norm_path(v: Any) -> str:
    return str(v or "").replace("\\", "/").lower()


def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def _classify_filename(name: str) -> str:
    stem = Path(name).stem
    if REAL_RE.search(stem):
        return "real_r"
    if SYN_RE.search(stem):
        return "synthetic_s"
    if DEG_RE.search(stem):
        return "degraded_or_aug_d"
    return "other"


def _analyze_one(path: Path) -> dict[str, Any] | None:
    try:
        info = analyze_image_hashes_v3(path)
        if not info:
            return None
        return {
            "path": str(path),
            "name": path.name,
            "sha256": sha256_file(path),
            **{k: int(info[k]) for k in HASH_KEYS},
        }
    except Exception:
        return None


def _analyze_many(paths: list[Path], max_workers: int = 8) -> dict[str, dict[str, Any]]:
    unique = sorted({str(p) for p in paths})
    out: dict[str, dict[str, Any]] = {}
    if not unique:
        return out
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_analyze_one, [Path(p) for p in unique]):
            if res is not None:
                out[res["path"]] = res
    return out


def _scan_split(cls_dir: Path, split: str, max_workers: int = 12) -> dict[str, Any]:
    split_dir = cls_dir / split
    files: list[Path] = []
    if split_dir.is_dir():
        for p in split_dir.rglob("*"):
            if p.is_file():
                files.append(p)
    rels = [str(p.relative_to(cls_dir)).replace("\\", "/") for p in files]

    def check(rel_path: Path) -> dict[str, Any]:
        rel = str(rel_path.relative_to(cls_dir)).replace("\\", "/")
        try:
            data = rel_path.read_bytes()
        except Exception as exc:
            return {"rel": rel, "size": -1, "sha256": "", "ok": False, "error": str(exc)}
        if len(data) == 0:
            return {"rel": rel, "size": 0, "sha256": "", "ok": False, "error": "zero_byte"}
        sha = hashlib.sha256(data).hexdigest()
        try:
            arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception as exc:
            return {"rel": rel, "size": len(data), "sha256": sha, "ok": False, "error": str(exc)}
        if arr is None or arr.size == 0:
            return {"rel": rel, "size": len(data), "sha256": sha, "ok": False, "error": "decode_failed"}
        cls_name = rel.split("/")[1] if rel.count("/") >= 2 else ""
        return {
            "rel": rel,
            "size": len(data),
            "sha256": sha,
            "ok": True,
            "error": "",
            "class_name": cls_name,
            "kind": _classify_filename(rel_path.name),
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(check, files))
    bad = [r for r in rows if not r["ok"]]
    zero = [r for r in rows if r["size"] == 0]
    kind_counts = Counter(r.get("kind", "other") for r in rows if r["ok"])
    per_class = Counter(r.get("class_name", "") for r in rows if r["ok"])
    real_classes = sorted({r.get("class_name", "") for r in rows if r["ok"] and r.get("kind") == "real_r"})
    return {
        "split": split,
        "exists": split_dir.is_dir(),
        "class_folders": sorted(p.name for p in split_dir.iterdir() if p.is_dir()) if split_dir.is_dir() else [],
        "total_files": len(files),
        "total_bytes": int(sum(r["size"] for r in rows if r["size"] > 0)),
        "zero_byte_files": [r["rel"] for r in zero][:20],
        "zero_byte_count": len(zero),
        "corrupt_files": [r for r in bad if r["size"] != 0][:20],
        "corrupt_count": len([r for r in bad if r["size"] != 0]),
        "bad_decode_count": len(bad),
        "kind_counts": dict(kind_counts),
        "per_class_file_counts": dict(per_class),
        "empty_classes": sorted(c for c in (p.name for p in split_dir.iterdir() if p.is_dir()) if per_class.get(c, 0) == 0) if split_dir.is_dir() else [],
        "real_classes": real_classes,
        "sha256_set": sorted({r["sha256"] for r in rows if r["sha256"]}),
        "rows": rows,
    }


def _load_bg_reference_sets(cls_dir: Path, max_workers: int) -> dict[str, list[Path]]:
    sets: dict[str, list[Path]] = {}
    neg100_names: list[str] = []
    if V8_MANIFEST.is_file():
        try:
            m = json.loads(V8_MANIFEST.read_text(encoding="utf-8"))
            neg100_names = [str(x) for x in (m.get("forbidden_negative_eval_names") or [])]
        except Exception:
            neg100_names = []
    sets["negatives100"] = sorted(p for p in (NEG_DIR / n for n in neg100_names) if p.is_file())
    extra: list[Path] = []
    if NEG_EXTRA_MANIFEST.is_file():
        try:
            ex = json.loads(NEG_EXTRA_MANIFEST.read_text(encoding="utf-8"))
            for it in ex.get("items") or []:
                p = Path(str(it.get("path") or ""))
                if p.is_file():
                    extra.append(p)
                else:
                    alt = NEG_DIR / str(it.get("image") or "")
                    if alt.is_file():
                        extra.append(alt)
        except Exception:
            extra = []
    sets["negatives_extra_50"] = sorted(set(extra))
    sets["qcvn257_cls_val_background"] = sorted(
        p for p in NEG_DIR.iterdir() if _is_image(p)
    ) if NEG_DIR.is_dir() else []
    v9_val_bg = cls_dir / "val" / "background"
    sets["qcvn257_cls_v9_val_background"] = sorted(
        p for p in v9_val_bg.iterdir() if _is_image(p)
    ) if v9_val_bg.is_dir() else []
    return sets


def _near_pair_stats(
    train_fps: dict[str, dict[str, Any]],
    refs: list[dict[str, Any]],
) -> dict[str, Any]:
    train_items = list(train_fps.values())
    sha_overlap = sorted(
        {t["name"] for t in train_items if t.get("sha256") and t.get("sha256") in {r.get("sha256") for r in refs}}
    )
    per_key: dict[str, int] = {}
    matched_train: set[str] = set()
    for key in HASH_KEYS:
        pairs = 0
        t_vals = [(t["name"], int(t[key])) for t in train_items if t.get(key) is not None]
        r_vals = [int(r[key]) for r in refs if r.get(key) is not None]
        for name, hv in t_vals:
            for rh in r_vals:
                if (hv ^ rh).bit_count() <= 6:
                    pairs += 1
                    matched_train.add(name)
        per_key[key] = pairs
    return {
        "reference_images": len(refs),
        "sha256_overlap_count": len(sha_overlap),
        "sha256_overlap_examples": sha_overlap[:10],
        "dhash_original_le6_pairs": per_key["dhash_original"],
        "dhash_reduced8_le6_pairs": per_key["dhash_reduced8"],
        "content_dhash_original_le6_pairs": per_key["content_dhash_original"],
        "content_dhash_reduced8_le6_pairs": per_key["content_dhash_reduced8"],
        "near_dup_train_files": len(matched_train),
        "zero_leak": bool(
            len(sha_overlap) == 0 and all(v == 0 for v in per_key.values())
        ),
    }


def _build_clean_split_sets(
    clean_det_dir: Path,
    content_manifest_path: Path,
) -> dict[str, dict[str, set[str]]]:
    cleaning_path = clean_det_dir / "_cleaning_manifest.json"
    cleaning = json.loads(cleaning_path.read_text(encoding="utf-8"))
    images = cleaning.get("images") or {}
    cm = json.loads(content_manifest_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, set[str]]] = {}
    for split in ("train", "val", "test"):
        source_shas: set[str] = set()
        output_shas: set[str] = set()
        clusters: set[str] = set()
        clean_rel: set[str] = set()
        source_paths: set[str] = set()
        recs = images.get(split) or [] if isinstance(images, dict) else []
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            if rec.get("sha256_source"):
                source_shas.add(str(rec["sha256_source"]))
            if rec.get("sha256_output"):
                output_shas.add(str(rec["sha256_output"]))
            if rec.get("cluster_id"):
                clusters.add(str(rec["cluster_id"]))
            if rec.get("output_image"):
                clean_rel.add(str(rec["output_image"]).replace("\\", "/"))
            if rec.get("source_image"):
                source_paths.add(_norm_path(rec["source_image"]))
        for row in (cm.get("splits") or {}).get(split, {}).get("images_list") or []:
            if not isinstance(row, dict):
                continue
            if row.get("sha256"):
                source_shas.add(str(row["sha256"]))
            if row.get("cluster_id"):
                clusters.add(str(row["cluster_id"]))
            if row.get("path"):
                source_paths.add(_norm_path(str(row["path"])))
        out[split] = {
            "source_shas": source_shas,
            "output_shas": output_shas,
            "clusters": clusters,
            "clean_rel": clean_rel,
            "source_paths": source_paths,
        }
    return out


def _prov_ids(prov: dict[str, Any]) -> dict[str, set[str]]:
    shas: set[str] = set()
    clusters: set[str] = set()
    rels: set[str] = set()
    srcs: set[str] = set()
    for k in (
        "source_sha256", "parent_sha256", "clean_output_sha256",
        "parent_output_sha256", "clean_image_sha256", "output_file_sha256",
        "background_sha256",
    ):
        v = prov.get(k)
        if v:
            shas.add(str(v))
    for k in ("cluster_id", "parent_cluster_id"):
        v = prov.get(k)
        if v:
            clusters.add(str(v))
    for k in ("clean_image", "parent_image"):
        v = prov.get(k)
        if v:
            rels.add(str(v).replace("\\", "/"))
    for k in ("source_image", "parent_source_image"):
        v = prov.get(k)
        if v:
            srcs.add(_norm_path(v))
    return {"shas": shas, "clusters": clusters, "rels": rels, "srcs": srcs}


def _leak_against(ids: dict[str, set[str]], other_ctx: dict[str, dict[str, set[str]]]) -> list[str]:
    reasons: list[str] = []
    for split, ctx in other_ctx.items():
        if ids["shas"] & (ctx["source_shas"] | ctx["output_shas"]):
            reasons.append(f"sha_in_{split}")
        if ids["clusters"] & ctx["clusters"]:
            reasons.append(f"cluster_in_{split}")
        if ids["rels"] & ctx["clean_rel"]:
            reasons.append(f"clean_image_in_{split}")
        src_low = {s for s in ids["srcs"] if s}
        if src_low & ctx["source_paths"]:
            reasons.append(f"source_path_in_{split}")
    return reasons


def _make_verify_sheet(
    cls_dir: Path,
    out_path: Path,
    *,
    seed: int = 13,
    real_count: int = 16,
    bg_count: int = 16,
    cols: int = 8,
    rows: int = 4,
    tile_w: int = 280,
    tile_h: int = 240,
) -> dict[str, Any]:
    rng = random.Random(seed)
    real_files: list[Path] = []
    train_dir = cls_dir / "train"
    for cls_dir_i in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        if cls_dir_i.name == "background":
            continue
        for f in sorted(cls_dir_i.iterdir()):
            if _is_image(f) and REAL_RE.search(f.stem):
                real_files.append(f)
    bg_files = sorted(
        p for p in (train_dir / "background").iterdir() if _is_image(p)
    ) if (train_dir / "background").is_dir() else []
    chosen_real = rng.sample(real_files, min(real_count, len(real_files))) if real_files else []
    chosen_bg = rng.sample(bg_files, min(bg_count, len(bg_files))) if bg_files else []
    tiles = [(p, "real") for p in chosen_real] + [(p, "background") for p in chosen_bg]
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 18, np.uint8)
    entries: list[dict[str, Any]] = []
    for k in range(rows * cols):
        tile = np.full((tile_h, tile_w, 3), 26, np.uint8)
        r, c = divmod(k, cols)
        if k < len(tiles):
            path, kind = tiles[k]
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            header = 36
            label1 = ""
            if img is not None:
                h, w = img.shape[:2]
                area_w, area_h = tile_w - 6, tile_h - header - 4
                scale = min(area_w / float(w), area_h / float(h))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                disp = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                px = (tile_w - nw) // 2
                py = header + (tile_h - header - nh) // 2
                tile[py:py + nh, px:px + nw] = disp
                cls_name = path.parent.name if kind == "real" else "background"
                label1 = f"{cls_name} {w}x{h}"
                entries.append({
                    "kind": kind,
                    "rel_path": str(path.relative_to(cls_dir)).replace("\\", "/"),
                    "class": cls_name,
                    "width": w,
                    "height": h,
                })
            else:
                label1 = f"{path.parent.name} DECODE_FAIL"
            cv2.putText(tile, label1[:32], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (238, 238, 238), 1, cv2.LINE_AA)
            cv2.putText(tile, path.name[:36], (5, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 230, 255), 1, cv2.LINE_AA)
        sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return {
        "path": str(out_path),
        "exists": out_path.is_file(),
        "shape": [int(sheet.shape[0]), int(sheet.shape[1])],
        "grid_rows": int(rows),
        "grid_cols": int(cols),
        "seed": int(seed),
        "real_crops_requested": int(real_count),
        "real_crops_rendered": sum(1 for e in entries if e["kind"] == "real"),
        "background_crops_requested": int(bg_count),
        "background_crops_rendered": sum(1 for e in entries if e["kind"] == "background"),
        "entries": entries,
    }


def validate_cls_v9(
    *,
    cls_dir: Path | str = DEFAULT_CLS_DIR,
    v8_dir: Path | str = DEFAULT_V8_DIR,
    ref_cls_dir: Path | str = DEFAULT_REF_CLS_DIR,
    clean_det_dir: Path | str = DEFAULT_CLEAN_DET,
    content_manifest_path: Path | str = DEFAULT_CLEAN_SPLIT,
    report_dir: Path | str = DEFAULT_REPORT_DIR,
    max_workers: int = 8,
    write_report: bool = True,
) -> dict[str, Any]:
    started = time.time()
    cls_dir = Path(cls_dir).resolve()
    v8_dir = Path(v8_dir).resolve()
    ref_cls_dir = Path(ref_cls_dir).resolve()
    clean_det_dir = Path(clean_det_dir).resolve()
    content_manifest_path = Path(content_manifest_path).resolve()
    report_dir = Path(report_dir).resolve()
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: dict[str, Any]) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    expected_classes = sorted(p.name for p in (ref_cls_dir / "train").iterdir() if p.is_dir())
    scan_train = _scan_split(cls_dir, "train", max_workers=max_workers)
    scan_val = _scan_split(cls_dir, "val", max_workers=max_workers)

    schema_ok = bool(
        len(expected_classes) == 346
        and scan_train["class_folders"] == expected_classes
        and scan_val["class_folders"] == expected_classes
    )
    add_check("schema_346_classes_exact_match", schema_ok, {
        "expected_class_count": len(expected_classes),
        "expected_classes_sha256": hashlib.sha256("\n".join(expected_classes).encode("utf-8")).hexdigest(),
        "train_class_folders": len(scan_train["class_folders"]),
        "val_class_folders": len(scan_val["class_folders"]),
        "train_matches_expected": scan_train["class_folders"] == expected_classes,
        "val_matches_expected": scan_val["class_folders"] == expected_classes,
        "missing_train": sorted(set(expected_classes) - set(scan_train["class_folders"]))[:20],
        "extra_train": sorted(set(scan_train["class_folders"]) - set(expected_classes))[:20],
        "missing_val": sorted(set(expected_classes) - set(scan_val["class_folders"]))[:20],
        "extra_val": sorted(set(scan_val["class_folders"]) - set(expected_classes))[:20],
    })

    integrity_ok = bool(
        scan_train["bad_decode_count"] == 0
        and scan_val["bad_decode_count"] == 0
        and scan_train["zero_byte_count"] == 0
        and scan_val["zero_byte_count"] == 0
        and scan_train["total_files"] > 0
        and scan_val["total_files"] > 0
    )
    add_check("file_integrity_zero_byte_and_decode_ok", integrity_ok, {
        "train_files": scan_train["total_files"],
        "val_files": scan_val["total_files"],
        "train_total_bytes": scan_train["total_bytes"],
        "val_total_bytes": scan_val["total_bytes"],
        "train_zero_byte": scan_train["zero_byte_count"],
        "val_zero_byte": scan_val["zero_byte_count"],
        "train_decode_errors": scan_train["corrupt_count"],
        "val_decode_errors": scan_val["corrupt_count"],
        "train_bad_examples": (scan_train["zero_byte_files"] + scan_train["corrupt_files"])[:10],
        "val_bad_examples": (scan_val["zero_byte_files"] + scan_val["corrupt_files"])[:10],
        "train_kind_counts": scan_train["kind_counts"],
        "val_kind_counts": scan_val["kind_counts"],
    })

    # v8 real classes (actual scan of qcvn257_cls_v8/train/_r* filenames)
    v8_real_classes: list[str] = []
    v8_train = v8_dir / "train"
    if v8_train.is_dir():
        for cls_i in sorted(p for p in v8_train.iterdir() if p.is_dir()):
            if any(_is_image(f) and REAL_RE.search(f.stem) for f in cls_i.iterdir()):
                v8_real_classes.append(cls_i.name)
    v9_real_classes = scan_train["real_classes"]
    missing_vs_v8 = sorted(set(v8_real_classes) - set(v9_real_classes))
    real_ok = bool(
        len(v9_real_classes) == 77
        and len(v8_real_classes) == 77
        and not missing_vs_v8
        and not scan_train["empty_classes"]
        and not scan_val["empty_classes"]
    )
    add_check("real_coverage_77_and_all_346_classes_nonempty", real_ok, {
        "v8_real_classes_count": len(v8_real_classes),
        "v9_real_classes_count": len(v9_real_classes),
        "v9_real_classes": v9_real_classes,
        "missing_real_classes_vs_v8": missing_vs_v8,
        "new_real_classes_vs_v8": sorted(set(v9_real_classes) - set(v8_real_classes)),
        "train_classes_with_zero_files": scan_train["empty_classes"],
        "val_classes_with_zero_files": scan_val["empty_classes"],
        "train_real_r_files": int(scan_train["kind_counts"].get("real_r", 0)),
        "val_real_r_files": int(scan_val["kind_counts"].get("real_r", 0)),
    })

    # Check 4a: train vs val SHA256 overlap
    train_sha_set = set(scan_train["sha256_set"])
    val_sha_set = set(scan_val["sha256_set"])
    sha_overlap = sorted(train_sha_set & val_sha_set)
    add_check("no_sha256_overlap_between_cls_train_and_val", len(sha_overlap) == 0, {
        "train_files": scan_train["total_files"],
        "val_files": scan_val["total_files"],
        "sha256_overlap_count": len(sha_overlap),
        "sha256_overlap_examples": sha_overlap[:10],
    })

    # Load provenance and clean_det_v3 split contexts for source/parent checks
    prov_path = cls_dir / "_crop_provenance.jsonl"
    prov_rows: list[dict[str, Any]] = []
    prov_error = ""
    if prov_path.is_file():
        try:
            with prov_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        prov_rows.append(json.loads(line))
        except Exception as exc:
            prov_error = str(exc)
    clean_sets = _build_clean_split_sets(clean_det_dir, content_manifest_path)
    prov_by_split = Counter(str(r.get("split") or "") for r in prov_rows)
    emitted_rels = {
        "train": {r["rel"] for r in scan_train["rows"]},
        "val": {r["rel"] for r in scan_val["rows"]},
    }
    prov_outputs = {"train": set(), "val": set()}
    for row in prov_rows:
        split = str(row.get("split") or "")
        rel = str(row.get("output_file") or "").replace("\\", "/")
        if split in prov_outputs and rel:
            prov_outputs[split].add(rel)

    train_leaks: list[dict[str, Any]] = []
    val_leaks: list[dict[str, Any]] = []
    origin_violations: list[dict[str, Any]] = []
    checked_train_rows = 0
    checked_val_rows = 0

    def check_prov_row(row: dict[str, Any], expected_split: str, *, is_background_ctx: bool = False) -> None:
        nonlocal checked_train_rows, checked_val_rows
        kind = str(row.get("kind") or "")
        if kind == "synthetic_compose":
            bgp = row.get("background_provenance")
            if isinstance(bgp, dict):
                check_prov_row(bgp, expected_split, is_background_ctx=True)
            return
        ids = _prov_ids(row)
        if not (ids["shas"] or ids["clusters"] or ids["rels"]):
            return
        others = {
            s: clean_sets[s] for s in ("train", "val", "test") if s != expected_split
        }
        reasons = _leak_against(ids, others)
        if reasons:
            rec = {
                "output_file": row.get("output_file") or row.get("clean_image") or row.get("parent_image"),
                "split": expected_split,
                "kind": kind,
                "reasons": reasons,
                "ids": {k: sorted(v)[:5] for k, v in ids.items()},
            }
            if expected_split == "train":
                train_leaks.append(rec)
            else:
                val_leaks.append(rec)
        if is_background_ctx:
            return
        # Membership in own split clean sets (source/parent provenance must exist in own split)
        own = clean_sets[expected_split]
        own_reasons: list[str] = []
        if row.get("source_sha256") and str(row["source_sha256"]) not in own["source_shas"]:
            own_reasons.append("source_sha256_not_in_own_split_manifest")
        if row.get("cluster_id") and str(row["cluster_id"]) not in own["clusters"]:
            own_reasons.append("cluster_id_not_in_own_split_manifest")
        for key in ("clean_image", "parent_image"):
            v = row.get(key)
            if v and not str(v).replace("\\", "/").startswith(f"{expected_split}/images/"):
                own_reasons.append(f"{key}_not_in_own_split_path")
        if str(row.get("parent_split") or expected_split) != expected_split:
            own_reasons.append("parent_split_mismatch")
        if own_reasons:
            origin_violations.append({
                "output_file": row.get("output_file") or row.get("clean_image"),
                "split": expected_split,
                "kind": kind,
                "reasons": own_reasons,
            })
        if expected_split == "train":
            checked_train_rows += 1
        else:
            checked_val_rows += 1

    for row in prov_rows:
        split = str(row.get("split") or "")
        if split == "train":
            check_prov_row(row, "train")
        elif split == "val":
            check_prov_row(row, "val")

    prov_coverage_ok = bool(
        prov_path.is_file()
        and not prov_error
        and prov_outputs["train"] == emitted_rels["train"]
        and prov_outputs["val"] == emitted_rels["val"]
    )
    train_ctx = {
        "train": clean_sets["train"],
        "val": clean_sets["val"],
        "test": clean_sets["test"],
    }
    no_train_parent_leak = bool(
        not train_leaks
        and checked_train_rows > 0
        and prov_coverage_ok
    )
    add_check("no_train_source_parent_in_clean_det_v3_val_test", no_train_parent_leak, {
        "provenance_rows": len(prov_rows),
        "provenance_by_split": dict(prov_by_split),
        "provenance_error": prov_error,
        "provenance_covers_all_files": prov_coverage_ok,
        "train_rows_checked_for_source_parent": checked_train_rows,
        "train_source_parent_leak_count": len(train_leaks),
        "train_source_parent_leaks": train_leaks[:20],
        "train_origin_violations": [v for v in origin_violations if v["split"] == "train"][:20],
        "train_origin_violation_count": len([v for v in origin_violations if v["split"] == "train"]),
        "clean_det_v3_val_test_source_shas": len(clean_sets["val"]["source_shas"] | clean_sets["test"]["source_shas"]),
        "clean_det_v3_val_test_output_shas": len(clean_sets["val"]["output_shas"] | clean_sets["test"]["output_shas"]),
        "clean_det_v3_val_test_clusters": len(clean_sets["val"]["clusters"] | clean_sets["test"]["clusters"]),
    })

    no_val_parent_leak = bool(
        not val_leaks
        and checked_val_rows > 0
        and prov_coverage_ok
    )
    add_check("no_val_source_parent_in_clean_det_v3_train_test", no_val_parent_leak, {
        "val_rows_checked_for_source_parent": checked_val_rows,
        "val_source_parent_leak_count": len(val_leaks),
        "val_source_parent_leaks": val_leaks[:20],
        "val_origin_violations": [v for v in origin_violations if v["split"] == "val"][:20],
        "val_origin_violation_count": len([v for v in origin_violations if v["split"] == "val"]),
        "clean_det_v3_train_test_source_shas": len(clean_sets["train"]["source_shas"] | clean_sets["test"]["source_shas"]),
        "clean_det_v3_train_test_output_shas": len(clean_sets["train"]["output_shas"] | clean_sets["test"]["output_shas"]),
        "clean_det_v3_train_test_clusters": len(clean_sets["train"]["clusters"] | clean_sets["test"]["clusters"]),
    })

    # Check 4d: train/background vs 4 negative/eval background sets (SHA + dHash/content_dHash<=6)
    ref_sets = _load_bg_reference_sets(cls_dir, max_workers=max_workers)
    all_ref_paths = sorted({p for paths in ref_sets.values() for p in paths})
    ref_fps_by_path = _analyze_many(all_ref_paths, max_workers=max_workers)
    train_bg_files = sorted(
        [p for p in (cls_dir / "train" / "background").iterdir() if _is_image(p)]
    ) if (cls_dir / "train" / "background").is_dir() else []
    train_bg_fps = _analyze_many(train_bg_files, max_workers=max_workers)
    bg_sets_detail: dict[str, Any] = {}
    for set_name, paths in ref_sets.items():
        refs = [ref_fps_by_path[str(p)] for p in paths if str(p) in ref_fps_by_path]
        bg_sets_detail[set_name] = _near_pair_stats(train_bg_fps, refs)
    bg_leak_ok = bool(
        len(train_bg_fps) > 0
        and all(v["zero_leak"] for v in bg_sets_detail.values())
    )
    add_check("cls_train_background_zero_sha_and_dhash_le6_vs_negative_sets", bg_leak_ok, {
        "train_background_images": len(train_bg_fps),
        "val_background_images": len(ref_sets.get("qcvn257_cls_v9_val_background") or []),
        "hash_keys_checked": list(HASH_KEYS),
        "threshold": 6,
        "sets": bg_sets_detail,
    })

    # Verify sheet: 16 random real crops + 16 random train background crops (4x8)
    verify_sheet_path = report_dir / "cls_v9_verify_sheet.jpg"
    verify_sheet = _make_verify_sheet(cls_dir, verify_sheet_path, seed=13)
    sheet_ok = bool(
        verify_sheet["exists"]
        and verify_sheet["real_crops_rendered"] == 16
        and verify_sheet["background_crops_rendered"] == 16
        and verify_sheet["shape"][0] > 0
        and verify_sheet["shape"][1] > 0
    )
    add_check("verify_sheet_16_real_16_background_grid_4x8", sheet_ok, {
        "path": verify_sheet["path"],
        "exists": verify_sheet["exists"],
        "shape": verify_sheet["shape"],
        "grid": [verify_sheet["grid_rows"], verify_sheet["grid_cols"]],
        "seed": verify_sheet["seed"],
        "real_crops_rendered": verify_sheet["real_crops_rendered"],
        "background_crops_rendered": verify_sheet["background_crops_rendered"],
        "sample_entries": verify_sheet["entries"][:6],
    })

    passed = all(c["passed"] for c in checks)
    payload = {
        "schema": "data-freeze-v3.cls-v9-validation.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/validate_cls_v9.py",
        "cls_dir": str(cls_dir),
        "v8_dir": str(v8_dir),
        "ref_cls_dir": str(ref_cls_dir),
        "clean_det_dir": str(clean_det_dir),
        "content_manifest_path": str(content_manifest_path),
        "passed": passed,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
        "summary": {
            "train_files_total": scan_train["total_files"],
            "val_files_total": scan_val["total_files"],
            "train_kind_counts": scan_train["kind_counts"],
            "val_kind_counts": scan_val["kind_counts"],
            "train_real_crop_files": int(scan_train["kind_counts"].get("real_r", 0)),
            "val_real_crop_files": int(scan_val["kind_counts"].get("real_r", 0)),
            "train_background_files": len(train_bg_fps),
            "val_background_files": len(ref_sets.get("qcvn257_cls_v9_val_background") or []),
            "class_folders_train": len(scan_train["class_folders"]),
            "class_folders_val": len(scan_val["class_folders"]),
            "real_classes_train": len(v9_real_classes),
            "synthetic_only_classes_train": 345 - len(v9_real_classes),
            "provenance_rows": len(prov_rows),
            "provenance_by_split": dict(prov_by_split),
        },
        "verify_sheet": verify_sheet,
        "elapsed_s": round(time.time() - started, 2),
    }
    if write_report:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "cls_v9_validation.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (report_dir / "cls_v9_validation.md").write_text(
            _render_md(payload), encoding="utf-8"
        )
    return payload


def _render_md(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# qcvn257_cls_v9 Data Quality Validation")
    lines.append("")
    lines.append(f"- Generated: {payload['generated_at']}")
    lines.append(f"- Dataset: `{payload['cls_dir']}`")
    lines.append(f"- Result: **{'PASS' if payload['passed'] else 'FAIL'} ({payload['checks_passed']}/{payload['checks_total']} checks)**")
    lines.append("")
    lines.append("| Check | Result | Detail |")
    lines.append("|---|---|---|")
    for c in payload["checks"]:
        det = json.dumps(c["detail"], ensure_ascii=False)
        if len(det) > 700:
            det = det[:700] + "…"
        lines.append(f"| `{c['name']}` | {'PASS' if c['passed'] else '**FAIL**'} | `{det.replace('|', '/')}` |")
    lines.append("")
    s = payload["summary"]
    lines.append("## Final dataset counts")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---:|")
    for k in (
        "train_files_total", "val_files_total", "class_folders_train", "class_folders_val",
        "train_real_crop_files", "val_real_crop_files", "train_background_files", "val_background_files",
        "real_classes_train", "synthetic_only_classes_train", "provenance_rows",
    ):
        lines.append(f"| `{k}` | {s.get(k)} |")
    lines.append("")
    lines.append(f"- Train kind counts: `{json.dumps(s['train_kind_counts'], ensure_ascii=False)}`")
    lines.append(f"- Val kind counts: `{json.dumps(s['val_kind_counts'], ensure_ascii=False)}`")
    lines.append(f"- Verify sheet: `{payload['verify_sheet']['path']}` shape={payload['verify_sheet']['shape']}")
    lines.append("")
    lines.append(f"Full structured report: `cls_v9_validation.json`.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent validator for qcvn257_cls_v9")
    parser.add_argument("--cls-dir", default=str(DEFAULT_CLS_DIR))
    parser.add_argument("--v8-dir", default=str(DEFAULT_V8_DIR))
    parser.add_argument("--ref-cls-dir", default=str(DEFAULT_REF_CLS_DIR))
    parser.add_argument("--clean-det-dir", default=str(DEFAULT_CLEAN_DET))
    parser.add_argument("--clean-split-manifest", default=str(DEFAULT_CLEAN_SPLIT))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    payload = validate_cls_v9(
        cls_dir=args.cls_dir,
        v8_dir=args.v8_dir,
        ref_cls_dir=args.ref_cls_dir,
        clean_det_dir=args.clean_det_dir,
        content_manifest_path=args.clean_split_manifest,
        report_dir=args.report_dir,
        max_workers=args.max_workers,
        write_report=True,
    )
    print(json.dumps({
        "passed": payload["passed"],
        "checks_passed": payload["checks_passed"],
        "checks_total": payload["checks_total"],
        "failed_checks": [c["name"] for c in payload["checks"] if not c["passed"]],
        "summary": payload["summary"],
        "verify_sheet": payload["verify_sheet"]["path"],
        "elapsed_s": payload["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
