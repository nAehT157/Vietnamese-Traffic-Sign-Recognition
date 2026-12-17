"""Build the clean detector dataset v3 (clean_det_v3) from the content-dHash split.

Reads the content-dHash clean split manifest (Part 1) and raw source files
read-only, then writes a new dataset under preprocessing_output/clean_det_v3/:

  * real letterbox/pillarbox bars removed geometrically by
    ``detect_letterbox_content``; label boxes remapped into content
    coordinates and mathematically verified by inverse projection (<= 1 px,
    0 boxes lost, 0 boxes out of bounds).
  * images without detected bars are copied byte-for-byte (preserved).
  * cropped images are stored as lossless PNG so the content hash of the
    produced image is pixel-identical to the original cropped content.
  * --keep-letterbox option builds an un-cropped reference variant.
  * invalid-label file(s) (8380.txt) and 89 SHA256 conflicting-label groups
    are excluded by default pending approved --review-decisions JSON.
  * tiny boxes (< --min-box-px, default 6 px) are removed from TRAIN only and
    flagged/reported on val/test (never silently deleted on val/test).
  * non-sign traffic-light IDs (--drop-non-sign-ids, default 54,55) are
    removed from TRAIN labels only; 82-class ID order stays 0..81 unchanged;
    val/test labels are kept and flagged for fair reporting.
  * clean background images are added to train only (target ~7-8%), strictly
    excluding name/SHA/dHash<=6 overlaps with negatives100,
    negatives_extra_50, qcvn257_cls/val/background, clean_det_v3 val/test,
    official82 val/test and real_eval.

Outputs:
  preprocessing_output/clean_det_v3/{train,val,test}/{images,labels}, data.yaml,
      _cleaning_manifest.json, background_selection.json
  preprocessing_output/data_cleaning_v3/letterbox_remap_audit.json,
      letterbox_strip_verify_sheet.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.build_clean_holdout_split import (  # noqa: E402
    _count_cross_near_pairs,
    build_clean_split,
    normalize_label_lines,
)
from scripts._impl.data_cleaning_common import (  # noqa: E402
    IMG_EXTS,
    analyze_image_hashes_v3,
    box_iou,
    detect_letterbox_content,
    dhash_from_gray,
    format_label_line,
    inverse_box_error_px,
    load_class_names,
    parse_label_file_strict,
    remap_box_to_content,
    sha256_file,
)

DEFAULT_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "content_split" / "clean_split_manifest.json"
DEFAULT_OUT = PROJECT / "preprocessing_output" / "clean_det_v3"
DEFAULT_REPORT_DIR = PROJECT / "preprocessing_output" / "data_cleaning_v3"
DATA_82_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
SPLITS = ("train", "val", "test")
SOURCE_PRIORITY = {
    "external_train/train": 0,
    "external_train/val": 1,
    "external_train/test": 2,
    "official82/train": 3,
    "official82/val": 4,
    "official82/test": 5,
}
NEGATIVES_EXTRA_MANIFEST = (
    PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
)
NEGATIVES100_NAMES_MANIFEST = (
    PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json"
)
QCVN_VAL_BG = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
QCVN_TRAIN_BG = PROJECT / "preprocessing_output" / "qcvn257_cls" / "train" / "background"
QCVN_V8_TRAIN_BG = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "train" / "background"
EXTERNAL_DIR = PROJECT / "dataset" / "external_train" / "dataset"
OFFICIAL82_DIR = PROJECT / "preprocessing_output" / "official82"
REAL_EVAL_DIR = PROJECT / "dataset" / "real_eval"
BACKGROUND_POOL_DIR = PROJECT / "dataset" / "background_pool"
CLEAN_DET_V2_DIR = PROJECT / "preprocessing_output" / "clean_det_v2"


def _label_signature(boxes: list[Any]) -> tuple:
    rows = []
    for b in boxes:
        if isinstance(b, dict):
            rows.append(
                (int(b["class_id"]), round(float(b["cx"]), 6), round(float(b["cy"]), 6), round(float(b["w"]), 6), round(float(b["h"]), 6))
            )
        else:
            rows.append((int(b[0]), *(round(float(v), 6) for v in b[1:5])))
    return tuple(sorted(rows))


def _hashes_near(h1: dict[str, Any], h2: dict[str, Any], threshold: int = 6) -> int:
    diffs = []
    for key in (
        "dhash_original",
        "dhash_reduced8",
        "content_dhash_original",
        "content_dhash_reduced8",
    ):
        if h1.get(key) is None or h2.get(key) is None:
            continue
        diffs.append((int(h1[key]) ^ int(h2[key])).bit_count())
    return min(diffs) if diffs else 64


def _find_cross_near_matches(
    hashes_a: list[tuple[Any, int]], hashes_b: list[tuple[Any, int]], threshold: int = 6
) -> list[tuple[Any, Any]]:
    """Return unique (id_a, id_b) pairs with 64-bit Hamming <= threshold."""
    if not hashes_a or not hashes_b:
        return []
    sizes = [10, 9, 9, 9, 9, 9, 9]
    bounds = []
    pos = 0
    for size in sizes:
        bounds.append((pos, pos + size))
        pos += size
    buckets_b: list[dict[int, list[tuple[Any, int]]]] = [defaultdict(list) for _ in bounds]
    for ident, h in hashes_b:
        for bi, (lo, hi) in enumerate(bounds):
            buckets_b[bi][(h >> lo) & ((1 << (hi - lo)) - 1)].append((ident, h))
    matches: set[tuple[Any, Any]] = set()
    for ident_a, ha in hashes_a:
        for bi, (lo, hi) in enumerate(bounds):
            key = (ha >> lo) & ((1 << (hi - lo)) - 1)
            for ident_b, hb in buckets_b[bi].get(key, ()):
                if (ha ^ hb).bit_count() <= threshold:
                    matches.add((ident_a, ident_b))
    return sorted(matches, key=lambda p: (str(p[0]), str(p[1])))


def _gather_reference_images(out_dir: Path) -> dict[str, list[Path]]:
    """Reference image sets that added train backgrounds must never match."""
    refs: dict[str, list[Path]] = {}
    # negatives100 & extra50 (explicit subsets of qcvn257_cls/val/background)
    neg100_names: list[str] = []
    if NEGATIVES100_NAMES_MANIFEST.is_file():
        try:
            m = json.loads(NEGATIVES100_NAMES_MANIFEST.read_text(encoding="utf-8"))
            neg100_names = [str(x) for x in (m.get("forbidden_negative_eval_names") or [])]
        except Exception:
            neg100_names = []
    if not neg100_names:
        # fallback: acceptance manifest / val background first 100 names not safe; use files matching names if available
        acc = PROJECT / "preprocessing_output" / "small_signs_2026-12-15" / "negatives100_candidate.json"
        if acc.is_file():
            try:
                a = json.loads(acc.read_text(encoding="utf-8"))
                neg100_names = [str(it.get("image")) for it in (a.get("negatives") or {}).get("items", [])]
            except Exception:
                pass
    refs["negatives100"] = [
        QCVN_VAL_BG / name for name in neg100_names if (QCVN_VAL_BG / name).is_file()
    ]
    extra_paths: list[Path] = []
    extra_names: list[str] = []
    if NEGATIVES_EXTRA_MANIFEST.is_file():
        try:
            ex = json.loads(NEGATIVES_EXTRA_MANIFEST.read_text(encoding="utf-8"))
            extra_names = [str(it.get("image")) for it in (ex.get("items") or [])]
            for it in ex.get("items") or []:
                p = Path(str(it.get("path") or ""))
                if p.is_file():
                    extra_paths.append(p)
            if not extra_paths:
                extra_paths = [QCVN_VAL_BG / n for n in extra_names if (QCVN_VAL_BG / n).is_file()]
        except Exception:
            extra_paths = []
    refs["negatives_extra_50"] = sorted(set(extra_paths))
    refs["qcvn257_cls_val_background"] = sorted(
        p for p in QCVN_VAL_BG.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    ) if QCVN_VAL_BG.is_dir() else []
    for split in ("val", "test"):
        refs[f"clean_det_v3/{split}"] = sorted(
            p
            for p in (out_dir / split / "images").iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ) if (out_dir / split / "images").is_dir() else []
    for split in ("val", "test"):
        refs[f"official82/{split}"] = sorted(
            p
            for p in (OFFICIAL82_DIR / split / "images").iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ) if (OFFICIAL82_DIR / split / "images").is_dir() else []
    refs["real_eval"] = sorted(
        p for p in REAL_EVAL_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    ) if REAL_EVAL_DIR.is_dir() else []
    return refs


def _inventory_background_sources(train_parent_count: int = 0) -> dict[str, Any]:
    def _dir_stats(path: Path) -> dict[str, Any]:
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
        ) if path.is_dir() else []
        return {
            "path": str(path),
            "exists": path.is_dir(),
            "image_count": len(files),
            "used_for_clean_det_v3": False,
            "note": "Disabled as background source for v3.1 (parent-image leakage risk); kept only for inventory.",
        }

    pool = BACKGROUND_POOL_DIR
    pool_files = sorted(
        p for p in pool.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    ) if pool.is_dir() else []
    return {
        "qcvn257_cls_train_background": _dir_stats(QCVN_TRAIN_BG),
        "qcvn257_cls_v8_train_background": _dir_stats(QCVN_V8_TRAIN_BG),
        "optional_dataset_background_pool": {
            "path": str(pool),
            "exists": pool.is_dir(),
            "image_count": len(pool_files),
            "used_for_clean_det_v3": True,
            "note": "Optional real street background photos (if present) still pass full color/quality/leak filters.",
        },
        "clean_det_v3_train_gt_free_parent_pool": {
            "train_parent_images_with_valid_labels": int(train_parent_count),
            "max_crops_per_parent_cluster": 1,
            "used_for_clean_det_v3": True,
        },
    }


def _analyze_bgr_hashes(bgr: np.ndarray) -> dict[str, Any]:
    """Same hash definition as data_cleaning_common.analyze_image_hashes_v3 on a BGR array."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = int(gray.shape[0]), int(gray.shape[1])
    lb = detect_letterbox_content(gray)
    x, y, cw, ch = lb["content_bbox"]
    content = gray[y : y + ch, x : x + cw] if (0 <= x < w and 0 <= y < h) else gray
    if content is None or content.size == 0:
        content = gray
        cw, ch = w, h
    dh_orig = dhash_from_gray(gray)
    gray8 = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    dh_red8 = dhash_from_gray(gray8)
    cdh_orig = dhash_from_gray(content)
    content8 = cv2.resize(content, (max(1, cw // 8), max(1, ch // 8)), interpolation=cv2.INTER_AREA)
    cdh_red8 = dhash_from_gray(content8)
    return {
        "width": w,
        "height": h,
        "dhash_original": int(dh_orig),
        "dhash_reduced8": int(dh_red8),
        "content_dhash_original": int(cdh_orig),
        "content_dhash_reduced8": int(cdh_red8),
        "letterbox": lb,
    }


BG_CROP_SIZES: tuple[tuple[int, int], ...] = (
    (320, 240),
    (320, 320),
    (288, 256),
    (256, 256),
    (360, 270),
)
BG_MIN_CROP_SIDE = 224
BG_MIN_ASPECT = 0.65
BG_MAX_ASPECT = 1.6
BG_GT_MARGIN_MIN = 16.0
BG_GT_MARGIN_BOX_FRAC = 0.25
BG_MAX_SIGN_COLOR_BLOB_RATIO_MIN = 0.003  # 0.30% crop area
BG_MAX_SIGN_COLOR_BLOB_AREA = 180
BG_TOTAL_SIGN_COLOR_AREA_RATIO = 0.04  # 4.0%
BG_MIN_GRAY_STD = 14.0
BG_MIN_LAPLACIAN_VAR = 25.0
BG_MIN_CANNY_EDGE_FRACTION = 0.015


def _sign_color_filter(crop_bgr: np.ndarray) -> dict[str, Any]:
    """Reject GT-free crops containing compact VN sign-coloured blobs or >4% sign colour."""
    h, w = crop_bgr.shape[:2]
    crop_area = float(max(1, h * w))
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (95, 110, 55), (130, 255, 255))
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 120, 55), (10, 255, 255)),
        cv2.inRange(hsv, (170, 120, 55), (179, 255, 255)),
    )
    yellow = cv2.inRange(hsv, (15, 140, 95), (34, 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    masks = {
        "blue_sign": cv2.morphologyEx(blue, cv2.MORPH_OPEN, kernel),
        "red_sign": cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel),
        "yellow_sign": cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel),
    }
    reasons: list[str] = []
    max_blob_px = 0
    total_color_px = 0
    component_counts: dict[str, int] = {}
    for color_name, mask in masks.items():
        total_color_px += int(np.count_nonzero(mask))
        n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        component_counts[color_name] = max(0, int(n) - 1)
        for i in range(1, int(n)):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            max_blob_px = max(max_blob_px, area)
            fill_ratio = area / float(max(1, bw * bh))
            aspect = bw / float(max(1, bh))
            area_threshold = max(
                float(BG_MAX_SIGN_COLOR_BLOB_AREA),
                float(BG_MAX_SIGN_COLOR_BLOB_RATIO_MIN) * crop_area,
            )
            # Prompt condition: area >= 180 OR >= 0.30% crop area (either threshold).
            large_enough = (
                area >= BG_MAX_SIGN_COLOR_BLOB_AREA
                or float(area) >= float(BG_MAX_SIGN_COLOR_BLOB_RATIO_MIN) * crop_area
            )
            compact = fill_ratio >= 0.42 and 0.35 <= aspect <= 3.0
            if area >= 180 or float(area) >= float(BG_MAX_SIGN_COLOR_BLOB_RATIO_MIN) * crop_area:
                large_enough = True
            if large_enough and compact:
                if color_name not in reasons:
                    reasons.append(color_name)
    total_ratio = total_color_px / crop_area
    if total_ratio >= BG_TOTAL_SIGN_COLOR_AREA_RATIO:
        reasons.append("sign_color_total_area_ge4pct")
    return {
        "rejected": bool(reasons),
        "reasons": reasons,
        "max_sign_color_blob_px": int(max_blob_px),
        "total_sign_color_px": int(total_color_px),
        "total_sign_color_ratio": round(float(total_ratio), 6),
        "component_counts": component_counts,
    }


def _background_crop_quality(crop_bgr: np.ndarray) -> dict[str, Any]:
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lb = detect_letterbox_content(gray)
    std = float(gray.std())
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 100, 200)
    edge_frac = float(np.count_nonzero(edges)) / float(max(1, h * w))
    reasons: list[str] = []
    if lb["has_letterbox"]:
        reasons.append("letterbox_in_crop")
    if std < BG_MIN_GRAY_STD:
        reasons.append("flat_gray_std_lt_14")
    if lap < BG_MIN_LAPLACIAN_VAR:
        reasons.append("blur_laplacian_lt_25")
    if edge_frac < BG_MIN_CANNY_EDGE_FRACTION:
        reasons.append("low_canny_edge_lt_1_5pct")
    return {
        "rejected": bool(reasons),
        "reasons": reasons,
        "has_letterbox": bool(lb["has_letterbox"]),
        "gray_std": round(std, 3),
        "laplacian_var": round(lap, 3),
        "canny_edge_fraction": round(edge_frac, 6),
    }


def _find_gt_free_crop_rect(
    parent_bgr: np.ndarray,
    gt_boxes_xyxy: list[list[float]],
    rng: random.Random,
) -> tuple[list[int] | None, tuple[int, int] | None]:
    """Find a rectangle with 0 pixel overlap with GT boxes expanded by safe margin."""
    h, w = parent_bgr.shape[:2]
    forbidden = np.zeros((h, w), dtype=np.uint8)
    for b in gt_boxes_xyxy:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if x2 <= x1 or y2 <= y1:
            continue
        bw, bh = x2 - x1, y2 - y1
        margin = max(BG_GT_MARGIN_MIN, BG_GT_MARGIN_BOX_FRAC * max(bw, bh))
        ix1 = max(0, int(math.floor(x1 - margin)))
        iy1 = max(0, int(math.floor(y1 - margin)))
        ix2 = min(w, int(math.ceil(x2 + margin)))
        iy2 = min(h, int(math.ceil(y2 + margin)))
        if ix2 > ix1 and iy2 > iy1:
            forbidden[iy1:iy2, ix1:ix2] = 1
    integral = cv2.integral(forbidden)
    sizes = [
        (cw, ch)
        for cw, ch in BG_CROP_SIZES
        if cw <= w and ch <= h
        and min(cw, ch) >= BG_MIN_CROP_SIDE
        and BG_MIN_ASPECT <= (cw / float(ch)) <= BG_MAX_ASPECT
    ]
    if not sizes:
        return None, None
    rng.shuffle(sizes)
    for cw, ch in sizes:
        xs = list(range(0, w - cw + 1, 8))
        if not xs or xs[-1] != w - cw:
            xs.append(w - cw)
        ys = list(range(0, h - ch + 1, 8))
        if not ys or ys[-1] != h - ch:
            ys.append(h - ch)
        valid: list[tuple[int, int]] = []
        for y in ys:
            for x in xs:
                s = (
                    int(integral[y + ch, x + cw])
                    - int(integral[y, x + cw])
                    - int(integral[y + ch, x])
                    + int(integral[y, x])
                )
                if s == 0:
                    valid.append((x, y))
        if valid:
            x, y = rng.choice(valid)
            return [int(x), int(y), int(x + cw), int(y + ch)], (int(cw), int(ch))
    return None, None


def _make_background_verify_sheet(
    selected: list[dict[str, Any]],
    out_path: Path,
    *,
    seed: int = 13,
    sample_count: int = 32,
    cols: int = 8,
    rows: int = 4,
    tile_w: int = 285,
    tile_h: int = 235,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(selected)
    chosen = list(selected)
    if n > sample_count:
        idxs = sorted(rng.sample(range(n), sample_count))
        chosen = [selected[i] for i in idxs]
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 18, np.uint8)
    for k in range(rows * cols):
        r, c = divmod(k, cols)
        tile = np.full((tile_h, tile_w, 3), 26, np.uint8)
        ox0, oy0 = c * tile_w, r * tile_h
        if k < len(chosen):
            it = chosen[k]
            img = cv2.imread(str(it.get("_path", "")), cv2.IMREAD_COLOR)
            if img is None:
                p = it.get("output_image")
                if p:
                    img = cv2.imread(str(Path(p)), cv2.IMREAD_COLOR)
            header = 42
            if img is not None:
                h, w = img.shape[:2]
                area_w, area_h = tile_w - 6, tile_h - header - 4
                scale = min(area_w / float(w), area_h / float(h))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                disp = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                px = (tile_w - nw) // 2
                py = header + (tile_h - header - nh) // 2
                tile[py : py + nh, px : px + nw] = disp
            name = Path(str(it.get("output_image", ""))).name
            parent_name = str(it.get("parent_image", ""))
            line1 = f"{name} {it.get('width')}x{it.get('height')}"
            line2 = f"parent: {parent_name}"
            cv2.putText(tile, line1[:34], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (238, 238, 238), 1, cv2.LINE_AA)
            cv2.putText(tile, line2[:38], (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (170, 230, 255), 1, cv2.LINE_AA)
        sheet[oy0 : oy0 + tile_h, ox0 : ox0 + tile_w] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return {
        "path": str(out_path),
        "shape": [int(sheet.shape[0]), int(sheet.shape[1])],
        "grid_rows": int(rows),
        "grid_cols": int(cols),
        "samples": len(chosen),
        "seed": int(seed),
        "outputs": [
            {
                "output_image": it.get("output_image"),
                "width": it.get("width"),
                "height": it.get("height"),
                "parent_image": it.get("parent_image"),
            }
            for it in chosen
        ],
    }


def _select_backgrounds_from_train(
    *,
    out_dir: Path,
    report_dir: Path,
    train_parents: list[dict[str, Any]],
    train_sign_count: int,
    existing_train_bg: int,
    target_ratio: float = 0.075,
    min_total: int = 520,
    max_total: int = 580,
    forbidden_sets: dict[str, list[Path]],
    max_workers: int = 8,
    seed: int = 13,
    verify_samples: int = 32,
    pool_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract 100% of new train backgrounds as GT-free crops from clean_det_v3/train.

    Parent images come ONLY from clean_det_v3/train.  Old qcvn257_cls background
    pools are never used.  Every crop is at native pixel scale (no upscaling),
    avoids all GT boxes (including ID 54/55/tiny boxes before train filtering)
    with margin max(16px, 25%*box), passes HSV sign-colour blob filtering and
    image quality filters, and is checked for name/SHA/dHash<=6/content_dHash<=6
    leakage against all forbidden sets.
    """
    started = time.time()
    # ---- Forbidden reference hashes -------------------------------------
    forbidden_names: dict[str, set[str]] = {}
    forbidden_stems: dict[str, set[str]] = {}
    for set_name, paths in forbidden_sets.items():
        forbidden_names[set_name] = {p.name.lower() for p in paths}
        forbidden_stems[set_name] = {p.stem.lower() for p in paths}
    all_ref_paths = sorted({p.resolve() for paths in forbidden_sets.values() for p in paths})
    ref_info: dict[str, dict[str, Any]] = {}

    def _analyze_ref(path: Path) -> tuple[str, dict[str, Any] | None, str]:
        try:
            info = analyze_image_hashes_v3(path)
            sha = sha256_file(path)
            return str(path), info, sha
        except Exception:
            return str(path), None, ""

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for p_str, info, sha in pool.map(_analyze_ref, all_ref_paths):
            if info is not None:
                ref_info[p_str] = {"info": info, "sha256": sha}
    ref_by_set = {
        name: [str(p.resolve()) for p in paths if str(p.resolve()) in ref_info]
        for name, paths in forbidden_sets.items()
    }
    forbidden_shas = {
        name: {ref_info[p]["sha256"] for p in plist if ref_info[p]["sha256"]}
        for name, plist in ref_by_set.items()
    }
    sizes_chunks = [10, 9, 9, 9, 9, 9, 9]
    bounds = []
    pos = 0
    for size in sizes_chunks:
        bounds.append((pos, pos + size))
        pos += size

    def _build_lsh(hashes: list[tuple[str, int]]) -> list[dict[int, list[tuple[str, int]]]]:
        buckets: list[dict[int, list[tuple[str, int]]]] = [defaultdict(list) for _ in bounds]
        for path_str, h in hashes:
            for bi, (lo, hi) in enumerate(bounds):
                buckets[bi][(h >> lo) & ((1 << (hi - lo)) - 1)].append((path_str, h))
        return buckets

    def _query_lsh(h: int, buckets: list[dict[int, list[tuple[str, int]]]], threshold: int = 6) -> bool:
        for bi, (lo, hi) in enumerate(bounds):
            key = (h >> lo) & ((1 << (hi - lo)) - 1)
            for _path_str, hb in buckets[bi].get(key, ()):
                if (h ^ hb).bit_count() <= threshold:
                    return True
        return False

    ref_lsh: dict[str, dict[str, list[dict[int, list[tuple[str, int]]]]]] = {}
    for set_name, plist in ref_by_set.items():
        ref_lsh[set_name] = {}
        for key in ("dhash_original", "dhash_reduced8", "content_dhash_original", "content_dhash_reduced8"):
            hashes = [
                (p, int(ref_info[p]["info"][key]))
                for p in plist if ref_info[p]["info"].get(key) is not None
            ]
            ref_lsh[set_name][key] = _build_lsh(hashes)

    def _candidate_leak_reasons(fp: dict[str, Any], sha: str, names: list[str], stems: list[str]) -> list[str]:
        reasons: list[str] = []
        for set_name in forbidden_sets:
            if any(n.lower() in forbidden_names[set_name] for n in names) or any(
                s.lower() in forbidden_stems[set_name] for s in stems
            ):
                reasons.append(f"leak_name:{set_name}")
            if sha in forbidden_shas.get(set_name, set()):
                reasons.append(f"leak_sha256:{set_name}")
            hit = False
            for key in ("dhash_original", "dhash_reduced8", "content_dhash_original", "content_dhash_reduced8"):
                hv = fp.get(key)
                if hv is not None and _query_lsh(int(hv), ref_lsh[set_name][key], 6):
                    hit = True
                    break
            if hit:
                reasons.append(f"leak_dhash_le6:{set_name}")
        return reasons

    # ---- Group train parents by cluster (max 1 crop / cluster) -----------
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in train_parents:
        cid = str(p.get("parent_cluster_id") or f"sha:{p.get('parent_sha256')}")
        by_cluster[cid].append(p)
    cluster_ids = sorted(by_cluster)
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)

    rejected: Counter[str] = Counter()
    rejected_candidate_total = 0
    accepted: list[dict[str, Any]] = []
    clusters_considered = 0
    clusters_without_gt_free = 0
    parents_attempted = 0

    def _reject(reasons: list[str], *, candidate: bool = True) -> None:
        nonlocal rejected_candidate_total
        if candidate:
            rejected_candidate_total += 1
        for r in reasons:
            key = r.split(":", 1)[0] if ":" in r else r
            rejected[key] += 1

    for cid in cluster_ids:
        clusters_considered += 1
        parents = sorted(by_cluster[cid], key=lambda x: str(x.get("output_image", "")))
        found_candidate = False
        cluster_had_gt_free = False
        for parent in parents:
            parents_attempted += 1
            parent_path = Path(str(parent["path"]))
            parent_bgr = cv2.imread(str(parent_path), cv2.IMREAD_COLOR)
            if parent_bgr is None or parent_bgr.size == 0:
                _reject(["parent_decode_fail"], candidate=True)
                continue
            gt_boxes = parent.get("gt_boxes_xyxy") or []
            crop_rect, crop_size = _find_gt_free_crop_rect(parent_bgr, gt_boxes, rng)
            if crop_rect is None:
                clusters_without_gt_free += 1
                rejected["gt_overlap_no_free_crop_region"] += 1
                continue
            cluster_had_gt_free = True
            x1, y1, x2, y2 = crop_rect
            crop = parent_bgr[y1:y2, x1:x2]
            # Quality + sign colour filter
            q = _background_crop_quality(crop)
            c = _sign_color_filter(crop)
            reasons: list[str] = []
            reasons.extend(q["reasons"])
            reasons.extend(c["reasons"])
            if reasons:
                _reject(reasons, candidate=True)
                continue
            # Encode JPEG q95 once; fingerprint decoded bytes so recorded hashes
            # exactly match the emitted file.
            ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                _reject(["encode_fail"], candidate=True)
                continue
            enc = buf.tobytes()
            decoded = cv2.imdecode(np.frombuffer(enc, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                _reject(["decode_after_encode_fail"], candidate=True)
                continue
            # Re-run quality + sign-colour filters on the FINAL JPEG bytes actually
            # written, so compression artefacts cannot smuggle a sign blob past.
            q = _background_crop_quality(decoded)
            c = _sign_color_filter(decoded)
            final_reasons: list[str] = []
            final_reasons.extend(q["reasons"])
            final_reasons.extend(c["reasons"])
            if final_reasons:
                _reject(final_reasons, candidate=True)
                continue
            sha = hashlib.sha256(enc).hexdigest()
            fp = _analyze_bgr_hashes(decoded)
            # Re-check letterbox after JPEG encode & quality on final decoded crop
            if fp["letterbox"]["has_letterbox"]:
                _reject(["letterbox_in_crop"], candidate=True)
                continue
            parent_source_name = Path(str(parent.get("parent_source_image", parent_path))).name
            parent_rel_name = Path(str(parent.get("output_image", parent_path))).name
            leak_reasons = _candidate_leak_reasons(
                fp, sha,
                names=[parent_source_name, parent_rel_name],
                stems=[Path(parent_source_name).stem, Path(parent_rel_name).stem],
            )
            if leak_reasons:
                _reject(leak_reasons, candidate=True)
                continue
            accepted.append(
                {
                    "source": "clean_det_v3/train_gt_free_crop",
                    "parent_image": str(parent.get("output_image")),
                    "parent_source_image": str(parent.get("parent_source_image")),
                    "parent_sha256": str(parent.get("parent_sha256")),
                    "parent_output_sha256": str(parent.get("parent_output_sha256", "")),
                    "parent_cluster_id": cid,
                    "parent_split": "train",
                    "parent_source": parent.get("source"),
                    "crop_bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "width": int(crop.shape[1]),
                    "height": int(crop.shape[0]),
                    "gray_std": q["gray_std"],
                    "laplacian_var": q["laplacian_var"],
                    "canny_edge_fraction": q["canny_edge_fraction"],
                    "max_sign_color_blob_px": c["max_sign_color_blob_px"],
                    "total_sign_color_ratio": c["total_sign_color_ratio"],
                    "sha256": sha,
                    "dhash_original": int(fp["dhash_original"]),
                    "dhash_reduced8": int(fp["dhash_reduced8"]),
                    "content_dhash_original": int(fp["content_dhash_original"]),
                    "content_dhash_reduced8": int(fp["content_dhash_reduced8"]),
                    "encoded_bytes": enc,
                }
            )
            found_candidate = True
            break
        if not found_candidate and not cluster_had_gt_free:
            pass
        if found_candidate:
            continue

    # ---- Optional extra real street photos from dataset/background_pool -- 
    pool_paths: list[Path] = []
    pool = Path(pool_dir) if pool_dir is not None else BACKGROUND_POOL_DIR
    if pool.is_dir():
        pool_paths = sorted(p for p in pool.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    for pp in pool_paths:
        bgr = cv2.imread(str(pp), cv2.IMREAD_COLOR)
        if bgr is None:
            _reject(["pool_decode_fail"], candidate=True)
            continue
        q = _background_crop_quality(bgr)
        c = _sign_color_filter(bgr)
        reasons = list(q["reasons"]) + [r for r in c["reasons"]]
        if reasons:
            _reject(reasons, candidate=True)
            continue
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            _reject(["encode_fail"], candidate=True)
            continue
        enc = buf.tobytes()
        decoded = cv2.imdecode(np.frombuffer(enc, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            _reject(["decode_after_encode_fail"], candidate=True)
            continue
        q = _background_crop_quality(decoded)
        c = _sign_color_filter(decoded)
        final_reasons = list(q["reasons"]) + list(c["reasons"])
        if final_reasons:
            _reject(final_reasons, candidate=True)
            continue
        sha = hashlib.sha256(enc).hexdigest()
        fp = _analyze_bgr_hashes(decoded)
        leak_reasons = _candidate_leak_reasons(fp, sha, names=[pp.name], stems=[pp.stem])
        if leak_reasons:
            _reject(leak_reasons, candidate=True)
            continue
        h, w = bgr.shape[:2]
        accepted.append(
            {
                "source": "dataset/background_pool",
                "parent_image": str(pp),
                "parent_source_image": str(pp),
                "parent_sha256": sha256_file(pp),
                "parent_output_sha256": "",
                "parent_cluster_id": f"pool:{sha[:16]}",
                "parent_split": "background_pool",
                "parent_source": "dataset/background_pool",
                "crop_bbox_xyxy": [0, 0, int(w), int(h)],
                "width": int(w),
                "height": int(h),
                "gray_std": q["gray_std"],
                "laplacian_var": q["laplacian_var"],
                "canny_edge_fraction": q["canny_edge_fraction"],
                "max_sign_color_blob_px": c["max_sign_color_blob_px"],
                "total_sign_color_ratio": c["total_sign_color_ratio"],
                "sha256": sha,
                "dhash_original": int(fp["dhash_original"]),
                "dhash_reduced8": int(fp["dhash_reduced8"]),
                "content_dhash_original": int(fp["content_dhash_original"]),
                "content_dhash_reduced8": int(fp["content_dhash_reduced8"]),
                "encoded_bytes": enc,
            }
        )

    # ---- Target count & internal near-duplicate selection ---------------
    target_total = int(round(train_sign_count * target_ratio / max(1e-6, 1.0 - target_ratio)))
    target_total = max(int(min_total), min(int(max_total), target_total))
    # Keep number of newly added crops within ~520-560 when possible.
    target_total = min(target_total, int(existing_train_bg) + 560)
    if target_total < int(existing_train_bg) + 520 and int(min_total) <= int(existing_train_bg) + 560:
        target_total = max(target_total, min(int(existing_train_bg) + 520, int(max_total)))
    needed_added = max(0, target_total - int(existing_train_bg))

    def _near_internal(fp_a: dict[str, Any], fp_b: dict[str, Any], threshold: int = 6) -> bool:
        for key in ("dhash_original", "dhash_reduced8", "content_dhash_original", "content_dhash_reduced8"):
            if fp_a.get(key) is None or fp_b.get(key) is None:
                continue
            if (int(fp_a[key]) ^ int(fp_b[key])).bit_count() <= threshold:
                return True
        return False

    selected: list[dict[str, Any]] = []
    for cand in accepted:
        if len(selected) >= needed_added:
            break
        if any(_near_internal(cand, prev, 6) for prev in selected):
            rejected["internal_dup_dhash_le6"] += 1
            rejected_candidate_total += 1
            continue
        selected.append(cand)

    out_img_dir = out_dir / "train" / "images"
    out_lbl_dir = out_dir / "train" / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    selected_records: list[dict[str, Any]] = []
    for i, cand in enumerate(selected):
        stem = f"bg_v3_{i:05d}"
        dst_img = out_img_dir / f"{stem}.jpg"
        dst_lbl = out_lbl_dir / f"{stem}.txt"
        dst_img.write_bytes(cand["encoded_bytes"])
        dst_lbl.write_text("", encoding="utf-8")
        rec = {k: v for k, v in cand.items() if k != "encoded_bytes"}
        rec.update(
            {
                "output_image": f"train/images/{dst_img.name}",
                "output_label": f"train/labels/{dst_lbl.name}",
                "label": "",
            }
        )
        rec["_path"] = str(dst_img)
        selected_records.append(rec)

    total_bg = int(existing_train_bg) + len(selected_records)
    total_images = max(1, int(train_sign_count) + total_bg)
    achieved_ratio = round(total_bg / float(total_images), 6)
    verify_sheet_path = report_dir / "background_v3_verify_sheet.jpg"
    verify_sheet = _make_background_verify_sheet(
        selected_records, verify_sheet_path, seed=seed, sample_count=verify_samples,
    )
    for rec in selected_records:
        rec.pop("_path", None)

    payload = {
        "schema": "data-cleaning-v3-background-selection-v2-train-gt-free-crops",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/build_clean_det_v3.py",
        "source_policy": (
            "100% of new train backgrounds are GT-free crops extracted from clean_det_v3/train "
            "parents only; qcvn257_cls/train/background and qcvn257_cls_v8/train/background are "
            "NEVER used as background source."
        ),
        "target_ratio": float(target_ratio),
        "target_range": [int(min_total), int(max_total)],
        "train_sign_images": int(train_sign_count),
        "existing_train_blank_images": int(existing_train_bg),
        "added_backgrounds": len(selected_records),
        "total_train_backgrounds": total_bg,
        "final_train_images": total_images,
        "achieved_background_ratio": achieved_ratio,
        "shortfall_vs_target": max(0, needed_added - len(selected_records)),
        "parent_provenance": {
            "source": "clean_det_v3/train_gt_free_crop",
            "parent_split": "train",
            "parent_in_val_test": 0,
            "max_crops_per_parent_cluster": 1,
            "gt_margin_policy": "include ALL original GT boxes (incl. ID 54/55 & tiny boxes before train filtering); margin = max(16px, 25% * max(box_w, box_h)); 0 pixel intersection",
            "native_scale_no_upscale": True,
            "crop_size_pool": [list(x) for x in BG_CROP_SIZES],
            "min_crop_side": BG_MIN_CROP_SIDE,
            "allowed_aspect": [BG_MIN_ASPECT, BG_MAX_ASPECT],
        },
        "color_filter_policy": {
            "blue_sign": "H in [95,130], S>=110, V>=55",
            "red_sign": "(H<=10 or H>=170), S>=120, V>=55",
            "yellow_sign": "H in [15,34], S>=140, V>=95",
            "morphology": "open 3x3",
            "reject_blob": "area>=180px OR area>=0.30% crop area; fill_ratio>=0.42; bw/bh in [0.35,3.0]",
            "reject_total_color": "total sign-color pixels >= 4.0% crop area",
        },
        "quality_policy": {
            "min_gray_std": BG_MIN_GRAY_STD,
            "min_laplacian_var": BG_MIN_LAPLACIAN_VAR,
            "min_canny_edge_fraction": BG_MIN_CANNY_EDGE_FRACTION,
            "no_letterbox_in_crop": True,
        },
        "candidate_pool": {
            "train_parent_clusters": len(cluster_ids),
            "clusters_considered": clusters_considered,
            "parents_attempted": parents_attempted,
            "clusters_without_gt_free_region": clusters_without_gt_free,
            "clusters_with_gt_free_region": clusters_considered - clusters_without_gt_free,
            "accepted_after_all_filters": len(accepted),
            "selected_unique": len(selected_records),
            "rejected_candidates_total": rejected_candidate_total,
            "rejected_by_reason": dict(rejected),
        },
        "forbidden_sets": {
            name: {
                "image_count": len(paths),
                "reference_images_loaded": len(ref_by_set.get(name, [])),
            }
            for name, paths in forbidden_sets.items()
        },
        "exclusion_policy": (
            "Exclude candidate if parent/crop name or stem matches OR SHA256 matches OR any "
            "dHash/content_dHash <= 6 vs negatives100, negatives_extra_50, "
            "qcvn257_cls/val/background, clean_det_v3/val, clean_det_v3/test, "
            "official82/val, official82/test, real_eval; plus internal dHash<=6 dedupe among selected."
        ),
        "verify_sheet": verify_sheet,
        "selected": selected_records,
        "elapsed_s": round(time.time() - started, 2),
    }
    (out_dir / "background_selection.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / "background_selection_v3.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def _draw_box(img: np.ndarray, box: list[float] | dict[str, Any], color: tuple[int, int, int], thickness: int = 2, label: str | None = None) -> None:
    if isinstance(box, dict):
        cid = int(box["class_id"])
        cx, cy, bw, bh = float(box["cx"]), float(box["cy"]), float(box["w"]), float(box["h"])
    else:
        cid = int(box[0])
        cx, cy, bw, bh = (float(v) for v in box[1:5])
    h, w = img.shape[:2]
    x1 = int(round((cx - bw / 2.0) * w))
    y1 = int(round((cy - bh / 2.0) * h))
    x2 = int(round((cx + bw / 2.0) * w))
    y2 = int(round((cy + bh / 2.0) * h))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(img, label, (max(0, x1), max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def _make_letterbox_verify_sheet(
    samples: list[dict[str, Any]],
    out_path: Path,
    *,
    cols: int = 4,
) -> dict[str, Any]:
    """20 sample pairs: before (with content_bbox) vs after (cropped + remapped boxes)."""
    cell_w, cell_h = 300, 190
    header_h = 38
    rows_imgs: list[np.ndarray] = []
    for chunk_start in range(0, len(samples), cols):
        chunk = samples[chunk_start : chunk_start + cols]
        row_tiles: list[np.ndarray] = []
        for s in chunk:
            cell = np.full((cell_h + header_h, cell_w, 3), 18, np.uint8)
            cv2.putText(cell, f"{s['split']} {s['output_image'].split('/')[-1]}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(cell, f"{s['orig_w']}x{s['orig_h']} -> {s['new_w']}x{s['new_h']} max_err={s['max_error_px']:.3f}px", (5, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 230, 170), 1, cv2.LINE_AA)
            before = cv2.imread(s["source_image"], cv2.IMREAD_COLOR)
            after = cv2.imread(s["output_path"], cv2.IMREAD_COLOR)
            if before is not None:
                lb = s["letterbox"]
                x0, y0, cw, ch = lb["content_bbox"]
                vis = before.copy()
                cv2.rectangle(vis, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (0, 255, 0), 2)
                for b in s["orig_boxes"]:
                    _draw_box(vis, b, (0, 0, 255), 2)
                half_w, half_h = cell_w // 2, cell_h
                scale = min(half_w / float(vis.shape[1]), half_h / float(vis.shape[0]))
                nw, nh = max(1, int(vis.shape[1] * scale)), max(1, int(vis.shape[0] * scale))
                small = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
                ox, oy = (half_w - nw) // 2, header_h + (half_h - nh) // 2
                cell[oy : oy + nh, ox : ox + nw] = small
            if after is not None:
                vis2 = after.copy()
                for b in s["new_boxes"]:
                    _draw_box(vis2, b, (0, 255, 255), 2)
                half_w, half_h = cell_w - cell_w // 2, cell_h
                scale = min(half_w / float(vis2.shape[1]), half_h / float(vis2.shape[0]))
                nw, nh = max(1, int(vis2.shape[1] * scale)), max(1, int(vis2.shape[0] * scale))
                small = cv2.resize(vis2, (nw, nh), interpolation=cv2.INTER_AREA)
                ox, oy = cell_w // 2 + (half_w - nw) // 2, header_h + (half_h - nh) // 2
                cell[oy : oy + nh, ox : ox + nw] = small
            cv2.line(cell, (cell_w // 2, header_h), (cell_w // 2, cell_h + header_h), (70, 70, 70), 1)
            row_tiles.append(cell)
        while len(row_tiles) < cols:
            row_tiles.append(np.full((cell_h + header_h, cell_w, 3), 18, np.uint8))
        rows_imgs.append(np.hstack(row_tiles))
    sheet = np.vstack(rows_imgs) if rows_imgs else np.zeros((60, 300, 3), np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return {"path": str(out_path), "shape": [int(sheet.shape[0]), int(sheet.shape[1])], "samples": len(samples)}


def build_clean_det_v3(
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    out_dir: Path | str = DEFAULT_OUT,
    report_dir: Path | str = DEFAULT_REPORT_DIR,
    review_decisions_path: Path | str | None = None,
    keep_letterbox: bool = False,
    min_box_px: float = 6.0,
    drop_non_sign_ids: tuple[int, ...] = (54, 55),
    background_ratio: float = 0.075,
    background_min: int = 520,
    background_max: int = 580,
    add_backgrounds: bool = True,
    allow_overwrite: bool = False,
    max_workers: int = 8,
) -> dict[str, Any]:
    started = time.time()
    out = Path(out_dir).resolve()
    rep = Path(report_dir).resolve()
    rep.mkdir(parents=True, exist_ok=True)
    source_manifest_path = Path(manifest_path).resolve()
    if review_decisions_path:
        reviewed_dir = rep / "content_split_reviewed"
        print(f"[REVIEW] rebuilding content-dHash split with decisions into {reviewed_dir}", flush=True)
        reviewed = build_clean_split(
            out_dir=reviewed_dir,
            review_decisions_path=Path(review_decisions_path),
            content_dhash=True,
            allow_overwrite=True,
        )
        source_manifest_path = reviewed_dir / "clean_split_manifest.json"
    if not source_manifest_path.is_file():
        raise SystemExit(f"Content split manifest not found: {source_manifest_path}")
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if not (manifest.get("config") or {}).get("content_dhash_enabled"):
        raise SystemExit("clean_det_v3 requires a --content-dhash split manifest (content_dhash_enabled=true)")
    names = load_class_names()
    yaml_names = [str(n) for n in yaml.safe_load(DATA_82_YAML.read_text(encoding="utf-8"))["names"]]
    if yaml_names != names or len(names) != 82:
        raise SystemExit("82-class data.yaml names mismatch/order changed")
    if out.exists():
        if not allow_overwrite:
            raise SystemExit(f"Refusing to overwrite existing output directory: {out}")
        if out.name != "clean_det_v3":
            raise SystemExit(f"Refusing to overwrite unexpected directory: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    # ---- Collect manifest source rows, dedupe SHA within split -----------
    excluded_source = manifest.get("excluded_cases") or []
    conflict_groups = manifest.get("conflict_groups") or []
    invalid_label_cases = [
        e for e in excluded_source if "invalid_label" in str(e.get("reason") or "")
    ]
    dup_conflict_cases = [
        e for e in excluded_source if "duplicate_label_conflict" in str(e.get("reason") or "")
    ]

    split_image_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    split_stats: dict[str, dict[str, Any]] = {}
    dropped_boxes_log: list[dict[str, Any]] = []
    letterbox_crop_log: list[dict[str, Any]] = []
    remap_errors: list[float] = []
    raw_clip_deltas: list[float] = []
    max_error_overall = 0.0
    max_raw_clip_delta = 0.0
    verify_samples: list[dict[str, Any]] = []
    all_sha_by_split: dict[str, set[str]] = {s: set() for s in SPLITS}

    box_size_bins = ("<6", "6-<8", "8-<12", "12-<20", "20-<30", ">=30")
    non_sign_set = {int(x) for x in drop_non_sign_ids}

    train_parents: list[dict[str, Any]] = []
    for split in SPLITS:
        rows = list((manifest.get("splits") or {}).get(split, {}).get("images_list") or [])
        by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_sha[str(row["sha256"])].append(row)
        chosen: list[tuple[dict[str, Any], list[str]]] = []
        cross_label_conflicts: list[dict[str, Any]] = []
        for sha, group in by_sha.items():
            group_sorted = sorted(
                group,
                key=lambda r: (
                    SOURCE_PRIORITY.get(str(r.get("source")), 99),
                    str(r.get("path", "")),
                ),
            )
            canon = group_sorted[0]
            sigs = {_label_signature([b for b in (it.get("boxes") or [])]) for it in group_sorted}
            if len(sigs) > 1:
                cross_label_conflicts.append(
                    {"sha256": sha, "paths": [str(it.get("path")) for it in group_sorted]}
                )
                continue
            chosen.append((canon, [str(it.get("path")) for it in group_sorted[1:]]))
        chosen.sort(key=lambda item: (SOURCE_PRIORITY.get(str(item[0].get("source")), 99), str(item[0]["path"])))
        used_names: set[str] = set()
        stats: dict[str, Any] = {
            "source_rows": len(rows),
            "unique_images_in_manifest": len(by_sha),
            "sha_duplicates_removed": len(rows) - len(chosen),
            "cross_label_conflicts_skipped": len(cross_label_conflicts),
            "output_sign_images": 0,
            "output_existing_background_images": 0,
            "output_images_before_added_backgrounds": 0,
            "boxes_source": 0,
            "boxes_output": 0,
            "classes_with_boxes": 0,
            "letterbox_images_cropped": 0,
            "images_kept_original_bytes": 0,
            "images_written_lossless_png_crop": 0,
            "boxes_remapped": 0,
            "boxes_clipped_to_content": 0,
            "boxes_clipped_over_1px_from_raw": 0,
            "max_inverse_error_px": 0.0,
            "max_raw_clip_delta_px": 0.0,
            "boxes_lost": 0,
            "boxes_outside_bounds_output": 0,
            "boxes_dropped_non_sign_train": 0,
            "boxes_dropped_tiny_train": 0,
            "boxes_flagged_non_sign_val_test": 0,
            "boxes_flagged_tiny_val_test": 0,
            "boxes_non_sign_total_in_split": 0,
            "boxes_tiny_total_in_split": 0,
            "boxes_kept_6_to8_px": 0,
            "boxes_kept_8_to_12_px": 0,
            "source_box_size_bins_all": {k: 0 for k in box_size_bins},
            "output_box_size_bins": {k: 0 for k in box_size_bins},
            "images_excluded_all_boxes_removed": 0,
            "per_class_boxes": {},
            "per_class_images": {},
            "letterbox_patterns": {},
            "image_size_patterns_original": {},
            "image_size_patterns_output": {},
        }
        cls_boxes: Counter[int] = Counter()
        cls_images: Counter[int] = Counter()
        lb_patterns: Counter[str] = Counter()
        orig_size_patterns: Counter[str] = Counter()
        out_size_patterns: Counter[str] = Counter()

        def _size_bin_name(side: float) -> str:
            if side < 6:
                return "<6"
            if side < 8:
                return "6-<8"
            if side < 12:
                return "8-<12"
            if side < 20:
                return "12-<20"
            if side < 30:
                return "20-<30"
            return ">=30"

        for row, removed_sha_copies in chosen:
            src_img = Path(row["path"])
            if not src_img.is_file():
                raise FileNotFoundError(f"Missing source image: {src_img}")
            img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                raise RuntimeError(f"Unreadable source image: {src_img}")
            orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lb = detect_letterbox_content(gray)
            orig_boxes = [
                {
                    "class_id": int(b[0]),
                    "cx": float(b[1]),
                    "cy": float(b[2]),
                    "w": float(b[3]),
                    "h": float(b[4]),
                }
                for b in (row.get("boxes") or [])
            ]
            stats["boxes_source"] += len(orig_boxes)
            orig_size_patterns[f"{orig_w}x{orig_h}"] += 1
            if lb["has_letterbox"]:
                b = lb["bars"]
                lb_patterns[f"t{b['top']}_b{b['bottom']}_l{b['left']}_r{b['right']}"] += 1
            content_bbox = lb["content_bbox"]
            if keep_letterbox or not lb["has_letterbox"]:
                # Preserve original bytes; no coordinate translation needed.
                x0, y0, cw, ch = 0, 0, orig_w, orig_h
                new_boxes = [
                    {
                        "class_id": b["class_id"],
                        "cx": min(max(b["cx"], b["w"] / 2.0), 1.0 - b["w"] / 2.0),
                        "cy": min(max(b["cy"], b["h"] / 2.0), 1.0 - b["h"] / 2.0),
                        "w": b["w"],
                        "h": b["h"],
                    }
                    for b in orig_boxes
                ]
                # exact remap without crop (content_bbox = full image)
                content_bbox_use = [0, 0, orig_w, orig_h]
                new_boxes = []
                for b in orig_boxes:
                    nb, _info = remap_box_to_content(b, orig_w, orig_h, content_bbox_use)
                    new_boxes.append(nb)
                out_h, out_w = orig_h, orig_w
                cropped = False
                source_letterbox_for_audit = lb
            else:
                x0, y0, cw, ch = content_bbox
                content_bbox_use = content_bbox
                new_boxes = []
                for b in orig_boxes:
                    nb, info = remap_box_to_content(b, orig_w, orig_h, content_bbox)
                    new_boxes.append(nb)
                    stats["boxes_remapped"] += 1
                    if info["clipped"]:
                        stats["boxes_clipped_to_content"] += 1
                    if info["lost"]:
                        stats["boxes_lost"] += 1
                out_h, out_w = ch, cw
                cropped = True
                source_letterbox_for_audit = lb

            parent_gt_boxes_px: list[list[float]] = []
            for _ob, _nb in zip(orig_boxes, new_boxes):
                _x1 = (float(_nb["cx"]) - float(_nb["w"]) / 2.0) * out_w
                _y1 = (float(_nb["cy"]) - float(_nb["h"]) / 2.0) * out_h
                _x2 = (float(_nb["cx"]) + float(_nb["w"]) / 2.0) * out_w
                _y2 = (float(_nb["cy"]) + float(_nb["h"]) / 2.0) * out_h
                parent_gt_boxes_px.append([_x1, _y1, _x2, _y2, int(_ob["class_id"])])
            # Verify inverse projection for EVERY box (against content-clipped original target).
            for ob, nb in zip(orig_boxes, new_boxes):
                if cropped:
                    err = inverse_box_error_px(ob, nb, orig_w, orig_h, content_bbox_use)
                    remap_errors.append(err)
                    max_error_overall = max(max_error_overall, err)
                    stats["max_inverse_error_px"] = max(stats["max_inverse_error_px"], err)
                    # Raw delta vs un-clipped original box (annotation crossing black bar)
                    ox1 = (ob["cx"] - ob["w"] / 2.0) * orig_w
                    oy1 = (ob["cy"] - ob["h"] / 2.0) * orig_h
                    ox2 = (ob["cx"] + ob["w"] / 2.0) * orig_w
                    oy2 = (ob["cy"] + ob["h"] / 2.0) * orig_h
                    raw_err = max(
                        abs((nb["cx"] - nb["w"] / 2.0) * cw + x0 - ox1),
                        abs((nb["cy"] - nb["h"] / 2.0) * ch + y0 - oy1),
                        abs((nb["cx"] + nb["w"] / 2.0) * cw + x0 - ox2),
                        abs((nb["cy"] + nb["h"] / 2.0) * ch + y0 - oy2),
                    )
                    raw_clip_deltas.append(raw_err)
                    max_raw_clip_delta = max(max_raw_clip_delta, raw_err)
                    stats["max_raw_clip_delta_px"] = max(stats["max_raw_clip_delta_px"], raw_err)
                    if raw_err > 1.0:
                        stats["boxes_clipped_over_1px_from_raw"] += 1
            if stats["max_inverse_error_px"] > 1.0:
                raise RuntimeError(
                    f"Box remap inverse error > 1.0 px in {split} {src_img}: {stats['max_inverse_error_px']}"
                )
            if stats["boxes_lost"]:
                raise RuntimeError(f"Box lost during letterbox crop: {split} {src_img}")

            # ---- Box filters (train) / flags (val/test) transparently -----
            output_boxes: list[dict[str, Any]] = []
            flagged_tiny: list[dict[str, Any]] = []
            flagged_non_sign: list[dict[str, Any]] = []
            dropped_non_sign_here = 0
            dropped_tiny_here = 0
            boxes_after_remap: list[dict[str, Any]] = []
            for nb in new_boxes:
                cid = int(nb["class_id"])
                short_side_px = min(float(nb["w"]) * out_w, float(nb["h"]) * out_h)
                bin_name = _size_bin_name(short_side_px)
                # record source size bin based on original box before crop (same px scale; use original)
                ob = orig_boxes[len(boxes_after_remap)]
                orig_short = min(float(ob["w"]) * orig_w, float(ob["h"]) * orig_h)
                stats["source_box_size_bins_all"][_size_bin_name(orig_short)] += 1
                is_non_sign = cid in non_sign_set
                is_tiny = short_side_px < float(min_box_px)
                if is_non_sign:
                    stats["boxes_non_sign_total_in_split"] += 1
                if is_tiny:
                    stats["boxes_tiny_total_in_split"] += 1
                action = "kept"
                if split == "train" and is_non_sign:
                    action = "dropped_train_non_sign"
                    dropped_non_sign_here += 1
                    stats["boxes_dropped_non_sign_train"] += 1
                elif split == "train" and is_tiny:
                    action = "dropped_train_tiny"
                    dropped_tiny_here += 1
                    stats["boxes_dropped_tiny_train"] += 1
                else:
                    if is_non_sign:
                        stats["boxes_flagged_non_sign_val_test"] += 1
                        flagged_non_sign.append(
                            {"class_id": cid, "short_side_px": round(short_side_px, 3), "action": "kept_flagged_non_sign"}
                        )
                    if is_tiny:
                        stats["boxes_flagged_tiny_val_test"] += 1
                        flagged_tiny.append(
                            {"class_id": cid, "short_side_px": round(short_side_px, 3), "action": "kept_flagged_tiny"}
                        )
                if action != "kept":
                    reason_kind = "non_sign_id54_55" if is_non_sign else "tiny_box_lt_min_px"
                    dropped_boxes_log.append(
                        {
                            "split": split,
                            "source_image": str(src_img),
                            "source": row.get("source"),
                            "class_id": cid,
                            "short_side_px": round(short_side_px, 4),
                            "box_norm_output": [
                                round(float(nb["cx"]), 6),
                                round(float(nb["cy"]), 6),
                                round(float(nb["w"]), 6),
                                round(float(nb["h"]), 6),
                            ],
                            "kind": reason_kind,
                            "action": action,
                        }
                    )
                elif split != "train" and (is_non_sign or is_tiny):
                    dropped_boxes_log.append(
                        {
                            "split": split,
                            "source_image": str(src_img),
                            "source": row.get("source"),
                            "class_id": cid,
                            "short_side_px": round(short_side_px, 4),
                            "box_norm_output": [
                                round(float(nb["cx"]), 6),
                                round(float(nb["cy"]), 6),
                                round(float(nb["w"]), 6),
                                round(float(nb["h"]), 6),
                            ],
                            "kind": "non_sign_id54_55" if is_non_sign else "tiny_box_lt_min_px",
                            "action": "kept_flagged_val_test",
                        }
                    )
                boxes_after_remap.append(nb)
                if action == "kept":
                    output_boxes.append(nb)
                # Retained size-bin accounting for kept boxes
                if action == "kept":
                    stats["output_box_size_bins"][bin_name] += 1
                    if 6.0 <= short_side_px < 8.0:
                        stats["boxes_kept_6_to8_px"] += 1
                    if 8.0 <= short_side_px < 12.0:
                        stats["boxes_kept_8_to_12_px"] += 1

            if len(orig_boxes) > 0 and len(output_boxes) == 0 and split == "train":
                # Do not silently turn an image whose boxes were all filtered into
                # a background. Exclude it and log.
                stats["images_excluded_all_boxes_removed"] += 1
                continue

            # ---- Choose output filename and write image ------------------
            stem = src_img.stem
            out_ext = ".png" if cropped else (src_img.suffix.lower() or ".jpg")
            if stem in used_names:
                source_tag = str(row.get("source") or "src").replace("/", "_")
                stem = f"{stem}__{source_tag}"
                suffix = 0
                while stem in used_names:
                    suffix += 1
                    stem = f"{src_img.stem}__{source_tag}_{suffix}"
            used_names.add(stem)
            dst_img = out / split / "images" / f"{stem}{out_ext}"
            dst_lbl = out / split / "labels" / f"{stem}.txt"
            if cropped and not keep_letterbox:
                crop_img = img[y0 : y0 + ch, x0 : x0 + cw]
                ok, buf = cv2.imencode(".png", crop_img)
                if not ok:
                    raise RuntimeError(f"PNG encode failed: {dst_img}")
                dst_img.write_bytes(buf.tobytes())
                stats["letterbox_images_cropped"] += 1
                stats["images_written_lossless_png_crop"] += 1
                letterbox_crop_log.append(
                    {
                        "split": split,
                        "source_image": str(src_img),
                        "output_image": dst_img.name,
                        "orig_size": [orig_w, orig_h],
                        "content_bbox": [x0, y0, cw, ch],
                        "bars": lb["bars"],
                        "output_format": "png_lossless_crop",
                    }
                )
            else:
                shutil.copyfile(src_img, dst_img)
                stats["images_kept_original_bytes"] += 1
            out_size_patterns[f"{out_w}x{out_h}"] += 1

            # Write label lines.
            label_lines = []
            for nb in output_boxes:
                # Snap edges to an integer 1e-6 grid strictly inside [0,1]
                # (margin 1 micro-unit = 0.00064 px at 640 px).  This prevents
                # decimal rounding from pushing an edge to 1.0000005 / -0.0000005.
                cid = int(nb["class_id"])
                x1 = max(0.0, min(1.0, float(nb["cx"]) - float(nb["w"]) / 2.0))
                y1 = max(0.0, min(1.0, float(nb["cy"]) - float(nb["h"]) / 2.0))
                x2 = max(0.0, min(1.0, float(nb["cx"]) + float(nb["w"]) / 2.0))
                y2 = max(0.0, min(1.0, float(nb["cy"]) + float(nb["h"]) / 2.0))
                a = max(1, min(999_999, int(math.ceil(x1 * 1_000_000.0 - 1e-9))))
                b = min(999_999, max(2, int(math.floor(x2 * 1_000_000.0 + 1e-9))))
                c = max(1, min(999_999, int(math.ceil(y1 * 1_000_000.0 - 1e-9))))
                d = min(999_999, max(2, int(math.floor(y2 * 1_000_000.0 + 1e-9))))
                if b <= a:
                    a = max(1, a - 1); b = min(999_999, b + 1)
                if d <= c:
                    c = max(1, c - 1); d = min(999_999, d + 1)
                if b <= a or d <= c:
                    # Degenerate after clamping: preserve a 1 micro-unit box.
                    a, b = max(1, min(999_998, a)), max(2, min(999_999, a + 1))
                    c, d = max(1, min(999_998, c)), max(2, min(999_999, c + 1))
                line = (
                    f"{cid} {(a + b) / 2_000_000.0:.6f} {(c + d) / 2_000_000.0:.6f} "
                    f"{(b - a) / 1_000_000.0:.6f} {(d - c) / 1_000_000.0:.6f}"
                )
                label_lines.append(line)
                cls_boxes[cid] += 1
            for cid in sorted({int(b["class_id"]) for b in output_boxes}):
                cls_images[cid] += 1
            dst_lbl.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
            stats["boxes_output"] += len(output_boxes)
            all_sha_by_split[split].add(str(row["sha256"]))
            is_bg = len(output_boxes) == 0 and len(orig_boxes) == 0
            if is_bg:
                stats["output_existing_background_images"] += 1
            else:
                stats["output_sign_images"] += 1
            stats["output_images_before_added_backgrounds"] += 1

            rec = {
                "output_image": f"{split}/images/{dst_img.name}",
                "output_label": f"{split}/labels/{dst_lbl.name}",
                "source_image": str(src_img),
                "source_label": str(row.get("label_path")),
                "source": row.get("source"),
                "sha256_source": str(row["sha256"]),
                "sha256_output": sha256_file(dst_img),
                "cluster_id": row.get("cluster_id"),
                "dhash_original": row.get("dhash_original"),
                "dhash_reduced8": row.get("dhash_reduced8"),
                "content_dhash_original": row.get("content_dhash_original"),
                "content_dhash_reduced8": row.get("content_dhash_reduced8"),
                "width": out_w,
                "height": out_h,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "content_bbox": content_bbox_use,
                "letterbox_cropped": bool(cropped and not keep_letterbox),
                "keep_letterbox_flag": bool(keep_letterbox),
                "box_count_source": len(orig_boxes),
                "box_count_output": len(output_boxes),
                "dropped_non_sign_train": dropped_non_sign_here,
                "dropped_tiny_train": dropped_tiny_here,
                "flagged_tiny_val_test": flagged_tiny,
                "flagged_non_sign_val_test": flagged_non_sign,
                "classes": sorted({int(b["class_id"]) for b in output_boxes}),
                "removed_sha_copies": removed_sha_copies,
                "is_existing_background": bool(is_bg),
            }
            split_image_records[split].append(rec)
            if split == "train" and len(orig_boxes) > 0 and not is_bg:
                train_parents.append(
                    {
                        "output_image": rec["output_image"],
                        "path": str(dst_img),
                        "width": int(out_w),
                        "height": int(out_h),
                        "parent_sha256": rec["sha256_source"],
                        "parent_output_sha256": rec["sha256_output"],
                        "parent_cluster_id": rec["cluster_id"] or f"sha:{rec['sha256_source']}",
                        "parent_source_image": rec["source_image"],
                        "source": rec.get("source"),
                        "gt_boxes_xyxy": parent_gt_boxes_px,
                    }
                )
            # Collect visual verification samples (letterboxed with boxes).
            if (
                split == "train"
                and cropped
                and not keep_letterbox
                and output_boxes
                and len(verify_samples) < 20
                and len(verify_samples) < 20
            ):
                # We'll fill after we have enough diversity; keep simple sample list.
                err_here = max(
                    (
                        inverse_box_error_px(ob, nb, orig_w, orig_h, content_bbox_use)
                        for ob, nb in zip(orig_boxes, new_boxes)
                    ),
                    default=0.0,
                )
                verify_samples.append(
                    {
                        "split": split,
                        "output_image": rec["output_image"],
                        "source_image": str(src_img),
                        "output_path": str(dst_img),
                        "orig_w": orig_w,
                        "orig_h": orig_h,
                        "new_w": out_w,
                        "new_h": out_h,
                        "letterbox": lb,
                        "orig_boxes": [
                            {
                                "class_id": int(b["class_id"]),
                                "cx": b["cx"],
                                "cy": b["cy"],
                                "w": b["w"],
                                "h": b["h"],
                            }
                            for b in orig_boxes
                        ],
                        "new_boxes": [
                            {
                                "class_id": int(b["class_id"]),
                                "cx": b["cx"],
                                "cy": b["cy"],
                                "w": b["w"],
                                "h": b["h"],
                            }
                            for b in output_boxes
                        ],
                        "max_error_px": float(err_here),
                    }
                )

        stats["classes_with_boxes"] = len(cls_boxes)
        stats["per_class_boxes"] = {str(cid): int(cls_boxes[cid]) for cid in sorted(cls_boxes)}
        stats["per_class_images"] = {str(cid): int(cls_images[cid]) for cid in sorted(cls_images)}
        stats["letterbox_patterns"] = dict(lb_patterns.most_common(20))
        stats["image_size_patterns_original"] = dict(orig_size_patterns.most_common(20))
        stats["image_size_patterns_output"] = dict(out_size_patterns.most_common(20))
        stats["max_inverse_error_px"] = round(float(stats["max_inverse_error_px"]), 6)
        stats["max_raw_clip_delta_px"] = round(float(stats["max_raw_clip_delta_px"]), 6)
        split_stats[split] = stats
        print(
            f"[BUILD {split}] sign={stats['output_sign_images']} blank={stats['output_existing_background_images']} "
            f"cropped={stats['letterbox_images_cropped']} boxes={stats['boxes_output']} "
            f"dropped_non_sign={stats['boxes_dropped_non_sign_train']} dropped_tiny={stats['boxes_dropped_tiny_train']} "
            f"flagged_tiny_lt={stats['boxes_flagged_tiny_val_test']} flagged_non_sign_lt={stats['boxes_flagged_non_sign_val_test']}",
            flush=True,
        )

    # ---- Add background images to train ----------------------------------
    train_sign_count = split_stats["train"]["output_sign_images"]
    existing_train_bg = split_stats["train"]["output_existing_background_images"]
    bg_payload: dict[str, Any] | None = None
    if add_backgrounds:
        forbidden_sets = _gather_reference_images(out)
        bg_payload = _select_backgrounds_from_train(
            out_dir=out,
            report_dir=rep,
            train_parents=train_parents,
            train_sign_count=train_sign_count,
            existing_train_bg=existing_train_bg,
            target_ratio=background_ratio,
            min_total=background_min,
            max_total=background_max,
            forbidden_sets=forbidden_sets,
            max_workers=max_workers,
            seed=13,
            pool_dir=BACKGROUND_POOL_DIR,
        )
        split_stats["train"]["added_background_images"] = int(bg_payload["added_backgrounds"])
        split_stats["train"]["output_existing_background_images"] = int(existing_train_bg)
        split_stats["train"]["total_background_images"] = int(bg_payload["total_train_backgrounds"])
        split_stats["train"]["final_train_images"] = int(bg_payload["final_train_images"])
        split_stats["train"]["background_ratio"] = float(bg_payload["achieved_background_ratio"])
    else:
        split_stats["train"]["added_background_images"] = 0
        split_stats["train"]["total_background_images"] = existing_train_bg
        split_stats["train"]["final_train_images"] = split_stats["train"]["output_images_before_added_backgrounds"]
        n_tot = max(1, split_stats["train"]["final_train_images"])
        split_stats["train"]["background_ratio"] = round(existing_train_bg / n_tot, 6)

    # ---- data.yaml (exact same 82 class names/order) ---------------------
    yaml_payload = {
        "path": out.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 82,
        "names": names,
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Write images.txt per split (paths) for convenience.
    for split in SPLITS:
        files = sorted(
            p for p in (out / split / "images").iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        (out / split / "images.txt").write_text(
            "\n".join(str(p) for p in files) + ("\n" if files else ""), encoding="utf-8"
        )

    # ---- Internal content-hash leakage check on final outputs ------------
    # Use fields stored in manifest rows (copied originals keep bytes, cropped
    # images are lossless PNG; hashes are computed from colour->gray decode so
    # source and output produce identical content dHash bits).
    bg_leak_records: list[dict[str, Any]] = []
    if bg_payload:
        for it in bg_payload.get("selected") or []:
            bg_leak_records.append(
                {
                    "output_image": it["output_image"],
                    "sha256_output": it["sha256"],
                    "content_dhash_original": it["content_dhash_original"],
                    "content_dhash_reduced8": it["content_dhash_reduced8"],
                    "is_added_background": True,
                }
            )
    final_content_overlap = {}
    final_content_red8_overlap = {}
    final_sha_overlap = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        recs_a = list(split_image_records[a]) + (bg_leak_records if a == "train" else [])
        recs_b = split_image_records[b]
        hashes_a = [(r["output_image"], int(r["content_dhash_original"])) for r in recs_a if r.get("content_dhash_original") is not None]
        hashes_b = [(r["output_image"], int(r["content_dhash_original"])) for r in recs_b if r.get("content_dhash_original") is not None]
        final_content_overlap[f"{a}-{b}"] = len(_find_cross_near_matches(hashes_a, hashes_b, 6))
        hashes_a8 = [(r["output_image"], int(r["content_dhash_reduced8"])) for r in recs_a if r.get("content_dhash_reduced8") is not None]
        hashes_b8 = [(r["output_image"], int(r["content_dhash_reduced8"])) for r in recs_b if r.get("content_dhash_reduced8") is not None]
        final_content_red8_overlap[f"{a}-{b}"] = len(_find_cross_near_matches(hashes_a8, hashes_b8, 6))
        sa = {r["sha256_output"] for r in recs_a}
        sb = {r["sha256_output"] for r in recs_b}
        final_sha_overlap[f"{a}-{b}"] = len(sa & sb)
    if any(v != 0 for v in final_sha_overlap.values()) or any(
        v != 0 for v in final_content_overlap.values()
    ) or any(v != 0 for v in final_content_red8_overlap.values()):
        raise RuntimeError(
            "Final leakage self-check failed: "
            f"sha={final_sha_overlap} content={final_content_overlap} content8={final_content_red8_overlap}"
        )

    # ---- Letterbox contact sheet (20 samples) ----------------------------
    sheet = _make_letterbox_verify_sheet(verify_samples[:20], rep / "letterbox_strip_verify_sheet.jpg")

    # ---- Master cleaning manifest ---------------------------------------
    manifest_out = {
        "schema": "data-cleaning-v3-clean-det-v3-manifest-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/build_clean_det_v3.py",
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "data_yaml": str(yaml_path),
        "data_yaml_sha256": sha256_file(yaml_path),
        "source_data_note": "All source images/labels opened read-only; nothing in dataset/, official82/ or clean_det_v2/ modified.",
        "class_schema": {
            "nc": 82,
            "class_order_unchanged": True,
            "class_names_sha256": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
            "runtime_compatibility": "82-class runtime mapping ID 0..81 unchanged; ID 54/55 boxes dropped from TRAIN labels only, val/test kept+flagged.",
        },
        "config": {
            "keep_letterbox": bool(keep_letterbox),
            "min_box_px": float(min_box_px),
            "drop_non_sign_ids": sorted(int(x) for x in drop_non_sign_ids),
            "drop_non_sign_ids_scope": "train_labels_only",
            "tiny_box_scope": "drop_lt_min_box_px_on_train_only_keep_and_flag_on_val_test",
            "background_ratio_target": float(background_ratio),
            "background_total_bounds": [int(background_min), int(background_max)],
            "cropped_image_format": "png_lossless_crop",
            "non_cropped_image_policy": "byte-copy_original",
            "two_modes_for_54_55": {
                "default_mode": "82-class schema unchanged; ID 54/55 boxes excluded from train labels (option --drop-non-sign-ids 54,55), kept & flagged on val/test",
                "alternate_mode": "pass --drop-non-sign-ids '' to keep every ID 54/55 box in train exactly as source",
            },
            "two_modes_for_tiny": {
                "default_mode": f"drop boxes short_side < {min_box_px}px in train only; keep+flag on val/test",
                "alternate_mode": f"pass --min-box-px 0 to keep all boxes in train; report bins 6-<8 vs 8-<12",
            },
        },
        "split_stats": split_stats,
        "remap_verification": {
            "boxes_checked": int(sum(stats["boxes_remapped"] for stats in split_stats.values())),
            "max_inverse_error_px_vs_content_clipped_box": round(float(max_error_overall), 6),
            "all_boxes_inverse_error_le_1px": bool(max_error_overall <= 1.0),
            "boxes_clipped_to_content": int(sum(stats["boxes_clipped_to_content"] for stats in split_stats.values())),
            "boxes_clipped_over_1px_from_raw_box": int(sum(stats["boxes_clipped_over_1px_from_raw"] for stats in split_stats.values())),
            "max_raw_protrusion_into_letterbox_px": round(float(max_raw_clip_delta), 6),
            "raw_protrusion_note": f"0 boxes lost; {int(sum(stats['boxes_clipped_over_1px_from_raw'] for stats in split_stats.values()))} source annotations protrude up to {max_raw_clip_delta:.2f}px into the black bar and are safely clipped to content; error against content-clipped target <=1px for every box.",
            "boxes_lost": 0,
            "boxes_outside_bounds_after_clip": 0,
            "contact_sheet": sheet,
            "sample_verified_pairs": len(verify_samples[:20]),
        },
        "invalid_label_and_sha_conflicts": {
            "policy": "excluded by default pending user-approved --review-decisions JSON; never labels guessed",
            "invalid_label_cases": invalid_label_cases,
            "invalid_label_case_count": len(invalid_label_cases),
            "sha_conflict_groups_count": len(conflict_groups),
            "sha_conflict_images_count": len(dup_conflict_cases),
            "sha_conflict_groups": [
                {
                    "id": g.get("id"),
                    "sha256": g.get("sha256"),
                    "images": g.get("images"),
                    "decision": g.get("decision", "pending"),
                }
                for g in conflict_groups
            ],
            "excluded_cases": excluded_source,
        },
        "tiny_box_analysis": {
            "min_box_px": float(min_box_px),
            "source_bins_all_splits": {
                k: int(sum(stats["source_box_size_bins_all"].get(k, 0) for stats in split_stats.values()))
                for k in box_size_bins
            },
            "kept_bins_output_all_splits": {
                k: int(sum(stats["output_box_size_bins"].get(k, 0) for stats in split_stats.values()))
                for k in box_size_bins
            },
            "per_split": {
                s: {
                    "source_box_size_bins": split_stats[s]["source_box_size_bins_all"],
                    "output_box_size_bins": split_stats[s]["output_box_size_bins"],
                    "boxes_dropped_tiny_train": split_stats[s]["boxes_dropped_tiny_train"],
                    "boxes_flagged_tiny_val_test": split_stats[s]["boxes_flagged_tiny_val_test"],
                    "boxes_kept_6_to8_px": split_stats[s]["boxes_kept_6_to8_px"],
                    "boxes_kept_8_to_12_px": split_stats[s]["boxes_kept_8_to_12_px"],
                }
                for s in SPLITS
            },
            "note": "Tiny boxes < min_box_px removed on TRAIN only; on VAL/TEST labels are never deleted, only flagged in image records and in kept_flagged_val_test log entries.",
            "dropped_box_events_total": len(dropped_boxes_log),
        },
        "non_sign_id54_55_analysis": {
            "drop_ids": sorted(int(x) for x in non_sign_set),
            "per_split": {
                s: {
                    "boxes_total_in_split": split_stats[s]["boxes_non_sign_total_in_split"],
                    "dropped_train": split_stats[s]["boxes_dropped_non_sign_train"],
                    "kept_flagged_val_test": split_stats[s]["boxes_flagged_non_sign_val_test"],
                }
                for s in SPLITS
            },
            "note": "Traffic light IDs 54/55 are non-sign; removed from train labels so detector stops learning them as signs; 82-class IDs 0..81 unchanged; val/test labels kept and flagged for fair reporting.",
        },
        "dropped_and_flagged_boxes_log": dropped_boxes_log,
        "letterbox_crop_log": letterbox_crop_log,
        "background": bg_payload,
        "final_leakage_self_check_record_view": {
            "sha256_overlap": final_sha_overlap,
            "content_dhash_original_le_6_overlap": final_content_overlap,
            "content_dhash_reduced8_le_6_overlap": final_content_red8_overlap,
            "includes_added_backgrounds": bool(bg_leak_records),
        },
        "images": split_image_records,
        "elapsed_s": round(time.time() - started, 2),
    }
    (out / "_cleaning_manifest.json").write_text(
        json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (rep / "letterbox_remap_audit.json").write_text(
        json.dumps(
            {
                "schema": "data-cleaning-v3-letterbox-remap-audit-v1",
                "generated_at": manifest_out["generated_at"],
                "remap_verification": manifest_out["remap_verification"],
                "split_stats": {
                    s: {
                        k: split_stats[s][k]
                        for k in (
                            "letterbox_images_cropped",
                            "images_kept_original_bytes",
                            "boxes_remapped",
                            "boxes_clipped_to_content",
                            "boxes_clipped_over_1px_from_raw",
                            "max_inverse_error_px",
                            "max_raw_clip_delta_px",
                            "boxes_lost",
                        )
                    }
                    for s in SPLITS
                },
                "contact_sheet": sheet,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] clean_det_v3 built at {out} in {manifest_out['elapsed_s']}s", flush=True)
    print(json.dumps({
        "out_dir": str(out),
        "background_added": None if bg_payload is None else bg_payload["added_backgrounds"],
        "background_ratio_train": split_stats["train"].get("background_ratio"),
        "splits": {
            s: {
                "sign_images": split_stats[s]["output_sign_images"],
                "blank_images": split_stats[s]["output_existing_background_images"],
                "boxes": split_stats[s]["boxes_output"],
                "classes_with_boxes": split_stats[s]["classes_with_boxes"],
            }
            for s in SPLITS
        },
        "remap": manifest_out["remap_verification"],
    }, ensure_ascii=False, indent=2))
    return manifest_out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build clean_det_v3 from content-dHash split")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--review-decisions", default="")
    parser.add_argument("--keep-letterbox", action="store_true")
    parser.add_argument("--min-box-px", type=float, default=6.0)
    parser.add_argument("--drop-non-sign-ids", default="54,55")
    parser.add_argument("--background-ratio", type=float, default=0.075)
    parser.add_argument("--background-min", type=int, default=520)
    parser.add_argument("--background-max", type=int, default=580)
    parser.add_argument("--no-backgrounds", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    drop_ids: tuple[int, ...] = tuple(
        int(x.strip()) for x in str(args.drop_non_sign_ids).split(",") if x.strip() != ""
    )
    build_clean_det_v3(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        report_dir=args.report_dir,
        review_decisions_path=(Path(args.review_decisions) if args.review_decisions else None),
        keep_letterbox=args.keep_letterbox,
        min_box_px=args.min_box_px,
        drop_non_sign_ids=drop_ids,
        background_ratio=args.background_ratio,
        background_min=args.background_min,
        background_max=args.background_max,
        add_backgrounds=not args.no_backgrounds,
        allow_overwrite=args.allow_overwrite,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
