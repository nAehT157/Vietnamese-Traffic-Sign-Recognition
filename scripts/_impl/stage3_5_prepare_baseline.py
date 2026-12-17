"""Stage 3.5: build fixed evaluation sets/fixtures and run the pre-change baseline.

Run before modifying engine/frontend code. Writes into a new output directory:
preprocessing_output/stage3_5_c2_audit_fixes/.
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.real_eval_common import IMAGES_DIR as REAL_IMAGES, list_images, load_labels  # noqa: E402
from scripts._impl import stage3_5_core as C  # noqa: E402

PREVIEW_EXPECTED = [
    ["W.208", "R.308b", "P.106a", "R.122"],
    ["W.201a", "W.210", "R.303", "P.139"],
]
SPEED_POS_VALUES = (10, 40, 50, 60, 80, 100, 120)
CONFUSABLE_P1 = (
    [f"R.301{x}" for x in "abcdefgh"]
    + ["R.308a", "R.308b", "P.136", "P.138", "P.139", "R.122"]
    + ["W.201a", "W.201b", "W.201c", "W.201d"]
    + ["W.203a", "W.203b", "W.203c"]
)


def load_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size, path
    return img


def paste_sign(canvas: np.ndarray, sign: np.ndarray, x: int, y: int, width: int) -> None:
    height = int(round(sign.shape[0] * width / sign.shape[1]))
    resized = cv2.resize(sign, (width, height), interpolation=cv2.INTER_CUBIC)
    canvas[y:y + height, x:x + width] = resized


def single_sign_scene(asset_path: Path, sign_width: int = 180) -> np.ndarray:
    canvas = np.full((454, 680, 3), 118, np.uint8)
    sign = cv2.imdecode(np.frombuffer(asset_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sign is not None, asset_path
    height = int(round(sign.shape[0] * sign_width / sign.shape[1]))
    paste_sign(canvas, sign, (680 - sign_width) // 2, (454 - height) // 2, sign_width)
    return canvas


def board_scene(width: int, height: int, grid: list[list[str]], bg=(238, 244, 248)) -> np.ndarray:
    img = np.full((height, width, 3), bg, np.uint8)
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    for row, codes in enumerate(grid):
        for col, code in enumerate(codes):
            icon = cv2.imdecode(
                np.frombuffer((C.ASSETS_QCVN / f"{code}.png").read_bytes(), dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            assert icon is not None, code
            if icon.shape[2] == 4:
                alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
                icon = np.clip(
                    icon[:, :, :3].astype(np.float32) * alpha + 238.0 * (1 - alpha), 0, 255
                ).astype(np.uint8)
            size = min(cellw, cellh) - 4
            icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            x = mx + col * cellw + (cellw - size) // 2
            y = my + row * cellh + (cellh - size) // 2
            img[y:y + size, x:x + size] = icon
    return img


def cell_rects(width: int, height: int) -> list[tuple[int, int, int, int]]:
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    rects = []
    for r in range(2):
        for c in range(4):
            x0 = mx + c * cellw
            y0 = my + r * cellh
            rects.append((x0, y0, x0 + cellw, y0 + cellh))
    return rects


def save_png(name: str, img: np.ndarray) -> Path:
    C.FIXTURES.mkdir(parents=True, exist_ok=True)
    path = C.FIXTURES / name
    ok = cv2.imwrite(str(path), img)
    assert ok, path
    return path


def build_fixtures() -> dict[str, dict]:
    C.FIXTURES.mkdir(parents=True, exist_ok=True)
    fx: dict[str, dict] = {}

    def add_file(name: str, path: Path, **meta):
        fx[name] = {"path": C.rel(path), **meta}

    # P0 positive speed controls 10/40/50/60/80/100/120 + confusables.
    for v in SPEED_POS_VALUES:
        asset = C.ASSETS_VALUES / f"P.127-{v}.png"
        out = save_png(f"p0_speed_{v}.png", single_sign_scene(asset))
        add_file(f"p0_speed_{v}", out, expected_code=f"P.127-{v}", expected_value_text=f"{v} km/h", group="speed_positive")
    for label, asset_name, expected_code, expected_value in (
        ("r306_60", "R.306-60.png", "R.306-60", "60 km/h"),
        ("p115_10t", "P.115-10t.png", "P.115-10t", "10t"),
        ("p115_3t", "P.115-3t.png", "P.115-3t", "3t"),
        ("p118_30m", "P.118-3.0m.png", "P.118-3.0m", "3,0m"),
    ):
        asset = C.ASSETS_VALUES / asset_name
        out = save_png(f"p0_confusable_{label}.png", single_sign_scene(asset))
        add_file(f"p0_confusable_{label}", out, expected_code=expected_code, expected_value_text=expected_value, group="confusable")

    # P1 pair/control synthetic scenes from QCVN assets.
    for code in CONFUSABLE_P1:
        asset = C.ASSETS_QCVN / f"{code}.png"
        assert asset.is_file(), asset
        out = save_png(f"p1_asset_{code}.png", single_sign_scene(asset))
        add_file(f"p1_asset_{code}", out, expected_code=code, group="asset_pair_control")

    # P1 user previews / ROIs / constructed boards / variants.
    for key, filename, dims in (
        ("preview_316_original", "preview_316x166.png", (316, 166)),
        ("preview_700_original", "preview_700x367.png", (700, 367)),
    ):
        original_path = C.GPU_DIR / filename
        expected = {
            f"{r}:{c}": code
            for r, row in enumerate(PREVIEW_EXPECTED)
            for c, code in enumerate(row)
        }
        add_file(
            key, original_path, kind="board", width=dims[0], height=dims[1],
            expected_cells=expected, expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
            review_only=True,
        )
    for key, filename, expected_code in (
        ("roi_R308b", "roi_R308b.png", "R.308b"),
        ("roi_W201a", "roi_W201a.png", "W.201a"),
        ("roi_P138", "roi_P138.png", "P.138"),
    ):
        add_file(key, C.GPU_DIR / filename, expected_code=expected_code, group="roi")

    # Constructed boards default and shuffled.
    for key, w, h in (("constructed_316_original", 316, 166), ("constructed_700_original", 700, 367)):
        img = board_scene(w, h, PREVIEW_EXPECTED)
        out = save_png(f"{key}.png", img)
        add_file(
            key, out, kind="board", width=w, height=h,
            expected_cells={f"{r}:{c}": code for r, row in enumerate(PREVIEW_EXPECTED) for c, code in enumerate(row)},
            expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
            review_only=True,
        )
    # Shuffled cells: deterministic permutation (reverse row-major order).
    perm = [7, 6, 5, 4, 3, 2, 1, 0]
    old_codes = [code for row in PREVIEW_EXPECTED for code in row]
    new_codes_flat = [old_codes[i] for i in perm]
    new_grid = [new_codes_flat[0:4], new_codes_flat[4:8]]
    expected_shuffled = {f"{r}:{c}": new_grid[r][c] for r in range(2) for c in range(4)}
    for key, filename, w, h in (
        ("preview_316_shuffled", "preview_316x166.png", 316, 166),
        ("preview_700_shuffled", "preview_700x367.png", 700, 367),
    ):
        img = load_bgr(C.GPU_DIR / filename).copy()
        rects = cell_rects(w, h)
        tiles = [img[y0:y1, x0:x1].copy() for (x0, y0, x1, y1) in rects]
        for new_idx, old_idx in enumerate(perm):
            x0, y0, x1, y1 = rects[new_idx]
            img[y0:y1, x0:x1] = tiles[old_idx]
        out = save_png(f"{key}.png", img)
        add_file(
            key, out, kind="board", width=w, height=h,
            expected_cells=expected_shuffled,
            expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
            review_only=True,
        )
    # Constructed shuffled board 700.
    out = save_png("constructed_700_shuffled.png", board_scene(700, 367, new_grid))
    add_file(
        "constructed_700_shuffled", out, kind="board", width=700, height=367,
        expected_cells=expected_shuffled,
        expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
        review_only=True,
    )

    # Missing cell (blank R.308b at cell 0:1) for both preview sizes.
    missing_expected = {
        f"{r}:{c}": code
        for r, row in enumerate(PREVIEW_EXPECTED)
        for c, code in enumerate(row)
        if not (r == 0 and c == 1)
    }
    for key, filename, w, h in (
        ("preview_316_missing_cell", "preview_316x166.png", 316, 166),
        ("preview_700_missing_cell", "preview_700x367.png", 700, 367),
    ):
        img = load_bgr(C.GPU_DIR / filename).copy()
        x0, y0, x1, y1 = cell_rects(w, h)[1]  # cell 0:1
        img[y0:y1, x0:x1] = (175, 249, 255)
        out = save_png(f"{key}.png", img)
        add_file(
            key, out, kind="board_missing", width=w, height=h,
            expected_cells=missing_expected,
            expected_missing_code="R.308b",
            expected_board={"rows": 2, "cols": 4, "count": 7, "missing_cells": 1},
            review_only=True,
        )

    # JPEG quality 60 compression variants.
    for key, filename in (
        ("preview_316_jpeg60", "preview_316x166.png"),
        ("preview_700_jpeg60", "preview_700x367.png"),
    ):
        img = load_bgr(C.GPU_DIR / filename)
        out = C.FIXTURES / f"{key}.jpg"
        ok = cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        assert ok, out
        w, h = img.shape[1], img.shape[0]
        add_file(
            key, out, kind="board", width=w, height=h,
            expected_cells={f"{r}:{c}": code for r, row in enumerate(PREVIEW_EXPECTED) for c, code in enumerate(row)},
            expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
            review_only=True,
        )

    # Different flat backgrounds (replace the pale-yellow board background).
    for key, filename, target_bg in (
        ("preview_316_bg_gray", "preview_316x166.png", (210, 210, 210)),
        ("preview_700_bg_blue", "preview_700x367.png", (240, 225, 205)),
    ):
        img = load_bgr(C.GPU_DIR / filename).copy()
        base = np.array([175, 249, 255], np.int16)
        dist = np.max(np.abs(img.astype(np.int16) - base), axis=2)
        mask = dist <= 28
        img[mask] = target_bg
        out = save_png(f"{key}.png", img)
        w, h = img.shape[1], img.shape[0]
        add_file(
            key, out, kind="board", width=w, height=h,
            expected_cells={f"{r}:{c}": code for r, row in enumerate(PREVIEW_EXPECTED) for c, code in enumerate(row)},
            expected_board={"rows": 2, "cols": 4, "count": 8, "missing_cells": 0},
            review_only=True,
        )

    # Edge/clipped sign control from official82 val (1424 P.130 at content edge).
    edge_1424 = PROJECT / "preprocessing_output" / "official82" / "val" / "images" / "1424.jpg"
    if edge_1424.is_file():
        add_file("edge_1424_P130", edge_1424, expected_code="P.130", group="edge_control")
    return fx


def build_val_fixed() -> tuple[list[dict], dict[str, list[dict]]]:
    val_meta = C.load_json(C.AUDIT / "det_val.json")
    data = C.load_json(C.AUDIT / "data.json")
    full = C.load_json(PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests" / "full_test_A4.json")
    id_counter: dict[int, Counter] = {}
    for r in full["images"]:
        for i, c in zip(r.get("gt_ids") or [], r.get("gt_codes") or []):
            id_counter.setdefault(int(i), Counter())[str(c)] += 1
    idmap = {i: cnt.most_common(1)[0][0] for i, cnt in id_counter.items()}
    old80_val = {
        str(x["image"]) for x in (data.get("old80_overlaps") or [])
        if x.get("split") == "val"
    }
    excluded = set(old80_val)
    all_names = sorted(n for n in val_meta if n not in excluded)
    rng = random.Random(3501)
    selected: list[str] = []
    sel_set: set[str] = set()

    def add_name(n: str) -> None:
        if n not in sel_set and n not in excluded:
            sel_set.add(n)
            selected.append(n)

    def images_with_codes(codes: set[str]) -> list[str]:
        out = []
        for n in all_names:
            labels = val_meta[n][3]
            if any(idmap.get(int(lab[0])) in codes for lab in labels):
                out.append(n)
        return out

    def add_code(code: str, cap: int) -> None:
        names = images_with_codes({code})
        if len(names) <= cap:
            for n in names:
                add_name(n)
        else:
            for n in rng.sample(names, cap):
                add_name(n)

    add_code("P.127-10", 15)
    for code in ("P.127-40", "P.127-50", "P.127-60", "P.127-80", "P.127-100", "P.127-120"):
        add_code(code, 10)
    for code in ("P.127-20", "P.127-30", "P.127-70", "P.127-90", "P.127-110"):
        add_code(code, 5)
    add_code("P.117", 10)
    add_code("P.139", 14)
    add_code("R.301d", 10)
    add_code("R.301e", 10)
    add_code("W.201a", 10)
    add_code("W.201b", 10)
    for code in ("W.203a", "W.203b", "W.203c"):
        add_code(code, 8)
    add_code("P.106a", 10)

    # Small-sign bins: add deterministic samples covering <8 and 8-12 px GT.
    def size_bin(h: int, w: int, lab: list) -> str:
        side = min(float(lab[3]) * w, float(lab[4]) * h)
        if side < 8:
            return "<8"
        if side < 12:
            return "8-12"
        if side < 20:
            return "12-20"
        if side < 30:
            return "20-30"
        return "30+"

    def has_bin(n: str, want: str) -> bool:
        meta = val_meta[n]
        w, h = int(meta[1]), int(meta[2])
        return any(size_bin(h, w, lab) == want for lab in meta[3])

    for want, cap in (("<8", 55), ("8-12", 55)):
        pool = [n for n in all_names if n not in sel_set and has_bin(n, want)]
        for n in rng.sample(pool, min(cap, len(pool))):
            add_name(n)
    rest_pool = [n for n in all_names if n not in sel_set]
    for n in rng.sample(rest_pool, min(60, len(rest_pool))):
        add_name(n)

    selected = sorted(selected)
    items: list[dict] = []
    gt_by_name: dict[str, list[dict]] = {}
    bin_counts: Counter = Counter()
    code_counts: Counter = Counter()
    for n in selected:
        meta = val_meta[n]
        w, h = int(meta[1]), int(meta[2])
        labels = meta[3]
        gts = []
        for lab in labels:
            cid, cx, cy, bw, bh = lab
            if int(cid) in (54, 55):
                continue
            code = idmap.get(int(cid), f"UNKNOWN-{cid}")
            bbox = [
                round((float(cx) - float(bw) / 2.0) * w, 2),
                round((float(cy) - float(bh) / 2.0) * h, 2),
                round((float(cx) + float(bw) / 2.0) * w, 2),
                round((float(cy) + float(bh) / 2.0) * h, 2),
            ]
            side = min(float(bw) * w, float(bh) * h)
            b = "<8" if side < 8 else "8-12" if side < 12 else "12-20" if side < 20 else "20-30" if side < 30 else "30+"
            bin_counts[b] += 1
            code_counts[code] += 1
            gts.append({"code": code, "bbox_px": bbox, "size_bin": b, "size_px": round(side, 2)})
        gt_by_name[n] = gts
        items.append({
            "set": "val_fixed",
            "name": n,
            "path": C.rel(C.CLEAN / "val" / "images" / n),
            "gt_labels": gts,
            "source_sha256": meta[0],
            "cluster": meta[4],
        })
    meta_out = {
        "images": len(items),
        "boxes": sum(len(v) for v in gt_by_name.values()),
        "size_bins": dict(bin_counts),
        "excluded_old80_val_suspects": sorted(old80_val),
        "selection": "deterministic seed=3501; capped target code samples + all P.127-10/P.139 + small-size <12 px samples + random fill",
        "code_counts": dict(sorted(code_counts.items())),
    }
    return items, gt_by_name, meta_out


def main() -> int:
    C.STAGE.mkdir(parents=True, exist_ok=True)
    C.FIXTURES.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "schema": "stage3_5.sets-manifest.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params_a4": C.load_a4_params(False),
        "sets": {},
    }

    # Diagnostic train 36 (from review.csv section 0 train).
    review_rows = list(csv.DictReader((C.AUDIT / "review.csv").open(encoding="utf-8-sig")))
    diag_items = []
    for r in review_rows:
        if str(r.get("section")) == "0" and str(r.get("split")) == "train":
            diag_items.append({
                "set": "diag_train_speed36",
                "name": str(r["name"]),
                "path": C.rel(C.CLEAN / "train" / "images" / str(r["name"])),
                "source_label": str(r.get("label") or ""),
                "gt_index": int(r.get("gt_index") or 0),
                "cluster": str(r.get("cluster") or ""),
                "source_sha256": str(r.get("sha256") or ""),
            })
    assert len(diag_items) == 36, len(diag_items)
    manifest["sets"]["diag_train_speed36"] = {
        "kind": "diagnostic_train",
        "description": "36 suspicious speed sources in clean_det_v3/train (review.csv section 0 train); labels are NOT treated as ground truth.",
        "items": diag_items,
    }

    # Fixtures
    fx = build_fixtures()
    p0_items = []
    for key, meta in fx.items():
        if meta.get("group") in ("speed_positive", "confusable"):
            p0_items.append({"set": "p0_controls", "name": key, "path": meta["path"], **meta})
    manifest["sets"]["p0_controls"] = {
        "kind": "asset_positive_controls",
        "description": "Synthetic single-sign scenes from QCVN/value assets: speed 10/40/50/60/80/100/120 + confusable R.306/P.115/P.118.",
        "items": p0_items,
    }
    p1_asset_items = [
        {"set": "p1_confusable_controls", "name": key, "path": meta["path"], **meta}
        for key, meta in fx.items() if meta.get("group") == "asset_pair_control"
    ]
    manifest["sets"]["p1_confusable_controls"] = {
        "kind": "asset_pair_controls",
        "description": "QCVN asset single-sign scenes for P.136/P.138/P.139, R.301*/R.308*, W.201*/W.203* and R.122.",
        "items": p1_asset_items,
    }
    p1_fx_items = []
    for key, meta in fx.items():
        if meta.get("group") in (None, "roi", "edge_control"):
            if str(meta.get("path", "")).endswith("p1_asset_") or "p0_" in str(meta.get("path", "")):
                continue
            item = {"set": "p1_fixtures", "name": key, **meta}
            p1_fx_items.append(item)
    manifest["sets"]["p1_fixtures"] = {
        "kind": "boards_rois_variants",
        "description": "User preview boards 316/700, constructed boards, shuffled cells, missing cell, JPEG60, background variants, ROIs, edge control.",
        "items": p1_fx_items,
    }

    # Fixed val
    val_items, val_gt, val_meta = build_val_fixed()
    manifest["sets"]["val_fixed"] = {
        "kind": "clean_det_val_fixed",
        "description": "Fixed deterministic subset of clean_det_v3/val (source labels, excludes 5 old80 suspect val sources from tuning set).",
        "summary": val_meta,
        "items": val_items,
    }

    # Real eval labelled vs unlabelled
    real_labels = load_labels()
    real_imgs = list_images(REAL_IMAGES)
    labelled_items = []
    unlabelled_items = []
    for p in real_imgs:
        if p.name in real_labels:
            rec = real_labels[p.name]
            gts = [
                {"code": str(l["code"]), "bbox_px": [round(float(v), 2) for v in l["bbox"]],
                 "note": str(l.get("note") or "")}
                for l in rec.get("labels", []) if not l.get("ignore")
            ]
            labelled_items.append({
                "set": "real_eval_labelled", "name": p.name, "path": C.rel(p),
                "gt_labels": gts, "seen": bool(rec.get("seen")),
                "confirmed": bool(rec.get("confirmed")),
            })
        else:
            unlabelled_items.append({
                "set": "real_eval_unlabelled", "name": p.name, "path": C.rel(p),
            })
    manifest["sets"]["real_eval_labelled"] = {
        "kind": "real_gt", "description": "6 labelled dataset/real_eval images (human labels; includes w211a GT W.211a).",
        "items": labelled_items,
    }
    manifest["sets"]["real_eval_unlabelled"] = {
        "kind": "real_unlabelled", "description": "15 real_eval web/news images without GT labels.",
        "items": unlabelled_items,
    }

    # Negatives (same fixed sets as Stage 3.3).
    extra_manifest = C.PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
    extra_data = C.load_json(extra_manifest)
    extra_items = []
    for item in extra_data["items"]:
        p = Path(item["path"])
        if not p.is_absolute():
            p = C.PROJECT / p
        extra_items.append({
            "set": "negatives_extra50", "name": str(item.get("image") or p.name),
            "path": C.rel(p),
        })
    assert len(extra_items) == 50, len(extra_items)
    manifest["sets"]["negatives_extra50"] = {
        "kind": "negatives", "description": "50 fixed extra negatives from Fix 06 audit.", "items": extra_items,
    }
    neg100_build = C.load_json(C.PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json")
    neg100_names = [str(n) for n in (neg100_build.get("forbidden_negative_eval_names") or [])]
    neg100_dir = C.PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
    neg100_items = [{
        "set": "negatives100", "name": n, "path": C.rel(neg100_dir / n),
    } for n in neg100_names]
    assert len(neg100_items) == 100, len(neg100_items)
    manifest["sets"]["negatives100"] = {
        "kind": "negatives", "description": "100 hard negatives (bg_00012 known real R.415a exception reported separately).",
        "items": neg100_items,
    }

    C.write_json(C.STAGE / "sets_manifest.json", manifest)
    print("[manifest] sets:", {k: len(v["items"]) for k, v in manifest["sets"].items()}, flush=True)
    print("[val_fixed]", json.dumps(val_meta, ensure_ascii=False), flush=True)

    # Snapshot model/code/config at start (before edits).
    code_files = [
        "backend/app/services/vision_engine.py",
        "backend/app/services/sign_value_reader.py",
        "backend/app/services/sign_number_refiner.py",
        "backend/app/services/sign_symbol_refiner.py",
        "backend/app/services/icon_verifier.py",
        "backend/app/services/face_evidence.py",
        "backend/app/services/prohibitory_matcher.py",
        "backend/app/services/prohibitory_verifier.py",
        "backend/app/services/stop_verifier.py",
        "backend/app/services/warning_verifier.py",
        "backend/app/domain/catalog.py",
        "backend/app/domain/value_classes.py",
        "backend/app/api/v1_routes.py",
        "frontend/src/components/detectionLedger.js",
        "frontend/src/components/boxOverlay.js",
        "frontend/src/features/dashcamPage.js",
        "frontend/src/features/detectPage.js",
        "frontend/src/core/appState.js",
        "frontend/index.html",
        "backend/models/best.pt",
        "backend/models/best_cls257.pt",
        "backend/models/metrics.json",
    ]
    snapshot = {
        "schema": "stage3_5.snapshot.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "a4_params": C.load_a4_params(False),
        "hashes": {rel: {"sha256": C.sha256_file(C.PROJECT / rel), "size_bytes": (C.PROJECT / rel).stat().st_size}
                   for rel in code_files if (C.PROJECT / rel).is_file()},
        "model_freeze_manifest_sha256": C.sha256_file(
            C.PROJECT / "preprocessing_output" / "stage3_1_model_freeze_onnx" / "MODEL_FREEZE_V3_MANIFEST.json"
        ),
        "data_freeze_manifest_sha256": C.sha256_file(
            C.PROJECT / "preprocessing_output" / "data_cleaning_v3" / "DATA_FREEZE_V3_MANIFEST.json"
        ),
    }
    C.write_json(C.STAGE / "start_snapshot.json", snapshot)
    print("[snapshot] wrote start_snapshot.json", flush=True)

    # Run baseline predictions on all sets with the same GPU/A4 preset.
    all_items: list[dict] = []
    for set_name, sdata in manifest["sets"].items():
        for item in sdata["items"]:
            it = dict(item)
            it["set"] = set_name
            all_items.append(it)
    engine = TrafficSignVisionEngine(C.BACKEND / "models", C.PROJECT)
    print(f"[engine] yolo={engine._yolo_device} cls={engine._cls_device} models={engine.yolo_model_path}", flush=True)
    params = C.load_a4_params(False)
    rows = C.run_set_predictions(engine, params, all_items, debug=False, progress_every=50)

    # Save per-box JSONL.
    pred_path = C.STAGE / "baseline_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build label maps for summary.
    gt_maps: dict[str, dict[str, list[dict]]] = {}
    for set_name, sdata in manifest["sets"].items():
        gm = {}
        for item in sdata["items"]:
            if item.get("gt_labels") is not None:
                gm[item["name"]] = item["gt_labels"]
        if gm:
            gt_maps[set_name] = gm

    # Summarize per set (evaluate labelled sets only).
    by_set: dict[str, list[dict]] = {}
    for row in rows:
        by_set.setdefault(row["set"], []).append(row)
    summary = {
        "schema": "stage3_5.baseline-summary.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "device": {"yolo": engine._yolo_device, "classifier": engine._cls_device},
        "params": params,
        "sets": {},
    }
    for set_name, srows in sorted(by_set.items()):
        # Reuse core summarization per set.
        s = C.summarize_rows(srows, gt_maps.get(set_name))[set_name]
        summary["sets"][set_name] = s
    C.write_json(C.STAGE / "baseline_summary.json", summary)
    print("[done] baseline predictions/summary written", flush=True)
    for set_name, s in summary["sets"].items():
        print(f"  {set_name}: imgs={s['images']} det={s['detections']} ver={s['verified']} review_rate={s['review_rate']} ms={s['ms_per_image']} ocr/img={s['ocr_calls_per_image']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
