"""Build a compact visual review workbench for VN-TSR data cleaning v3.

Reads:
  * preprocessing_output/fix_04_mapping_and_clean_split/review_decisions_template.json
  * source images/labels referenced by the template (read-only)
  * preprocessing_output/clean_det_v3/ (for mapping sample crops, read-only)
Writes only into preprocessing_output/data_cleaning_v3/review_workbench/:

  high_priority/
    01_single_0241_compare.jpg
    02_single_0602_compare.jpg
    03_single_da_lat_compare.jpg
    04_label_8380_broken_vs_fixed.jpg
    05_mapping_5_decisions_contact_sheet.jpg
    mapping_ID{11,13,18,31,37}_5samples.jpg
  high_priority_decisions.json        (~9 decisions, ready to edit)
  duplicate_conflicts_decisions.json  (89 groups, auto suggestions only)
  conflict_groups_summary.md
  conflict_groups/ (top 20 priority group illustrations)
  conflict_groups_top20_contact_sheet.jpg
  README.md
  index.html
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.data_cleaning_common import box_iou  # noqa: E402

TEMPLATE_PATH = PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split" / "review_decisions_template.json"
CLEAN_DET_V3 = PROJECT / "preprocessing_output" / "clean_det_v3"
DEFAULT_OUT = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "review_workbench"
DATA_82_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"


def _load_names() -> list[str]:
    return [str(n) for n in yaml.safe_load(DATA_82_YAML.read_text(encoding="utf-8"))["names"]]


def _class_codes(names: list[str]) -> dict[int, str]:
    codes: dict[int, str] = {}
    try:
        from app.domain.sign_registry import resolve_class

        for cid, name in enumerate(names):
            try:
                codes[cid] = str((resolve_class(name, cid) or {}).get("code") or f"ID{cid}")
            except Exception:
                codes[cid] = f"ID{cid}"
    except Exception:
        for cid in range(len(names)):
            codes[cid] = f"ID{cid}"
    return codes


def _imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _draw_rect_box(
    img: np.ndarray,
    box: list[float] | tuple[float, ...],
    color: tuple[int, int, int],
    label: str,
    thickness: int = 2,
) -> None:
    """box = [x1,y1,x2,y2] in pixels."""
    h, w = img.shape[:2]
    x1 = int(round(max(0, min(w - 1, box[0]))))
    y1 = int(round(max(0, min(h - 1, box[1]))))
    x2 = int(round(max(0, min(w - 1, box[2]))))
    y2 = int(round(max(0, min(h - 1, box[3]))))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty1 = max(0, y1 - th - 4)
        cv2.rectangle(img, (x1, ty1), (min(w - 1, x1 + tw + 4), ty1 + th + 4), color, -1)
        cv2.putText(img, label, (x1 + 2, ty1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)


def _yolo_to_px_panel(box: list[float] | dict[str, Any], w: int, h: int) -> tuple[int, list[float]]:
    if isinstance(box, dict):
        cid, cx, cy, bw, bh = int(box["class_id"]), float(box["cx"]), float(box["cy"]), float(box["w"]), float(box["h"])
    else:
        cid, cx, cy, bw, bh = int(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])
    return cid, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def _parse_label_text(text: str) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in str(text or "").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            try:
                out.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
            except ValueError:
                continue
    return out


def _fit_panel(img: np.ndarray, panel_w: int, panel_h: int, title: str) -> np.ndarray:
    header = 30
    panel = np.full((panel_h + header, panel_w, 3), 20, np.uint8)
    cv2.putText(panel, title[:120], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    if img is not None:
        scale = min(panel_w / float(img.shape[1]), panel_h / float(img.shape[0]))
        nw, nh = max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        ox, oy = (panel_w - nw) // 2, header + (panel_h - nh) // 2
        panel[oy : oy + nh, ox : ox + nw] = small
    return panel


def _save_compare(left: np.ndarray, right: np.ndarray, title_l: str, title_r: str, out_path: Path, panel: tuple[int, int] = (440, 360)) -> None:
    lp = _fit_panel(left, panel[0], panel[1], title_l)
    rp = _fit_panel(right, panel[0], panel[1], title_r)
    sheet = np.hstack([lp, np.full((lp.shape[0], 4, 3), 90, np.uint8), rp])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out_path))


def _build_single_compare(item: dict[str, Any], names: list[str], codes: dict[int, str], out_dir: Path) -> dict[str, Any]:
    case_id = item["id"]
    info = item.get("review_queue_info") or {}
    if case_id == "single_da_lat":
        img_path = PROJECT / "dataset" / "real_eval" / "images" / item["image"]
        img = _imread_unicode(img_path)
        if img is None:
            raise RuntimeError(f"Missing Da Lat image: {img_path}")
        left = img.copy()
        old = info.get("old_label") or {}
        old_box = old.get("bbox")
        if old_box:
            _draw_rect_box(left, old_box, (0, 0, 255), f"OLD label: {old.get('code')}  [x1,y1,x2,y2]")
        right = img.copy()
        prop = info.get("proposal_unconfirmed") or {}
        fb = prop.get("R.303_face_bbox")
        rb = prop.get("right_board_bbox")
        if fb:
            _draw_rect_box(right, fb, (0, 220, 0), "PROPOSED (unconfirmed) R.303 face")
        if rb:
            _draw_rect_box(right, rb, (0, 200, 255), f"PROPOSED right board: {prop.get('right_board_code')}")
        out_path = out_dir / "high_priority" / "03_single_da_lat_compare.jpg"
        _save_compare(
            left,
            right,
            f"Da Lat: OLD label ({old.get('code', 'n/a')})",
            "Da Lat: PROPOSED unconfirmed boxes (diagnostic only, not applied)",
            out_path,
            panel=(480, 360),
        )
        return {"id": case_id, "comparison_image": str(out_path), "note": "Do not modify labels_bundle.json source; decision in template."}

    # 0241.jpg / 0602.jpg
    src_paths = item.get("source_paths") or []
    img_path = None
    for p in src_paths:
        cand = Path(p)
        if cand.is_file():
            img_path = cand
            break
    if img_path is None:
        img_path = Path(item.get("current_label_path", "")).parent.parent / "images" / item.get("image", "")
    img = _imread_unicode(img_path)
    if img is None:
        raise RuntimeError(f"Missing source image for {case_id}: {img_path}")
    h, w = img.shape[:2]
    left = img.copy()
    boxes = _parse_label_text(item.get("current_label_text", ""))
    for i, b in enumerate(boxes):
        cid, px = _yolo_to_px_panel(b, w, h)
        _draw_rect_box(left, px, (0, 140, 255), f"GT box{i}: ID{cid} {codes.get(cid, names[cid])}")
    right = img.copy()
    pred = info.get("prediction_box")
    pred_code = info.get("final") or info.get("S0") or "?"
    if pred and len(pred) == 4:
        _draw_rect_box(
            right,
            [float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3])],
            (0, 0, 255),
            f"Reference model prediction box: {pred_code}",
        )
    # Also draw the conflicting GT box highlighted on right in dotted-ish thin green.
    gt_cid = info.get("gt_class_id")
    if gt_cid is not None:
        try:
            gt_cid_i = int(gt_cid)
            for b in boxes:
                if int(b[0]) == gt_cid_i:
                    _cid, px = _yolo_to_px_panel(b, w, h)
                    _draw_rect_box(right, px, (0, 210, 0), f"GT box under review: ID{gt_cid_i} {info.get('gt_code', codes.get(gt_cid_i, ''))}")
        except Exception:
            pass
    out_name = "01_single_0241_compare.jpg" if case_id == "single_0241" else "02_single_0602_compare.jpg"
    out_path = out_dir / "high_priority" / out_name
    _save_compare(
        left,
        right,
        f"{item.get('image')}: CURRENT GT labels",
        f"{item.get('image')}: reference prediction box + GT under review",
        out_path,
        panel=(440, 380),
    )
    return {
        "id": case_id,
        "comparison_image": str(out_path),
        "image": str(img_path),
        "current_label_text": item.get("current_label_text"),
        "review_hint": info.get("review_hint"),
        "review_queue_info": {
            k: info.get(k)
            for k in ("gt_class_id", "gt_code", "prediction_box", "final", "S0", "S1", "S5", "S7", "S8", "review_hint")
        },
    }


def _build_8380_image(item: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    img_rel = item.get("image_path") or ""
    img_path = Path(img_rel)
    if not img_path.is_absolute():
        img_path = PROJECT / img_rel
    img = _imread_unicode(img_path)
    if img is None:
        raise RuntimeError(f"Missing 8380 image: {img_path}")
    h, w = img.shape[:2]
    raw_lines = str(item.get("raw_label_text") or "").splitlines()
    corrected_lines = list(item.get("corrected_label") or [])
    # Left: naive 5-field parsing of the broken 6-field line (takes fields 1..4).
    left = img.copy()
    right = img.copy()
    # draw the 3 valid lines lightly on both
    broken_line_idx = None
    for i, line in enumerate(raw_lines):
        parts = line.split()
        if len(parts) == 5:
            b = (int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            cid, px = _yolo_to_px_panel(b, w, h)
            _draw_rect_box(left, px, (255, 160, 0), f"valid line {i+1}: ID{cid}")
            _draw_rect_box(right, px, (255, 160, 0), f"valid line {i+1}: ID{cid}")
        elif len(parts) == 6:
            broken_line_idx = i
            # naive parse: class=parts[0], cx=parts[1], cy=parts[2], w=parts[3], h=parts[4]
            naive = (int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            cid, px = _yolo_to_px_panel(naive, w, h)
            _draw_rect_box(left, px, (0, 0, 255), f"BROKEN 6-field naive parse: ID{cid} cx=0 cy={naive[2]}")
    for i, line in enumerate(corrected_lines):
        parts = line.split()
        if len(parts) == 5:
            b = (int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            cid, px = _yolo_to_px_panel(b, w, h)
            # only highlight the corrected broken line (last line / matching 12 0.63125...)
            if i == len(corrected_lines) - 1:
                _draw_rect_box(right, px, (0, 230, 0), f"SUGGESTED fix line {i+1}: ID{cid} cx=0.63125")
    # Add text bars at bottom
    banner_h = 96
    left2 = np.vstack([left, np.full((banner_h, w, 3), 25, np.uint8)])
    right2 = np.vstack([right, np.full((banner_h, w, 3), 25, np.uint8)])
    raw_err = f"BROKEN line: {raw_lines[broken_line_idx]}" if broken_line_idx is not None else "BROKEN line"
    fix_line = corrected_lines[-1] if corrected_lines else ""
    cv2.putText(left2, "6 fields instead of 5 -> naive parse draws a long thin box on left edge", (8, h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 255), 1, cv2.LINE_AA)
    cv2.putText(left2, raw_err[:95], (8, h + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(left2, "(stray extra token 0 makes 6 fields -> NOT valid YOLO detect)", (8, h + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(right2, "PROPOSED correction (drop stray extra 0):", (8, h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 120), 1, cv2.LINE_AA)
    cv2.putText(right2, fix_line[:95], (8, h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(right2, "Not applied automatically: requires decision include_with_corrected_label", (8, h + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
    out_path = out_dir / "high_priority" / "04_label_8380_broken_vs_fixed.jpg"
    _save_compare(left2, right2, "8380.txt: BROKEN 6-field line (naive box)", "8380.txt: SUGGESTED correction (pending user approval)", out_path, panel=(465, 470))
    return {
        "id": "label_8380",
        "comparison_image": str(out_path),
        "raw_line": raw_lines[broken_line_idx] if broken_line_idx is not None else None,
        "suggested_corrected_line": fix_line,
        "image": str(img_path),
    }


def _crop_for_box(img: np.ndarray, box: tuple[int, float, float, float, float], tile: int = 170) -> np.ndarray:
    cid, cx, cy, bw, bh = box
    h, w = img.shape[:2]
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    pad_x, pad_y = 0.18 * (x2 - x1), 0.18 * (y2 - y1)
    x1, y1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
    x2, y2 = int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))
    x1, x2 = max(0, min(w - 1, x1)), max(x1 + 1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(y1 + 1, min(h, y2))
    crop = img[y1:y2, x1:x2]
    out = np.full((tile, tile, 3), 18, np.uint8)
    if crop.size:
        scale = min(tile / float(crop.shape[1]), tile / float(crop.shape[0]))
        nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
        small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        out[oy : oy + nh, ox : ox + nw] = small
    return out


def _collect_mapping_samples(ids: list[int], per_id: int = 5) -> dict[int, list[dict[str, Any]]]:
    """Collect real box samples per class ID from clean_det_v3 (fallback raw sources)."""
    samples: dict[int, list[dict[str, Any]]] = defaultdict(list)
    roots: list[tuple[str, Path, Path]] = []
    if CLEAN_DET_V3.is_dir():
        for split in ("train", "val", "test"):
            roots.append((f"clean_det_v3/{split}", CLEAN_DET_V3 / split / "images", CLEAN_DET_V3 / split / "labels"))
    # Fallback raw source dirs
    for split in ("train", "val", "test"):
        roots.append((f"external_train/{split}", PROJECT / "dataset" / "external_train" / "dataset" / split / "images", PROJECT / "dataset" / "external_train" / "dataset" / split / "labels"))
        roots.append((f"official82/{split}", PROJECT / "preprocessing_output" / "official82" / split / "images", PROJECT / "preprocessing_output" / "official82" / split / "labels"))
    seen_sources: dict[int, set[str]] = defaultdict(set)
    for root_name, img_dir, lbl_dir in roots:
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        for lp in sorted(lbl_dir.glob("*.txt")):
            try:
                text = lp.read_text(encoding="utf-8")
            except Exception:
                continue
            if not text.strip():
                continue
            parsed = _parse_label_text(text)
            if not parsed:
                continue
            for b in parsed:
                cid = int(b[0])
                if cid not in ids or len(samples[cid]) >= per_id:
                    continue
                stem = lp.stem
                if stem in seen_sources[cid]:
                    continue
                # find image
                img_path = None
                for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG"):
                    cand = img_dir / f"{stem}{ext}"
                    if cand.is_file():
                        img_path = cand
                        break
                if img_path is None:
                    continue
                img = _imread_unicode(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                short = min(b[3] * w, b[4] * h)
                if short < 24:
                    continue
                samples[cid].append(
                    {
                        "root": root_name,
                        "image": str(img_path),
                        "label": str(lp),
                        "box": b,
                        "short_side_px": round(short, 2),
                        "image_size": [w, h],
                        "img": img,
                    }
                )
                seen_sources[cid].add(stem)
        if all(len(samples[cid]) >= per_id for cid in ids):
            break
    # sort each by box size desc for visible samples
    for cid in ids:
        samples[cid].sort(key=lambda s: -float(s["short_side_px"]))
        samples[cid] = samples[cid][:per_id]
    return samples


def _build_mapping_sheets(items: list[dict[str, Any]], names: list[str], codes: dict[int, str], out_dir: Path) -> dict[str, Any]:
    ids = [11, 13, 18, 31, 37]
    by_id = {int(it["class_id"]): it for it in items if it.get("type") == "mapping_decision"}
    samples = _collect_mapping_samples(ids, per_id=5)
    tile = 170
    header_w = 250
    title_h = 30
    row_h = title_h + tile + 34
    rows: list[np.ndarray] = []
    per_id_paths = {}
    for cid in ids:
        item = by_id.get(cid, {})
        title = (
            f"ID {cid} | {names[cid]} ({codes.get(cid, '?')}) | box count: "
            f"{(item.get('current_runtime_metadata') or {}).get('code', '?')}"
        )
        row = np.full((row_h, header_w + 5 * (tile + 8), 3), 18, np.uint8)
        cv2.putText(row, f"ID {cid}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(row, f"{codes.get(cid, '?')} - {names[cid][:28]}", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        rec = str(item.get("recommended_decision") or "keep_separate")
        cv2.putText(row, f"recommended: {rec}", (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 235, 150), 1, cv2.LINE_AA)
        cv2.putText(row, "allowed: keep_separate / drop_class / remap", (8, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(row, "Do not force QCVN template for CLS-31/37/11", (8, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(row, f"real samples: {len(samples.get(cid, []))}/5", (8, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        sample_meta = []
        for j in range(5):
            x0 = header_w + j * (tile + 8) + 4
            y0 = title_h + 4
            if j < len(samples.get(cid, [])):
                s = samples[cid][j]
                crop = _crop_for_box(s["img"], s["box"], tile=tile)
                row[y0 : y0 + tile, x0 : x0 + tile] = crop
                src_name = Path(s["image"]).name
                cv2.putText(row, f"{s['root'].split('/')[0]} {src_name}"[:32], (x0 + 2, y0 + tile + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.putText(row, f"box {s['short_side_px']:.0f}px", (x0 + 2, y0 + tile + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 230, 170), 1, cv2.LINE_AA)
                sample_meta.append(
                    {
                        "source_image": s["image"],
                        "source_label": s["label"],
                        "short_side_px": s["short_side_px"],
                        "image_size": s["image_size"],
                    }
                )
            else:
                row[y0 : y0 + tile, x0 : x0 + tile] = 30
        rows.append(row)
        # save individual row as its own sheet too
        p = out_dir / "high_priority" / f"mapping_ID{cid}_5samples.jpg"
        cv2.imencode(".jpg", row, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(p))
        per_id_paths[str(cid)] = {"sheet": str(p), "samples": sample_meta}
    full = np.vstack(rows)
    full_path = out_dir / "high_priority" / "05_mapping_5_decisions_contact_sheet.jpg"
    cv2.imencode(".jpg", full, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(full_path))
    return {"combined_sheet": str(full_path), "per_id": per_id_paths}


def _best_matching(
    boxes_a: list[tuple[int, float, float, float, float]],
    boxes_b: list[tuple[int, float, float, float, float]],
    *,
    same_class: bool = True,
    iou_threshold: float = 0.35,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Brute-force best bipartite matching between small box lists (<=6 boxes)."""
    na, nb = len(boxes_a), len(boxes_b)
    best = {"count": -1, "sum_iou": -1.0, "pairs": [], "unmatched_a": list(range(na)), "unmatched_b": list(range(nb))}

    def rec(i: int, used: set[int], pairs: list[tuple[int, int]], sum_iou: float) -> None:
        if i == na:
            used_a = {a for a, _ in pairs}
            used_b = {b for _, b in pairs}
            score = (len(pairs), sum_iou)
            if score > (best["count"], best["sum_iou"]):
                best.update(
                    {
                        "count": len(pairs),
                        "sum_iou": sum_iou,
                        "pairs": list(pairs),
                        "unmatched_a": [k for k in range(na) if k not in used_a],
                        "unmatched_b": [k for k in range(nb) if k not in used_b],
                    }
                )
            return
        # option skip a
        rec(i + 1, used, pairs, sum_iou)
        ca, cxa, cya, wa, ha = boxes_a[i]
        for j in range(nb):
            if j in used:
                continue
            cb, cxb, cyb, wb, hb = boxes_b[j]
            if same_class and ca != cb:
                continue
            iou = box_iou((cxa, cya, wa, ha), (cxb, cyb, wb, hb))
            if iou >= iou_threshold:
                used.add(j)
                pairs.append((i, j))
                rec(i + 1, used, pairs, sum_iou + iou)
                pairs.pop()
                used.remove(j)

    rec(0, set(), [], 0.0)
    return best["pairs"], best["unmatched_a"], best["unmatched_b"]


def _parse_label_lines_to_boxes(text: str) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in str(text or "").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return boxes


def _classify_conflict_group(group: dict[str, Any], names: list[str]) -> dict[str, Any]:
    labels = group.get("labels") or {}
    # distinct variants by parsed box tuple
    variants: list[dict[str, Any]] = []
    seen_sigs: set[tuple] = set()
    for path_str, text in labels.items():
        boxes = _parse_label_lines_to_boxes(text)
        sig = tuple(sorted((b[0], round(b[1], 5), round(b[2], 5), round(b[3], 5), round(b[4], 5)) for b in boxes))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        variants.append({"path": path_str, "text": text, "boxes": boxes, "sig": sig})
    classification = "other_count_or_geometry_difference"
    priority = 4
    suggestion = "manual_review"
    detail = ""
    extra_box = None

    # 1) direct cross-class spatial conflict at same position
    class_conflicts = []
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            for a in variants[i]["boxes"]:
                for b in variants[j]["boxes"]:
                    if int(a[0]) != int(b[0]):
                        iou = box_iou(a[1:], b[1:])
                        if iou >= 0.35:
                            class_conflicts.append(
                                {
                                    "variant_a": Path(variants[i]["path"]).name,
                                    "variant_b": Path(variants[j]["path"]).name,
                                    "class_a": int(a[0]),
                                    "class_b": int(b[0]),
                                    "iou": round(iou, 3),
                                }
                            )
    class_multisets = {tuple(sorted(b[0] for b in v["boxes"])) for v in variants}
    if class_conflicts:
        classification = "true_class_conflict_same_position"
        priority = 1
        first = class_conflicts[0]
        suggestion = (
            f"manual_choose_class: same box position has class ID {first['class_a']} ({names[first['class_a']]}) "
            f"vs ID {first['class_b']} ({names[first['class_b']]}); IoU={first['iou']}. Review visually before choosing."
        )
        detail = f"{len(class_conflicts)} cross-class geometric overlap(s)"
    else:
        # 2) subset missing/extra ONE small box
        subset_hit = None
        for i, va in enumerate(variants):
            for j, vb in enumerate(variants):
                if i == j:
                    continue
                if len(va["boxes"]) >= len(vb["boxes"]):
                    continue
                pairs, ua, ub = _best_matching(va["boxes"], vb["boxes"], same_class=True, iou_threshold=0.35)
                if not ua and len(ub) == len(vb["boxes"]) - len(va["boxes"]):
                    for extra_idx in ub:
                        eb = vb["boxes"][extra_idx]
                        short_px = min(eb[3] * 640.0, eb[4] * 640.0)
                        if short_px <= 32.0:
                            subset_hit = {
                                "smaller_variant": Path(va["path"]).name,
                                "larger_variant": Path(vb["path"]).name,
                                "extra_class_id": int(eb[0]),
                                "extra_short_side_px": round(float(short_px), 2),
                                "extra_box_norm": [round(float(x), 6) for x in eb[1:]],
                            }
                            break
                    if subset_hit:
                        break
            if subset_hit:
                break
        if subset_hit is not None:
            classification = "subset_missing_or_extra_one_small_box"
            priority = 3
            suggestion = (
                f"likely missing/extra 1 small box: ID {subset_hit['extra_class_id']} "
                f"({names[subset_hit['extra_class_id']]}, ~{subset_hit['extra_short_side_px']} px) only in "
                f"{subset_hit['larger_variant']}; suggest keep superset after visual check (not auto-applied)."
            )
            detail = f"extra small box ID {subset_hit['extra_class_id']} ~{subset_hit['extra_short_side_px']}px"
            extra_box = subset_hit
        elif len(class_multisets) > 1:
            classification = "class_multiset_difference"
            priority = 2
            suggestion = (
                "class ID sets/counts differ between identical-SHA copies (often tiny traffic-light 54/55 boxes); "
                "check which class list matches the image and choose representative / corrected label (not auto-applied)."
            )
            detail = "class multiset differs"
        else:
            # same class multiset; check geometry variation
            _, ua, ub = _best_matching(variants[0]["boxes"], variants[1]["boxes"], same_class=True, iou_threshold=0.0) if len(variants) > 1 else ([], [], [])
            geometry_ok = True
            min_iou = 1.0
            if len(variants) > 1 and len(variants[0]["boxes"]) == len(variants[1]["boxes"]):
                pairs, ua, ub = _best_matching(variants[0]["boxes"], variants[1]["boxes"], same_class=True, iou_threshold=0.25)
                if ua or ub:
                    geometry_ok = False
                for ia, ib in pairs:
                    iou = box_iou(variants[0]["boxes"][ia][1:], variants[1]["boxes"][ib][1:])
                    min_iou = min(min_iou, iou)
            if geometry_ok and len(class_multisets) == 1:
                classification = "same_class_geometry_variant"
                priority = 4
                suggestion = (
                    "identical SHA image, same class/box count, only slight box-coordinate jitter; "
                    "suggest keep one representative (or keep_all) — duplicate copy unnecessary (not auto-applied)."
                )
                detail = f"same classes, min matched IoU={min_iou:.2f}"
            else:
                classification = "other_count_or_geometry_difference"
                priority = 4
                suggestion = "manual review: box count/geometry differs between identical-SHA copies."
                detail = f"counts={[len(v['boxes']) for v in variants]}"
    # Greedy representative suggestion (NOT applied automatically): path with most boxes / first sorted.
    suggested_keep_path = sorted(labels, key=lambda p: (-len(_parse_label_lines_to_boxes(labels[p])), p))[0] if labels else ""
    return {
        "classification": classification,
        "priority": int(priority),
        "suggestion": suggestion,
        "suggestion_detail": detail,
        "extra_box": extra_box,
        "class_conflicts": class_conflicts,
        "variants": [
            {
                "path": v["path"],
                "image": Path(v["path"]).name,
                "boxes": [[int(b[0]), round(float(b[1]), 6), round(float(b[2]), 6), round(float(b[3]), 6), round(float(b[4]), 6)] for b in v["boxes"]],
                "classes": [int(b[0]) for b in v["boxes"]],
            }
            for v in variants
        ],
        "suggested_keep_path": suggested_keep_path,
    }


def _draw_group_illustration(
    group: dict[str, Any],
    classification: dict[str, Any],
    names: list[str],
    codes: dict[int, str],
    out_path: Path,
    panel_w: int = 420,
    panel_h: int = 360,
) -> None:
    labels = group.get("labels") or {}
    items = list(labels.items())
    panels = []
    palette = [
        (0, 0, 255),
        (0, 200, 0),
        (255, 120, 0),
        (0, 220, 255),
        (255, 0, 220),
        (180, 180, 0),
        (255, 180, 180),
    ]
    for pi, (path_str, text) in enumerate(items[:4]):
        img = _imread_unicode(Path(path_str))
        if img is None:
            img = np.full((320, 320, 3), 30, np.uint8)
        h, w = img.shape[:2]
        vis = img.copy()
        boxes = _parse_label_lines_to_boxes(text)
        for bi, b in enumerate(boxes):
            cid, px = _yolo_to_px_panel(b, w, h)
            color = palette[bi % len(palette)]
            _draw_rect_box(vis, px, color, f"ID{cid} {codes.get(cid, names[cid])}")
        title = f"{Path(path_str).name} | {pi+1}/{len(items)}" if len(items) > 1 else Path(path_str).name
        panels.append(_fit_panel(vis, panel_w, panel_h, title))
    # header with group id / classification
    header_text = (
        f"{group.get('id')} | {classification['classification']} | priority {classification['priority']} | "
        f"boxes: " + ", ".join(str(len(v['boxes'])) for v in classification["variants"])
    )
    head = np.full((36, panel_w * max(1, len(panels)), 3), 20, np.uint8)
    cv2.putText(head, header_text[:150], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    body = np.hstack(panels) if panels else np.zeros((10, 10, 3), np.uint8)
    sheet = np.vstack([head, body])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(out_path))


def build_workbench(
    *,
    template_path: Path = TEMPLATE_PATH,
    out_dir: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    (out_path / "high_priority").mkdir(parents=True, exist_ok=True)
    (out_path / "conflict_groups").mkdir(parents=True, exist_ok=True)
    names = _load_names()
    codes = _class_codes(names)
    tpl = json.loads(Path(template_path).read_text(encoding="utf-8"))
    items = list(tpl.get("items") or [])
    singles = [it for it in items if str(it.get("type", "")).startswith("single_image_review")]
    invalid = [it for it in items if it.get("type") == "invalid_label_review"]
    mappings = [it for it in items if it.get("type") == "mapping_decision"]
    dups = [it for it in items if it.get("type") == "duplicate_label_conflict_group"]

    # ---- Reuse existing mapping crops if present, plus generate 5-sample sheets
    mapping_sheets = _build_mapping_sheets(mappings, names, codes, out_path)

    # ---- High-priority comparison images
    high_results: dict[str, Any] = {}
    for it in singles:
        res = _build_single_compare(it, names, codes, out_path)
        high_results[str(it["id"])] = res
    for it in invalid:
        res = _build_8380_image(it, out_path)
        high_results[str(it["id"])] = res

    # ---- High-priority decisions JSON (~9 template items, pending)
    hp_items = []
    for it in singles + invalid + mappings:
        entry = {
            "id": it.get("id"),
            "type": it.get("type"),
            "status": "pending",
            "decision": "pending",
            "allowed_decisions": it.get("allowed_decisions"),
            "image": it.get("image"),
        }
        if it.get("type") == "mapping_decision":
            entry.update(
                {
                    "class_id": it.get("class_id"),
                    "label_name": it.get("label_name"),
                    "current_runtime_metadata": it.get("current_runtime_metadata"),
                    "recommended_decision": it.get("recommended_decision"),
                    "target_class_id": it.get("target_class_id"),
                    "notes": it.get("notes"),
                    "samples_sheet": mapping_sheets["per_id"].get(str(it.get("class_id")), {}).get("sheet"),
                }
            )
        elif it.get("id") == "label_8380":
            entry["raw_label_text"] = it.get("raw_label_text")
            entry["suggested_corrected_label"] = it.get("corrected_label")
            entry["comparison_image"] = high_results.get("label_8380", {}).get("comparison_image")
        elif it.get("type", "").startswith("single_image_review"):
            entry["current_label_text"] = it.get("current_label_text")
            entry["review_hint"] = (it.get("review_queue_info") or {}).get("review_hint")
            entry["comparison_image"] = high_results.get(str(it.get("id")), {}).get("comparison_image")
        entry["instructions"] = "Fill decision (allowed_decisions). Keep pending to exclude by default. This workbench never modifies source data."
        hp_items.append(entry)
    high_payload = {
        "schema": "review-workbench-v3-high-priority-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/build_review_workbench_v3.py",
        "note": "Compact high-priority review only: 3 single images + 1 broken label + 5 mapping decisions. Auto previews are suggestions, decisions are pending and never applied automatically.",
        "count": len(hp_items),
        "breakdown": {
            "single_images": len(singles),
            "invalid_label_files": len(invalid),
            "mapping_decisions": len(mappings),
            "total": len(hp_items),
        },
        "mapping_contact_sheet": mapping_sheets,
        "evidence": high_results,
        "items": hp_items,
    }
    (out_path / "high_priority_decisions.json").write_text(
        json.dumps(high_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- Classify all 89 duplicate-label conflict groups (suggestions only)
    clf_rows: list[dict[str, Any]] = []
    for g in dups:
        clf = _classify_conflict_group(g, names)
        clf_rows.append(
            {
                "id": g.get("id"),
                "sha256": g.get("sha256"),
                "scope": g.get("scope"),
                "image_count": len(g.get("images") or []),
                "images": g.get("images") or [],
                "labels": g.get("labels") or {},
                "decision": "pending",
                "allowed_decisions": g.get("allowed_decisions") or ["keep_all", "keep_representative", "exclude"],
                **{k: clf[k] for k in ("classification", "priority", "suggestion", "suggestion_detail", "extra_box", "class_conflicts", "variants", "suggested_keep_path")},
            }
        )
    clf_rows.sort(key=lambda r: (int(r["priority"]), str(r["id"])))
    counts = Counter(r["classification"] for r in clf_rows)
    dup_payload = {
        "schema": "review-workbench-v3-duplicate-conflicts-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "AUTO CLASSIFICATION IS SUGGESTION ONLY — decisions remain pending and are NOT applied to any dataset. Pass user-approved decisions explicitly with --review-decisions.",
        "total_groups": len(clf_rows),
        "classification_counts": dict(sorted(counts.items())),
        "priority_counts": {
            "priority_1_true_class_conflict": sum(1 for r in clf_rows if r["priority"] == 1),
            "priority_2_class_multiset_difference": sum(1 for r in clf_rows if r["priority"] == 2),
            "priority_3_subset_one_small_box": sum(1 for r in clf_rows if r["priority"] == 3),
            "priority_4_geometry_variant_other": sum(1 for r in clf_rows if r["priority"] == 4),
        },
        "items": [
            {
                "id": r["id"],
                "sha256": r["sha256"],
                "scope": r["scope"],
                "status": "pending",
                "decision": "pending",
                "allowed_decisions": r["allowed_decisions"],
                "classification": r["classification"],
                "priority": r["priority"],
                "suggestion": r["suggestion"],
                "suggestion_detail": r["suggestion_detail"],
                "extra_box": r["extra_box"],
                "class_conflicts": r["class_conflicts"],
                "variants": r["variants"],
                "images": r["images"],
                "labels": r["labels"],
                "suggested_keep_path": r["suggested_keep_path"],
            }
            for r in clf_rows
        ],
    }
    (out_path / "duplicate_conflicts_decisions.json").write_text(
        json.dumps(dup_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- Illustrations for top 20 priority groups
    top20 = clf_rows[:20]
    top20_paths: list[str] = []
    for rank, r in enumerate(top20, 1):
        g = next((x for x in dups if x.get("id") == r["id"]), None)
        if g is None:
            continue
        out_img = out_path / "conflict_groups" / f"{rank:02d}_{r['id']}.jpg"
        _draw_group_illustration(g, r, names, codes, out_img)
        r["illustration_image"] = str(out_img)
        top20_paths.append(str(out_img))

    # ---- conflict_groups_summary.md
    md_lines: list[str] = []
    md_lines.append("# 89 nhóm trùng SHA256 khác nhãn — phân loại tự động (chỉ gợi ý, KHÔNG tự áp dụng)")
    md_lines.append("")
    md_lines.append(f"- Tổng số nhóm: **{len(clf_rows)}**; ảnh tham gia: **{sum(r['image_count'] for r in clf_rows)}**.")
    md_lines.append("- Trạng thái: tất cả `decision = \"pending\"`; mặc định `clean_det_v3` loại sạch toàn bộ 89 nhóm cho đến khi người dùng duyệt.")
    md_lines.append("- Phân loại tự động bên dưới chỉ để ưu tiên duyệt, **không sửa/nhãn nào được tự động áp dụng**.")
    md_lines.append("")
    md_lines.append("| Phân loại | Số nhóm |")
    md_lines.append("|---|---:|")
    for k, v in sorted(counts.items()):
        md_lines.append(f"| `{k}` | {v} |")
    md_lines.append("")
    md_lines.append("## Ưu tiên duyệt")
    md_lines.append("")
    md_lines.append("1. **`true_class_conflict_same_position`** — cùng vị trí box nhưng khác class ID (xung đột thực sự).")
    md_lines.append("2. **`class_multiset_difference`** — tập class ID khác nhau giữa các bản trùng SHA.")
    md_lines.append("3. **`subset_missing_or_extra_one_small_box`** — chỉ khác thiếu/thêm 1 box nhỏ (subset nhãn).")
    md_lines.append("4. **`same_class_geometry_variant` / `other_count_or_geometry_difference`** — cùng lớp, lệch tọa độ hoặc khác số box.")
    md_lines.append("")
    md_lines.append("## Bảng đầy đủ 89 nhóm (sắp theo ưu tiên)")
    md_lines.append("")
    md_lines.append("| # | Group ID | Classification | Images | Box counts | Gợi ý (không tự áp dụng) | Ảnh minh họa |")
    md_lines.append("|---:|---|---|---:|---|---|---|")
    for i, r in enumerate(clf_rows, 1):
        counts_str = "/".join(str(len(v["boxes"])) for v in r["variants"])
        illus = r.get("illustration_image")
        illus_cell = f"[{Path(illus).name}](conflict_groups/{Path(illus).name})" if illus else "—"
        if illus:
            try:
                illus_cell = f"[{Path(illus).name}]({Path(illus).relative_to(out_path).as_posix()})"
            except Exception:
                pass
        md_lines.append(
            f"| {i} | `{r['id']}` | `{r['classification']}` | {r['image_count']} | {counts_str} | "
            f"{str(r['suggestion']).replace('|', '/')[:180]} | {illus_cell} |"
        )
    md_lines.append("")
    md_lines.append("## Top 20 nhóm ưu tiên có ảnh minh họa")
    md_lines.append("")
    for rank, r in enumerate(top20, 1):
        illus = r.get("illustration_image")
        rel = Path(illus).relative_to(out_path).as_posix() if illus else ""
        md_lines.append(
            f"{rank}. `{r['id']}` — **{r['classification']}** — ảnh: `{rel}` — {r['suggestion']}"
        )
    md_lines.append("")
    (out_path / "conflict_groups_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ---- README.md
    readme = f"""# Review Workbench v3 (duyệt nhanh, trực quan)

Thư mục này gom toàn bộ việc duyệt tay cần làm trước khi train sạch v3. Nguồn dữ liệu gốc **không bị sửa**;
mọi đề xuất tự động chỉ là gợi ý, quyết định mặc định vẫn `pending`.

## 1. Ưu tiên cao — {len(hp_items)} mục (duyệt nhanh trong ~5 phút)

| # | ID | Loại | Ảnh minh họa / bằng chứng |
|---:|---|---|---|
| 1 | `single_0241` | ảnh đơn | `high_priority/01_single_0241_compare.jpg` |
| 2 | `single_0602` | ảnh đơn | `high_priority/02_single_0602_compare.jpg` |
| 3 | `single_da_lat` | ảnh đơn (real_eval) | `high_priority/03_single_da_lat_compare.jpg` |
| 4 | `label_8380` | nhãn lỗi 6 trường | `high_priority/04_label_8380_broken_vs_fixed.jpg` |
| 5-9 | `mapping_ID11/13/18/31/37` | 5 quyết định ánh xạ | `high_priority/05_mapping_5_decisions_contact_sheet.jpg` + `mapping_ID*_5samples.jpg` |

- File quyết định: **`high_priority_decisions.json`** (điền `decision` theo `allowed_decisions`; giữ `pending` = bỏ mặc định).
- Nguồn gốc 3 ảnh đơn + 8380 + 5 mapping: `preprocessing_output/fix_04_mapping_and_clean_split/review_decisions_template.json`.

## 2. 89 nhóm trùng SHA256 khác nhãn

- Tóm tắt phân loại tự động: **`conflict_groups_summary.md`**.
- File quyết định: **`duplicate_conflicts_decisions.json`** (tất cả `pending`).
- Phân loại gợi ý: true class conflict (ưu tiên 1), class multiset khác (ưu tiên 2), subset thiếu/thêm 1 box nhỏ (ưu tiên 3),
  cùng lớp lệch geometry / khác số box (ưu tiên 4).
- Ảnh minh họa top 20 nhóm ưu tiên: `conflict_groups/`. Ảnh contact sheet: `conflict_groups_top20_contact_sheet.jpg`.

## 3. Cách áp dụng quyết định đã duyệt

1. Sửa `decision` trong JSON (có thể gộp thành một file `items[]` duy nhất).
2. Chạy lại bước dựng split + dataset với cờ `--review-decisions <file.json>`:
   ```powershell
   .venv\\Scripts\\python.exe scripts\\_impl\\build_clean_det_v3.py --review-decisions <file.json>
   ```
   Builder sẽ dựng lại content-dHash split có áp dụng quyết định đã duyệt (chỉ mục không còn `pending`).

## 4. Lưu ý

- Preview ảnh `03_single_da_lat_compare.jpg` chỉ là chẩn đoán; **không sửa** `dataset/real_eval/labels/labels_bundle.json`.
- Không có nhãn nào được tự động sửa theo prediction của model.
- `label_8380`: sửa đề xuất bỏ token `0` thừa; chỉ áp dụng khi chọn `include_with_corrected_label`.
- 5 quyết định ánh xạ: giữ nguyên thứ tự ID 0..81 runtime; `ID 31/37` đề xuất giữ `CLS-31/CLS-37`, không ép template `P.123b/P.104`.
"""
    (out_path / "README.md").write_text(readme, encoding="utf-8")

    # ---- simple offline index.html
    def img_tag(rel: str, caption: str) -> str:
        return f'<figure><img src="{html.escape(rel)}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'

    blocks = []
    blocks.append("<h1>VN-TSR Data Cleaning v3 — Review Workbench</h1>")
    blocks.append(f"<p>Ưu tiên cao: <b>{len(hp_items)}</b> mục · Nhóm trùng SHA khác nhãn: <b>{len(clf_rows)}</b> nhóm (tất cả pending, gợi ý tự động không áp dụng).</p>")
    blocks.append("<h2>1. Ưu tiên cao (duyệt nhanh)</h2>")
    for fname, cap in (
        ("high_priority/01_single_0241_compare.jpg", "0241.jpg — GT (trái) vs prediction/reference box (phải)"),
        ("high_priority/02_single_0602_compare.jpg", "0602.jpg — GT (trái) vs prediction/reference box (phải)"),
        ("high_priority/03_single_da_lat_compare.jpg", "Đà Lạt — old label (trái) vs proposed unconfirmed (phải)"),
        ("high_priority/04_label_8380_broken_vs_fixed.jpg", "8380.txt — dòng lỗi 6 trường (trái) vs đề xuất sửa (phải)"),
        ("high_priority/05_mapping_5_decisions_contact_sheet.jpg", "5 quyết định ánh xạ ID 11/13/18/31/37 — 5 mẫu thật mỗi ID"),
    ):
        if (out_path / fname).is_file():
            blocks.append(img_tag(fname, cap))
    blocks.append("<h2>2. 89 nhóm trùng SHA256 khác nhãn</h2>")
    blocks.append("<p>Xem <a href='conflict_groups_summary.md'>conflict_groups_summary.md</a> và <code>duplicate_conflicts_decisions.json</code>.</p>")
    blocks.append(f"<p>Phân loại: <code>{html.escape(json.dumps(dict(counts), ensure_ascii=False))}</code></p>")
    for idx, r in enumerate(top20, 1):
        illus = r.get("illustration_image")
        if not illus:
            continue
        rel = Path(illus).relative_to(out_path).as_posix()
        blocks.append(img_tag(rel, f"Top {idx}: {r['id']} — {r['classification']}"))
    html_doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Review Workbench v3</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}figure{{display:inline-block;vertical-align:top;margin:8px;padding:6px;background:#fff;border:1px solid #ddd;max-width:640px}}img{{max-width:620px;height:auto}}figcaption{{font-size:12px;color:#555;margin-top:4px}}code{{background:#eee;padding:1px 4px}}</style></head>
<body>{''.join(blocks)}</body></html>
"""
    (out_path / "index.html").write_text(html_doc, encoding="utf-8")

    # ---- top20 contact sheet (resize individual illustrations into grid)
    tiles = []
    for rel in top20_paths:
        img = _imread_unicode(Path(rel))
        if img is None:
            continue
        scale = min(520 / float(img.shape[1]), 380 / float(img.shape[0]))
        nw, nh = max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        tile = np.full((400, 530, 3), 18, np.uint8)
        tile[:nh, :nw] = small
        tiles.append(tile)
    if tiles:
        cols = 2
        rows_tiles = []
        for i in range(0, len(tiles), cols):
            row = tiles[i : i + cols]
            while len(row) < cols:
                row.append(np.full((400, 530, 3), 18, np.uint8))
            rows_tiles.append(np.hstack(row))
        sheet = np.vstack(rows_tiles)
    else:
        sheet = np.zeros((60, 530, 3), np.uint8)
    sheet_path = out_path / "conflict_groups_top20_contact_sheet.jpg"
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(sheet_path))

    summary = {
        "out_dir": str(out_path),
        "high_priority_items": len(hp_items),
        "high_priority_breakdown": high_payload["breakdown"],
        "duplicate_conflict_groups": len(clf_rows),
        "classification_counts": dict(sorted(counts.items())),
        "top20_illustrated": len(top20_paths),
        "files": {
            "high_priority_decisions": str(out_path / "high_priority_decisions.json"),
            "duplicate_conflicts_decisions": str(out_path / "duplicate_conflicts_decisions.json"),
            "conflict_groups_summary": str(out_path / "conflict_groups_summary.md"),
            "index_html": str(out_path / "index.html"),
            "top20_contact_sheet": str(sheet_path),
        },
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build visual review workbench v3")
    parser.add_argument("--template", default=str(TEMPLATE_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    summary = build_workbench(template_path=Path(args.template), out_dir=Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
