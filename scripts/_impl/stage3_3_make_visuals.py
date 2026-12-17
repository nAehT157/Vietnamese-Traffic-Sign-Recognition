"""Stage 3.3 — build B0 vs winner visual side-by-side grids for dense web images.

Reads the quick A/B JSONs (ab_quick/B0.json and ab_quick/<winner>.json) and
writes annotated before/after grids into web_ab_visuals/ for at least 6 dense
real_eval web/news images (all 8 dense-focus images by default).

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/stage3_3_make_visuals.py ^
        --winner A2 --quick-dir preprocessing_output/stage3_3_c2_recall_tiling/ab_quick ^
        --out-dir preprocessing_output/stage3_3_c2_recall_tiling/web_ab_visuals
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.eval_clean_holdout_fix05 import load_bgr  # noqa: E402
from scripts._impl.eval_stage3_3_c2_recall_tiling import DENSE_FOCUS_NAMES  # noqa: E402
from scripts._impl.real_eval_common import box_iou  # noqa: E402

REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
STAGE = PROJECT / "preprocessing_output" / "stage3_3_c2_recall_tiling"


def _shorten(name: str, limit: int = 56) -> str:
    if len(name) <= limit:
        return name
    return name[: limit - 3] + "..."


def _iou(a: list[float], b: list[float]) -> float:
    return float(box_iou([float(v) for v in a], [float(v) for v in b]))


def _working_frame_size(width: int, height: int, max_side: int = 1280) -> tuple[int, int]:
    """Mirror process_frame max_side resize: bbox_px lives in the working frame."""
    if max(width, height) > max_side:
        scale = float(max_side) / float(max(width, height))
        return int(round(width * scale)), int(round(height * scale))
    return int(width), int(height)


def _scale_dets_to_original(
    dets: list[dict[str, Any]], orig_w: int, orig_h: int
) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    work_w, work_h = _working_frame_size(orig_w, orig_h)
    sx = float(orig_w) / float(max(1, work_w))
    sy = float(orig_h) / float(max(1, work_h))
    if abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9:
        return [dict(d) for d in dets], (work_w, work_h)
    out: list[dict[str, Any]] = []
    for d in dets:
        nd = dict(d)
        box = d.get("bbox_px")
        if box and len(box) == 4:
            nd["bbox_px"] = [
                round(float(box[0]) * sx, 2), round(float(box[1]) * sy, 2),
                round(float(box[2]) * sx, 2), round(float(box[3]) * sy, 2),
            ]
        out.append(nd)
    return out, (work_w, work_h)


def _new_vs_baseline(
    winner_dets: list[dict[str, Any]],
    baseline_dets: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    added: list[dict[str, Any]] = []
    for d in winner_dets:
        bbox = list(d.get("bbox_px") or [0, 0, 0, 0])
        if not any(_iou(bbox, list(b.get("bbox_px") or [0, 0, 0, 0])) >= 0.5 for b in baseline_dets):
            added.append(d)
    removed: list[dict[str, Any]] = []
    for b in baseline_dets:
        bbox = list(b.get("bbox_px") or [0, 0, 0, 0])
        if not any(_iou(bbox, list(d.get("bbox_px") or [0, 0, 0, 0])) >= 0.5 for d in winner_dets):
            removed.append(b)
    return added, removed


def _annotate(
    img: np.ndarray,
    detections: list[dict[str, Any]],
    header_left: str,
    header_right: str,
    panel_w: int,
    panel_h: int,
    header_h: int = 46,
) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(panel_w / max(1, w), panel_h / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    panel = np.full((header_h + panel_h, panel_w, 3), 248, np.uint8)
    ox = (panel_w - nw) // 2
    oy = header_h + (panel_h - nh) // 2
    panel[oy:oy + nh, ox:ox + nw] = resized
    cv2.rectangle(panel, (0, 0), (panel_w - 1, header_h - 1), (235, 238, 242), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, header_left, (10, 30), font, 0.62, (20, 30, 40), 1, cv2.LINE_AA)
    cv2.putText(panel, header_right, (panel_w - 360, 30), font, 0.62, (20, 30, 40), 1, cv2.LINE_AA)
    thickness = max(1, int(round(min(panel_w, panel_h) / 360)))
    font_scale = max(0.38, min(0.75, min(panel_w, panel_h) / 1100.0))
    for d in detections:
        box = d.get("bbox_px")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        X1 = int(round(ox + x1 * scale))
        Y1 = int(round(oy + y1 * scale))
        X2 = int(round(ox + x2 * scale))
        Y2 = int(round(oy + y2 * scale))
        X1, X2 = sorted((max(0, min(panel_w - 1, X1)), max(0, min(panel_w - 1, X2))))
        Y1, Y2 = sorted((max(header_h, min(header_h + panel_h - 1, Y1)), max(header_h, min(header_h + panel_h - 1, Y2))))
        verified = bool(d.get("verified")) and not bool(d.get("needs_review"))
        color = (20, 165, 40) if verified else (0, 125, 255)  # RGB-ish in BGR: green / orange
        cv2.rectangle(panel, (X1, Y1), (X2, Y2), color, thickness, cv2.LINE_AA)
        tag = f"{d.get('code', '?')} {float(d.get('conf', d.get('confidence', 0.0)) or 0.0):.2f} {'V' if verified else 'R'}"
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 1)
        ty = Y1 - 3 if Y1 - th - 5 >= header_h else min(Y1 + th + 4, header_h + panel_h - 2)
        tx = max(1, min(panel_w - tw - 2, X1))
        cv2.rectangle(panel, (tx - 1, ty - th - 2), (tx + tw + 1, ty + 2), (255, 255, 255), -1)
        cv2.putText(panel, tag, (tx, ty), font, font_scale, color, 1, cv2.LINE_AA)
    return panel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="B0")
    parser.add_argument("--winner", default="A2")
    parser.add_argument("--quick-dir", default=str(STAGE / "ab_quick"))
    parser.add_argument("--out-dir", default=str(STAGE / "web_ab_visuals"))
    parser.add_argument("--panel-width", type=int, default=1000)
    parser.add_argument("--panel-height", type=int, default=620)
    args = parser.parse_args(argv)

    quick_dir = Path(args.quick_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_payload = json.loads((quick_dir / f"{args.baseline}.json").read_text(encoding="utf-8"))
    win_payload = json.loads((quick_dir / f"{args.winner}.json").read_text(encoding="utf-8"))
    base_rows = {r["image"]: r for r in base_payload["real_eval_images"]["images"]}
    win_rows = {r["image"]: r for r in win_payload["real_eval_images"]["images"]}

    ordered = [r["image"] for r in win_payload["real_eval_images"]["images"] if r.get("dense_focus")]
    for name in sorted(DENSE_FOCUS_NAMES):
        if name not in ordered and name in win_rows:
            ordered.append(name)
    # Ensure at least 6 images; add largest-detection images if needed.
    if len(ordered) < 6:
        rest = sorted(
            (r for r in win_payload["real_eval_images"]["images"] if r["image"] not in ordered),
            key=lambda r: (-int(r.get("detections_count", 0)), r["image"]),
        )
        ordered.extend(r["image"] for r in rest[: 6 - len(ordered)])

    visual_rows: list[dict[str, Any]] = []
    panels_for_sheets: list[np.ndarray] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, name in enumerate(ordered, 1):
        img_path = REAL_IMAGES / name
        if not img_path.is_file():
            print(f"[skip] missing image {img_path}", flush=True)
            continue
        img = load_bgr(img_path)
        b_row = base_rows.get(name, {"detections": [], "detections_count": 0, "verified_count": 0})
        w_row = win_rows.get(name, {"detections": [], "detections_count": 0, "verified_count": 0})
        orig_w, orig_h = int(img.shape[1]), int(img.shape[0])
        b_dets_work = list(b_row.get("detections") or [])
        w_dets_work = list(w_row.get("detections") or [])
        added, removed = _new_vs_baseline(w_dets_work, b_dets_work)
        b_dets, work_size = _scale_dets_to_original(b_dets_work, orig_w, orig_h)
        w_dets, _ = _scale_dets_to_original(w_dets_work, orig_w, orig_h)
        added, _ = _scale_dets_to_original(added, orig_w, orig_h)
        removed, _ = _scale_dets_to_original(removed, orig_w, orig_h)
        left = _annotate(
            img, b_dets,
            f"{args.baseline} | det={len(b_dets)} ver={int(b_row.get('verified_count', 0))}",
            _shorten(name),
            args.panel_width, args.panel_height,
        )
        right = _annotate(
            img, w_dets,
            f"{args.winner} | det={len(w_dets)} ver={int(w_row.get('verified_count', 0))}",
            f"new={len(added)} removed={len(removed)}",
            args.panel_width, args.panel_height,
        )
        grid = np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:70]
        out_file = out_dir / f"{idx:02d}_{safe}__{args.baseline}_vs_{args.winner}.jpg"
        cv2.imwrite(str(out_file), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        # Header strip with image name for contact-sheet readability.
        strip = np.full((34, grid.shape[1], 3), 255, np.uint8)
        cv2.putText(
            strip,
            f"#{idx:02d} {_shorten(name, 110)}  |  {args.baseline}: {len(b_dets)} det  ->  {args.winner}: {len(w_dets)} det",
            (10, 24), font, 0.65, (20, 20, 20), 1, cv2.LINE_AA,
        )
        panels_for_sheets.append(np.vstack([strip, grid]))
        visual_rows.append({
            "index": idx,
            "image": name,
            "out_file": str(out_file.relative_to(PROJECT)).replace("\\", "/"),
            "original_size_wh": [orig_w, orig_h],
            "working_frame_size_wh": [work_size[0], work_size[1]],
            "coordinates": "original_image_px",
            "baseline_detections": len(b_dets),
            "winner_detections": len(w_dets),
            "baseline_verified": int(b_row.get("verified_count", 0)),
            "winner_verified": int(w_row.get("verified_count", 0)),
            "added_box_count": len(added),
            "removed_box_count": len(removed),
            "added_boxes": [
                {
                    "code": d.get("code"),
                    "conf": d.get("conf"),
                    "verified": bool(d.get("verified")),
                    "needs_review": bool(d.get("needs_review")),
                    "bbox_px": d.get("bbox_px"),
                    "source": d.get("source"),
                    "code_source": d.get("code_source"),
                }
                for d in added
            ],
            "removed_boxes": [
                {
                    "code": d.get("code"),
                    "conf": d.get("conf"),
                    "verified": bool(d.get("verified")),
                    "needs_review": bool(d.get("needs_review")),
                    "bbox_px": d.get("bbox_px"),
                }
                for d in removed
            ],
            "baseline_boxes": [
                {"code": d.get("code"), "conf": d.get("conf"), "verified": bool(d.get("verified")),
                 "bbox_px": d.get("bbox_px")}
                for d in b_dets
            ],
            "winner_boxes": [
                {"code": d.get("code"), "conf": d.get("conf"), "verified": bool(d.get("verified")),
                 "needs_review": bool(d.get("needs_review")), "bbox_px": d.get("bbox_px"),
                 "source": d.get("source"), "code_source": d.get("code_source")}
                for d in w_dets
            ],
        })
        print(
            f"[{idx}/{len(ordered)}] {name}: B0={len(b_dets)} -> {args.winner}={len(w_dets)} "
            f"(new={len(added)} removed={len(removed)}) -> {out_file.name}",
            flush=True,
        )

    # Contact sheets: 2 images per sheet (each row is a full side-by-side grid).
    sheets: list[str] = []
    for sheet_idx in range(0, len(panels_for_sheets), 2):
        chunk = panels_for_sheets[sheet_idx:sheet_idx + 2]
        if len(chunk) == 1:
            sheet = chunk[0]
        else:
            sheet = np.vstack([
                chunk[0],
                np.full((10, chunk[0].shape[1], 3), 255, np.uint8),
                chunk[1],
            ])
        sheet_path = out_dir / f"web_ab_grid_{sheet_idx // 2 + 1}_{args.baseline}_vs_{args.winner}.jpg"
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        sheets.append(str(sheet_path.relative_to(PROJECT)).replace("\\", "/"))
        print(f"[sheet] {sheet_path}", flush=True)

    manifest = {
        "schema": "stage3_3.c2-recall-tiling.web-ab-visuals.v1",
        "baseline": args.baseline,
        "winner": args.winner,
        "image_count": len(visual_rows),
        "contact_sheets": sheets,
        "images": visual_rows,
    }
    manifest_path = out_dir / "visuals_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[done] {manifest_path} images={len(visual_rows)} sheets={len(sheets)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
