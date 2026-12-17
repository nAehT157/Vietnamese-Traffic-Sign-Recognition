"""Stage 3.5 shared helpers: A4 params, hashing, prediction compaction, metrics."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "preprocessing_output" / "stage3_5_c2_audit_fixes"
FIXTURES = STAGE / "fixtures"
BACKEND = PROJECT / "backend"
ASSETS_QCVN = BACKEND / "app" / "assets" / "qcvn"
ASSETS_VALUES = BACKEND / "app" / "assets" / "qcvn_values"
CLEAN = PROJECT / "preprocessing_output" / "clean_det_v3"
AUDIT = PROJECT / "preprocessing_output" / "codex_audit_20261217"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"

A4_PARAMS: dict[str, Any] = {
    "detector_mode": "yolo",
    "yolo_conf": 0.35,
    "yolo_iou": 0.45,
    "yolo_imgsz": 640,
    "agnostic_nms": True,
    "enable_bilateral": True,
    "bilateral_d": 5,
    "sigma_color": 40,
    "sigma_space": 40,
    "enable_clahe": True,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "noise_sigma": 0,
    "blur_kernel": 1,
    "brightness_shift": 0,
    "rotate_deg": 0,
    "fast_stream": False,
    "review_conf": 0.55,
    "enable_tiling": True,
    "enable_multiscale": True,
    "enable_fallback": True,
    "color_gate_mode": "graded",
    "keep_edge_clipped": True,
    "fallback_require_verifier": True,
    "code_override_mode": "yolo_only",
    "refiner_min_side": 48,
    "min_box_side": 8,
    "low_conf_cls_gate": True,
    "tiling_min_side": 800,
    "multiscale_conf": 0.25,
    "tile_conf": 0.25,
    "debug": False,
    "debug_images": False,
}


def load_a4_params(debug: bool = False) -> dict[str, Any]:
    """Use the exact A4 upload preset recorded by Stage 3.4 (and frontend defaults)."""
    src = PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests" / "full_test_A4.json"
    params = dict(A4_PARAMS)
    if src.is_file():
        saved = json.loads(src.read_text(encoding="utf-8"))
        cfg = ((saved.get("config") or {}).get("params") or {})
        for k, v in cfg.items():
            if k not in ("debug", "debug_images"):
                params[k] = v
    params["debug"] = bool(debug)
    params["debug_images"] = False
    return params


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compact_value_evidence(ev: Any) -> dict[str, Any]:
    if not isinstance(ev, dict):
        return {}
    keep = (
        "source", "confidence", "independent", "derived_from_code", "conflict",
        "missing", "value", "unit", "rejection_reasons", "code",
        "family_requires_value", "value_specific_code",
    )
    out = {k: ev.get(k) for k in keep if k in ev}
    votes = []
    for v in (ev.get("votes") or []):
        if not isinstance(v, dict):
            continue
        votes.append({
            k: v.get(k)
            for k in (
                "source", "value", "suffix", "confidence", "usable", "accepted",
                "reason", "raw_text", "normalized_value", "normalized_from_separator",
            )
            if k in v
        })
    out["votes"] = votes
    return out


def compact_det(det: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "code", "confidence", "bbox_px", "verified", "needs_review", "review_reason",
        "code_source", "source_engine", "classifier_score", "matcher_score",
        "value_text", "value", "value_unit", "value_source", "value_confidence",
        "value_confirmed", "value_conflict", "value_missing", "board",
        "has_template", "name_vi", "name_en", "action_vi", "detection_reason",
        "display_code", "display_name_vi", "value_display_state",
    )
    out = {k: det.get(k) for k in keys if k in det}
    out["value_evidence"] = compact_value_evidence(det.get("value_evidence"))
    return out


def board_summary(board: Any) -> dict[str, Any] | None:
    if not isinstance(board, dict):
        return None
    return {
        k: board.get(k)
        for k in ("bbox_px", "count", "rows", "cols", "missing_cells")
        if k in board
    }


def run_set_predictions(
    engine: Any,
    params: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    debug: bool = False,
    progress_every: int = 25,
) -> list[dict[str, Any]]:
    import cv2
    import numpy as np

    rows: list[dict[str, Any]] = []
    p = {**params, "debug": bool(debug), "debug_images": False}
    for idx, item in enumerate(items, 1):
        path = PROJECT / item["path"]
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None or not bgr.size:
            rows.append({
                "set": item["set"], "name": item["name"], "path": item["path"],
                "error": "unreadable_image", "detections": [], "ocr_calls": 0,
                "elapsed_ms": 0.0,
            })
            continue
        engine._ocr_calls = 0
        t0 = time.perf_counter()
        res = engine.process_frame(bgr, p)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ocr_calls = int(getattr(engine, "_ocr_calls", 0) or 0)
        h, w = bgr.shape[:2]
        row = {
            "set": item["set"],
            "name": item["name"],
            "path": item["path"],
            "width": int(w),
            "height": int(h),
            "elapsed_ms": elapsed_ms,
            "ocr_calls": ocr_calls,
            "detections": [compact_det(d) for d in (res.get("detections") or [])],
            "board": board_summary(res.get("board")),
            "fast_stream": bool(res.get("fast_stream", False)),
            "inference": {
                "status": (res.get("inference") or {}).get("status"),
                "errors": list((res.get("inference") or {}).get("errors") or []),
            },
        }
        rows.append(row)
        if progress_every and idx % progress_every == 0:
            print(f"  [{item['set']}] {idx}/{len(items)} {item['name']} det={len(row['detections'])} ocr={ocr_calls} {elapsed_ms}ms", flush=True)
    return rows


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_pairs(gt_boxes: list[list[float]], det_boxes: list[list[float]], thr: float = 0.5) -> list[tuple[int, int]]:
    cands = []
    for gi, g in enumerate(gt_boxes):
        for di, d in enumerate(det_boxes):
            s = iou(g, d)
            if s >= thr:
                cands.append((s, gi, di))
    cands.sort(key=lambda t: (-t[0], -t[1], -t[2]))
    used_g: set[int] = set()
    used_d: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _s, gi, di in cands:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        pairs.append((gi, di))
    return pairs


def is_review_det(d: dict[str, Any]) -> bool:
    return bool(d.get("board") or d.get("needs_review") or d.get("verified") is False)


def is_verified_det(d: dict[str, Any]) -> bool:
    return bool(d.get("verified") is True and not d.get("needs_review") and not d.get("board"))


def evaluate_labelled_rows(rows: list[dict[str, Any]], gt_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """One-to-one IoU>=0.5 metrics + verified subset + review rate + OCR/latency."""
    agg = {
        "images": 0, "gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0,
        "missed": 0, "spurious": 0,
        "verified_det": 0, "verified_tp": 0, "verified_wrong": 0,
        "verified_spurious": 0, "verified_matched": 0,
        "review_dets": 0, "board_dets": 0,
        "ocr_calls": 0, "elapsed_ms_sum": 0.0, "elapsed_ms_max": 0.0,
        "images_with_error": 0, "images_with_det": 0, "images_with_verified": 0,
    }
    errors = {"wrong": {}, "missed": {}, "spurious": {}, "verified_wrong": {}}
    for row in rows:
        name = row["name"]
        if name not in gt_by_name:
            continue
        gts = gt_by_name[name]
        dets = row.get("detections") or []
        agg["images"] += 1
        agg["gt"] += len(gts)
        agg["det"] += len(dets)
        agg["ocr_calls"] += int(row.get("ocr_calls") or 0)
        ms = float(row.get("elapsed_ms") or 0.0)
        agg["elapsed_ms_sum"] += ms
        agg["elapsed_ms_max"] = max(agg["elapsed_ms_max"], ms)
        if row.get("error") or (row.get("inference") or {}).get("errors"):
            agg["images_with_error"] += 1
        if dets:
            agg["images_with_det"] += 1
        if any(is_verified_det(d) for d in dets):
            agg["images_with_verified"] += 1
        for d in dets:
            if is_review_det(d):
                agg["review_dets"] += 1
            if d.get("board"):
                agg["board_dets"] += 1
        gt_boxes = [list(map(float, g["bbox_px"])) for g in gts]
        det_boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in dets]
        pairs = greedy_pairs(gt_boxes, det_boxes, 0.5)
        pair_by_gt = {gi: di for gi, di in pairs}
        matched_d = {di for _, di in pairs}
        agg["matched"] += len(pairs)
        for gi, g in enumerate(gts):
            di = pair_by_gt.get(gi)
            if di is None:
                agg["missed"] += 1
                key = g["code"]
                errors["missed"][key] = errors["missed"].get(key, 0) + 1
                continue
            d = dets[di]
            ok = str(d.get("code") or "") == str(g["code"])
            if ok:
                agg["tp"] += 1
            else:
                agg["wrong"] += 1
                key = f"{g['code']} > {d.get('code')}"
                errors["wrong"][key] = errors["wrong"].get(key, 0) + 1
        for di, d in enumerate(dets):
            if di in matched_d:
                continue
            agg["spurious"] += 1
            key = str(d.get("code") or "")
            errors["spurious"][key] = errors["spurious"].get(key, 0) + 1
        # Verified subset: pair verified detections only against the same GT.
        keep_v = {i for i, d in enumerate(dets) if is_verified_det(d)}
        pairs_v = [(gi, di) for gi, di in pairs if di in keep_v]
        pair_v_by_gt = {gi: di for gi, di in pairs_v}
        matched_v = {di for _, di in pairs_v}
        v_det = len(keep_v)
        v_tp = 0
        v_wrong = 0
        for gi, g in enumerate(gts):
            di = pair_v_by_gt.get(gi)
            if di is None:
                continue
            d = dets[di]
            if str(d.get("code") or "") == str(g["code"]):
                v_tp += 1
            else:
                v_wrong += 1
                key = f"{g['code']} > {d.get('code')}"
                errors["verified_wrong"][key] = errors["verified_wrong"].get(key, 0) + 1
        v_spurious = v_det - len(pairs_v)
        agg["verified_det"] += v_det
        agg["verified_matched"] += len(pairs_v)
        agg["verified_tp"] += v_tp
        agg["verified_wrong"] += v_wrong
        agg["verified_spurious"] += v_spurious
    det = agg["det"]
    gt = agg["gt"]
    v_det = agg["verified_det"]
    v_den = agg["verified_tp"] + agg["verified_wrong"] + agg["verified_spurious"]
    den = agg["tp"] + agg["wrong"] + agg["spurious"]
    agg["review_rate"] = round(agg["review_dets"] / det, 4) if det else 0.0
    agg["precision"] = round(agg["tp"] / den, 4) if den else 0.0
    agg["detection_recall"] = round((agg["matched"]) / gt, 4) if gt else 0.0
    agg["end_to_end_recall"] = round(agg["tp"] / gt, 4) if gt else 0.0
    agg["verified_precision"] = round(agg["verified_tp"] / v_den, 4) if v_den else 0.0
    agg["verified_recall"] = round(agg["verified_tp"] / gt, 4) if gt else 0.0
    agg["ms_per_image"] = round(agg["elapsed_ms_sum"] / max(1, agg["images"]), 2)
    agg["ocr_calls_per_image"] = round(agg["ocr_calls"] / max(1, agg["images"]), 3)
    agg["errors_top"] = {
        k: sorted(v.items(), key=lambda kv: -kv[1])[:20] for k, v in errors.items()
    }
    return agg


def summarize_rows(rows: list[dict[str, Any]], label_map: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Per-set summary for all sets, with labelled metrics when label_map is provided."""
    by_set: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_set.setdefault(str(r.get("set")), []).append(r)
    out: dict[str, Any] = {}
    for set_name, srows in sorted(by_set.items()):
        dets = sum(len(r.get("detections") or []) for r in srows)
        verified = sum(1 for r in srows for d in (r.get("detections") or []) if is_verified_det(d))
        review = sum(1 for r in srows for d in (r.get("detections") or []) if is_review_det(d))
        board = sum(1 for r in srows for d in (r.get("detections") or []) if d.get("board"))
        ocr_calls = sum(int(r.get("ocr_calls") or 0) for r in srows)
        ms = sum(float(r.get("elapsed_ms") or 0.0) for r in srows)
        codes: dict[str, int] = {}
        reviews: dict[str, int] = {}
        for r in srows:
            for d in (r.get("detections") or []):
                code = str(d.get("code") or "")
                codes[code] = codes.get(code, 0) + 1
                if is_review_det(d):
                    why = str(d.get("review_reason") or ("board" if d.get("board") else "review"))
                    reviews[why] = reviews.get(why, 0) + 1
        entry = {
            "images": len(srows),
            "detections": dets,
            "verified": verified,
            "review": review,
            "board_detections": board,
            "review_rate": round(review / dets, 4) if dets else 0.0,
            "images_with_detections": sum(1 for r in srows if r.get("detections")),
            "ocr_calls_total": ocr_calls,
            "ocr_calls_per_image": round(ocr_calls / max(1, len(srows)), 3),
            "ms_per_image": round(ms / max(1, len(srows)), 2),
            "max_ms": round(max((float(r.get("elapsed_ms") or 0.0) for r in srows), default=0.0), 2),
            "codes": dict(sorted(codes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "review_reasons": dict(sorted(reviews.items(), key=lambda kv: (-kv[1], kv[0]))),
            "errors": [
                {"name": r["name"], "error": r.get("error"), "inference": r.get("inference")}
                for r in srows if r.get("error") or ((r.get("inference") or {}).get("errors"))
            ],
        }
        if label_map is not None:
            sub = {r["name"]: label_map[r["name"]] for r in srows if r["name"] in label_map}
            if sub:
                entry["labelled"] = evaluate_labelled_rows(srows, sub)
        out[set_name] = entry
    return out
