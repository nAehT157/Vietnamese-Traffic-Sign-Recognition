"""Stage 3.5 P1 small-sign funnel stats by GT size bin (<8, 8-<12, 12-<20, 20-<30, >=30 px).

Runs val_fixed with debug=True (same A4 preset) and records, per GT size bin:
GT boxes, raw proposal matches (YOLO/fallback), proposal rejection stages
(size/NMS/colour/shape/classifier/context/other), and final matched codes
(TP/wrong/missed, verified TP/wrong, review).

Usage (GPU):
    VISION_DEVICE=0 CUDA_VISIBLE_DEVICES=0 .venv\\Scripts\\python.exe ^
        scripts/_impl/stage3_5_small_bins.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl import stage3_5_core as C  # noqa: E402

BINS = ["<8", "8-<12", "12-<20", "20-<30", ">=30"]


def bin_of_side(side: float) -> str:
    if side < 8:
        return "<8"
    if side < 12:
        return "8-<12"
    if side < 20:
        return "12-<20"
    if side < 30:
        return "20-<30"
    return ">=30"


def stage_of(status: str, reason: str) -> str:
    r = str(reason or "").lower()
    s = str(status or "").lower()
    if s == "dedup_dropped" or any(t in r for t in ("covered_by", "overlaps_existing", "duplicate", "merge_", "nms")):
        return "nms"
    if any(t in r for t in ("too_small", "crop_too_small", "min_box", "min_side", "size", "tiny")):
        return "size"
    if any(t in r for t in ("color", "colour")):
        return "color"
    if any(t in r for t in ("structure", "shape", "red_ring", "triangle", "blue_disc")):
        return "shape"
    if any(t in r for t in ("classifier", "cls", "background", "matcher", "verifier", "low_conf", "confidence", "icon", "stop_", "warning_", "prohibitory_")):
        return "classifier"
    if any(t in r for t in ("outside", "context", "category", "edge", "plate", "guide", "touches")):
        return "context"
    return "other"


def is_verified(d: dict) -> bool:
    return bool(d.get("verified") is True and not d.get("needs_review") and not d.get("board"))


def is_review(d: dict) -> bool:
    return bool(d.get("board") or d.get("needs_review") or d.get("verified") is False)


def main() -> int:
    import cv2
    import numpy as np
    from app.services.vision_engine import TrafficSignVisionEngine

    manifest = C.load_json(C.STAGE / "sets_manifest.json")
    items = manifest["sets"]["val_fixed"]["items"]
    engine = TrafficSignVisionEngine(C.BACKEND / "models", C.PROJECT)
    params = C.load_a4_params(True)
    stats = {
        b: {
            "gt": 0,
            "yolo_raw_proposal_matched_gt": 0,
            "fallback_raw_proposal_matched_gt": 0,
            "any_raw_proposal_matched_gt": 0,
            "gt_with_all_raw_rejected": 0,
            "proposal_reject_stage_counts": Counter(),
            "proposal_reject_reason_counts": Counter(),
            "proposal_status_counts": Counter(),
            "final_matched_gt": 0,
            "final_tp": 0,
            "final_wrong": 0,
            "final_missed": 0,
            "verified_tp": 0,
            "verified_wrong": 0,
            "matched_review_boxes": 0,
        }
        for b in BINS
    }
    per_image = []
    for idx, item in enumerate(items, 1):
        raw = np.frombuffer((PROJECT / item["path"]).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        res = engine.process_frame(img, dict(params))
        gts = item.get("gt_labels") or []
        gboxes = [[float(v) for v in g["bbox_px"]] for g in gts]
        dets = res.get("detections") or []
        dbg = res.get("debug") or {}
        yolo_entries = list(dbg.get("yolo_proposals") or [])
        fb_entries = list(dbg.get("fallback_proposals") or [])
        # Raw yolo proposal boxes: status raw_proposal/dedup_dropped/accepted entries all
        # carry raw det_bbox; deduplicate identical boxes from entries.
        raw_yolo = []
        seen_y = set()
        for e in yolo_entries:
            box = e.get("det_bbox")
            if not box:
                continue
            key = tuple(int(v) for v in box)
            if key in seen_y:
                continue
            seen_y.add(key)
            raw_yolo.append((box, e))
        raw_fb = [(e.get("det_bbox"), e) for e in fb_entries if e.get("det_bbox")]
        all_props = [(box, e, "yolo") for box, e in raw_yolo] + [(box, e, "fallback") for box, e in raw_fb]
        # Proposal entries overlap/duplicate raw yolo entries; dedup entry identity:
        # raw yolo entries with status raw_proposal/dedup_dropped/accepted are one per raw box
        # except raw_proposal entries can duplicate accepted box (different box slightly).
        # For rejection stage stats we use entries whose status is 'rejected' or 'dedup_dropped'.
        for g, gb in zip(gts, gboxes):
            b = g.get("size_bin") or bin_of_side(min(gb[2] - gb[0], gb[3] - gb[1]))
            # normalize prior manifest bins (8-12 etc.) to new labels
            if b in ("8-12",):
                b = "8-<12"
            elif b == "12-20":
                b = "12-<20"
            elif b == "20-30":
                b = "20-<30"
            elif b == "30+":
                b = ">=30"
            s = stats[b]
            s["gt"] += 1
            matched_y = [e for box, e, src in all_props if src == "yolo" and C.iou(gb, box) >= 0.5]
            matched_f = [e for box, e, src in all_props if src == "fallback" and C.iou(gb, box) >= 0.5]
            if matched_y:
                s["yolo_raw_proposal_matched_gt"] += 1
            if matched_f:
                s["fallback_raw_proposal_matched_gt"] += 1
            if matched_y or matched_f:
                s["any_raw_proposal_matched_gt"] += 1
            # rejection stage counts for entries matched to this GT
            matched_entries = [(e, "yolo") for e in matched_y] + [(e, "fallback") for e in matched_f]
            for e, src in matched_entries:
                st = str(e.get("status") or "")
                s["proposal_status_counts"][f"{src}:{st}"] += 1
                if st in ("rejected", "dedup_dropped"):
                    reason = str(e.get("reject_reason") or "unknown")
                    s["proposal_reject_reason_counts"][f"{src}:{st}:{reason}"] += 1
                    s["proposal_reject_stage_counts"][stage_of(st, reason)] += 1
            # final matching one-to-one greedy on GT vs dets
            # evaluate per-image pairs outside loop below; do simple best per GT here
        pairs = C.greedy_pairs(gboxes, [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in dets], 0.5)
        pair_by_gt = {gi: di for gi, di in pairs}
        for gi, g in enumerate(gts):
            gb = gboxes[gi]
            b = g.get("size_bin") or bin_of_side(min(gb[2] - gb[0], gb[3] - gb[1]))
            if b == "8-12":
                b = "8-<12"
            elif b == "12-20":
                b = "12-<20"
            elif b == "20-30":
                b = "20-<30"
            elif b == "30+":
                b = ">=30"
            s = stats[b]
            di = pair_by_gt.get(gi)
            if di is None:
                s["final_missed"] += 1
                if s["any_raw_proposal_matched_gt"]:
                    pass
                continue
            d = dets[di]
            s["final_matched_gt"] += 1
            if d.get("code") == g["code"]:
                s["final_tp"] += 1
                if is_verified(d):
                    s["verified_tp"] += 1
            else:
                s["final_wrong"] += 1
                if is_verified(d):
                    s["verified_wrong"] += 1
            if is_review(d):
                s["matched_review_boxes"] += 1
        # count GT whose raw proposals all rejected / final missed although raw exists
        all_pairs = C.greedy_pairs(gboxes, [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in dets], 0.5)
        matched_gi = {gi for gi, _ in all_pairs}
        for gi, g in enumerate(gts):
            gb = gboxes[gi]
            b = g.get("size_bin") or bin_of_side(min(gb[2] - gb[0], gb[3] - gb[1]))
            if b == "8-12":
                b = "8-<12"
            elif b == "12-20":
                b = "12-<20"
            elif b == "20-30":
                b = "20-<30"
            elif b == "30+":
                b = ">=30"
            if gi in matched_gi:
                continue
            has_raw = any(C.iou(gb, box) >= 0.5 for box, e, src in all_props)
            if has_raw:
                stats[b]["gt_with_all_raw_rejected"] += 1
        if idx % 40 == 0:
            print(f"  [small_bins] {idx}/{len(items)}", flush=True)
    out = {
        "schema": "stage3_5.small_bins.v1",
        "params": params,
        "device": {"yolo": engine._yolo_device, "classifier": engine._cls_device},
        "note": "Proposal entries matched to GT by IoU>=0.5; rejected stage counts may include overlapping raw/fallback entries for the same GT. Size bins use GT box min side at image pixels.",
        "bins": {b: {**{k: v for k, v in s.items() if not isinstance(v, Counter)}, **{k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in s.items() if isinstance(v, Counter)}} for b, s in stats.items()},
    }
    C.write_json(C.STAGE / "small_bins_debug_summary.json", out)
    print(json.dumps(out["bins"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
