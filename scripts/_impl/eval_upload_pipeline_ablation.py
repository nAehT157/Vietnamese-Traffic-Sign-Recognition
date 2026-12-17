"""Stage-by-stage evaluation of the real upload pipeline (official82).

This is the ablation/provenance tool for `docs/UPLOAD_PIPELINE_ABLATION.md`.
It keeps the production preset (YOLO conf 0.45, NMS IoU 0.45, agnostic NMS,
tiling/multiscale, QCVN257 classifier, fallback) and traces every proposal
through the pipeline using the engine's debug payload.  No dataset files are
written or changed.

Stage order
-----------
S0  raw YOLO base pass (before local filters)
S1  raw YOLO base + multiscale + tile (union, duplicates collapsed)
S2  after min-side >= 20 px
S3  after aspect 0.22..4.5
S4  after dropping non-sign YOLO classes
S5  after uncovered-proposal merge + IoU/containment dedup
S6  after crop/structure check
S7  after QCVN257 classifier + verifier code assignment (pre colour gate)
S8  after colour/geometry gate
S9  after QCVN fallback additions
S10 after final merge

Matching is one-to-one over the whole image at IoU 0.5 before GT boxes are
split into size bins (<12, 12-<20, 20-<30, >=30 px short side).

Usage:
    VISION_DEVICE=cpu python scripts/_impl/eval_upload_pipeline_ablation.py ^
        --split val --out-json preprocessing_output/upload_ablation_val_baseline.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

os.environ.setdefault("VISION_DEVICE", "cpu")

_threads = int(os.environ.get("EVAL_TORCH_THREADS", "0") or 0)
if _threads > 0:
    try:
        import torch  # type: ignore

        torch.set_num_threads(_threads)
    except Exception:
        pass
    cv2.setNumThreads(_threads)

from app.core.config import MODELS_DIR  # noqa: E402
from app.domain.sign_registry import resolve_class, resolve_yolo_label  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for, _resolve_entries  # noqa: E402
from scripts._impl.fix06_eval_context import build_eval_context  # noqa: E402
from scripts._impl.real_eval_common import (  # noqa: E402
    NON_SIGN_MODEL_CLASS_IDS,
    box_iou,
    greedy_match,
    missing_gt_ids_warning,
)

FOCUS_NAMES = ("0388.jpg", "0389.jpg", "0390.jpg", "0391.jpg", "0395.jpg", "0617.jpg")
BIN_EDGES = (12.0, 20.0, 30.0)
BIN_LABELS = ("<12", "12-<20", "20-<30", ">=30")
STAGE_ORDER = (
    "S0_yolo_base_raw",
    "S1_yolo_base_ms_tile_raw",
    "S2_after_min_side",
    "S3_after_aspect",
    "S4_after_non_sign_label",
    "S5_after_proposal_merge",
    "S6_after_structure",
    "S7_after_classifier",
    "S8_after_color_gate",
    "S9_after_fallback",
    "S10_final_merged",
)
STAGE_TITLES = {
    "S0_yolo_base_raw": "YOLO thô (base)",
    "S1_yolo_base_ms_tile_raw": "YOLO thô + multiscale/tile",
    "S2_after_min_side": "Sau lọc cạnh ngắn >=20 px",
    "S3_after_aspect": "Sau lọc tỉ lệ",
    "S4_after_non_sign_label": "Sau loại lớp ngoài phạm vi",
    "S5_after_proposal_merge": "Sau gộp multiscale/tile + dedup",
    "S6_after_structure": "Sau kiểm tra cấu trúc crop",
    "S7_after_classifier": "Sau classifier/verifier (trước cổng màu)",
    "S8_after_color_gate": "Sau cổng màu/hình học",
    "S9_after_fallback": "Sau fallback QCVN",
    "S10_final_merged": "Sau merge cuối",
}
UPLOAD_PARAMS = {
    "detector_mode": "yolo",
    "yolo_conf": 0.45,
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
    # Kept explicit so the historical Stage 3.2 UPLOAD_PARAMS preset and the
    # archive_c0_serving regression fixture stay bit-for-bit on the legacy
    # 0.45 operating point after Stage 3.3 enabled its default gate for C2.
    "low_conf_cls_gate": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else PROJECT / path


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def gt_for(image: Path, names: list[str]) -> dict:
    size = _image_size(image)
    if size is None:
        return {"boxes": [], "codes": [], "ids": [], "sizes": [], "size_px": None}
    raw, _errors = _valid_boxes(_label_for(image), size)
    boxes: list[list[float]] = []
    codes: list[str] = []
    ids: list[int] = []
    sizes: list[float] = []
    for cid, vals in raw:
        try:
            cx, cy, bw, bh = (float(v) for v in vals)
        except ValueError:
            continue
        box = [
            (cx - bw / 2) * size[0],
            (cy - bh / 2) * size[1],
            (cx + bw / 2) * size[0],
            (cy + bh / 2) * size[1],
        ]
        boxes.append(box)
        name = names[cid] if 0 <= cid < len(names) else f"class {cid}"
        meta = resolve_class(name, cid)
        codes.append(str(meta.get("code") or f"CLS-{cid:02d}"))
        ids.append(int(meta.get("model_class_id", cid)))
        sizes.append(float(min(box[2] - box[0], box[3] - box[1])))
    return {"boxes": boxes, "codes": codes, "ids": ids, "sizes": sizes, "size_px": size}


def _bin_index(size: float) -> int:
    if size < BIN_EDGES[0]:
        return 0
    if size < BIN_EDGES[1]:
        return 1
    if size < BIN_EDGES[2]:
        return 2
    return 3


def _entry_code(entry: dict, key: str) -> str | None:
    if key != "label":
        value = entry.get(key)
        if value:
            return str(value)
    label = entry.get("label")
    if label:
        meta = resolve_yolo_label(str(label))
        if meta:
            return str(meta["code"])
    return None


def _dedupe_items(items: list[dict], code_key: str = "label", iou_thr: float = 0.75) -> list[dict]:
    """Collapse duplicate boxes produced by base/multiscale/tile passes.

    Matching is one-to-one, but duplicate proposals would inflate the spurious
    count and hide the real stage behaviour.  Keep the highest-confidence box.
    """
    ordered = sorted(
        items,
        key=lambda e: float(e.get("yolo_conf") or e.get("confidence") or 0.0),
        reverse=True,
    )
    kept: list[dict] = []
    for entry in ordered:
        bbox = entry.get("det_bbox")
        if not bbox or len(bbox) != 4:
            continue
        area = max(1.0, float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
        duplicate = False
        for other in kept:
            obox = other["det_bbox"]
            o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
            inter = max(0.0, min(bbox[2], obox[2]) - max(bbox[0], obox[0])) * max(
                0.0, min(bbox[3], obox[3]) - max(bbox[1], obox[1])
            )
            if box_iou(bbox, obox) >= iou_thr or inter / max(1.0, min(area, o_area)) >= 0.90:
                duplicate = True
                break
        if not duplicate:
            kept.append(entry)
    out: list[dict] = []
    for entry in kept:
        out.append({
            "bbox": [float(v) for v in entry["det_bbox"]],
            "code": _entry_code(entry, code_key),
            "entry": entry,
        })
    return out


def _status_vector(gt: dict, props: list[dict]) -> list[int]:
    """0 = no box, 1 = box but wrong code, 2 = correct code."""
    boxes = [p["bbox"] for p in props]
    codes = [p.get("code") for p in props]
    pairs = greedy_match(gt["boxes"], boxes, iou_thr=0.5)
    status = [0] * len(gt["boxes"])
    for gi, di in pairs:
        status[gi] = 2 if codes[di] == gt["codes"][gi] else 1
    matched_det = {di for _, di in pairs}
    return status, matched_det, pairs


def _stage_summary(gt: dict, props: list[dict], stage: str) -> dict:
    status, matched_det, pairs = _status_vector(gt, props)
    matched_codes = [None] * len(gt["boxes"])
    for gi, di in pairs:
        matched_codes[gi] = props[di].get("code")
    tp = sum(1 for gi, di in pairs if gt["codes"][gi] == props[di].get("code"))
    wrong = len(pairs) - tp
    n_gt = len(gt["boxes"])
    n_det = len(props)
    bins = {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}
    for gi, size in enumerate(gt["sizes"]):
        bin_label = BIN_LABELS[_bin_index(size)]
        bins[bin_label]["gt"] += 1
        if status[gi] == 0:
            bins[bin_label]["missed"] += 1
        else:
            bins[bin_label]["matched"] += 1
            if status[gi] == 2:
                bins[bin_label]["tp"] += 1
            else:
                bins[bin_label]["wrong"] += 1
    return {
        "stage": stage,
        "gt": n_gt,
        "det": n_det,
        "matched": len(pairs),
        "tp": tp,
        "wrong": wrong,
        "missed": n_gt - len(pairs),
        "spurious": n_det - len(pairs),
        "detection_recall": round(len(pairs) / n_gt, 4) if n_gt else None,
        "classification_acc": round(tp / len(pairs), 4) if pairs else None,
        "end_to_end_recall": round(tp / n_gt, 4) if n_gt else None,
        "precision": round(tp / n_det, 4) if n_det else None,
        "bins": bins,
        "status": status,
        "matched_codes": matched_codes,
        "_detected": sorted(matched_det),
    }


def classifier_diag_from_entry(entry: dict) -> dict:
    """Return the classifier state actually passed to the gate; never turns null into model failure."""
    diag = entry.get("classifier_diag")
    if isinstance(diag, dict):
        gate = dict(diag.get("gate") or {})
        return {
            "raw": dict(diag.get("raw") or {}),
            "seg": dict(diag.get("seg") or {}),
            "branch": diag.get("branch"),
            "branch_before_background": diag.get("branch_before_background"),
            "branch_reason": diag.get("branch_reason"),
            "raw_ran": bool(diag.get("raw_ran")),
            "seg_ran": bool(diag.get("seg_ran")),
            "dropped_background": bool(diag.get("dropped_background")),
            "background_rejected": bool(diag.get("background_rejected")),
            "gate": gate,
        }
    raw_cls = entry.get("raw_cls")
    seg_cls = entry.get("seg_cls")

    def legacy(res: dict | None, key: str, ran: bool) -> dict:
        if res is None:
            return {
                "present": False, "ran": ran, "status": "missing" if ran else "not_run",
                "missing_reason": "no_result" if ran else "classifier_diag_absent",
                "code": None, "score": None, "margin": None, "is_background": False,
            }
        code = str(res.get("code") or "")
        return {
            "present": True, "ran": True,
            "status": "background" if code.lower() == "background" else (
                "zero_score" if float(res.get("score", 0.0)) == 0.0 else "present"
            ),
            "missing_reason": "", "code": code,
            "score": round(float(res.get("score", 0.0)), 6),
            "margin": round(float(res.get("margin", 0.0)), 6),
            "is_background": code.lower() == "background",
        }

    raw = legacy(raw_cls, "raw_cls", "raw_cls" in entry)
    seg = legacy(seg_cls, "seg_cls", "seg_cls" in entry)
    return {
        "raw": raw,
        "seg": seg,
        "branch": "none",
        "branch_before_background": "none",
        "branch_reason": "classifier_diag_absent",
        "raw_ran": "raw_cls" in entry,
        "seg_ran": "seg_cls" in entry,
        "dropped_background": False,
        "background_rejected": False,
        "gate": {
            "present": False, "code": None, "score": None, "margin": None,
            "score_passed": None, "margin_passed": None,
            "is_background": False, "status": "missing",
            "missing_reason": "classifier_diag_absent",
        },
    }


def _prop_pid(prop: dict) -> int | None:
    entry = prop.get("entry") or {}
    pid = entry.get("proposal_id", entry.get("_proposal_id"))
    return int(pid) if isinstance(pid, int) else pid


def _det_pid(det: dict) -> int | None:
    pid = det.get("_proposal_id", det.get("proposal_id"))
    return int(pid) if isinstance(pid, int) else pid


def _match_stage(gt: dict, props: list[dict]) -> tuple[dict[int, dict], dict[int, dict]]:
    """One-to-one IoU>=0.5 matching returning lookups by proposal_id and GT index."""
    pairs = greedy_match(gt["boxes"], [p["bbox"] for p in props], iou_thr=0.5)
    by_pid: dict[int, dict] = {}
    by_gt: dict[int, dict] = {}
    matched_det = {di for _, di in pairs}
    for di, prop in enumerate(props):
        pid = _prop_pid(prop)
        entry = prop.get("entry") or {}
        code = str(prop.get("code") or "")
        rec = {
            "present": True, "matched": False, "result": "spurious",
            "gt_index": None, "gt_code": None, "code": code,
            "proposal_id": pid,
            "bbox": [round(float(v), 1) for v in prop.get("bbox", [])],
            "source_min_side": entry.get("source_min_side"),
            "tag": entry.get("tag"),
        }
        if di in matched_det:
            gi, pdi = next((g, d) for g, d in pairs if d == di)
            gt_code = gt["codes"][gi]
            rec.update({
                "matched": True, "gt_index": gi, "gt_code": gt_code,
                "result": "tp" if code == gt_code else "wrong",
            })
            by_gt[gi] = dict(rec)
        if pid is not None:
            by_pid[pid] = rec
    return by_pid, by_gt


def trace_image(
    gt: dict,
    stages: dict[str, list[dict]],
    entries: list[dict],
    detections: list[dict],
    image_name: str,
) -> dict:
    """Proposal- and GT-level trace; keeps S7/S8 1-1 IoU>=0.5 matching and gate-immediate state."""
    s7 = stages.get("S7_after_classifier", [])
    s8 = stages.get("S8_after_color_gate", [])
    s9 = stages.get("S9_after_fallback", [])
    s10 = stages.get("S10_final_merged", [])
    analysis_entries = [
        e for e in entries
        if e.get("source") in ("yolo", "fallback") and e.get("analysis")
    ]
    after_gate_props: list[dict] = []
    for entry in analysis_entries:
        ag = entry.get("after_color_gate") or {}
        if ag.get("passed"):
            code = str(ag.get("code") or entry.get("pre_gate_code") or entry.get("final_code") or "")
            bbox = entry.get("det_bbox")
            if code and bbox and len(bbox) == 4:
                after_gate_props.append({"bbox": [float(v) for v in bbox], "code": code, "entry": entry})

    final_props = _final_props(detections)
    stage_props = {
        "S7": s7,
        "after_gate": after_gate_props,
        "S8": s8,
        "S9": s9,
        "S10": s10,
    }
    lookups = {name: _match_stage(gt, props) for name, props in stage_props.items()}

    # Aggregate every profile entry by proposal_id: raw/dedup + analysis + merge.
    by_pid: dict[int, dict] = {}
    merge_by_pid: dict[int, dict] = {}
    for entry in entries:
        pid = entry.get("proposal_id")
        if pid is None:
            continue
        source = str(entry.get("source") or "")
        if source == "merge":
            merge_by_pid[int(pid)] = {
                "status": entry.get("status"),
                "reason": entry.get("reject_reason"),
                "bbox": entry.get("det_bbox"),
                "final_code": entry.get("final_code"),
                "confidence": entry.get("confidence"),
            }
            continue
        if isinstance(pid, str):
            try:
                pid = int(pid)
            except ValueError:
                pass
        rec = by_pid.setdefault(int(pid) if isinstance(pid, int) else pid, {
            "image": image_name,
            "proposal_id": pid,
            "source": source or entry.get("source"),
            "analysis": False,
            "raw_profile": None,
            "merge_dropped": None,
        })
        for field in (
            "tag", "det_bbox", "det_size_px", "det_frame_shape", "source_shape",
            "source_scale", "source_bbox_raw", "source_size_raw", "source_min_side",
            "touches_edge", "yolo_conf", "label", "yolo_code",
        ):
            value = entry.get(field)
            if field == "label":
                value = entry.get("yolo_label") or value
            if value is None:
                rec.setdefault(field, value)
            elif entry.get("analysis") or rec.get(field) is None:
                rec[field] = value
        if not entry.get("analysis"):
            rec["raw_profile"] = {
                "status": entry.get("status"),
                "reject_reason": entry.get("reject_reason"),
                "tag": entry.get("tag"),
                "label": entry.get("label"),
                "yolo_conf": entry.get("yolo_conf"),
                "det_bbox": entry.get("det_bbox"),
            }
            continue
        rec["analysis"] = True
        rec["status"] = entry.get("status")
        rec["reject_reason"] = entry.get("reject_reason")
        rec["pre_gate_code"] = entry.get("pre_gate_code")
        rec["final_code"] = entry.get("final_code")
        rec["bits"] = list(entry.get("bits") or [])
        rec["pre_gate_bits"] = list(entry.get("pre_gate_bits") or [])
        rec["classifier"] = classifier_diag_from_entry(entry)
        rec["after_color_gate"] = entry.get("after_color_gate")
        rec["color_gate"] = entry.get("color_gate")
        rec["face"] = entry.get("face")
        rec["padding_diag"] = entry.get("padding_diag")
        rec["crop_shape"] = entry.get("crop_shape")
        rec["crop_box"] = entry.get("crop_box")
        rec["confidence"] = entry.get("confidence")
        rec["verified"] = entry.get("verified")
        rec["needs_review"] = entry.get("needs_review")
        rec["review_reason"] = entry.get("review_reason")
        rec["code_source"] = entry.get("code_source")
        rec["label"] = entry.get("yolo_label") or entry.get("label") or rec.get("label")
        rec["yolo_code"] = entry.get("yolo_code") or rec.get("yolo_code")
        rec["yolo_conf"] = entry.get("yolo_conf") if entry.get("yolo_conf") is not None else rec.get("yolo_conf")

    final_by_pid: dict[int, dict] = {}
    for det in detections:
        pid = _det_pid(det)
        if pid is not None:
            final_by_pid[int(pid) if isinstance(pid, int) else pid] = det

    candidates = []
    for pid, rec in by_pid.items():
        merge_info = merge_by_pid.get(pid)
        rec["merge_dropped"] = merge_info
        rec["stages"] = {}
        for stage_name in ("S7", "after_gate", "S8", "S9", "S10"):
            stage = lookups[stage_name][0].get(pid)
            rec["stages"][stage_name] = dict(stage) if stage else {"present": False}
        final_det = final_by_pid.get(pid)
        if final_det is not None:
            rec["final_detection"] = {
                "code": final_det.get("code"),
                "bbox_px": final_det.get("bbox_px"),
                "confidence": final_det.get("confidence"),
                "verified": final_det.get("verified"),
                "needs_review": final_det.get("needs_review"),
                "review_reason": final_det.get("review_reason"),
                "detection_reason": final_det.get("detection_reason"),
                "source_engine": final_det.get("source_engine"),
                "code_source": final_det.get("code_source"),
            }
        else:
            rec["final_detection"] = None
        if rec.get("raw_profile") and not rec.get("analysis"):
            if rec["raw_profile"].get("status") == "dedup_dropped":
                rec["decision"] = "dedup_dropped"
            elif rec["raw_profile"].get("status") == "raw_proposal":
                rec["decision"] = "raw_proposal_without_analysis"
            else:
                rec["decision"] = str(rec["raw_profile"].get("status") or "raw_dropped")
        elif rec.get("analysis"):
            ag = rec.get("after_color_gate") or {}
            if rec.get("status") == "accepted":
                if final_det is not None:
                    rec["decision"] = "kept"
                elif merge_info is not None:
                    rec["decision"] = "merge_dropped"
                else:
                    rec["decision"] = "accepted_not_in_final"
            elif rec.get("status") == "rejected":
                if rec.get("reject_reason") == "color_gate_hopeless" or ag.get("passed") is False:
                    rec["decision"] = "rejected_color_gate"
                elif ag.get("passed") is True:
                    rec["decision"] = "rejected_after_color_gate"
                else:
                    rec["decision"] = "rejected_before_gate"
            else:
                rec["decision"] = str(rec.get("status") or "unknown")
        else:
            rec["decision"] = "unknown"
        candidates.append(rec)

    gt_records = []
    loss_records = []
    for gi, gt_code in enumerate(gt["codes"]):
        size = float(gt["sizes"][gi])
        states = {}
        for stage_name in ("S7", "after_gate", "S8", "S9", "S10"):
            st = lookups[stage_name][1].get(gi)
            states[stage_name] = (
                dict(st) if st else {
                    "present": False, "matched": False, "result": "missed",
                    "gt_index": gi, "gt_code": gt_code, "code": None, "proposal_id": None,
                }
            )
        entry7 = None
        if states["S7"].get("proposal_id") is not None:
            for prop in s7:
                if _prop_pid(prop) == states["S7"].get("proposal_id"):
                    entry7 = prop.get("entry") or {}
                    break
        ev = {
            "image": image_name,
            "gt_index": gi,
            "gt_id": gt["ids"][gi] if gi < len(gt["ids"]) else None,
            "gt_code": gt_code,
            "gt_size": round(size, 2),
            "size_bin": BIN_LABELS[_bin_index(size)],
            "states": states,
            "events": [],
            "loss_cause_s7_s8": None,
            "loss_cause_s8_final": None,
            "s7_source_min_side": states["S7"].get("source_min_side"),
        }
        s7_res = states["S7"]["result"]
        s8_res = states["S8"]["result"]
        final_res = states["S10"]["result"]
        if s7_res == "tp" and s8_res != "tp":
            gate = (entry7 or {}).get("color_gate") or {}
            ag = (entry7 or {}).get("after_color_gate") or {}
            if gate.get("accepted") is False or (entry7 or {}).get("reject_reason") == "color_gate_hopeless":
                cause = "color_gate_rejected"
            elif gate.get("accepted") is True or ag.get("passed") is True:
                if states["after_gate"]["result"] == "tp":
                    cause = (
                        "iou_rematch_or_dedupe_after_gate"
                        if s8_res == "missed" else "code_change_or_iou_rematch_at_s8"
                    )
                elif states["after_gate"]["result"] == "missed":
                    cause = "iou_rematch_at_color_gate"
                else:
                    cause = "code_change_at_color_gate"
            else:
                cause = "post_gate_or_rematch"
            ev["loss_cause_s7_s8"] = cause
            ev["events"].append({"transition": "S7->S8", "event": f"s7_tp_lost_by_s8:{cause}"})
        elif s7_res == "wrong" and s8_res != "wrong":
            ev["events"].append({
                "transition": "S7->S8",
                "event": "s7_wrong_lost_by_s8" if s8_res == "missed" else "s7_wrong_changed_by_s8",
            })
        elif s7_res == "missed" and s8_res != "missed":
            ev["events"].append({"transition": "S7->S8", "event": "s8_regained_box"})
        if s8_res == "tp" and final_res != "tp":
            matched_prop_pid = states["S8"].get("proposal_id")
            merge_info = merge_by_pid.get(matched_prop_pid) if matched_prop_pid is not None else None
            if final_res == "missed":
                cause = (
                    "merge_dropped:" + str(merge_info.get("reason"))
                    if merge_info else "post_s8_dropped_or_deduplicated"
                )
            else:
                cause = "code_changed_after_s8"
            ev["loss_cause_s8_final"] = cause
            ev["events"].append({"transition": "S8->S10", "event": f"s8_tp_lost_by_final:{cause}"})
        elif s8_res == "wrong" and final_res != "wrong":
            ev["events"].append({
                "transition": "S8->S10",
                "event": "s8_wrong_lost_or_changed_by_final",
            })
        gt_records.append(ev)

        if s7_res == "tp" and s8_res != "tp":
            entry = entry7 or {}
            gate = entry.get("color_gate") or {}
            ag = entry.get("after_color_gate") or {}
            cls_diag = classifier_diag_from_entry(entry)
            prop7 = next((p for p in s7 if _prop_pid(p) == states["S7"].get("proposal_id")), {})
            reason = str(entry.get("reject_reason") or "")
            if not reason:
                reason = ev["loss_cause_s7_s8"] or ""
            loss_records.append({
                "image": image_name,
                "gt_index": gi,
                "gt_id": gt["ids"][gi] if gi < len(gt["ids"]) else None,
                "gt_code": gt_code,
                "gt_size": round(size, 2),
                "size_bin": BIN_LABELS[_bin_index(size)],
                "s7_code": states["S7"].get("code"),
                "s7_proposal_id": states["S7"].get("proposal_id"),
                "s7_bbox": [round(float(v), 1) for v in prop7.get("bbox", [])],
                "s7_yolo_code": entry.get("yolo_code"),
                "s7_yolo_conf": entry.get("yolo_conf"),
                "s7_label": entry.get("yolo_label") or entry.get("label"),
                "s7_cls_score": cls_diag["gate"].get("score"),
                "s7_cls_score_passed": cls_diag["gate"].get("score_passed"),
                "s7_cls_margin": cls_diag["gate"].get("margin"),
                "s7_cls_code": cls_diag["gate"].get("code"),
                "s7_cls_branch": cls_diag.get("branch"),
                "s7_cls_status": cls_diag["gate"].get("status"),
                "classifier": cls_diag,
                "s7_bits": list(entry.get("pre_gate_bits") or entry.get("bits") or []),
                "s7_status": entry.get("status"),
                "gate_accepted": gate.get("accepted"),
                "gate_reason": gate.get("reason") or "",
                "gate_evidence": gate.get("evidence"),
                "after_color_gate": ag,
                "s8_present": states["S8"].get("matched", False),
                "s8_code": states["S8"].get("code"),
                "s8_result": s8_res,
                "loss_cause": ev["loss_cause_s7_s8"],
                "reject_reason": reason,
                "crop_shape": entry.get("crop_shape"),
                "source_min_side": entry.get("source_min_side"),
                "source_size_raw": entry.get("source_size_raw"),
                "det_size_px": entry.get("det_size_px"),
                "tag": entry.get("tag"),
                "touches_edge": entry.get("touches_edge"),
                "face_shape": (entry.get("face") or {}).get("shape"),
                "face_symbol": (entry.get("face") or {}).get("symbol"),
                "padding_diag": entry.get("padding_diag"),
            })
    return {
        "s7_s8_loss_records": loss_records,
        "gt_records": gt_records,
        "candidates": candidates,
    }


def _transition(prev: dict, nxt: dict) -> dict:
    lost = recovered = correct_to_wrong = wrong_to_correct = 0
    for a, b in zip(prev["status"], nxt["status"]):
        if a > 0 and b == 0:
            lost += 1
        elif a == 0 and b > 0:
            recovered += 1
        elif a == 2 and b == 1:
            correct_to_wrong += 1
        elif a == 1 and b == 2:
            wrong_to_correct += 1
    return {
        "from": prev["stage"],
        "to": nxt["stage"],
        "lost_box": lost,
        "recovered_box": recovered,
        "correct_to_wrong": correct_to_wrong,
        "wrong_to_correct": wrong_to_correct,
        "delta_matched": nxt["matched"] - prev["matched"],
        "delta_tp": nxt["tp"] - prev["tp"],
        "delta_spurious": nxt["spurious"] - prev["spurious"],
    }


def _aggregate_stage(rows: list[dict], stage: str) -> dict:
    bins = {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}
    gt = det = matched = tp = wrong = missed = spurious = 0
    for row in rows:
        s = row["stages"][stage]
        gt += s["gt"]
        det += s["det"]
        matched += s["matched"]
        tp += s["tp"]
        wrong += s["wrong"]
        missed += s["missed"]
        spurious += s["spurious"]
        for label in BIN_LABELS:
            for key in bins[label]:
                bins[label][key] += s["bins"][label][key]
    return {
        "stage": stage,
        "images": len(rows),
        "gt": gt,
        "det": det,
        "matched": matched,
        "tp": tp,
        "wrong": wrong,
        "missed": missed,
        "spurious": spurious,
        "detection_recall": round(matched / gt, 4) if gt else None,
        "classification_acc": round(tp / matched, 4) if matched else None,
        "end_to_end_recall": round(tp / gt, 4) if gt else None,
        "precision": round(tp / det, 4) if det else None,
        "bins": bins,
    }


def _evaluate_final(gt: dict, detections: list[dict]) -> dict:
    boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in detections]
    codes = [str(d.get("code") or "") for d in detections]
    pairs = greedy_match(gt["boxes"], boxes, iou_thr=0.5)
    pair_by_gt = {gi: di for gi, di in pairs}
    matched_det = {di for _, di in pairs}
    status = [0] * len(gt["boxes"])
    matched_codes = [None] * len(gt["boxes"])
    for gi, di in pairs:
        status[gi] = 2 if codes[di] == gt["codes"][gi] else 1
        matched_codes[gi] = codes[di]
    tp = sum(1 for gi, di in pairs if codes[di] == gt["codes"][gi])
    return {
        "gt": len(gt["boxes"]),
        "det": len(detections),
        "matched": len(pairs),
        "tp": tp,
        "wrong": len(pairs) - tp,
        "missed": len(gt["boxes"]) - len(pairs),
        "spurious": len(detections) - len(pairs),
        "detection_recall": round(len(pairs) / len(gt["boxes"]), 4) if gt["boxes"] else None,
        "classification_acc": round(tp / len(pairs), 4) if pairs else None,
        "end_to_end_recall": round(tp / len(gt["boxes"]), 4) if gt["boxes"] else None,
        "precision": round(tp / len(detections), 4) if detections else None,
        "status": status,
        "pairs": pairs,
        "matched_det": sorted(matched_det),
        "pair_by_gt": pair_by_gt,
        "matched_codes": matched_codes,
    }


def _evaluate_sign_only_row(gt: dict, detections: list[dict], final: dict) -> dict:
    """Build the per-image sign-only table from the all-GT 1-1 matching.

    ID 54/55 (real traffic lights) are dropped *after* the all-GT greedy match
    using ``gt["ids"]`` (model_class_id), never by filtering the shared label
    string ``W.209``.  A detection matched to an ignored light GT is ignored
    from the scored detection denominator too; ID 22 remains a real sign.
    """
    gt_ids = list(gt.get("ids") or gt.get("gt_ids") or [])
    n_gt_all = len(gt.get("boxes") or [])
    if len(gt_ids) != n_gt_all:
        warning = missing_gt_ids_warning([{
            "image": gt.get("image") or gt.get("name") or "?",
            "gt_ids": gt_ids if len(gt_ids) == n_gt_all else None,
        }])
        return {
            "available": False,
            "warning": warning or f"missing gt_ids: {len(gt_ids)} ids for {n_gt_all} boxes",
        }
    ignored_gt = {
        gi for gi, cid in enumerate(gt_ids)
        if int(cid) in NON_SIGN_MODEL_CLASS_IDS
    }
    if "pairs" in final:
        pairs_all = list(final.get("pairs") or [])
    else:
        det_boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in detections]
        pairs_all = greedy_match(gt.get("boxes") or [], det_boxes, iou_thr=0.5)
    pairs = [(gi, di) for gi, di in pairs_all if gi not in ignored_gt]
    ignored_matched_dets = {di for gi, di in pairs_all if gi in ignored_gt}
    pair_by_gt = {gi: di for gi, di in pairs}
    bins = {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}
    by_class: dict[str, dict[str, int]] = {}
    tp = wrong = 0
    for gi, code in enumerate(gt["codes"]):
        if gi in ignored_gt:
            continue
        size = float(gt["sizes"][gi])
        bin_label = BIN_LABELS[_bin_index(size)]
        bins[bin_label]["gt"] += 1
        entry = by_class.setdefault(
            str(code), {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0}
        )
        entry["gt"] += 1
        di = pair_by_gt.get(gi)
        if di is None:
            bins[bin_label]["missed"] += 1
            entry["missed"] += 1
            continue
        bins[bin_label]["matched"] += 1
        entry["matched"] += 1
        pred = str(detections[di].get("code") or "")
        if pred == str(code):
            tp += 1
            bins[bin_label]["tp"] += 1
            entry["tp"] += 1
        else:
            wrong += 1
            bins[bin_label]["wrong"] += 1
            entry["wrong"] += 1
    n_gt = n_gt_all - len(ignored_gt)
    scored_det = len(detections) - len(ignored_matched_dets)
    matched = len(pairs)
    summary = {
        "gt": n_gt,
        "det": scored_det,
        "matched": matched,
        "tp": tp,
        "wrong": wrong,
        "missed": n_gt - matched,
        "spurious": scored_det - matched,
        "ignored_gt_boxes": len(ignored_gt),
        "ignored_detections": len(ignored_matched_dets),
    }
    keep = {
        i for i, d in enumerate(detections)
        if bool(d.get("verified")) and not bool(d.get("needs_review"))
    }
    pairs_v_all = [(gi, di) for gi, di in pairs_all if di in keep]
    pairs_v = [(gi, di) for gi, di in pairs_v_all if gi not in ignored_gt]
    ignored_v = [di for gi, di in pairs_v_all if gi in ignored_gt]
    v_tp = sum(
        1 for gi, di in pairs_v
        if str(detections[di].get("code") or "") == str(gt["codes"][gi])
    )
    v_det = len(keep) - len(ignored_v)
    v_matched = len(pairs_v)
    verified = {
        "gt": n_gt,
        "det": v_det,
        "matched": v_matched,
        "tp": v_tp,
        "wrong": v_matched - v_tp,
        "missed": n_gt - v_matched,
        "spurious": v_det - v_matched,
    }
    return {
        "available": True,
        "ignored_gt_boxes": len(ignored_gt),
        "ignored_detections": len(ignored_matched_dets),
        "summary": summary,
        "verified": verified,
        "bins": bins,
        "by_class": [
            {"code": code, **vals}
            for code, vals in sorted(by_class.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
        ],
    }


def _aggregate_sign_only_rows(rows: list[dict]) -> tuple[dict, dict, dict]:
    """Aggregate per-row sign-only tables; explicitly warn if gt_ids is absent."""
    missing_gt_ids = [
        str(row.get("image") or "?")
        for row in rows
        if not (row.get("sign_only") or {}).get("available")
    ]
    warnings = []
    if missing_gt_ids:
        preview = ", ".join(missing_gt_ids[:5]) + ("…" if len(missing_gt_ids) > 5 else "")
        warnings.append(
            f"Thiếu gt_ids ở {len(missing_gt_ids)} ảnh ({preview}); bảng sign-only "
            "chỉ tổng hợp các ảnh có model_class_id và được đánh dấu incomplete. "
            "Không lọc theo chuỗi W.209."
        )
    totals = Counter()
    verified = Counter()
    bins = {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}
    by_class: dict[str, dict[str, int]] = {}
    valid_rows = 0
    for row in rows:
        table = row.get("sign_only") or {}
        if not table.get("available"):
            continue
        valid_rows += 1
        totals.update(table["summary"])
        verified.update(table["verified"])
        for label in BIN_LABELS:
            for key in bins[label]:
                bins[label][key] += int(table["bins"][label][key])
        for item in table["by_class"]:
            entry = by_class.setdefault(
                str(item["code"]), {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0}
            )
            for key in entry:
                entry[key] += int(item[key])
    n_gt = totals["gt"]
    n_det = totals["det"]
    summary = {
        "scope": "sign_only",
        "images": len(rows),
        "available": len(missing_gt_ids) == 0,
        "complete": len(missing_gt_ids) == 0,
        "ignored_model_class_ids": sorted(NON_SIGN_MODEL_CLASS_IDS),
        "ignored_gt_ids_rule": (
            "Bỏ GT ID 54/55 sau ghép 1-1 toàn ảnh theo model_class_id; giữ ID 22 "
            "(W.209 thật); detection khớp GT bị bỏ cũng không tính spurious."
        ),
        "warning": warnings[0] if warnings else "",
        "warnings": warnings,
        "missing_gt_ids_images": missing_gt_ids,
        **dict(totals),
        "detection_recall": round(totals["matched"] / n_gt, 4) if n_gt else None,
        "classification_acc": round(totals["tp"] / totals["matched"], 4) if totals["matched"] else None,
        "end_to_end_recall": round(totals["tp"] / n_gt, 4) if n_gt else None,
        "precision": round(totals["tp"] / n_det, 4) if n_det else None,
        "bins": bins,
        "by_class": [
            {"code": code, **vals}
            for code, vals in sorted(by_class.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
        ],
    }
    v_gt = verified["gt"]
    v_det = verified["det"]
    verified_summary = {
        "scope": "sign_only",
        "images": len(rows),
        "ignored_model_class_ids": sorted(NON_SIGN_MODEL_CLASS_IDS),
        **dict(verified),
        "detection_recall": round(verified["matched"] / v_gt, 4) if v_gt else None,
        "classification_acc": round(verified["tp"] / verified["matched"], 4) if verified["matched"] else None,
        "end_to_end_recall": round(verified["tp"] / v_gt, 4) if v_gt else None,
        "precision": round(verified["tp"] / v_det, 4) if v_det else None,
    }
    meta = {"rows_with_sign_only": valid_rows, "missing_gt_ids_images": missing_gt_ids}
    return summary, verified_summary, meta


def _build_stage_props(entries: list[dict]) -> dict[str, list[dict]]:
    yolo_pass = [
        e for e in entries
        if e.get("source") == "yolo" and not e.get("analysis")
    ]
    yolo_analysis = [
        e for e in entries
        if e.get("source") == "yolo" and e.get("analysis")
    ]
    fallback_analysis = [
        e for e in entries
        if e.get("source") == "fallback" and e.get("analysis")
    ]
    accepted_yolo = [
        e for e in yolo_analysis
        if e.get("status") == "accepted" and e.get("final_code")
    ]
    accepted_fallback = [
        e for e in fallback_analysis
        if e.get("status") == "accepted" and e.get("final_code")
    ]
    base_raw = [e for e in yolo_pass if e.get("tag") == "base"]
    stages: dict[str, list[dict]] = {}
    stages["S0_yolo_base_raw"] = _dedupe_items(base_raw)
    stages["S1_yolo_base_ms_tile_raw"] = _dedupe_items(yolo_pass)
    stages["S2_after_min_side"] = _dedupe_items([
        e for e in yolo_pass
        if e.get("reject_reason") != "box_too_small"
    ])
    stages["S3_after_aspect"] = _dedupe_items([
        e for e in yolo_pass
        if e.get("reject_reason") not in ("box_too_small", "aspect_out_of_range")
    ])
    stages["S4_after_non_sign_label"] = _dedupe_items([
        e for e in yolo_pass
        if e.get("reject_reason") not in ("box_too_small", "aspect_out_of_range", "non_sign_class")
    ])
    stages["S5_after_proposal_merge"] = _dedupe_items(yolo_analysis)
    stages["S6_after_structure"] = _dedupe_items([
        e for e in yolo_analysis
        if e.get("reject_reason") not in ("crop_too_small", "no_sign_structure")
    ])
    stages["S7_after_classifier"] = _dedupe_items([
        e for e in yolo_analysis
        if e.get("pre_gate_code")
    ], code_key="pre_gate_code")
    stages["S8_after_color_gate"] = _dedupe_items(accepted_yolo, code_key="final_code")
    stages["S9_after_fallback"] = _dedupe_items(
        accepted_yolo + accepted_fallback, code_key="final_code"
    )
    return stages


def _final_props(detections: list[dict]) -> list[dict]:
    return [
        {
            "bbox": [float(v) for v in (d.get("bbox_px") or [0, 0, 0, 0])],
            "code": str(d.get("code") or ""),
            "entry": d,
        }
        for d in detections
    ]


def _class_breakdown(gt: dict, final: dict) -> list[dict]:
    buckets: dict[str, dict] = defaultdict(lambda: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
    for gi, code in enumerate(gt["codes"]):
        row = buckets[code]
        row["gt"] += 1
        if gi not in final["pair_by_gt"]:
            row["missed"] += 1
        elif final["status"][gi] == 2:
            row["matched"] += 1
            row["tp"] += 1
        else:
            row["matched"] += 1
            row["wrong"] += 1
    return [
        {"code": code, **row,
         "e2e_recall": round(row["tp"] / row["gt"], 4) if row["gt"] else None}
        for code, row in sorted(buckets.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
    ]


def _detection_breakdown(detections: list[dict], final: dict, key: str) -> list[dict]:
    matched = set(final["matched_det"])
    tp_det = {
        di for gi, di in final["pairs"]
        if detections[di].get("code") == final.get("gt_codes", [None] * len(detections))[gi]
    }
    # pair_by_gt does not carry codes; rebuild TP det set explicitly.
    tp_det = {
        di for gi, di in final["pairs"]
        if detections[di].get("code") == final.get("gt_codes", [])[gi]
    }
    buckets: dict[str, dict] = defaultdict(lambda: {"det": 0, "matched": 0, "tp": 0, "spurious": 0})
    for di, det in enumerate(detections):
        name = str(det.get(key) or "")
        row = buckets[name]
        row["det"] += 1
        if di in matched:
            row["matched"] += 1
        else:
            row["spurious"] += 1
        if di in tp_det:
            row["tp"] += 1
    return [
        {"key": name, **row,
         "precision": round(row["tp"] / row["det"], 4) if row["det"] else None}
        for name, row in sorted(buckets.items(), key=lambda kv: (-kv[1]["det"], kv[0]))
    ]


def _rejection_counts(entries: list[dict]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for entry in entries:
        if entry.get("status") == "rejected" and entry.get("reject_reason"):
            counter[str(entry["reject_reason"])] += 1
        elif entry.get("status") == "dedup_dropped" and entry.get("reject_reason"):
            counter[f"dedup:{entry['reject_reason']}"] += 1
    return dict(counter.most_common())


def _manifest(images: list[Path], names: list[str]) -> dict:
    missing = [str(p.name) for p in images if not _label_for(p).is_file()]
    digest = hashlib.sha256()
    for path in sorted(images, key=lambda p: p.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\n")
    return {
        "image_count": len(images),
        "label_count": len(images) - len(missing),
        "missing_labels": len(missing),
        "missing_label_samples": missing[:10],
        "manifest_sha256": digest.hexdigest(),
    }


def _run_negatives(
    engine: TrafficSignVisionEngine,
    folder: Path,
    params: dict,
    limit: int = 0,
    seed: int = 42,
) -> dict:
    images = sorted(
        p for p in folder.glob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    )
    if limit > 0 and limit < len(images):
        import random
        images = sorted(random.Random(seed).sample(images, limit))
    per_image: list[dict] = []
    start = time.perf_counter()
    for image in images:
        bgr = load_bgr(image)
        result = engine.process_frame(bgr, params)
        dets = result.get("detections") or []
        per_image.append({
            "image": image.name,
            "detections": len(dets),
            "verified": sum(
                1 for d in dets if bool(d.get("verified")) and not bool(d.get("needs_review"))
            ),
            "codes": [d.get("code") for d in dets],
            "confs": [d.get("confidence") for d in dets],
        })
    elapsed = time.perf_counter() - start
    return {
        "folder": str(folder),
        "images": len(images),
        "images_with_detections": sum(1 for row in per_image if row["detections"] > 0),
        "images_with_verified": sum(1 for row in per_image if row["verified"] > 0),
        "detections": sum(row["detections"] for row in per_image),
        "verified": sum(row["verified"] for row in per_image),
        "ms_per_image": round(elapsed * 1000 / max(1, len(images)), 1),
        "per_image": per_image,
    }


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-by-stage upload pipeline evaluation")
    parser.add_argument("--data", default=str(PROJECT / "preprocessing_output" / "data_official82.yaml"))
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--names", default="", help="comma-separated image names; overrides split list")
    parser.add_argument("--negatives", default="", help="optional folder of negative (no-sign) crops")
    parser.add_argument("--negatives-limit", type=int, default=0)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--trace-json", default="", help="optional per-GT S7->S8 loss trace output")
    parser.add_argument("--set", action="append", default=[], help="override engine param key=value")
    args = parser.parse_args()

    data_path = Path(args.data)
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(str(data.get("path") or data_path.parent))
    if not root.is_absolute():
        root = data_path.parent / root
    names = [str(v) for v in (data.get("names") or [])]
    if args.names:
        wanted = {n.strip() for n in args.names.split(",") if n.strip()}
        images = [p for p in _resolve_entries(root, data[args.split]) if p.name in wanted]
    else:
        images = _resolve_entries(root, data[args.split])
    if args.limit > 0 and args.limit < len(images):
        import random
        images = sorted(random.Random(args.seed).sample(images, args.limit))
    if not images:
        raise RuntimeError(f"No images for split={args.split}")

    params = dict(UPLOAD_PARAMS)
    for item in args.set:
        key, _, raw = item.partition("=")
        key = key.strip()
        raw = raw.strip()
        if not key:
            continue
        if raw.lower() in ("true", "false"):
            params[key] = raw.lower() == "true"
            continue
        number = _float_or_none(raw)
        if number is not None and key not in ("detector_mode",):
            params[key] = int(number) if number.is_integer() and key.endswith(("imgsz", "_d", "grid", "calls", "side")) else number
        else:
            params[key] = raw
    params["debug"] = True
    params["debug_images"] = False

    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    rows: list[dict] = []
    s7_s8_trace: list[dict] = []
    all_candidates: list[dict] = []
    all_gt_records: list[dict] = []
    errors: Counter[str] = Counter()
    fallback_images = 0
    error_images = 0
    detector_device = None
    start = time.perf_counter()
    for idx, image in enumerate(images, 1):
        t_image = time.perf_counter()
        bgr = load_bgr(image)
        result = engine.process_frame(bgr, params)
        elapsed_image_ms = round((time.perf_counter() - t_image) * 1000.0, 1)
        inference = result.get("inference") or {}
        detector_device = inference.get("detector_device") or detector_device
        if inference.get("fallback_used"):
            fallback_images += 1
        for err in inference.get("errors") or []:
            errors[str(err)] += 1
        if inference.get("status") == "error":
            error_images += 1
        gt = gt_for(image, names)
        detections = result.get("detections") or []
        debug = result.get("debug") or {}
        entries = list(debug.get("yolo_proposals") or [])
        entries += list(debug.get("fallback_proposals") or [])
        entries += list(debug.get("merge_dropped") or [])
        stages = _build_stage_props(entries)
        stages["S10_final_merged"] = _final_props(detections)
        if args.trace_json:
            trace_bundle = trace_image(gt, stages, entries, detections, image.name)
            s7_s8_trace.extend(trace_bundle["s7_s8_loss_records"])
            all_candidates.extend(trace_bundle["candidates"])
            all_gt_records.extend(trace_bundle["gt_records"])
        stage_rows = {
            stage: _stage_summary(gt, stages.get(stage, []), stage)
            for stage in STAGE_ORDER
        }
        final = _evaluate_final(gt, detections)
        final["gt_codes"] = gt["codes"]
        sign_only_row = _evaluate_sign_only_row(gt, detections, final)
        row = {
            "image": image.name,
            "size_px": gt["size_px"],
            "elapsed_ms": elapsed_image_ms,
            "yolo_input_stage": (debug.get("stages") or {}).get("yolo_input", {}).get("stage"),
            "gt_boxes": len(gt["boxes"]),
            "gt_codes": gt["codes"],
            "gt_ids": gt["ids"],
            "gt_sizes": [round(v, 2) for v in gt["sizes"]],
            "stages": {
                stage: {k: v for k, v in stage_rows[stage].items() if k not in ("status",)}
                for stage in STAGE_ORDER
            },
            "final": {k: v for k, v in final.items() if k not in ("status", "pairs", "pair_by_gt", "matched_det", "gt_codes")},
            "sign_only": sign_only_row,
            "detections": [
                {
                    "code": d.get("code"),
                    "model_class_id": d.get("model_class_id", d.get("class_id")),
                    "class_id": d.get("class_id"),
                    "has_template": d.get("has_template"),
                    "bbox_px": d.get("bbox_px"),
                    "confidence": d.get("confidence"),
                    "verified": d.get("verified"),
                    "needs_review": d.get("needs_review"),
                    "source_engine": d.get("source_engine"),
                    "detection_reason": d.get("detection_reason"),
                    "code_source": d.get("code_source"),
                    "classifier_score": d.get("classifier_score"),
                    "review_reason": d.get("review_reason"),
                    "proposal_id": d.get("_proposal_id"),
                }
                for d in detections
            ],
            "rejections": _rejection_counts(entries),
            "class_breakdown": _class_breakdown(gt, final),
            "source_breakdown": _detection_breakdown(detections, final, "source_engine"),
            "review_breakdown": _detection_breakdown(
                [dict(d, review_bucket="verified" if bool(d.get("verified")) and not bool(d.get("needs_review")) else "needs_review") for d in detections],
                final,
                "review_bucket",
            ),
            "reason_breakdown": _detection_breakdown(
                [dict(d, reason_bucket=str(d.get("detection_reason") or "none")) for d in detections],
                final,
                "reason_bucket",
            ),
            "proposal_rejections": _rejection_counts(entries),
        }
        # store internal status vectors for transitions; stripped before writing
        row["_status"] = {stage: stage_rows[stage]["status"] for stage in STAGE_ORDER}
        row["_final"] = final
        rows.append(row)
        if image.name in FOCUS_NAMES:
            row["focus"] = True
        if idx % 10 == 0 or idx == len(images):
            print(
                f"[{idx}/{len(images)}] {image.name} · final TP {final['tp']} · "
                f"matched {final['matched']}/{final['gt']} · det {final['det']}",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    stages_summary = [_aggregate_stage(rows, stage) for stage in STAGE_ORDER]
    # Per-GT transitions must be computed from status vectors, not aggregate counts.
    gt_transitions = []
    for prev, nxt in zip(STAGE_ORDER, STAGE_ORDER[1:]):
        agg = Counter()
        for row in rows:
            a = row["_status"][prev]
            b = row["_status"][nxt]
            for x, y in zip(a, b):
                if x > 0 and y == 0:
                    agg["lost_box"] += 1
                elif x == 0 and y > 0:
                    agg["recovered_box"] += 1
                elif x == 2 and y == 1:
                    agg["correct_to_wrong"] += 1
                elif x == 1 and y == 2:
                    agg["wrong_to_correct"] += 1
        gt_transitions.append({"from": prev, "to": nxt, **agg})

    rejected = Counter()
    for row in rows:
        for key, value in row["rejections"].items():
            rejected[key] += value

    final_stage = {**stages_summary[-1], "scope": "all_gt"}
    sign_only_summary, sign_only_verified_summary, sign_only_meta = _aggregate_sign_only_rows(rows)
    evaluation_warnings = list(sign_only_summary.get("warnings") or [])
    verified_rows = []
    for row in rows:
        dets = [d for d in row["detections"] if bool(d.get("verified")) and not bool(d.get("needs_review"))]
        # Re-evaluate verified subset for the official "verified" summary.
        # Reconstruct GT from stored codes/sizes is not enough; use final pairs.
        # A detection is verified if the final row's detection object says so.
        row_verified = [d for d in row["detections"] if bool(d.get("verified")) and not bool(d.get("needs_review"))]
        # Count TP using the final pair map stored on the row.
        verified_rows.append((row, row_verified))

    # Aggregate verified summary from final pairs.
    v_gt = v_det = v_tp = v_matched = 0
    for row, dets in verified_rows:
        final = row["_final"]
        gt_codes = row["gt_codes"]
        det_by_index = {i: d for i, d in enumerate(row["detections"])}
        keep = {i for i, d in det_by_index.items() if bool(d.get("verified")) and not bool(d.get("needs_review"))}
        pairs = [(gi, di) for gi, di in final["pairs"] if di in keep]
        v_gt += final["gt"]
        v_det += len(keep)
        v_matched += len(pairs)
        v_tp += sum(1 for gi, di in pairs if det_by_index[di].get("code") == gt_codes[gi])
    verified_summary = {
        "images": len(rows),
        "gt": v_gt,
        "det": v_det,
        "matched": v_matched,
        "tp": v_tp,
        "wrong": v_matched - v_tp,
        "missed": v_gt - v_matched,
        "spurious": v_det - v_matched,
        "detection_recall": round(v_matched / v_gt, 4) if v_gt else None,
        "classification_acc": round(v_tp / v_matched, 4) if v_matched else None,
        "end_to_end_recall": round(v_tp / v_gt, 4) if v_gt else None,
        "precision": round(v_tp / v_det, 4) if v_det else None,
    }

    negatives = None
    if args.negatives:
        negatives = _run_negatives(
            engine, Path(args.negatives), params,
            limit=args.negatives_limit, seed=args.seed,
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "upload-pipeline-ablation",
        "split": args.split,
        "evaluation_scope": "all_gt_and_sign_only_tables",
        "warnings": evaluation_warnings,
        "dataset": {
            "yaml": str(data_path),
            "root": str(root),
            "manifest": _manifest(images, names),
        },
        "weights": {
            "best": engine.yolo_model_path,
            "best_sha256": sha256(resolve_path(engine.yolo_model_path)) if resolve_path(engine.yolo_model_path) and resolve_path(engine.yolo_model_path).is_file() else None,
            "classifier": engine.cls_model_path,
            "classifier_sha256": sha256(resolve_path(engine.cls_model_path)) if resolve_path(engine.cls_model_path) and resolve_path(engine.cls_model_path).is_file() else None,
        },
        "config": {
            "params": params,
            "stage_order": list(STAGE_ORDER),
            "stage_titles": STAGE_TITLES,
            "bins": list(BIN_LABELS),
            "match_iou": 0.5,
            "matching_policy": (
                "one-to-one greedy by IoU>=0.5 descending; equal IoU keeps earlier "
                "insertion order (lower GT index, then lower detection index)"
            ),
            "nms_iou": params.get("yolo_iou"),
            "conf": params.get("yolo_conf"),
            "device": detector_device,
        },
        "evaluation_context": build_eval_context(
            data_yaml=data_path,
            params=params,
            split=args.split,
            device=detector_device,
            detector_path=engine.yolo_model_path,
            classifier_path=engine.cls_model_path,
            image_list=[p.name for p in images],
        ),
        "inference": {
            "detector_device": detector_device,
            "fallback_images": fallback_images,
            "fallback_used": fallback_images > 0,
            "error_images": error_images,
            "errors": dict(errors),
        },
        "elapsed_ms": round(elapsed * 1000, 1),
        "ms_per_image": round(elapsed * 1000 / max(1, len(images)), 1),
        # `stages` / `final_stage` retain the existing all-GT table.  The
        # sign-only table is explicitly separate and uses model_class_id
        # (54/55) after 1-1 matching, never the shared W.209 string.
        "stages": stages_summary,
        "all_gt_summary": final_stage,
        "sign_only_summary": sign_only_summary,
        "sign_only_verified_summary": sign_only_verified_summary,
        "evaluation_tables": {
            "all_gt": final_stage,
            "sign_only": sign_only_summary,
            "all_gt_verified": verified_summary,
            "sign_only_verified": sign_only_verified_summary,
        },
        "sign_only_meta": sign_only_meta,
        "transitions": gt_transitions,
        "verified_summary": verified_summary,
        "rejections": dict(rejected.most_common()),
        "final_by_class": _merge_class_breakdown(rows),
        "final_by_source": _merge_key_breakdown(rows, "source_breakdown"),
        "final_by_review": _merge_key_breakdown(rows, "review_breakdown"),
        "final_by_reason": _merge_key_breakdown(rows, "reason_breakdown"),
        "focus_images": [
            {
                "image": row["image"],
                "gt_codes": row["gt_codes"],
                "gt_boxes": row["gt_boxes"],
                "detections": row["detections"],
                "final": row["final"],
                "stages": row["stages"],
                "rejections": row["rejections"],
            }
            for row in rows if row.get("focus")
        ],
        "negatives": negatives,
        "notes": [
            "Báo cáo có 2 bảng tách biệt: all_gt_summary (mọi GT) và sign_only_summary (bỏ GT model_class_id 54/55 sau ghép 1-1 toàn ảnh; giữ ID 22 W.209).",
            "Một GT chỉ được tính TP khi box khớp IoU>=0.5 và mã trả về trùng mã GT.",
            "Ghép 1-1 trên toàn ảnh trước khi chia nhóm kích thước.",
            "Nếu thiếu gt_ids, sign_only_summary.available=false và warnings ghi rõ lý do; không lọc theo chuỗi W.209.",
            "rejections đếm số lần một đề xuất bị loại, không phải số biển mất; dùng transitions để đọc mất box.",
            "Các ảnh 0388/0389/0390/0391/0395/0617 chỉ để kiểm tra hồi quy, không dùng chọn ngưỡng.",
        ],
        "images": [
            {
                key: value for key, value in row.items()
                if key not in ("_status", "_final")
            }
            for row in rows
        ],
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.trace_json:
        trace_path = Path(args.trace_json)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps({
            "split": args.split,
            "images": len(rows),
            "records": s7_s8_trace,
            "gt_records": all_gt_records,
            "candidates": all_candidates,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"wrote {trace_path} ({len(s7_s8_trace)} S7->S8 GT loss records, "
            f"{len(all_gt_records)} GT records, {len(all_candidates)} candidates)"
        )
    print(json.dumps({
        "split": args.split,
        "images": len(rows),
        "all_gt": final_stage,
        "sign_only": sign_only_summary,
        "final": final_stage,
        "verified_all_gt": verified_summary,
        "verified_sign_only": sign_only_verified_summary,
        "warnings": evaluation_warnings,
        "ms_per_image": payload["ms_per_image"],
        "negatives": None if negatives is None else {
            "images": negatives["images"],
            "detections": negatives["detections"],
            "verified": negatives["verified"],
        },
    }, ensure_ascii=False))
    print(f"wrote {out}")


def _merge_class_breakdown(rows: list[dict]) -> list[dict]:
    buckets: dict[str, dict] = defaultdict(lambda: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
    for row in rows:
        for item in row["class_breakdown"]:
            for key in ("gt", "matched", "tp", "wrong", "missed"):
                buckets[item["code"]][key] += item[key]
    return [
        {
            "code": code,
            **bucket,
            "e2e_recall": round(bucket["tp"] / bucket["gt"], 4) if bucket["gt"] else None,
            "classification_acc": round(bucket["tp"] / bucket["matched"], 4) if bucket["matched"] else None,
        }
        for code, bucket in sorted(buckets.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
    ]


def _merge_key_breakdown(rows: list[dict], field: str) -> list[dict]:
    buckets: dict[str, dict] = defaultdict(lambda: {"det": 0, "matched": 0, "tp": 0, "spurious": 0})
    for row in rows:
        for item in row[field]:
            for key in ("det", "matched", "tp", "spurious"):
                buckets[item["key"]][key] += item[key]
    return [
        {
            "key": key,
            **bucket,
            "precision": round(bucket["tp"] / bucket["det"], 4) if bucket["det"] else None,
        }
        for key, bucket in sorted(buckets.items(), key=lambda kv: (-kv[1]["det"], kv[0]))
    ]


if __name__ == "__main__":
    main()
