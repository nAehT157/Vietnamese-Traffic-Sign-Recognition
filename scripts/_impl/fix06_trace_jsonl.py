"""Export Fix 06 debug pipeline result to stable-ID JSONL trace records.

Records:
  * image: source shapes, content_bbox/letterbox, S0/S2/yolo_input, board, params
  * proposal: one record per stable proposal_id from base/multiscale/tile/fallback
    through dedup/merge/final, with coordinates, real vs padded ROI, classifier
    raw/seg top-k, background objection, OCR/refiner/verifier evidence, colour
    gate, code before/after and rejection/change reason.
  * final_detection: emitted detections with proposal_id + model_class_id.

Privacy: inline *_data_url image payloads are stripped by default and replaced
with a presence flag + SHA256.  Pass include_images=True only for local files
that are allowed to contain image data (never commit them to the repo).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sanitize(value: Any, include_images: bool = False) -> Any:
    """Strip inline image data URLs unless explicitly requested."""
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            if isinstance(val, str) and val.startswith("data:image/"):
                if include_images:
                    out[key] = val
                else:
                    out[key] = {"redacted": True, "sha256": _sha_text(val)}
            else:
                out[key] = _sanitize(val, include_images)
        return out
    if isinstance(value, list):
        return [_sanitize(v, include_images) for v in value]
    return value


def _top_entries(value: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not isinstance(value, dict):
        return None
    raw = value.get("top")
    if not isinstance(raw, list):
        return None
    return [
        {"code": item.get("code"), "label": item.get("label"), "score": round(float(item.get("score", 0.0)), 6)}
        for item in raw[:5]
        if isinstance(item, dict)
    ]


def _classifier_trace(entry: dict[str, Any]) -> dict[str, Any]:
    raw = entry.get("raw_cls")
    seg = entry.get("seg_cls")
    diag = entry.get("classifier_diag") or {}
    objection = entry.get("classifier_objection")
    return {
        "raw": {
            "present": raw is not None,
            "code": (raw or {}).get("code"),
            "score": round(float((raw or {}).get("score", 0.0) or 0.0), 6) if raw else None,
            "top5": _top_entries(raw),
            "is_background": str((raw or {}).get("code") or "").strip().lower() == "background",
        },
        "seg": {
            "present": seg is not None,
            "code": (seg or {}).get("code"),
            "score": round(float((seg or {}).get("score", 0.0) or 0.0), 6) if seg else None,
            "top5": _top_entries(seg),
            "is_background": str((seg or {}).get("code") or "").strip().lower() == "background",
        },
        "branch": entry.get("branch"),
        "branch_reason": entry.get("branch_reason"),
        "cls_best": entry.get("cls_best"),
        "diag": diag,
        "background_objection": objection,
        "dropped_background": bool(diag.get("dropped_background")) if isinstance(diag, dict) else False,
        "background_rejected": bool(diag.get("background_rejected")) if isinstance(diag, dict) else False,
    }


def build_trace_records(
    result: dict[str, Any],
    *,
    image_name: str,
    image_sha256: str | None = None,
    params: dict[str, Any] | None = None,
    include_images: bool = False,
) -> list[dict[str, Any]]:
    debug = result.get("debug") or {}
    stages = debug.get("stages") or {}
    s0 = stages.get("S0") or {}
    s2 = stages.get("S2") or {}
    yolo_input = stages.get("yolo_input") or {}
    records: list[dict[str, Any]] = []
    records.append({
        "record_type": "image",
        "image": image_name,
        "image_sha256": image_sha256,
        "resolution": result.get("resolution"),
        "source_shape_hw": s0.get("shape"),
        "content_bbox": debug.get("content_bbox") or s0.get("content_bbox"),
        "letterbox": debug.get("letterbox") or s0.get("letterbox"),
        "s0_stats_full": s0.get("stats_full"),
        "s0_stats_content": s0.get("stats_content"),
        "s2_shape_hw": s2.get("shape"),
        "classify_src_shape_hw": stages.get("classify_src"),
        "yolo_input": yolo_input,
        "detector_mode": result.get("detector_mode"),
        "fast_stream": result.get("fast_stream"),
        "board": result.get("board"),
        "params": params or (debug.get("params") if isinstance(debug.get("params"), dict) else None),
        "warnings": result.get("warnings") or [],
        "proposal_count_debug": len(debug.get("yolo_proposals") or []) + len(debug.get("fallback_proposals") or []),
    })

    for bucket in ("yolo_proposals", "fallback_proposals"):
        for entry in debug.get(bucket) or []:
            if not isinstance(entry, dict):
                continue
            pid = entry.get("proposal_id")
            record = {
                "record_type": "proposal",
                "image": image_name,
                "proposal_id": pid,
                "origin": entry.get("source") or ("fallback" if bucket.startswith("fallback") else "yolo"),
                "tag": entry.get("tag"),
                "proposal_source": entry.get("proposal_source"),
                "proposal_has_base_match": entry.get("proposal_has_base_match"),
                "status": entry.get("status"),
                "reject_reason": entry.get("reject_reason"),
                "det_bbox": entry.get("det_bbox"),
                "det_frame_shape": entry.get("det_frame_shape") or entry.get("pass_shape"),
                "det_size_px": entry.get("det_size_px"),
                "offset": entry.get("offset"),
                "source_shape_hw": entry.get("source_shape"),
                "source_scale": entry.get("source_scale"),
                "source_bbox_raw": entry.get("source_bbox_raw"),
                "source_size_raw": entry.get("source_size_raw"),
                "source_roi_box": entry.get("source_roi_box"),
                "source_roi_size_hw": entry.get("source_roi_size_hw"),
                "crop_box_padded": entry.get("crop_box"),
                "crop_shape_hw": entry.get("crop_shape"),
                "source_min_side": entry.get("source_min_side"),
                "touches_edge": entry.get("touches_edge"),
                "padding_diag": entry.get("padding_diag"),
                "raw_classifier_padding": entry.get("raw_classifier_padding"),
                "yolo_code": entry.get("yolo_code"),
                "yolo_label": entry.get("yolo_label") or entry.get("label"),
                "yolo_conf": entry.get("yolo_conf"),
                "classifier": _classifier_trace(entry),
                "matcher": entry.get("matcher"),
                "value_read": entry.get("value_read"),
                "green_guide_suppressed": entry.get("green_guide_suppressed"),
                "face": entry.get("face"),
                "verifier_probes": entry.get("verifier_probes"),
                "guide_gate": entry.get("guide_gate"),
                "color_gate": entry.get("color_gate"),
                "after_color_gate": entry.get("after_color_gate"),
                "stop_probe": entry.get("stop_probe"),
                "sign_symbol_refiner_blocked": entry.get("sign_symbol_refiner_blocked"),
                "icon_verifier_blocked": entry.get("icon_verifier_blocked"),
                "value_read_blocked": entry.get("value_read_blocked"),
                "multiscale_conflict": entry.get("multiscale_conflict"),
                "safe_override_reason": entry.get("safe_override_reason"),
                "pre_gate_code": entry.get("pre_gate_code"),
                "pre_gate_bits": entry.get("pre_gate_bits"),
                "pre_gate_cls_score": entry.get("pre_gate_cls_score"),
                "pre_gate_yolo_conf": entry.get("pre_gate_yolo_conf"),
                "final_code": entry.get("final_code"),
                "confidence": entry.get("confidence"),
                "code_source": entry.get("code_source"),
                "bits": entry.get("bits"),
                "verified": entry.get("verified"),
                "needs_review": entry.get("needs_review"),
                "review_reason": entry.get("review_reason"),
                "code_scores": entry.get("code_scores"),
                "trace": entry.get("trace"),
                "decision_chain": entry.get("decision_chain"),
                "reject_context": entry.get("reject_context"),
                "classifier_input_images_present": {
                    k: (isinstance(v, str) and v.startswith("data:image/"))
                    for k, v in entry.items()
                    if k.endswith("data_url")
                },
            }
            records.append(_sanitize(record, include_images=include_images))

    final_list = debug.get("final_detections") or result.get("detections") or []
    for det in final_list:
        if not isinstance(det, dict):
            continue
        minimal = {
            "record_type": "final_detection",
            "image": image_name,
            "proposal_id": det.get("_proposal_id"),
            "code": det.get("code"),
            "model_class_id": det.get("model_class_id", det.get("class_id")),
            "class_id": det.get("class_id"),
            "has_template": det.get("has_template"),
            "template_redacted": bool(det.get("template_data_url")) if not include_images else None,
            "confidence": det.get("confidence"),
            "code_source": det.get("code_source"),
            "source_engine": det.get("source_engine"),
            "detection_reason": det.get("detection_reason"),
            "review_reason": det.get("review_reason"),
            "verified": det.get("verified"),
            "needs_review": det.get("needs_review"),
            "board": det.get("board"),
            "bbox_px": det.get("bbox_px"),
            "value_text": det.get("value_text"),
        }
        records.append(_sanitize(minimal, include_images=include_images))
    return records


def write_trace_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
