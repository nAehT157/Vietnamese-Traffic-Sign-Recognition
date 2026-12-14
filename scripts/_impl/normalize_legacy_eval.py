"""Normalize the legacy upload-pipeline JSON to the ablation schema.

The legacy `upload_pipeline_eval_final_review_v2.json` only stores the final
summary and per-image `detections_detail`.  This adapter keeps its numbers
unchanged and adds the keys the new report expects.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/normalize_legacy_eval.py ^
        --src preprocessing_output/upload_pipeline_eval_final_review_v2.json ^
        --out preprocessing_output/upload_ablation_test_baseline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    old = json.loads(Path(args.src).read_text(encoding="utf-8"))
    s = old["summary"]
    stage = {
        "stage": "S10_final_merged",
        "images": s["images"],
        "gt": s["gt_boxes"],
        "det": s["detections"],
        "matched": s["detections"] - s["spurious"],
        "tp": s["tp"],
        "wrong": s["wrong_class"],
        "missed": s["missed"],
        "spurious": s["spurious"],
        "detection_recall": s["detection_recall"],
        "classification_acc": s["classification_acc"],
        "end_to_end_recall": s["end_to_end_recall"],
        "precision": s["precision"],
        "bins": {},
    }
    images = []
    for row in old.get("images", []):
        matched = row["detections"] - row["spurious"]
        images.append({
            "image": row["image"],
            "gt_boxes": row["gt_boxes"],
            "gt_codes": row["gt_codes"],
            "detections": row.get("detections_detail") or [],
            "final": {
                "gt": row["gt_boxes"],
                "det": row["detections"],
                "matched": matched,
                "tp": row["tp"],
                "wrong": row["wrong_class"],
                "missed": row["missed"],
                "spurious": row["spurious"],
                "detection_recall": row["detection_recall"],
                "classification_acc": row["classification_acc"],
                "end_to_end_recall": row["end_to_end_recall"],
                "precision": row["precision"],
            },
            "rejections": {},
        })
    v = old.get("verified_summary") or {}
    verified_summary = {
        "images": v.get("images"),
        "gt": v.get("gt_boxes"),
        "det": v.get("detections"),
        "matched": (v.get("detections") - v.get("spurious")) if v.get("detections") is not None and v.get("spurious") is not None else None,
        "tp": v.get("tp"),
        "wrong": v.get("wrong_class"),
        "missed": v.get("missed"),
        "spurious": v.get("spurious"),
        "detection_recall": v.get("detection_recall"),
        "classification_acc": v.get("classification_acc"),
        "end_to_end_recall": v.get("end_to_end_recall"),
        "precision": v.get("precision"),
    }
    payload = {
        "generated_at": old.get("generated_at"),
        "mode": "upload-pipeline-baseline-normalized",
        "split": old.get("config", {}).get("split", "test"),
        "dataset": {
            "yaml": old.get("config", {}).get("eval_yaml"),
            "root": "preprocessing_output/official82",
            "manifest": old.get("config", {}).get("manifest"),
        },
        "weights": old.get("weights"),
        "config": old.get("config"),
        "inference": old.get("inference"),
        "elapsed_ms": old.get("elapsed_ms"),
        "ms_per_image": old.get("ms_per_image"),
        "stages": [stage],
        "transitions": [],
        "verified_summary": verified_summary,
        "rejections": {},
        "final_by_class": [],
        "final_by_source": [],
        "final_by_review": [],
        "final_by_reason": [],
        "focus_images": [],
        "images": images,
        "notes": [
            "Adapter for the legacy final_review_v2 JSON; numbers are unchanged.",
            "No per-stage or code-provenance fields existed in the legacy run.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
