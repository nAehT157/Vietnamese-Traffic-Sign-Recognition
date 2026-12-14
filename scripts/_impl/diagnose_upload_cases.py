"""Diagnose every stage for selected upload images.

Reads official82 test images and prints raw YOLO proposals (before filters),
then each post-processing rejection with its reason.  Read-only.

Usage:
    VISION_DEVICE=cpu python scripts/_impl/diagnose_upload_cases.py --names 0388.jpg,0389.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

os.environ.setdefault("VISION_DEVICE", "cpu")

from app.core.config import MODELS_DIR  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

DEFAULT_NAMES = "0388.jpg,0389.jpg,0390.jpg,0391.jpg,0395.jpg,0617.jpg"


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def compact(entry: dict) -> dict:
    keys = (
        "source", "tag", "proposal_id", "det_bbox", "label", "yolo_conf", "status",
        "reject_reason", "final_code", "confidence", "bits", "code_source",
        "branch", "color_profile", "guide_gate", "crop_shape", "yolo_code",
        "cls_score", "pre_gate_code", "pre_gate_bits", "pre_gate_cls_score",
        "analysis",
    )
    out = {k: entry[k] for k in keys if k in entry}
    if "raw_cls" in entry and entry["raw_cls"]:
        out["raw_cls_code"] = entry["raw_cls"].get("code")
        out["raw_cls_score"] = round(float(entry["raw_cls"].get("score", 0.0)), 4)
    if "seg_cls" in entry and entry["seg_cls"]:
        out["seg_cls_code"] = entry["seg_cls"].get("code")
        out["seg_cls_score"] = round(float(entry["seg_cls"].get("score", 0.0)), 4)
    if "norm" in entry and entry["norm"]:
        out["norm"] = {
            k: entry["norm"].get(k) for k in ("found", "usable", "coverage", "solidity", "method")
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", default=DEFAULT_NAMES)
    parser.add_argument("--split", default="test")
    parser.add_argument("--image-dir", default="")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    root = PROJECT / "preprocessing_output" / "official82" / args.split / "images"
    if args.image_dir:
        root = Path(args.image_dir)
        if not root.is_absolute():
            root = PROJECT / root
    params = {
        "detector_mode": "yolo",
        "yolo_conf": args.conf,
        "yolo_iou": args.iou,
        "yolo_imgsz": 640,
        "agnostic_nms": True,
        "enable_bilateral": True,
        "bilateral_d": 5,
        "sigma_color": 40,
        "sigma_space": 40,
        "enable_clahe": True,
        "clahe_clip": 2.0,
        "clahe_grid": 8,
        "debug": True,
    }
    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    payload: dict[str, dict] = {}
    for name in [n.strip() for n in args.names.split(",") if n.strip()]:
        image = root / name
        if not image.is_file():
            print(f"missing {image}")
            continue
        result = engine.process_frame(load_bgr(image), params)
        debug = result.get("debug") or {}
        print("=" * 100)
        print(name, "->", [(d["code"], round(d["confidence"], 3), d["bbox_px"]) for d in result["detections"]])
        print("yolo_input:", debug.get("stages", {}).get("yolo_input"))
        print("-- YOLO proposals --")
        for entry in debug.get("yolo_proposals") or []:
            print(json.dumps(compact(entry), ensure_ascii=False))
        print("-- fallback proposals --")
        for entry in debug.get("fallback_proposals") or []:
            print(json.dumps(compact(entry), ensure_ascii=False))
        payload[name] = {
            "detections": result["detections"],
            "yolo_proposals": [compact(e) for e in debug.get("yolo_proposals") or []],
            "fallback_proposals": [compact(e) for e in debug.get("fallback_proposals") or []],
            "stages": debug.get("stages"),
        }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
