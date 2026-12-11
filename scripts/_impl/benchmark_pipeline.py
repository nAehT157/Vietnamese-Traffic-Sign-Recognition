"""Đo tốc độ pipeline trên ảnh thật cho 3 chế độ opencv / yolo / hybrid."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

IMAGES = PROJECT / "dataset" / "real_eval" / "images"
OUT = PROJECT / "preprocessing_output" / "pipeline_speed.json"


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(IMAGES))
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--modes", nargs="+", default=["opencv", "yolo", "hybrid"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    paths = sorted(
        p for p in Path(args.images).iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    )
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("Không có ảnh để đo")
    images = [load_bgr(p) for p in paths]

    engine = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = engine.load_yolo_weights(Path(args.model))
    print("[MODEL]", msg)
    if not ok:
        raise SystemExit("Không nạp được detector")

    base_params = {
        "yolo_conf": 0.40,
        "yolo_imgsz": 1024,
        "enable_tiling": True,
        "max_side": 1600,
        "review_conf": 0.55,
    }

    results: dict[str, dict] = {}
    for mode in args.modes:
        params = dict(base_params, detector_mode=mode)
        engine.process_frame(images[0], params)  # warm-up
        times = []
        detections = 0
        for image in images:
            start = time.perf_counter()
            result = engine.process_frame(image, params)
            times.append((time.perf_counter() - start) * 1000.0)
            detections += len(result.get("detections", []))
        results[mode] = {
            "images": len(images),
            "detections": detections,
            "median_ms": round(statistics.median(times), 1),
            "mean_ms": round(statistics.fmean(times), 1),
            "p95_ms": round(sorted(times)[max(0, int(len(times) * 0.95) - 1)], 1),
            "min_ms": round(min(times), 1),
            "max_ms": round(max(times), 1),
        }
        print(mode, json.dumps(results[mode], ensure_ascii=False))

    payload = {
        "model": args.model,
        "images": str(args.images),
        "params": base_params,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
