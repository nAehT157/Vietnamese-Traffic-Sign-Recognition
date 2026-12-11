"""Chạy thử pipeline backend trên ảnh hard-case (CPU, không chiếm GPU đang train)."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODEL = PROJECT / "runs" / "vn_traffic_yolov8s_82" / "weights" / "best.pt"
SRC = PROJECT / "dataset" / "hard_cases_84" / "raw"
OUT = PROJECT / "dataset" / "hard_cases_84" / "review"
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    "img16758435478521675929745200-011675930881258-1675988445279-16759884454211627995559.webp",
    "4Bien.jpg",
    "Bien-Bao.jpg",
    "bien-bao-giao-thong-duong-bo-6.webp",
    "2021_03_22_17_53_IMG_4997-6652ea3395824f8196967eef236f68de.jpg",
]


def load(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def save_b64(data_url: str, path: Path) -> None:
    if not data_url:
        return
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))


def main() -> None:
    eng = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = eng.load_yolo_weights(MODEL)
    print("[MODEL]", ok, msg)
    print(json.dumps(eng.model_info(), ensure_ascii=False, indent=2))

    for name in CASES:
        p = SRC / name
        if not p.exists():
            print("[SKIP]", name)
            continue
        img = load(p)
        res = eng.process_frame(
            img,
            {
                "detector_mode": "yolo",
                "yolo_conf": 0.25,
                "yolo_imgsz": 960,
                "enable_tiling": True,
                "max_side": 1280,
                "review_conf": 0.55,
            },
        )
        print(f"\n=== {name} ({img.shape[1]}x{img.shape[0]}) ===")
        print("  warnings:", res["warnings"])
        print("  model:", res["model_info"])
        for det in res["detections"]:
            print(
                f"  - {det['code']:10s} {det['confidence']*100:5.1f}% "
                f"{'REVIEW' if det['needs_review'] else 'ok    '} "
                f"{det['bbox_px']} {det['name_vi']}"
            )
        stem = p.stem[:40]
        save_b64(res["stages"][-1]["image_url"], OUT / f"{stem}_annotated.jpg")

    print("\n[DONE]", OUT)


if __name__ == "__main__":
    main()
