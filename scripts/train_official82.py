"""
Train YOLO11s trên split chính thức 82 lớp (đã dedup + augment lớp hiếm).

Cấu hình hạ cho GPU 4 GB: imgsz 640, batch 8 (notebook gốc: 832/12).
"""

from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    model = YOLO("yolo11s.pt")
    result = model.train(
        data=str(PROJECT / "preprocessing_output" / "data_official82_aug.yaml"),
        imgsz=640,
        epochs=70,
        batch=8,
        optimizer="AdamW",
        lr0=0.001,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        mosaic=0.3,
        close_mosaic=10,
        patience=15,
        device=0,
        workers=2,
        cache=False,
        amp=True,
        pretrained=True,
        plots=False,
        project=str(PROJECT / "runs"),
        name="vn_traffic_yolo11s_official82",
        exist_ok=True,
    )
    best = PROJECT / "runs" / "vn_traffic_yolo11s_official82" / "weights" / "best.pt"
    summary = {
        "best": str(best),
        "exists": best.exists(),
        "save_dir": str(result.save_dir) if hasattr(result, "save_dir") else "",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
