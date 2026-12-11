"""
Train YOLO11s trên split chính thức 82 lớp, an toàn cho GPU 4 GB.

Bắt buộc tắt lật ảnh / erasing để bảo toàn hướng mũi tên và chữ số.
Thử imgsz 768 batch 4 trước; nếu OOM tự hạ về 640 batch 8.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "data_official82.yaml"
PRETRAINED = PROJECT / "backend" / "models" / "pretrained" / "yolo11s.pt"


def _train_once(imgsz: int, batch: int) -> YOLO:
    model_path = PRETRAINED if PRETRAINED.exists() else Path("yolo11s.pt")
    model = YOLO(str(model_path))
    model.train(
        data=str(DATA),
        imgsz=imgsz,
        epochs=70,
        batch=batch,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=0.3,
        close_mosaic=12,
        patience=15,
        device=0,
        workers=2,
        cache=False,
        amp=True,
        pretrained=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name="vn_traffic_yolo11s_official82_v2",
        exist_ok=True,
    )
    return model


def main() -> None:
    try:
        model = _train_once(768, 4)
        used = {"imgsz": 768, "batch": 4}
    except Exception as exc:
        if "out of memory" not in str(exc).lower():
            raise
        print(f"[WARN] 768/4 lỗi VRAM ({exc}); hạ về 640/8")
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        model = _train_once(640, 8)
        used = {"imgsz": 640, "batch": 8}

    best = PROJECT / "runs" / "vn_traffic_yolo11s_official82_v2" / "weights" / "best.pt"
    summary = {
        "best": str(best),
        "exists": best.exists(),
        "imgsz": used["imgsz"],
        "batch": used["batch"],
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": 70,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "detector_v2_train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
