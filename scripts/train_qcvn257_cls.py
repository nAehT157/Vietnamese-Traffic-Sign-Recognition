"""
Train classifier 257 lớp QCVN trên dataset sinh từ mẫu + crop thật.

Cấu hình cho GPU 4 GB: YOLO11s-cls, imgsz 224, batch 32, 30 epochs.
"""

from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"


def main() -> None:
    model = YOLO("yolo11s-cls.pt")
    model.train(
        data=str(DATA),
        imgsz=224,
        epochs=30,
        batch=32,
        optimizer="AdamW",
        lr0=0.001,
        patience=8,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        device=0,
        workers=2,
        amp=True,
        plots=False,
        project=str(PROJECT / "runs"),
        name="vn_qcvn257_cls",
        exist_ok=True,
    )
    metrics = model.val(data=str(DATA), imgsz=224, batch=32, split="val")
    result = {
        "top1": round(float(metrics.top1), 4),
        "top5": round(float(metrics.top5), 4),
        "classes": len(model.names),
        "best": str(PROJECT / "runs" / "vn_qcvn257_cls" / "weights" / "best.pt"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "qcvn257_cls_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
