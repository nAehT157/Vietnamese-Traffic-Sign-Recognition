"""
Fine-tune classifier QCVN mở rộng (343 biển + background = 344 lớp).

Tái lập v6: khởi tạo từ checkpoint remap 317→344 lớp, fine-tune 10 epoch
với fraction 0.5. Tắt hoàn toàn lật ảnh và erasing để bảo toàn hướng
mũi tên/chữ số. workers=0 để tránh lỗi shared file mapping trên Windows.
"""

from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"
PRETRAINED = PROJECT / "backend" / "models" / "pretrained" / "yolo11s-cls.pt"
INIT = PROJECT / "runs" / "vn_qcvn257_cls_v6_init.pt"


def main() -> None:
    model_path = INIT if INIT.exists() else (PRETRAINED if PRETRAINED.exists() else Path("yolo11s-cls.pt"))
    model = YOLO(str(model_path))
    model.train(
        data=str(DATA),
        imgsz=224,
        epochs=10,
        batch=32,
        optimizer="AdamW",
        lr0=0.0005,
        patience=6,
        device=0,
        workers=0,
        fraction=0.5,
        amp=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name="vn_qcvn257_cls_v6_repro",
        exist_ok=True,
    )
    best_path = PROJECT / "runs" / "vn_qcvn257_cls_v6_repro" / "weights" / "best.pt"
    top1 = top5 = None
    results_csv = best_path.parents[1] / "results.csv"
    if results_csv.exists():
        import csv

        rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
        if rows:
            top1 = round(float(rows[-1]["metrics/accuracy_top1"]), 4)
            top5 = round(float(rows[-1]["metrics/accuracy_top5"]), 4)
    result = {
        "top1": top1,
        "top5": top5,
        "classes": len([p for p in (DATA / "train").iterdir() if p.is_dir()]),
        "best": str(best_path),
        "base": str(model_path),
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": 10,
        "fraction": 0.5,
        "note": "Tái lập v6: fine-tune 10 epoch từ checkpoint remap 344 lớp; top1/top5 là epoch cuối.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "qcvn257_cls_metrics_v6_repro.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
