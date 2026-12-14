"""
Fine-tune classifier QCVN mở rộng (343 biển + background = 344 lớp).

Khởi tạo từ classifier đang triển khai, fine-tune 10 epoch
với fraction 0.5. Tắt hoàn toàn lật ảnh và erasing để bảo toàn hướng
mũi tên/chữ số. workers=0 để tránh lỗi shared file mapping trên Windows.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"
PRETRAINED = PROJECT / "backend" / "models" / "best_cls257.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune classifier QCVN257 (không deploy)")
    parser.add_argument("--run-name", default=None, help="Tên run riêng; mặc định timestamp")
    parser.add_argument("--device", default="0", help="Thiết bị train: 0, cpu, …")
    parser.add_argument("--epochs", type=int, default=10, help="Số epoch")
    args = parser.parse_args()
    run_name = args.run_name or f"vn_qcvn257_cls_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)

    model_path = PRETRAINED
    if not model_path.is_file():
        raise FileNotFoundError(f"Thiếu classifier {model_path}")
    model = YOLO(str(model_path))
    model.train(
        data=str(DATA),
        imgsz=224,
        epochs=args.epochs,
        batch=32,
        optimizer="AdamW",
        lr0=0.0005,
        patience=6,
        device=args.device,
        workers=0,
        fraction=0.5,
        amp=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name=run_name,
        exist_ok=False,
    )
    best_path = PROJECT / "runs" / run_name / "weights" / "best.pt"
    top1 = top5 = None
    results_csv = best_path.parents[1] / "results.csv"
    if results_csv.exists():
        import csv

        rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
        if rows:
            top1 = round(float(rows[-1]["metrics/accuracy_top1"]), 4)
            top5 = round(float(rows[-1]["metrics/accuracy_top5"]), 4)
    train_dir = DATA / "train"
    result = {
        "run_name": run_name,
        "top1": top1,
        "top5": top5,
        "classes": len([p for p in train_dir.iterdir() if p.is_dir()]) if train_dir.exists() else None,
        "best": str(best_path),
        "base": str(model_path),
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": args.epochs,
        "fraction": 0.5,
        "deployed": False,
        "note": "Fine-tune classifier QCVN257; top1/top5 là epoch cuối. Không ghi backend/models.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "qcvn257_cls_metrics_v6_repro.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
