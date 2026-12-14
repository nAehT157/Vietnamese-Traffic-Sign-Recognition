"""
Fine-tune YOLOv8s trên bộ dữ liệu 82 lớp, an toàn cho GPU 4 GB.

Bắt buộc tắt lật ảnh / erasing để bảo toàn hướng mũi tên và chữ số.
Thử imgsz 768 batch 4 trước; nếu OOM tự hạ về 640 batch 8.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "data_official82_clean_ext_verified.yaml"
if not DATA.exists():
    DATA = PROJECT / "preprocessing_output" / "data_official82_clean_ext.yaml"
PRETRAINED = PROJECT / "backend" / "models" / "best.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _train_once(imgsz: int, batch: int, run_name: str, device: str, epochs: int) -> YOLO:
    if not PRETRAINED.is_file():
        raise FileNotFoundError(f"Thiếu detector {PRETRAINED}")
    model = YOLO(str(PRETRAINED))
    model.train(
        data=str(DATA),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=0.3,
        close_mosaic=12,
        patience=15,
        device=device,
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
        name=run_name,
        exist_ok=False,
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO official82 (không deploy)")
    parser.add_argument("--run-name", default=None, help="Tên run riêng; mặc định timestamp")
    parser.add_argument("--device", default="0", help="Thiết bị train: 0, cpu, …")
    parser.add_argument("--epochs", type=int, default=70, help="Số epoch")
    args = parser.parse_args()
    run_name = args.run_name or f"vn_traffic_yolov8s_official82_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)

    try:
        model = _train_once(768, 4, run_name, args.device, args.epochs)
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
        model = _train_once(640, 8, run_name, args.device, args.epochs)
        used = {"imgsz": 640, "batch": 8}

    best = PROJECT / "runs" / run_name / "weights" / "best.pt"
    summary = {
        "run_name": run_name,
        "best": str(best),
        "exists": best.exists(),
        "checkpoint_sha256": _sha256(best) if best.exists() else None,
        "imgsz": used["imgsz"],
        "batch": used["batch"],
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": args.epochs,
        "deployed": False,
        "note": "Script này chỉ ghi vào runs/<run_name>; không ghi backend/models/best.pt.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "detector_v2_train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
