"""Fine-tune detector trên tập clean mở rộng external_train (>3216) + official82 train."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scripts._impl.yolo_safe_save import safe_save_model  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "data_official82_clean_ext.yaml"
BASE = PROJECT / "runs" / "vn_traffic_yolo11s_official82_v2" / "weights" / "best.pt"
NAME = "vn_traffic_yolo11s_clean_ext"


def main() -> None:
    BaseTrainer.save_model = safe_save_model
    model_path = BASE if BASE.exists() else PROJECT / "backend" / "models" / "pretrained" / "yolo11s.pt"
    print("base", model_path, flush=True)
    model = YOLO(str(model_path))
    model.train(
        data=str(DATA),
        imgsz=640,
        epochs=30,
        batch=8,
        optimizer="AdamW",
        lr0=0.0005,
        mosaic=0.3,
        close_mosaic=8,
        patience=8,
        device=0,
        workers=1,
        cache=False,
        amp=True,
        pretrained=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name=NAME,
        exist_ok=True,
    )
    best = PROJECT / "runs" / NAME / "weights" / "best.pt"
    payload = {
        "base": str(model_path),
        "best": str(best),
        "exists": best.exists(),
        "data": str(DATA),
        "imgsz": 640,
        "batch": 8,
        "epochs": 30,
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "plots": True,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    (PROJECT / "preprocessing_output" / "clean_ext_train_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
