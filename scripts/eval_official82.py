"""Đo model hiện tại trên 581 ảnh test chính thức (không rò rỉ)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT / "backend" / "models" / "best.pt")
    data = PROJECT / "preprocessing_output" / "data_official82.yaml"
    model = YOLO(model_path)
    metrics = model.val(data=str(data), split="test", imgsz=640, batch=4, conf=0.001, verbose=False, plots=False)
    result = {
        "model": model_path,
        "split": "official_test_581",
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = PROJECT / "preprocessing_output" / "official82_baseline.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
