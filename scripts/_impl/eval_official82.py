"""Đo model trên 581 ảnh test chính thức (không rò rỉ)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--out", default=str(PROJECT / "preprocessing_output" / "official82_eval.json"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    data = PROJECT / "preprocessing_output" / "data_official82.yaml"
    model = YOLO(args.model)
    metrics = model.val(
        data=str(data), split="test", imgsz=args.imgsz, batch=args.batch,
        conf=0.001, verbose=False, plots=False,
    )
    result = {
        "model": args.model,
        "split": "official_test_581",
        "imgsz": args.imgsz,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
