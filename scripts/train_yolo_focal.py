"""
Huấn luyện YOLOv8 với Focal Loss + class weighting cho lớp hiếm.

- Focal Loss thay cho BCE mặc định ở nhánh phân loại của YOLOv8.
- Class weights tính từ tần suất instance trong tập TRAIN (căn bậc hai, clip).
- Không tự ghi đè backend/models/best.pt; chỉ lưu run + summary để đánh giá sau.

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\train_yolo_focal.py \
        --data preprocessing_output\\data_raw_kaggle.yaml \
        --epochs 80 --batch 8 --name vn_traffic_yolov8s_kaggle_raw_focal80
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FocalBCE(nn.Module):
    """Element-wise focal BCE compatible with v8DetectionLoss' bce callable."""

    def __init__(self, gamma: float = 1.5):
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        p = torch.sigmoid(pred)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        return bce * (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)


class FocalDetectionLoss(v8DetectionLoss):
    def __init__(self, model: nn.Module, gamma: float = 1.5):
        super().__init__(model)
        self.bce = FocalBCE(gamma)


def count_train_instances(data_yaml: Path) -> tuple[Counter, int]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    label_dir = root / str(cfg["train"]).replace("images", "labels")
    counts = Counter()
    files = 0
    for p in label_dir.glob("*.txt"):
        files += 1
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(float(line.split()[0]))] += 1
    return counts, files


def make_class_weights(counts: Counter, nc: int, power: float, max_weight: float) -> list[float]:
    present = [counts[i] for i in range(nc) if counts[i] > 0]
    if not present:
        return [1.0] * nc
    median = float(sorted(present)[len(present) // 2])
    weights = []
    for i in range(nc):
        c = counts[i]
        w = max_weight if c <= 0 else (median / float(c)) ** power
        weights.append(min(max_weight, max(0.5, w)))
    mean = sum(weights) / len(weights)
    return [w / mean for w in weights]


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 with focal loss and class weights")
    parser.add_argument("--data", required=True)
    parser.add_argument("--base-model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", required=True)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--max-class-weight", type=float, default=4.0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--resume", default="", help="Checkpoint last.pt để tiếp tục đúng epoch đã chạy")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    nc = int(cfg["nc"])
    names = cfg["names"]

    counts, n_train = count_train_instances(data_path)
    weights = [1.0] * nc if args.no_class_weights else make_class_weights(
        counts, nc, args.weight_power, args.max_class_weight
    )
    print(f"[INFO] TRAIN images: {n_train}, instances: {sum(counts.values())}")
    for i, name in enumerate(names):
        print(f"  [{i:02d}] n={counts[i]:5d} w={weights[i]:.3f}  {name}")

    run_dir = PROJECT_ROOT / "runs"
    (run_dir / args.name).mkdir(parents=True, exist_ok=True)
    (run_dir / args.name / "class_weights.json").write_text(
        json.dumps({names[i]: {"count": counts[i], "weight": round(weights[i], 4)} for i in range(nc)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    gamma = float(args.focal_gamma)
    original_init = DetectionModel.init_criterion

    def _init_criterion(self):
        return FocalDetectionLoss(self, gamma=gamma)

    DetectionModel.init_criterion = _init_criterion
    try:
        if args.resume:
            print(f"[INFO] Resume từ checkpoint: {args.resume}")
            model = YOLO(args.resume)
            model.model.class_weights = torch.tensor(weights, dtype=torch.float32)
            model.train(resume=True)
        else:
            model = YOLO(args.base_model)
            model.model.class_weights = torch.tensor(weights, dtype=torch.float32)
            model.train(
                data=str(data_path),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=args.device,
                project=str(run_dir),
                name=args.name,
                exist_ok=True,
                patience=args.patience,
                optimizer="AdamW",
                lr0=args.lr0,
                lrf=args.lrf,
                cos_lr=True,
                close_mosaic=10,
                amp=True,
                seed=0,
                deterministic=True,
                verbose=True,
                plots=True,
            )
    finally:
        DetectionModel.init_criterion = original_init

    best_pt = Path(model.trainer.best)
    print(f"[INFO] Best checkpoint: {best_pt}")
    best_model = YOLO(str(best_pt))
    val = best_model.val(
        data=str(data_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(model.trainer.save_dir),
        name="val_best",
        exist_ok=True,
    )
    summary = {
        "name": args.name,
        "data": str(data_path),
        "base_model": args.base_model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "focal_gamma": gamma,
        "weight_power": args.weight_power,
        "max_class_weight": args.max_class_weight,
        "class_weights": {names[i]: round(weights[i], 4) for i in range(nc)},
        "val_precision": round(float(val.box.mp), 4),
        "val_recall": round(float(val.box.mr), 4),
        "val_map50": round(float(val.box.map50), 4),
        "val_map50_95": round(float(val.box.map), 4),
    }
    (Path(model.trainer.save_dir) / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[SUCCESS]", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
