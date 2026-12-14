"""Fine-tune detector đang triển khai trên tập clean-ext 82 lớp."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts._impl.yolo_safe_save import safe_save_model  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
_DATA_VERIFIED = PROJECT / "preprocessing_output" / "data_official82_clean_ext_verified.yaml"
_DATA_LEGACY = PROJECT / "preprocessing_output" / "data_official82_clean_ext.yaml"
DATA = _DATA_VERIFIED if _DATA_VERIFIED.exists() else _DATA_LEGACY
EVAL_DATA = PROJECT / "preprocessing_output" / "data_official82.yaml"
PRETRAINED = PROJECT / "backend" / "models" / "best.pt"
NAME = "vn_yolov8s_clean_ext"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 từ best.pt trên tập clean-ext 82 lớp")
    parser.add_argument("--data", type=str, default=str(DATA), help="Đường dẫn tệp data YAML")
    parser.add_argument("--base-model", type=str, default=str(PRETRAINED), help="Trọng số pretrained khởi tạo")
    parser.add_argument("--epochs", type=int, default=60, help="Số vòng huấn luyện")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh huấn luyện (640 cho GPU 4GB)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--workers", type=int, default=1, help="DataLoader workers")
    parser.add_argument("--device", default="0", help="Thiết bị train: 0, cpu, 0,1, …")
    parser.add_argument("--lr0", type=float, default=0.001, help="Learning rate khởi đầu cho AdamW")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Tên thư mục run riêng; mặc định sinh timestamp cho lượt train mới.",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Chỉ khi có cờ này mới copy best.pt vào backend/models/best.pt.",
    )
    args = parser.parse_args()

    BaseTrainer.save_model = safe_save_model
    base_path = Path(args.base_model)
    if base_path == PRETRAINED and not base_path.is_file():
        raise FileNotFoundError(f"Thiếu detector {base_path}. Hãy chỉ định --base-model.")
    print(f"[INFO] Base model: {base_path}", flush=True)

    run_name = args.run_name or f"{NAME}_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)

    model = YOLO(str(base_path))
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        optimizer="AdamW",
        lr0=args.lr0,
        mosaic=0.4,
        close_mosaic=10,
        patience=15,
        device=args.device,
        workers=args.workers,
        cache=False,
        amp=True,
        pretrained=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name=run_name,
        exist_ok=False,
    )

    best = PROJECT / "runs" / run_name / "weights" / "best.pt"
    eval_metrics: dict[str, float] = {}
    eval_yaml = EVAL_DATA if EVAL_DATA.exists() else Path(args.data)
    eval_split = "test" if eval_yaml == EVAL_DATA else "val"
    classes_with_gt = None
    if best.exists() and eval_yaml.exists():
        trained = YOLO(str(best))
        val_res = trained.val(
            data=str(eval_yaml),
            split=eval_split,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            agnostic_nms=True,
            conf=0.001,
            iou=0.7,
        )
        eval_metrics = {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "map50": round(float(val_res.box.map50), 4),
            "map50_95": round(float(val_res.box.map), 4),
        }
        try:
            classes_with_gt = int(len(set(int(i) for i in val_res.box.ap_class_index)))
        except Exception:
            classes_with_gt = None

    checkpoint_hash = _sha256(best) if best.exists() else None
    training_config = {
        "model_name": base_path.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "cos_lr": True,
        "mosaic": 0.4,
        "close_mosaic": 10,
        "patience": 15,
    }
    evaluation = {
        "source": str(Path("runs") / run_name / "metrics.json"),
        "dataset": eval_yaml.name,
        "split": eval_split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "nms_iou": 0.7,
        "ap_conf": 0.001,
        "agnostic_nms": True,
        "device": str(args.device),
        "classes_with_gt": classes_with_gt,
        "total_classes": len(getattr(model, "names", {}) or {}),
        **eval_metrics,
    }

    run_metrics = {
        "schema_version": 2,
        "run_name": run_name,
        "model": {
            "name": "YOLOv8s fine-tuned (clean-ext)",
            "checkpoint": str(best),
            "sha256": checkpoint_hash,
            "classes": len(getattr(model, "names", {}) or {}),
        },
        "training": training_config,
        "evaluation": evaluation,
        "deployed": bool(args.deploy),
    }
    run_metrics_path = PROJECT / "runs" / run_name / "metrics.json"
    run_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    run_metrics_path.write_text(json.dumps(run_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    deployed_to = None
    if args.deploy and best.exists():
        target_pt = PROJECT / "backend" / "models" / "best.pt"
        target_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target_pt)
        deployed_to = str(target_pt)
        if _sha256(target_pt) != checkpoint_hash:
            raise RuntimeError("Checkpoint deploy hash mismatch")
        if eval_metrics:
            (PROJECT / "backend" / "models" / "metrics.json").write_text(
                json.dumps(run_metrics, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    elif best.exists():
        print("[KEEP] Không deploy: thiếu cờ --deploy. backend/models/best.pt giữ nguyên.")

    payload = {
        "run_name": run_name,
        "base": str(base_path),
        "best": str(best),
        "checkpoint_sha256": checkpoint_hash,
        "metrics": str(run_metrics_path),
        "deployed_to": deployed_to,
        "exists": best.exists(),
        "data": str(args.data),
        **training_config,
        **eval_metrics,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    (PROJECT / "preprocessing_output" / "clean_ext_train_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
