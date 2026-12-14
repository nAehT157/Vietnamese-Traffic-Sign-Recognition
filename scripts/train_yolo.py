"""
Huấn luyện mô hình Ultralytics YOLOv8 nhận diện biển báo giao thông Việt Nam trên ảnh tĩnh.
Tương thích trực tiếp với đầu ra `data.yaml` từ `scripts/preprocessing_yolo.py`.
Mỗi lượt train ghi vào `runs/<run-name>/`; chỉ copy checkpoint vào
`backend/models/best.pt` khi truyền rõ cờ `--deploy`.

Cải tiến so với bản cũ:
  - Tắt tuyệt đối `fliplr=0.0` và `flipud=0.0` để không đảo ngược nhãn biển rẽ trái/phải,
    ngã ba trái/phải, thu hẹp trái/phải và chữ số giới hạn tốc độ (40/50/60/80).
  - Tắt `erasing=0.0` để không xóa mất ký hiệu lõi của biển báo nhỏ.
  - Giảm biến dạng màu HSV (`hsv_h=0.01, hsv_s=0.3, hsv_v=0.3`), bật `cos_lr=True`,
    `close_mosaic=10`, `patience=15`, mặc định `imgsz=640`, `batch=8`.

Ví dụ fine-tune bộ trọng số đang triển khai:
    .venv\\Scripts\\python.exe scripts/train_yolo.py --epochs 100 --imgsz 800 --batch 16
    # Train + deploy trong cùng lượt (chỉ khi thực sự muốn thay model chính):
    .venv\\Scripts\\python.exe scripts/train_yolo.py --run-name my_run --deploy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts._impl.eval_target import choose_eval_target  # noqa: E402

_DATA_VERIFIED = PROJECT_ROOT / "preprocessing_output" / "data_official82_clean_ext_verified.yaml"
_DATA_LEGACY = PROJECT_ROOT / "preprocessing_output" / "data_official82_clean_ext.yaml"
DEFAULT_DATA_YAML = _DATA_VERIFIED if _DATA_VERIFIED.exists() else _DATA_LEGACY
DEFAULT_BASE_MODEL = PROJECT_ROOT / "backend" / "models" / "best.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 từ detector hiện tại trên dữ liệu biển báo Việt Nam"
    )
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="Đường dẫn tới tệp data.yaml")
    parser.add_argument(
        "--base-model",
        type=str,
        default=str(DEFAULT_BASE_MODEL),
        help="Trọng số khởi tạo (mặc định: backend/models/best.pt)",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Số vòng huấn luyện (epochs)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào (640 tối ưu cho GPU 4GB)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 tối ưu cho GPU 4GB)")
    parser.add_argument("--workers", type=int, default=1, help="Số worker nạp dữ liệu (nên dùng 1 trên Windows)")
    parser.add_argument("--lr0", type=float, default=0.001, help="Learning rate khởi đầu cho fine-tune AdamW")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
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
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="CHECKPOINT",
        help="Tiếp tục từ checkpoint last.pt",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp cấu hình dataset tại: {data_path}\n"
            "Hãy dựng tập clean-ext bằng scripts/build_datasets.py clean-ext hoặc truyền --data."
        )

    resume_path = Path(args.resume).resolve() if args.resume else None
    if resume_path:
        if not resume_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để tiếp tục: {resume_path}")
        print(f"[INFO] Tiếp tục huấn luyện từ checkpoint: {resume_path}")
        model = YOLO(str(resume_path))
    else:
        base_path = Path(args.base_model)
        if base_path == DEFAULT_BASE_MODEL and not base_path.is_file():
            raise FileNotFoundError(f"Thiếu detector {base_path}. Hãy chỉ định --base-model.")
        print(f"[INFO] Khởi tạo mô hình YOLO từ: {args.base_model}")
        model = YOLO(args.base_model)

    from ultralytics.engine.trainer import BaseTrainer
    from scripts._impl.yolo_safe_save import safe_save_model

    BaseTrainer.save_model = safe_save_model

    # Each new training run gets its own directory; resume keeps the old name.
    run_name = args.run_name
    if not run_name:
        if resume_path:
            run_name = resume_path.parents[1].name
        else:
            run_name = f"vn_yolov8s_clean_ext_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)

    # Traffic-sign-safe training configuration:
    # - fliplr=0.0 & flipud=0.0: NEVER mirror directional arrows or speed-limit digits!
    # - erasing=0.0: NEVER erase inner symbol cores of small signs!
    # - conservative HSV jitter: keep red/yellow/blue QCVN chromatic cues faithful!
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        optimizer="AdamW",
        lr0=args.lr0,
        patience=args.patience,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=8.0,
        translate=0.1,
        scale=0.4,
        perspective=0.0005,
        mosaic=0.4,
        close_mosaic=10,
        plots=True,
        project=str(PROJECT_ROOT / "runs"),
        name=run_name,
        exist_ok=bool(resume_path),
        resume=bool(resume_path),
    )

    best_pt = model.trainer.best
    if not best_pt.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất: {best_pt}")

    train_args = model.trainer.args
    eval_target = choose_eval_target(
        data_path,
        PROJECT_ROOT,
        model_names=getattr(model, "names", None),
    )
    if not eval_target["class_order_ok"]:
        raise RuntimeError(
            "Thứ tự/tên lớp giữa YAML huấn luyện, YAML đánh giá và model không khớp: "
            f"{eval_target['class_mismatch']}"
        )
    eval_split = str(eval_target["split"])
    print(
        f"[EVAL] yaml={eval_target['eval_yaml']} split={eval_split} "
        f"reason={eval_target['reason']} images={eval_target['manifest']['image_count']} "
        f"labels={eval_target['manifest']['label_count']} "
        f"manifest={eval_target['manifest']['manifest_sha256'][:16]}",
        flush=True,
    )
    val_metrics = model.val(
        data=str(eval_target["eval_yaml"]),
        split=eval_split,
        imgsz=train_args.imgsz,
        batch=train_args.batch,
        workers=train_args.workers,
        agnostic_nms=True,
        project=str(model.trainer.save_dir),
        name=f"eval_{eval_split}",
    )

    summary = {
        "model_name": args.base_model,
        "run_name": run_name,
        "epochs": model.trainer.epoch + 1,
        "imgsz": train_args.imgsz,
        "batch": train_args.batch,
        "workers": train_args.workers,
        "fliplr": 0.0,
        "erasing": 0.0,
        "cos_lr": True,
        "resumed_from": resume_path.name if resume_path else None,
        "checkpoint": {
            "path": str(best_pt),
            "sha256": _sha256(best_pt),
        },
        "data": {
            "requested_yaml": str(data_path),
            "requested_yaml_sha256": _sha256(data_path),
            "eval_yaml": eval_target["eval_yaml"],
            "eval_yaml_sha256": _sha256(Path(eval_target["eval_yaml"])),
            "split": eval_split,
            "manifest": eval_target["manifest"],
            "class_order_ok": eval_target["class_order_ok"],
        },
        "config": {
            "imgsz": train_args.imgsz,
            "batch": train_args.batch,
            "workers": train_args.workers,
            "optimizer": "AdamW",
            "lr0": args.lr0,
            "patience": args.patience,
            "cos_lr": True,
            "fliplr": 0.0,
            "flipud": 0.0,
            "erasing": 0.0,
        },
        "eval_target": eval_target,
        "eval_split": eval_split,
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "map50": round(float(val_metrics.box.map50), 4),
        "map50_95": round(float(val_metrics.box.map), 4),
        "deployed": bool(args.deploy),
    }
    classes_with_gt = None
    try:
        classes_with_gt = int(len(set(int(i) for i in val_metrics.box.ap_class_index)))
    except Exception:
        classes_with_gt = None
    summary["schema_version"] = 2
    summary["model"] = {
        "name": "YOLOv8s fine-tuned (train_yolo)",
        "checkpoint": str(best_pt),
        "sha256": summary["checkpoint"]["sha256"],
        "classes": len(getattr(model, "names", {}) or {}),
    }
    summary["evaluation"] = {
        "source": str(Path("runs") / run_name / "metrics.json"),
        "dataset": Path(eval_target["eval_yaml"]).name,
        "split": eval_split,
        "images": eval_target["manifest"]["image_count"],
        "labels": eval_target["manifest"]["label_count"],
        "gt_boxes": eval_target["manifest"]["gt_boxes"],
        "classes_with_gt": classes_with_gt,
        "total_classes": len(getattr(model, "names", {}) or {}),
        "imgsz": train_args.imgsz,
        "batch": train_args.batch,
        "nms_iou": 0.7,
        "ap_conf": 0.001,
        "agnostic_nms": True,
        "device": str(train_args.device),
        "precision": summary["precision"],
        "recall": summary["recall"],
        "map50": summary["map50"],
        "map50_95": summary["map50_95"],
    }
    summary["training"] = {
        "epochs": summary["epochs"],
        "imgsz": train_args.imgsz,
        "batch": train_args.batch,
        "workers": train_args.workers,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "patience": args.patience,
        "cos_lr": True,
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
    }

    # Metrics always stay with the run, so they are traceable to this checkpoint.
    run_metrics_path = Path(model.trainer.save_dir) / "metrics.json"
    run_metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SUCCESS] Metrics của lượt train: {run_metrics_path}")

    if args.deploy:
        models_dir = PROJECT_ROOT / "backend" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        target_pt = models_dir / "best.pt"
        shutil.copy2(best_pt, target_pt)
        deployed_hash = _sha256(target_pt)
        if deployed_hash != summary["checkpoint"]["sha256"]:
            raise RuntimeError("Checkpoint deploy hash mismatch")
        metrics_path = models_dir / "metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SUCCESS] Đã deploy best.pt và metrics.json vào: {models_dir}")
    else:
        print("[KEEP] Không deploy: thiếu cờ --deploy. backend/models/best.pt giữ nguyên.")


if __name__ == "__main__":
    main()
