"""
Huấn luyện Tầng 1 — YOLO phát hiện 4 siêu nhóm biển báo QCVN 41:2019:
  0: prohibitory  (Biển báo cấm)
  1: warning      (Biển cảnh báo nguy hiểm)
  2: mandatory    (Biển hiệu lệnh)
  3: informatory  (Biển chỉ dẫn & biển phụ)

Cấu hình chuẩn an toàn cho biển báo:
  - Tắt tuyệt đối `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`.
  - Độ phân giải `imgsz=800` (tối ưu cho biển nhỏ ở xa), `cos_lr=True`, `close_mosaic=15`.
  - Lưu trọng số tại `backend/models/best_4group.pt` (thêm `--deploy` để đặt làm `backend/models/best.pt`).

Ví dụ chạy:
    python scripts/train_yolo_4group.py --base-model yolo11s.pt --epochs 80 --imgsz 800 --batch 16 --deploy
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = PROJECT_ROOT / "preprocessing_output" / "data_4group.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 4-Supergroup YOLO Traffic Sign Detector")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="Đường dẫn data_4group.yaml")
    parser.add_argument("--base-model", type=str, default="yolo11s.pt", help="Trọng số gốc (yolo11s.pt hoặc yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=80, help="Số epoch huấn luyện")
    parser.add_argument("--imgsz", type=int, default=800, help="Kích thước ảnh huấn luyện (khuyến nghị 800)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (nếu GPU 4GB dùng 8)")
    parser.add_argument("--workers", type=int, default=2, help="Số worker nạp dữ liệu")
    parser.add_argument("--lr0", type=float, default=0.005, help="Learning rate khởi đầu")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--device", type=str, default="", help="Thiết bị (''=tự chọn, '0'=GPU 0, 'cpu')")
    parser.add_argument("--resume", type=str, default=None, help="Tiếp tục từ checkpoint last.pt")
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Sao chép trực tiếp thành backend/models/best.pt và cập nhật backend/models/metrics.json",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {data_path}.\n"
            "Hãy chạy `python scripts/prepare_4group_dataset.py --sources ...` trước."
        )

    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {resume_path}")
        model = YOLO(str(resume_path))
    else:
        model = YOLO(args.base_model)

    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        lr0=args.lr0,
        patience=args.patience,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        perspective=0.0005,
        mosaic=0.8,
        close_mosaic=15,
        project=str(PROJECT_ROOT / "runs"),
        name="vn_traffic_yolo_4group",
        exist_ok=True,
        resume=bool(args.resume),
    )
    if args.device:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    best_pt = Path(model.trainer.best)
    if not best_pt.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất: {best_pt}")

    val_metrics = model.val(
        data=str(data_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        agnostic_nms=True,
        project=str(model.trainer.save_dir),
        name="val_4group",
    )

    summary = {
        "stage": "stage1_4supergroup_detector",
        "model_name": args.base_model,
        "num_classes": 4,
        "supergroups": ["prohibitory", "warning", "mandatory", "informatory"],
        "epochs": int(model.trainer.epoch + 1),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "fliplr": 0.0,
        "erasing": 0.0,
        "cos_lr": True,
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "map50": round(float(val_metrics.box.map50), 4),
        "map50_95": round(float(val_metrics.box.map), 4),
    }

    models_dir = PROJECT_ROOT / "backend" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_4g = models_dir / "best_4group.pt"
    shutil.copy2(best_pt, target_4g)
    (models_dir / "metrics_4group.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SUCCESS] Đã lưu YOLO 4 siêu nhóm vào: {target_4g}")

    if args.deploy:
        shutil.copy2(best_pt, models_dir / "best.pt")
        (models_dir / "metrics.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[DEPLOY] Đã kích hoạt {models_dir / 'best.pt'} (4 siêu nhóm) làm mô hình mặc định.")


if __name__ == "__main__":
    main()
