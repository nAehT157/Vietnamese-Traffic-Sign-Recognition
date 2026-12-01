"""
Huấn luyện mô hình Ultralytics YOLOv8 nhận diện biển báo giao thông Việt Nam.
Tương thích trực tiếp với đầu ra `data.yaml` từ `preprocessing_yolo.py` của nhóm
và tự động xuất `models/best.pt` + `models/metrics.json` cho giao diện Web Demo.

Cách chạy sau khi đã chạy `preprocessing_yolo.py`:
    .venv\\Scripts\\python.exe scripts/train_yolo.py --epochs 50 --imgsz 640 --batch 16
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = (
    PROJECT_ROOT
    / "preprocessing_output"
    / "data.yaml"
)


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Vietnamese Traffic Signs Dataset")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="Đường dẫn tới tệp data.yaml")
    parser.add_argument("--base-model", type=str, default="yolov8n.pt", help="Trọng số khởi tạo (yolov8n.pt, yolov8s.pt...)")
    parser.add_argument("--epochs", type=int, default=50, help="Số vòng huấn luyện (epochs)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào (chuẩn hóa 640x640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Số worker nạp dữ liệu (nên dùng 0-2 trên Windows)",
    )
    parser.add_argument("--lr0", type=float, default=0.01, help="Learning rate khởi đầu")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="CHECKPOINT",
        help="Tiếp tục từ checkpoint last.pt (giữ optimizer và số epoch đã chạy)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp cấu hình dataset tại: {data_path}\n"
            "Hãy chạy `scripts/preprocessing_yolo.py` trước để sinh "
            "thư mục preprocessing_output/yolo_final/ và data.yaml."
        )

    resume_path = Path(args.resume).resolve() if args.resume else None
    if resume_path:
        if not resume_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để tiếp tục: {resume_path}")
        print(f"[INFO] Tiếp tục huấn luyện từ checkpoint: {resume_path}")
        model = YOLO(str(resume_path))
    else:
        print(f"[INFO] Khởi tạo mô hình YOLO từ: {args.base_model}")
        model = YOLO(args.base_model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        lr0=args.lr0,
        project=str(PROJECT_ROOT / "runs"),
        name="vn_traffic_yolo",
        exist_ok=True,
        resume=bool(resume_path),
    )

    best_pt = model.trainer.best
    if not best_pt.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất: {best_pt}")

    train_args = model.trainer.args
    val_metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=train_args.imgsz,
        batch=train_args.batch,
        workers=train_args.workers,
        project=str(model.trainer.save_dir),
        name="test",
    )

    summary = {
        "model_name": args.base_model,
        "epochs": model.trainer.epoch + 1,
        "imgsz": train_args.imgsz,
        "batch": train_args.batch,
        "workers": train_args.workers,
        "resumed_from": resume_path.name if resume_path else None,
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "map50": round(float(val_metrics.box.map50), 4),
        "map50_95": round(float(val_metrics.box.map), 4),
    }

    models_dir = PROJECT_ROOT / "backend" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_pt = models_dir / "best.pt"
    shutil.copy2(best_pt, target_pt)
    print(f"[SUCCESS] Đã sao chép trọng số tốt nhất vào: {target_pt}")

    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SUCCESS] Đã lưu kết quả đánh giá thực nghiệm vào: {metrics_path}")


if __name__ == "__main__":
    main()
