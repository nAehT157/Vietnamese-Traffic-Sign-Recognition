"""
Huấn luyện mô hình Ultralytics YOLOv8 nhận diện biển báo giao thông Việt Nam trên ảnh tĩnh.
Tương thích trực tiếp với đầu ra `data.yaml` từ `scripts/preprocessing_yolo.py`
và tự động xuất `backend/models/best.pt` + `backend/models/metrics.json`.

Cải tiến so với bản cũ:
  - Tắt tuyệt đối `fliplr=0.0` và `flipud=0.0` để không đảo ngược nhãn biển rẽ trái/phải,
    ngã ba trái/phải, thu hẹp trái/phải và chữ số giới hạn tốc độ (40/50/60/80).
  - Tắt `erasing=0.0` để không xóa mất ký hiệu lõi của biển báo nhỏ.
  - Giảm biến dạng màu HSV (`hsv_h=0.01, hsv_s=0.3, hsv_v=0.3`), bật `cos_lr=True`,
    `close_mosaic=15`, `patience=25`, khuyến nghị `yolov8s.pt` ở `imgsz=800`.

Ví dụ chạy sau khi chạy `scripts/preprocessing_yolo.py`:
    .venv\\Scripts\\python.exe scripts/train_yolo.py --base-model yolov8s.pt --epochs 100 --imgsz 800 --batch 16
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = PROJECT_ROOT / "preprocessing_output" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on Vietnamese Traffic Signs Dataset (traffic-sign safe augmentations)"
    )
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="Đường dẫn tới tệp data.yaml")
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolov8s.pt",
        help="Trọng số khởi tạo (khuyến nghị yolov8s.pt hoặc yolov8m.pt cho 52 lớp)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Số vòng huấn luyện (epochs)")
    parser.add_argument("--imgsz", type=int, default=800, help="Kích thước ảnh đầu vào (khuyến nghị 800 cho biển báo nhỏ)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--workers", type=int, default=2, help="Số worker nạp dữ liệu (nên dùng 0-2 trên Windows)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Learning rate khởi đầu")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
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
        mosaic=0.8,
        close_mosaic=15,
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
        agnostic_nms=True,
        project=str(model.trainer.save_dir),
        name="test",
    )

    summary = {
        "model_name": args.base_model,
        "epochs": model.trainer.epoch + 1,
        "imgsz": train_args.imgsz,
        "batch": train_args.batch,
        "workers": train_args.workers,
        "fliplr": 0.0,
        "erasing": 0.0,
        "cos_lr": True,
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
