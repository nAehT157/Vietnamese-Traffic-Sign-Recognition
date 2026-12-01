"""
Script độc lập nhận diện biển báo giao thông bằng Ultralytics YOLO trên Ảnh, Video hoặc Webcam
(theo luồng thực hành chuẩn Ultralytics + OpenCV).

Ví dụ sử dụng:
    # Nhận diện trên ảnh
    .venv\\Scripts\\python.exe scripts/detect_yolo.py --model models/best.pt --source path/to/image.jpg

    # Nhận diện trên video (.mp4)
    .venv\\Scripts\\python.exe scripts/detect_yolo.py --model models/best.pt --source path/to/video.mp4

    # Nhận diện trực tiếp qua Webcam
    .venv\\Scripts\\python.exe scripts/detect_yolo.py --model models/best.pt --source 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def apply_preprocessing(frame):
    """Tiền xử lý khử nhiễu Bilateral + cân bằng tương phản LAB-CLAHE đồng bộ với đồ án."""
    denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=40, sigmaSpace=40)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def main():
    parser = argparse.ArgumentParser(description="Nhận diện biển báo giao thông bằng YOLO + OpenCV")
    parser.add_argument("--model", type=str, default="backend/models/best.pt", help="Đường dẫn file trọng số .pt (ví dụ: backend/models/best.pt)")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn ảnh, video hoặc '0' cho webcam")
    parser.add_argument("--conf", type=float, default=0.40, help="Ngưỡng độ tin cậy (Confidence threshold)")
    parser.add_argument("--iou", type=float, default=0.45, help="Ngưỡng NMS IoU")
    parser.add_argument("--preprocess", action="store_true", help="Bật tiền xử lý Bilateral + LAB-CLAHE trước khi đưa vào YOLO")
    parser.add_argument("--save", type=str, default="", help="Đường dẫn lưu ảnh/video kết quả (tùy chọn)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[WARN] Chưa tìm thấy {model_path}, chuyển sang trọng số mặc định yolov8n.pt để kiểm thử luồng chạy.")
        model = YOLO("yolov8n.pt")
    else:
        model = YOLO(str(model_path))

    # Trường hợp nguồn là Ảnh tĩnh
    if args.source != "0" and Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(args.source)
        if img is None:
            raise ValueError(f"Không đọc được ảnh: {args.source}")
        proc = apply_preprocessing(img) if args.preprocess else img
        results = model.predict(source=proc, conf=args.conf, iou=args.iou, verbose=False)
        annotated = results[0].plot()
        if args.save:
            cv2.imwrite(args.save, annotated)
            print(f"[INFO] Đã lưu ảnh kết quả tại: {args.save}")
        cv2.imshow("YOLO Traffic Sign Recognition", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Trường hợp nguồn là Video hoặc Webcam
    cap_src = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video/camera: {args.source}")

    writer = None
    if args.save:
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

    print("[INFO] Đang chạy nhận diện YOLO thời gian thực. Nhấn phím 'q' để thoát.")
    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        proc = apply_preprocessing(frame) if args.preprocess else frame
        results = model.predict(source=proc, conf=args.conf, iou=args.iou, verbose=False)
        annotated = results[0].plot()
        fps = 1.0 / max(1e-3, time.perf_counter() - t0)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 118), 2, cv2.LINE_AA)
        if writer is not None:
            writer.write(annotated)
        cv2.imshow("YOLO Traffic Sign Recognition", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
