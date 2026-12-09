"""
Script CLI nhận diện biển báo giao thông Việt Nam trên ẢNH TĨNH bằng Ultralytics YOLO + OpenCV.
Hỗ trợ 1 ảnh tĩnh hoặc cả thư mục ảnh tĩnh (không xử lý video/webcam).

Mặc định:
  - Bật tiền xử lý Bilateral + LAB-CLAHE đồng bộ với pipeline huấn luyện (`--no-preprocess` để tắt).
  - Bật `agnostic_nms=True` chống trùng nhãn đa lớp trên cùng 1 biển báo.
  - Ánh xạ chính xác 1-1 nhãn YOLO sang mã QCVN 41:2019/BGTVT.

Ví dụ sử dụng:
    # Nhận diện 1 ảnh tĩnh và lưu kết quả
    .venv\\Scripts\\python.exe scripts/detect_yolo.py --model backend/models/best.pt --source sample.jpg --save-dir outputs/

    # Nhận diện hàng loạt toàn bộ ảnh trong thư mục ở độ phân giải 800px
    .venv\\Scripts\\python.exe scripts/detect_yolo.py --model backend/models/best.pt --source test_images/ --imgsz 800 --save-dir outputs/
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Chỉ hỗ trợ tệp ảnh tĩnh ({', '.join(sorted(IMAGE_EXTENSIONS))}): {source}")
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"Không tìm thấy tệp ảnh tĩnh nào trong thư mục: {source}")
        return files
    raise FileNotFoundError(f"Không tìm thấy đường dẫn ảnh hoặc thư mục: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nhận diện biển báo giao thông trên ảnh tĩnh (YOLO + OpenCV)")
    parser.add_argument("--model", type=str, default="backend/models/best.pt", help="Đường dẫn tệp trọng số .pt")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn tệp ảnh tĩnh hoặc thư mục ảnh tĩnh")
    parser.add_argument("--conf", type=float, default=0.45, help="Ngưỡng tin cậy YOLO (mặc định 0.45)")
    parser.add_argument("--iou", type=float, default=0.45, help="Ngưỡng NMS IoU (mặc định 0.45)")
    parser.add_argument("--imgsz", type=int, default=640, choices=[640, 800, 960], help="Kích thước ảnh suy luận YOLO")
    parser.add_argument("--no-preprocess", action="store_true", help="Tắt tiền xử lý Bilateral + LAB-CLAHE")
    parser.add_argument("--no-agnostic-nms", action="store_true", help="Tắt lọc chồng lấn đa lớp (Agnostic NMS)")
    parser.add_argument("--save-dir", type=str, default="", help="Thư mục lưu ảnh kết quả đã gắn nhãn")
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ xem ảnh kết quả (chỉ áp dụng khi nạp 1 ảnh)")
    args = parser.parse_args()

    source_path = Path(args.source)
    images = collect_images(source_path)

    engine = TrafficSignVisionEngine(PROJECT_ROOT / "backend" / "models", PROJECT_ROOT)
    model_path = Path(args.model)
    if model_path.exists():
        ok, msg = engine.load_yolo_weights(model_path)
        print(f"[INFO] {msg}")
        if not ok:
            raise RuntimeError(msg)
    elif engine.yolo_model is None:
        raise FileNotFoundError(f"Không tìm thấy trọng số YOLO tại: {model_path}")

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "detector_mode": "yolo",
        "yolo_conf": args.conf,
        "yolo_iou": args.iou,
        "yolo_imgsz": args.imgsz,
        "agnostic_nms": not args.no_agnostic_nms,
        "enable_bilateral": not args.no_preprocess,
        "enable_clahe": not args.no_preprocess,
    }

    total_signs = 0
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Không đọc được ảnh: {img_path}")
            continue

        result = engine.process_frame(bgr, params)
        dets = result["detections"]
        total_signs += len(dets)
        print(f"\n[IMAGE] {img_path.name} ({result['timing']['total_ms']:.1f} ms) -> {len(dets)} biển báo:")
        for idx, d in enumerate(dets, start=1):
            print(f"  #{idx} {d['code']:10s} | {d['name_vi']} | conf={d['confidence']:.3f} | bbox={d['bbox_px']}")

        s4_url = result["stages"][4]["image_url"]
        _, b64_data = s4_url.split(",", 1)
        annotated = cv2.imdecode(np.frombuffer(base64.b64decode(b64_data), dtype=np.uint8), cv2.IMREAD_COLOR)

        if save_dir is not None and annotated is not None:
            out_file = save_dir / f"{img_path.stem}_detected.jpg"
            cv2.imwrite(str(out_file), annotated)
            print(f"  [SAVED] {out_file}")

        if args.show and len(images) == 1 and annotated is not None:
            cv2.imshow("VN-TSR Static Image Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    print(f"\n[DONE] Đã xử lý {len(images)} ảnh tĩnh, tổng cộng phát hiện {total_signs} biển báo.")


if __name__ == "__main__":
    main()
