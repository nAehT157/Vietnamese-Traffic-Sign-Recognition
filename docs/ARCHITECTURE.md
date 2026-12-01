# Kiến trúc Hệ thống — VN-TSR (Đề tài 19: Nhận dạng Biển báo Giao thông Việt Nam)

## 1. Sơ đồ Kiến trúc Phân tầng (Service-Oriented Architecture)

```text
Frontend Web SPA (frontend/, ES Modules :3000 / :5050)
       │
       │  HTTP JSON / Multipart RESTful API (/api/v1/*)
       ▼
Flask RESTful API Service (backend/app/api/v1_routes.py :5050)
       │
       ├──► Tầng Tiền xử lý Ảnh số OpenCV (backend/app/services/vision_engine.py)
       │      ├─ S0: Ảnh đầu vào & Giả lập suy giảm môi trường (Nhiễu, Mờ, Phơi sáng, Xoay)
       │      ├─ S1: Lọc song phương bảo toàn biên (cv2.bilateralFilter)
       │      ├─ S2: Cân bằng tương phản cục bộ kênh độ chói L (CIE LAB CLAHE + Histogram)
       │      └─ S3: Phân đoạn không gian màu HSV + Đóng/Mở hình thái học + Biên Canny
       │
       └──► Tầng Phát hiện & Phân loại Lai (Hybrid Inference Engine)
              ├─ Nhánh Deep Learning: Ultralytics YOLOv8 (.pt trong backend/models/)
              └─ Nhánh Classical Baseline: Lọc Contour/NMS + Đa giác/Độ tròn + Tương quan QCVN 41:2019
```

## 2. Phân tách Thư mục Chuẩn

- `frontend/`: Giao diện Web thuần SPA sử dụng ES Modules (`src/components`, `src/features`, `src/lib`, `src/styles`, `public/fonts`), không phụ thuộc template phía máy chủ.
- `backend/`: Dịch vụ Python Flask theo mô hình App Factory (`app/core`, `app/domain`, `app/services`, `app/api`, `models/`, `tests/`).
- `dataset/`: Quy chuẩn lưu trữ bộ dữ liệu Kaggle `maitam/vietnamese-traffic-signs`.
- `scripts/`: Bộ công cụ CLI cho tiền xử lý dữ liệu (`preprocessing_yolo.py`), huấn luyện (`train_yolo.py`) và suy luận độc lập (`detect_yolo.py`).
- `ops/`: Cấu hình vận hành và bộ tham số mẫu cho kịch bản bảo vệ đồ án.
- `docs/`: Trung tâm tài liệu kiến trúc, đặc tả API, kịch bản chạy demo và học liệu môn học.
