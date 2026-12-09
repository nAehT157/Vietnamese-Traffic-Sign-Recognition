# VN-TSR — Hệ thống Nhận dạng Biển báo Giao thông Việt Nam trên Ảnh tĩnh

> **Đồ án cuối kỳ môn Xử lý ảnh số (Đề tài 19): Hệ thống nhận dạng biển báo giao thông Việt Nam (QCVN 41:2019/BGTVT) tập trung hoàn toàn cho ảnh tĩnh, kết hợp chuỗi tiền xử lý OpenCV minh bạch 5 bước (`S0 → S4`) và suy luận Ultralytics YOLOv8.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV 4.x](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF.svg?style=flat-square)](https://docs.ultralytics.com/)
[![Flask REST API](https://img.shields.io/badge/Flask-RESTful%20API-000000.svg?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)

---

## 1. Phạm vi & Kiến trúc hệ thống

**VN-TSR** chỉ xử lý **ảnh tĩnh** (tải tệp JPG/PNG/WebP/BMP, kéo thả, dán từ clipboard `Ctrl+V`, hoặc chọn cảnh mẫu QCVN). Chức năng video/webcam/dashcam đã được loại bỏ khỏi mã nguồn để tập trung tối đa vào độ chính xác nhận diện biển báo trên ảnh tĩnh.

```text
Frontend Web SPA (frontend/, ES Modules — 2 tab: Phòng thí nghiệm ảnh & Thực nghiệm/QCVN)
       │
       │  HTTP JSON / Multipart RESTful API (/api/v1/*)
       ▼
Flask RESTful API Service (backend/app/api/v1_routes.py :5050)
       │
       ├──► Tầng Tiền xử lý Ảnh số OpenCV (tối đa 1280px cạnh dài)
       │      ├─ S0: Ảnh tĩnh đầu vào & giả lập suy giảm môi trường (nhiễu, mờ, sáng, xoay)
       │      ├─ S1: Lọc song phương bảo toàn biên (Bilateral Filter)
       │      ├─ S2: Cân bằng tương phản cục bộ kênh L (CIE LAB CLAHE) + Histogram
       │      └─ S3: Phân đoạn màu HSV + Hình thái học + Trích biên Canny
       │
       └──► Tầng Phát hiện & Phân loại Ảnh tĩnh (S4)
              ├─ Ultralytics YOLOv8 (.pt): 52 lớp, ánh xạ chính xác 1-1 mã QCVN, Agnostic NMS
              ├─ OpenCV Baseline: Tương quan NCC không âm (đã siết ngưỡng chống báo giả)
              └─ Hybrid: YOLO chính + bổ sung OpenCV lọc chặt cho cảnh đồ họa QCVN
```

---

## 2. Các cải tiến giảm tỷ lệ nhận diện sai

1. **Ánh xạ chính xác 1-1 cho toàn bộ 52 lớp YOLO → QCVN 41:2019** (`backend/app/domain/catalog.py`): loại bỏ hoàn toàn kiểu so khớp chuỗi con gây đổi sai nhãn (ví dụ lỗi `Cấm dừng và đỗ xe` bị biến thành `P.122 STOP`, hay `Cấm rẽ phải và quay đầu` bị gán nhầm thành `P.123b`).
2. **Loại bỏ nhiễu False Positive từ nhánh OpenCV** (`backend/app/services/vision_engine.py`):
   - Khi tải lên ảnh thực tế và đã nạp `best.pt`, giao diện tự động chọn **Ultralytics YOLO thuần** thay vì ép chạy thêm OpenCV lên đèn xe/biển quảng cáo.
   - Nhánh OpenCV chuyển sang tương quan NCC không âm `max(0, corr)`, thêm cổng kiểm tra đồng thời hình ảnh + màu sắc + độ tương đồng và bỏ sàn độ tin cậy giả `52%`.
3. **Lọc chồng lấn đa lớp (`agnostic_nms=True`) & tùy chọn `imgsz` (`640/800/960`)**: ngăn 2 lớp khác nhau cùng gắn lên một biển báo và tăng độ chi tiết cho biển báo nhỏ trên ảnh tĩnh.
4. **Sửa lỗi cấu hình huấn luyện YOLO (`scripts/train_yolo.py`, `scripts/preprocessing_yolo.py`)**:
   - Tắt tuyệt đối **`fliplr=0.0` và `flipud=0.0`** (tránh lật ngược nhãn trái/phải và đảo gương chữ số tốc độ `40/50/60/80`).
   - Tắt **`erasing=0.0`**, giảm biến dạng màu `hsv_s=0.3`, `hsv_v=0.3`, bật `cos_lr=True`, `close_mosaic=15`, nâng mặc định khuyến nghị lên `yolov8s.pt` ở `imgsz=800`.
5. **Đồng bộ tiền xử lý CLI ảnh tĩnh (`scripts/detect_yolo.py`)**: chỉ xử lý 1 ảnh tĩnh hoặc thư mục ảnh tĩnh, bật mặc định tiền xử lý Bilateral + LAB-CLAHE và `agnostic_nms=True`.

---

## 3. Cấu trúc thư mục

```text
.
├── backend/
│   ├── app/
│   │   ├── api/v1_routes.py         # RESTful API: /health, /bootstrap, /process, /models
│   │   ├── core/config.py           # Cấu hình môi trường & đường dẫn
│   │   ├── domain/catalog.py        # Danh mục QCVN 41:2019 & bảng ánh xạ chính xác 52 lớp
│   │   └── services/
│   │       ├── vision_engine.py     # Pipeline xử lý ảnh tĩnh 5 bước (S0..S4)
│   │       └── sample_scenes.py     # Bộ vẽ 18 mẫu QCVN & 6 cảnh mẫu tĩnh
│   ├── models/                      # Trọng số YOLO (best.pt, metrics.json)
│   ├── tests/test_vision_api.py     # Kiểm thử API, ánh xạ 52 lớp, chống báo giả & 12/12 mẫu
│   └── main.py
├── frontend/
│   ├── index.html                   # Giao diện 2 tab: Phòng thí nghiệm ảnh & Thực nghiệm/QCVN
│   └── src/
│       ├── components/              # Bàn soi kéo rèm, biểu đồ Histogram, sổ kết quả ROI
│       ├── features/                # pipelineLab.js, modelManager.js, qcvnCatalog.js
│       ├── lib/apiClient.js
│       └── styles/
├── scripts/
│   ├── download_dataset.py          # Tải dataset Kaggle maitam/vietnamese-traffic-signs
│   ├── preprocessing_yolo.py        # Tiền xử lý Bilateral + LAB-CLAHE + Resize/Pad (mặc định 800px)
│   ├── train_yolo.py                # Huấn luyện YOLOv8 an toàn cho biển báo (fliplr=0, erasing=0)
│   └── detect_yolo.py               # Nhận diện CLI cho 1 ảnh tĩnh hoặc thư mục ảnh tĩnh
└── run_demo.bat
```

---

## 4. Hướng dẫn chạy & Huấn luyện

### Chạy giao diện Web Demo trên Windows

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Mở trình duyệt tại `http://127.0.0.1:5050` — tải ảnh tĩnh từ máy, kéo thả hoặc nhấn **`Ctrl+V`** để dán trực tiếp ảnh vào bàn soi quang học.

### Huấn luyện lại mô hình YOLO với cấu hình chuẩn (khuyến nghị)

```powershell
# 1. Tải dataset (nếu chưa có) & tiền xử lý Bilateral + LAB-CLAHE ở độ phân giải 800x800
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\preprocessing_yolo.py --imgsz 800 --augment-copies 0

# 2. Huấn luyện YOLOv8s (fliplr=0, erasing=0, cos_lr=True) -> tự động cập nhật backend/models/best.pt
.\.venv\Scripts\python.exe scripts\train_yolo.py --base-model yolov8s.pt --epochs 100 --imgsz 800 --batch 16

# 3. Nhận diện ảnh tĩnh hoặc cả thư mục ảnh qua CLI
.\.venv\Scripts\python.exe scripts\detect_yolo.py --model backend\models\best.pt --source path\to\image.jpg --save-dir outputs
```

---

## 5. Đặc tả RESTful API v1

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái máy chủ, phạm vi `static-image` và mô hình YOLO đang nạp. |
| `GET` | `/api/v1/bootstrap` | Trả về danh mục 18 mẫu QCVN, 6 cảnh mẫu tĩnh, thông số dataset, metrics và kết quả khởi tạo. |
| `POST` | `/api/v1/process` | Thực thi pipeline S0–S4 và nhận diện từ tệp ảnh tải lên (`multipart`), `image_base64` hoặc `scene_id`. |
| `POST` | `/api/v1/models` | Tải tệp trọng số `.pt` mới vào `backend/models/` hoặc nạp lại trọng số theo tên. |

---

## 6. Kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe backend\tests\test_vision_api.py
```

Bộ kiểm thử xác nhận:
- Endpoint `/api/v1/dashcam` đã bị xóa (`404`) và hệ thống chạy phạm vi `static-image`.
- Ánh xạ chính xác 100% toàn bộ 52 lớp trong `backend/models/best.pt` sang mã QCVN 41:2019 (không còn lỗi `P.130 → P.122`).
- Không phát sinh nhận diện giả (0 false positives) trên ảnh nhiễu màu đỏ/xanh/vàng không phải biển báo.
- Đạt `12/12` biển báo trên 6 cảnh mẫu QCVN ở chế độ OpenCV baseline.
