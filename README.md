# VN-TSR — Hệ thống Nhận dạng Biển báo Giao thông Việt Nam & Phòng thí nghiệm Xử lý Ảnh số

> **Đồ án cuối kỳ môn Xử lý ảnh số (Đề tài 19): Trực quan hóa toàn diện chuỗi tiền xử lý ảnh OpenCV, phân đoạn không gian màu HSV & hình thái học, kết hợp suy luận Ultralytics YOLOv8 theo kiến trúc phân tầng Frontend SPA & RESTful API.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV 4.x](https://img.shields.io/badge/OpenCV-4.13-5C3EE8.svg?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF.svg?style=flat-square)](https://docs.ultralytics.com/)
[![Flask REST API](https://img.shields.io/badge/Flask-RESTful%20API-000000.svg?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

---

## Mục lục

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Kiến trúc hệ thống & Cấu trúc thư mục](#2-kiến-trúc-hệ-thống--cấu-trúc-thư-mục)
3. [Điểm nhấn kỹ thuật bám sát thang điểm đồ án](#3-điểm-nhấn-kỹ-thuật-bám-sát-thang-điểm-đồ-án)
4. [Hướng dẫn cài đặt & Chạy ứng dụng](#4-hướng-dẫn-cài-đặt--chạy-ứng-dụng)
5. [Huấn luyện & Nạp trọng số Ultralytics YOLO](#5-huấn-luyện--nạp-trọng-số-ultralytics-yolo)
6. [Đặc tả RESTful API v1](#6-đặc-tả-restful-api-v1)
7. [Kiểm thử tự động & Tài liệu tham chiếu](#7-kiểm-thử-tự-động--tài-liệu-tham-chiếu)

---

## 1. Tổng quan dự án

**VN-TSR** giải quyết bài toán phát hiện và phân loại biển báo đường bộ Việt Nam theo quy chuẩn **QCVN 41:2019/BGTVT** (trên tập dữ liệu **Vietnamese Traffic Signs Dataset** gồm 3.216 ảnh từ Kaggle).

Khác với các giao diện demo hộp đen chỉ trả về ảnh cuối cùng, hệ thống được thiết kế như một **Bàn soi Quang học & Phòng thí nghiệm Xử lý ảnh trực tiếp**, cho phép giảng viên và sinh viên kiểm chứng tức thì từng bước biến đổi toán học trên ảnh, kéo thanh trượt thay đổi tham số và kiểm thử trên cả **Ảnh tĩnh**, **Tệp Video (`.mp4`)**, **Webcam trực tiếp** lẫn **Camera hành trình xe giả lập**.

```text
Frontend SPA (frontend/ :3000 / :5050) ───► Flask RESTful API v1 (backend/ :5050)
                                                   │
                                                   ├──► OpenCV Pipeline (Bilateral → LAB-CLAHE → HSV/Morph/Canny)
                                                   └──► Hybrid Recognizer (Ultralytics YOLO .pt + Đối sánh QCVN)
```

---

## 2. Kiến trúc hệ thống & Cấu trúc thư mục

Dự án tuân thủ cấu trúc phân tách rõ ràng giữa giao diện, dịch vụ API, dữ liệu, vận hành và tài liệu:

```text
.
├── backend/                     # Dịch vụ RESTful API Python Flask + OpenCV + Ultralytics YOLO
│   ├── app/
│   │   ├── api/                 # Endpoints RESTful (/api/v1/health, /bootstrap, /process, /dashcam, /models)
│   │   ├── core/                # Cấu hình môi trường & đường dẫn
│   │   ├── domain/              # Danh mục 18 lớp biển báo QCVN 41:2019 & thông số dataset
│   │   └── services/            # Engine xử lý ảnh 5 bước & bộ sinh cảnh giao thông 960x540
│   ├── models/                  # Thư mục chứa trọng số YOLO (best.pt, metrics.json)
│   ├── tests/                   # Suite kiểm thử tự động API & độ chính xác nhận dạng 12/12
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
│
├── frontend/                    # Tầng Giao diện Web SPA độc lập (ES Modules thuần, không cần bundler)
│   ├── public/fonts/            # 30 tệp WOFF2 Be Vietnam Pro & JetBrains Mono tự host offline
│   ├── src/
│   │   ├── components/          # Bàn soi kéo rèm (Split-Curtain), biểu đồ SVG Histogram, sổ ROI
│   │   ├── features/            # Phòng thí nghiệm Pipeline, Luồng Video/Webcam, Quản lý .pt, Danh mục QCVN
│   │   ├── lib/                 # Tầng giao tiếp RESTful API (apiClient.js)
│   │   ├── styles/              # Design Tokens, Base, Layout, Components tách biệt
│   │   └── main.js
│   ├── DESIGN.md
│   ├── Dockerfile
│   └── index.html
│
├── dataset/                     # Quy chuẩn lưu trữ bộ dữ liệu Kaggle Vietnamese Traffic Signs
├── docs/                        # Kiến trúc, Kịch bản bảo vệ (DEMO_RUNBOOK), Đặc tả API & Học liệu môn học
│   ├── assets/screenshots/      # Ảnh chụp giao diện thực tế Desktop & Mobile
│   └── course-materials/        # Đề cương đồ án và bài giảng PDF gốc
├── ops/                         # Cấu hình tham số mẫu cho buổi bảo vệ (ops/demo-presets/)
├── scripts/                     # Công cụ CLI tiền xử lý (preprocessing_yolo.py), train & detect YOLO
├── .env.example
├── docker-compose.yml
└── run_demo.bat
```

---

## 3. Điểm nhấn kỹ thuật bám sát thang điểm đồ án

- **Pipeline 5 bước tường minh (`S0` → `S4`):** Hiển thị đồng thời dải phim 5 bước và bàn soi kéo rèm giữa **Ảnh đầu vào (`S0`)**, **Lọc song phương bảo toàn biên (`S1`)**, **Cân bằng tương phản cục bộ trên kênh độ chói L của không gian CIE LAB (`S2`)**, **Mặt nạ phân đoạn màu HSV + Hình thái học + Biên Canny (`S3`)** và **Khoanh vùng phân loại (`S4`)**.
- **Đo lường định lượng thời gian thực:** Tính trực tiếp độ chói trung bình, độ tương phản RMS, chỉ số **PSNR (dB)**, **Entropy thông tin (bit)**, thời gian thực thi (ms/FPS) và vẽ biểu đồ **Histogram** trước/sau CLAHE.
- **Phòng thí nghiệm Độ bền vững & Ablation (Mục 2.4, 2.5):** Cho phép bật/tắt từng khâu tiền xử lý và thêm nhiễu Gaussian, làm mờ Gaussian, thay đổi phơi sáng, nghiêng góc chụp ngay trên giao diện.
- **Ba chế độ suy luận linh hoạt:** Chuyển đổi tức thì giữa **Hybrid (YOLO + Tiền xử lý OpenCV)**, **Thuần Ultralytics YOLO (`.pt`)** và **Baseline OpenCV + Mẫu QCVN 41:2019**.

---

## 4. Hướng dẫn cài đặt & Chạy ứng dụng

### Cách 1: Chạy trực tiếp trên Windows (Khuyến nghị khi bảo vệ đồ án)

Ở thư mục gốc, tạo môi trường và cài thư viện một lần sau khi clone:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Nhấp đúp vào tệp `run_demo.bat` hoặc chạy trên PowerShell:

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Sau đó mở trình duyệt tại địa chỉ: `http://127.0.0.1:5050`

### Cách 2: Chạy phân tách bằng Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- Giao diện Frontend Nginx: `http://localhost:3000`
- Dịch vụ Backend RESTful API: `http://localhost:5050/api/v1/health`

---

## 5. Huấn luyện & Nạp trọng số Ultralytics YOLO

Demo tự nạp `backend/models/best.pt` khi khởi động. Mô hình YOLOv8n đi kèm được huấn luyện 20 epoch cho 52 lớp và đạt mAP@50 **97,57%**, mAP@50–95 **72,22%** trên 639 ảnh test. Xem [kết quả đánh giá](backend/models/metrics.json).

Chạy các lệnh dưới đây khi cần huấn luyện lại:

```powershell
# Bước 1: Tải dataset Kaggle & chạy tiền xử lý Bilateral + LAB-CLAHE chuẩn 640x640
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\preprocessing_yolo.py

# Bước 2: Huấn luyện YOLOv8 và tự động xuất backend/models/best.pt + metrics.json
.\.venv\Scripts\python.exe scripts\train_yolo.py --epochs 20 --imgsz 640 --batch 12 --workers 2

# Bước 3: Hoặc chạy nhận diện độc lập bằng cửa sổ OpenCV trên Ảnh / Video / Webcam
.\.venv\Scripts\python.exe scripts\detect_yolo.py --model backend\models\best.pt --source video.mp4 --preprocess
```

Bạn cũng có thể bấm nút **Nạp tệp .pt** ngay trên thanh công cụ bên trái của giao diện Web để tải bất kỳ tệp trọng số `.pt` nào vào hệ thống mà không cần khởi động lại server.

---

## 6. Đặc tả RESTful API v1

Xem chi tiết tại [`docs/RESTFUL_API.md`](docs/RESTFUL_API.md). Các endpoint chính:

- `GET /api/v1/health` — Kiểm tra trạng thái máy chủ và mô hình YOLO.
- `GET /api/v1/bootstrap` — Tải danh mục QCVN 41:2019, cảnh mẫu và dữ liệu khởi tạo.
- `POST /api/v1/process` — Thực thi pipeline 5 bước và nhận diện biển báo trên ảnh tải lên / cảnh mẫu / khung hình video.
- `POST /api/v1/dashcam` — Xử lý luồng khung hình camera hành trình giả lập.
- `POST /api/v1/models` — Tải lên hoặc chuyển đổi trọng số `.pt` của Ultralytics YOLO.

---

## 7. Kiểm thử tự động & Tài liệu tham chiếu

Chạy bộ kiểm thử tự động xác nhận API và độ chính xác nhận dạng 12/12 biển báo mẫu:

```powershell
.\.venv\Scripts\python.exe backend\tests\test_vision_api.py
```

- Kiến trúc chi tiết: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Kịch bản trình diễn bảo vệ đồ án: [`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md)
- Hồ sơ sản phẩm & Hệ thống thiết kế: [`PRODUCT.md`](PRODUCT.md) · [`DESIGN.md`](DESIGN.md)
