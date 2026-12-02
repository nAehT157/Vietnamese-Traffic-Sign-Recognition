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
7. [Bộ dữ liệu & Trọng số mô hình](#7-bộ-dữ-liệu--trọng-số-mô-hình)
8. [Kịch bản trình diễn bảo vệ đồ án](#8-kịch-bản-trình-diễn-bảo-vệ-đồ-án)
9. [Hồ sơ sản phẩm](#9-hồ-sơ-sản-phẩm)
10. [Hệ thống thiết kế giao diện](#10-hệ-thống-thiết-kế-giao-diện)
11. [Kiểm thử tự động & Tài liệu nguồn](#11-kiểm-thử-tự-động--tài-liệu-nguồn)

---

## 1. Tổng quan dự án

**VN-TSR** giải quyết bài toán phát hiện và phân loại biển báo đường bộ Việt Nam theo quy chuẩn **QCVN 41:2019/BGTVT** (trên tập dữ liệu **Vietnamese Traffic Signs Dataset** gồm 3.216 ảnh từ Kaggle).

Khác với các giao diện demo hộp đen chỉ trả về ảnh cuối cùng, hệ thống được thiết kế như một **Bàn soi Quang học & Phòng thí nghiệm Xử lý ảnh trực tiếp**, cho phép giảng viên và sinh viên kiểm chứng tức thì từng bước biến đổi toán học trên ảnh, kéo thanh trượt thay đổi tham số và kiểm thử trên cả **Ảnh tĩnh**, **Tệp Video (`.mp4`)**, **Webcam trực tiếp** lẫn **Camera hành trình xe giả lập**.

```text
Frontend Web SPA (frontend/, ES Modules :3000 / :5050)
       │
       │  HTTP JSON / Multipart RESTful API (/api/v1/*)
       ▼
Flask RESTful API Service (backend/app/api/v1_routes.py :5050)
       │
       ├──► Tầng Tiền xử lý Ảnh số OpenCV
       │      ├─ S0: Ảnh đầu vào & giả lập suy giảm môi trường
       │      ├─ S1: Lọc song phương bảo toàn biên
       │      ├─ S2: Cân bằng tương phản CIE LAB CLAHE + Histogram
       │      └─ S3: HSV + Hình thái học + Biên Canny
       │
       └──► Tầng Phát hiện & Phân loại Lai
              ├─ Deep Learning: Ultralytics YOLOv8 (.pt)
              └─ Classical: Contour/NMS + Đặc trưng hình học + QCVN 41:2019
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
│   ├── Dockerfile
│   └── index.html
│
├── dataset/                     # Quy chuẩn lưu trữ bộ dữ liệu Kaggle Vietnamese Traffic Signs
├── docs/                        # Kiến trúc, Kịch bản bảo vệ (DEMO_RUNBOOK), Đặc tả API & Học liệu môn học
│   ├── assets/screenshots/      # Ảnh chụp giao diện desktop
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

### Cấu hình tiền xử lý tham chiếu

Các giá trị mặc định đồng bộ với pipeline chuẩn hóa dữ liệu của nhóm:

| Tham số | Giá trị |
|---|---:|
| Kích thước ảnh (`IMG_SIZE`) | `640 × 640` |
| Bilateral Filter | `d=5`, `sigmaColor=40`, `sigmaSpace=40` |
| CLAHE | `clipLimit=2.0`, `tileGridSize=(8, 8)` |
| Letterbox padding | `(114, 114, 114)` |
| Tỷ lệ validation | `0.15` |
| Random seed | `42` |

---

## 4. Hướng dẫn cài đặt & Chạy ứng dụng

### Cách 1: Chạy trực tiếp trên Windows (Khuyến nghị khi bảo vệ đồ án)

Nhấp đúp vào tệp `run_demo.bat` hoặc chạy trên PowerShell:

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Sau đó mở trình duyệt tại địa chỉ: `http://127.0.0.1:5050`

Giao diện được thiết kế cho desktop với chiều rộng làm việc tối thiểu 1200 px ở cỡ chữ mặc định.

### Cách 2: Chạy phân tách bằng Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- Giao diện Frontend Nginx: `http://localhost:3000`
- Dịch vụ Backend RESTful API: `http://localhost:5050/api/v1/health`

---

## 5. Huấn luyện & Nạp trọng số Ultralytics YOLO

```powershell
# Bước 1: Tải dataset Kaggle & chạy tiền xử lý Bilateral + LAB-CLAHE chuẩn 640x640
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\preprocessing_yolo.py

# Bước 2: Huấn luyện YOLOv8 và tự động xuất backend/models/best.pt + metrics.json
.\.venv\Scripts\python.exe scripts\train_yolo.py --epochs 50 --imgsz 640 --batch 16

# Bước 3: Hoặc chạy nhận diện độc lập bằng cửa sổ OpenCV trên Ảnh / Video / Webcam
.\.venv\Scripts\python.exe scripts\detect_yolo.py --model backend\models\best.pt --source video.mp4 --preprocess
```

Bạn cũng có thể bấm nút **Nạp tệp .pt** ngay trên thanh công cụ bên trái của giao diện Web để tải bất kỳ tệp trọng số `.pt` nào vào hệ thống mà không cần khởi động lại server.

---

## 6. Đặc tả RESTful API v1

Tất cả endpoint được định tuyến dưới tiền tố `/api/v1` và hỗ trợ CORS cho tầng `frontend/`.

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái máy chủ và trọng số YOLO đang nạp. |
| `GET` | `/api/v1/bootstrap` | Trả về danh mục 18 biển báo QCVN 41:2019, 6 cảnh mẫu, thông số dataset và dữ liệu khởi tạo. |
| `POST` | `/api/v1/process` | Thực thi pipeline S0–S4, tính PSNR/Histogram và nhận diện từ tệp ảnh, `image_base64` hoặc `scene_id`. |
| `POST` | `/api/v1/dashcam` | Sinh và xử lý khung hình thứ `step` của camera hành trình giả lập. |
| `POST` | `/api/v1/models` | Tải trọng số `.pt` mới vào `backend/models/` hoặc kích hoạt mô hình theo tên. |

---

## 7. Bộ dữ liệu & Trọng số mô hình

### Nguồn dữ liệu

- **Nguồn:** [Vietnam Traffic Signs, bản 8](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/versions/8), do [maitam](https://www.kaggle.com/maitam) công bố trên Kaggle.
- **Giấy phép dữ liệu:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Quy mô:** 3.216 ảnh đường phố thực tế tại Việt Nam, định dạng RGB JPEG.
- **Nhãn YOLO:** `class_id x_center y_center width height`, chuẩn hóa trong đoạn `[0, 1]`.

```text
dataset/
└── maitam/vietnamese-traffic-signs/versions/8/archive/
    ├── images/
    ├── labels/
    ├── split_dataset/
    │   ├── train_files.txt
    │   └── test_files.txt
    ├── classes.txt
    ├── classes_en.txt
    └── classes_vie.txt
```

Nếu chưa có `archive/`, chạy `scripts/download_dataset.py`. Sau đó chạy `scripts/preprocessing_yolo.py` để tạo `preprocessing_output/yolo_final/` và `data.yaml`.

### Trọng số mô hình

Đặt kết quả huấn luyện trong `backend/models/`:

- `best.pt`: trọng số Ultralytics YOLOv8 huấn luyện theo `preprocessing_output/data.yaml`.
- `metrics.json` *(tùy chọn)*: các chỉ số `accuracy`, `precision`, `recall`, `f1`, `map50` và `map50_95` để giao diện hiển thị kết quả thực nghiệm.

Khi chưa có `best.pt`, ứng dụng vẫn hoạt động bằng pipeline OpenCV và đối sánh đặc trưng QCVN 41:2019.

---

## 8. Kịch bản trình diễn bảo vệ đồ án

### Bước 1 — Khởi động hệ thống

Chạy `run_demo.bat` hoặc:

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Mở `http://127.0.0.1:5050`.

### Bước 2 — Chứng minh pipeline ảnh trung gian

1. Trong tab **Phòng thí nghiệm Pipeline**, chọn cảnh **Chiều tối: Cấm dừng đỗ & Cấm rẽ trái**.
2. Bấm lần lượt **S0 → S1 → S2 → S3 → S4** và kéo rèm so sánh:
   - **S1 — Bilateral Filter:** nền đường giảm nhiễu nhưng biên tròn của biển báo được bảo toàn.
   - **S2 — LAB-CLAHE:** Histogram được giãn trên kênh độ chói, làm rõ biển báo tối mà không làm sai lệch màu đỏ/xanh.
   - **S3 — HSV + Morphology + Canny:** quan sát mặt nạ màu và biên của vùng ứng viên.
   - **S4 — Nhận dạng:** đối chiếu ROI thực tế với mẫu QCVN 41:2019.

### Bước 3 — Ablation và kiểm thử độ bền vững

1. Tắt **Bật cân bằng LAB-CLAHE** để quan sát thay đổi độ tương phản RMS.
2. Thêm **Nhiễu Gaussian** và **Góc nghiêng** để kiểm tra độ bền vững.
3. So sánh ba phương pháp: **Hybrid YOLO + OpenCV**, **Ultralytics YOLO** và **Baseline OpenCV HSV**.

### Bước 4 — Video, Webcam và hành trình giả lập

Chuyển sang tab **Video, Webcam & Hành trình**, sau đó tải video `.mp4`, dùng Webcam hoặc chạy mô phỏng hành trình để theo dõi FPS và nhật ký nhận dạng theo thời gian thực.

---

## 9. Hồ sơ sản phẩm

### Người dùng và mục tiêu

- **Sinh viên thực hiện đồ án:** thực nghiệm tiền xử lý, kiểm tra độ bền vững và trình diễn trực tiếp trong buổi bảo vệ.
- **Giảng viên và hội đồng:** quan sát từng bước trung gian, kiểm tra tham số Bilateral Filter, CLAHE, phân đoạn màu và biên.

Ứng dụng vừa là chương trình nhận dạng trên ảnh, Webcam và camera hành trình giả lập, vừa là phòng thí nghiệm trực quan hóa toàn bộ chuỗi xử lý ảnh số.

### Định vị sản phẩm

Thay vì hoạt động như hộp đen chỉ trả về nhãn cuối cùng, VN-TSR hiển thị chuỗi:

```text
Ảnh gốc
  → Giả lập suy giảm chất lượng
  → Bilateral Filter
  → LAB-CLAHE + Histogram
  → HSV + Morphology + Canny
  → ROI + Bounding Box + Phân loại
```

### Năng lực chính

- Ba chế độ đầu vào: ảnh/cảnh mẫu, Webcam và camera hành trình giả lập.
- Pipeline OpenCV chạy thật, tính PSNR, độ tương phản RMS, entropy, thời gian xử lý và Histogram.
- Hỗ trợ mô hình `.pt`/`.onnx` để so sánh Classical CV, Deep Learning hoặc Hybrid.
- Phòng thí nghiệm tham số cho Bilateral, CLAHE, nhiễu, mờ, độ sáng, tương phản và góc xoay.
- Khu vực dataset và đánh giá ghi rõ đâu là số liệu đo trực tiếp, đâu là cấu hình chờ kết quả huấn luyện.

### Nguyên tắc sản phẩm

1. **Tường minh thuật toán:** mọi bước đều có ảnh trung gian và chỉ số định lượng.
2. **Chạy được ngay:** luôn có cảnh mẫu và kịch bản hành trình để trình diễn.
3. **Trung thực học thuật:** không trình bày số liệu huấn luyện chưa được đo như kết quả thật.
4. **Hỗ trợ vấn đáp:** giao diện rõ trên máy chiếu, phản hồi nhanh và giải thích được lựa chọn kỹ thuật.

### Bối cảnh vận hành và căn cứ học thuật

- Mục tiêu chính là trình diễn trực tiếp trên Windows trong phòng học hoặc hội trường, thường qua máy chiếu/màn hình lớn.
- Chức năng được đối chiếu với đặc tả đề tài và thang điểm trong `docs/course-materials/19. Ứng dụng nhận dạng biển báo gia.txt` và `docs/course-materials/YeuCau_DoAn_XuLyAnh.pdf`.
- Mã tiền xử lý tham chiếu nằm trong `scripts/preprocessing_yolo.py`; mọi số liệu đánh giá phải đến từ phiên chạy hoặc tệp metrics thực tế, không dùng số liệu giả lập như kết quả huấn luyện.

---

## 10. Hệ thống thiết kế giao diện

**Creative North Star:** “Gantry Cao tốc Bắc–Nam & Bàn soi Quang học”. Thanh điều hướng lấy cảm hứng từ bảng chỉ dẫn cao tốc; vùng làm việc sử dụng nền trung tính để không làm sai lệch cảm nhận màu HSV và biển báo QCVN 41:2019.

### Màu sắc

| Token | Giá trị | Vai trò |
|---|---:|---|
| Gantry Emerald | `#0b3b2e` | Thanh tiêu đề, nút chính, đường độ chói sau CLAHE |
| Gantry Deep Pine | `#072920` | Tab đang mở, bước đang soi, HUD camera |
| Signal Red | `#c81e1e` | Biển cấm và kênh đỏ Histogram |
| Signal Cobalt | `#0050a8` | Biển hiệu lệnh/chỉ dẫn và kênh xanh Histogram |
| Signal Amber | `#92400e` | Biển cảnh báo và trạng thái suy giảm môi trường |
| Optical Bench | `#f2f5f3` | Nền trung tính của ứng dụng |
| Panel White | `#ffffff` | Bảng điều khiển |
| Light-Trap Well | `#141917` | Giếng tối quanh ảnh xử lý |

> **Signal Quarantine Rule:** đỏ, xanh cobalt và hổ phách chỉ được dùng khi mang ngữ nghĩa biển báo, cảnh báo hoặc kênh màu; không dùng như màu trang trí.

### Kiểu chữ và bố cục

- **Be Vietnam Pro:** tiêu đề và nội dung, tối ưu khả năng đọc tiếng Việt trên máy chiếu.
- **JetBrains Mono:** mã bước S0–S4, FPS, PSNR và tọa độ YOLO với chữ số thẳng hàng.
- Khung desktop tối đa `1600px`; lưới ba cột `280px · 1fr · 312px`; bàn soi tỷ lệ `16:9`.
- Bảng ngoài bo góc `12px`, nút và ô điều khiển bo góc `6px`; phân lớp bằng viền thay vì lạm dụng bóng đổ.

### Thành phần đặc trưng

- **Pipeline Route Strip:** dải trạng thái S0–S4 hiển thị bước đang soi và chỉ số đo.
- **Split-Curtain Loupe:** rèm kéo so sánh hai bước xử lý, hỗ trợ chuột và phím mũi tên.
- **Ruled Panel:** bảng điều khiển nền trắng, viền mảnh, không lồng nhiều lớp thẻ.

### Quy tắc triển khai giao diện

- Giữ cỡ chữ nhãn tối thiểu `12px` và dùng `tabular-nums` cho PSNR, FPS, thời gian và tọa độ.
- Đặt ảnh xử lý trong giếng tối `#141917` để biên Canny, mặt nạ HSV và ROI dễ quan sát.
- Không dùng emoji thay cho biểu tượng SVG; không dùng tiêu đề gradient, hiệu ứng neon hoặc thẻ bo góc lồng nhiều lớp.
- Bảng chính bo góc `12px`; nút và điều khiển bo góc `6px`; phân cấp bằng viền `1px` và sắc độ bề mặt.
- Bóng đổ chỉ dành cho núm kéo của **Split-Curtain Loupe**, giúp thể hiện rõ khả năng tương tác.

Các token được triển khai trong `frontend/src/styles/tokens.css`; bố cục và thành phần nằm trong `base.css`, `layout.css` và `components.css`.

---

## 11. Kiểm thử tự động & Phạm vi tài liệu

Chạy bộ kiểm thử tự động xác nhận API và độ chính xác nhận dạng 12/12 biển báo mẫu:

```powershell
.\.venv\Scripts\python.exe backend\tests\test_vision_api.py
```

`README.md` là tài liệu dự án duy nhất và đã hợp nhất kiến trúc, REST API, kịch bản demo, quy ước dataset/trọng số, hồ sơ sản phẩm và hệ thống thiết kế. Các tài liệu kỹ thuật thuộc công cụ phát triển trong `.agents/` và README của mã nguồn tham khảo được giữ độc lập vì không thuộc tài liệu vận hành của VN-TSR.
