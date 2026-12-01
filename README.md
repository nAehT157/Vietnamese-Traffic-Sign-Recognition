# Vietnamese Traffic Sign Recognition

Dự án xây dựng hệ thống nhận dạng và phân loại biển báo giao thông Việt Nam bằng Computer Vision và Deep Learning.

Dự án sử dụng bộ dữ liệu **Vietnamese Traffic Signs Dataset** từ Kaggle, định dạng nhãn YOLO, hướng đến việc tiền xử lý dữ liệu, huấn luyện mô hình và xây dựng ứng dụng nhận dạng biển báo giao thông.

## 1. Giới thiệu

**Mục tiêu:**
- Nhận dạng và phân loại các biển báo giao thông Việt Nam.
- Tiền xử lý và tăng cường chất lượng ảnh đầu vào.
- Xây dựng mô hình nhận dạng sử dụng YOLO.
- Hỗ trợ hướng phát triển phân loại ảnh bằng CNN/MobileNet.
- Phát triển ứng dụng Web Demo cho phép người dùng tải ảnh biển báo để nhận dạng.

**Các chức năng dự kiến:**
- Image Preprocessing.
- Image Augmentation.
- Object Detection và Classification.
- Bounding Box Visualization.
- Web Demo nhận dạng biển báo.

## 2. Dataset

**Tên dataset:** Vietnamese Traffic Signs Dataset

**Nguồn:** Kaggle

Link: https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs

**Thống kê dữ liệu:**

| Thuộc tính | Giá trị |
|---|---|
| Tổng số ảnh | 3.216 |
| Định dạng | JPEG |
| Không gian màu | RGB |
| Kích thước phổ biến | 960 × 540 |
| Kích thước khác | 1920 × 1080; 540 × 960 |
| Định dạng nhãn | YOLO |

Dataset sử dụng Bounding Box theo định dạng YOLO:

```text
class_id x_center y_center width height
```

Trong đó tọa độ được chuẩn hóa theo kích thước ảnh.

## 3. Công nghệ sử dụng

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| OpenCV | Xử lý ảnh |
| NumPy | Xử lý dữ liệu số |
| Albumentations | Image Augmentation và cập nhật Bounding Box |
| Pillow | Xử lý ảnh và hiển thị Unicode |
| Matplotlib | Trực quan hóa kết quả |
| PyYAML | Tạo cấu hình dataset |
| YOLO | Phát hiện và nhận dạng biển báo |
| CNN / MobileNet | Hướng phân loại ảnh mở rộng |

## 4. Cấu trúc dự án

```text
Project/
│
├── dataset/
│   └── maitam/
│       └── vietnamese-traffic-signs/
│           └── versions/
│               └── 8/
│                   └── archive/
│                       ├── images/
│                       ├── labels/
│                       ├── split_dataset/
│                       ├── classes.txt
│                       ├── classes_en.txt
│                       └── classes_vie.txt
│
├── scripts/
│   └── preprocessing_yolo.py
│
├── requirements.txt
├── README.md
│
└── preprocessing_output/
    ├── processed/
    ├── augmented/
    ├── classification/
    ├── visualization/
    ├── split_dataset/
    ├── yolo_final/
    └── data.yaml
```

*Lưu ý: `preprocessing_output/` được tạo tự động sau khi chạy chương trình. Không cần tạo thủ công.*

## 5. Cài đặt môi trường

### Bước 1: Clone repository

```bash
git clone <REPOSITORY_URL>
cd <PROJECT_FOLDER>
```

### Bước 2: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Nội dung `requirements.txt`:

```text
opencv-python
numpy
matplotlib
albumentations==1.4.24
tqdm
pyyaml
pillow
```

### Bước 3: Chuẩn bị Dataset

Tải dataset từ Kaggle:

https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs

```bash
python scripts/download_dataset.py
```

Đảm bảo các file sau tồn tại:

- `classes.txt`
- `classes_en.txt`
- `classes_vie.txt`
- `split_dataset/train_files.txt`
- `split_dataset/test_files.txt`

Thứ tự các lớp trong file tên lớp phải tương ứng với Class ID trong nhãn YOLO.

## 6. Task 2 – Image Preprocessing & Augmentation

Task 2 xây dựng pipeline tiền xử lý và tăng cường ảnh, đồng thời bảo toàn Bounding Box và Class ID.

**Các kỹ thuật được sử dụng:**

| Kỹ thuật | Mục đích |
|---|---|
| Bilateral Filter | Khử nhiễu và bảo toàn biên |
| CLAHE | Cải thiện tương phản cục bộ |
| Resize + Padding | Chuẩn hóa ảnh về 640 × 640, giữ tỷ lệ |
| Rotate | Mô phỏng góc chụp lệch |
| Brightness & Contrast | Mô phỏng điều kiện ánh sáng |
| Gaussian Noise | Mô phỏng nhiễu cảm biến |
| Gaussian Blur | Mô phỏng ảnh mất nét nhẹ |

Augmentation chỉ được áp dụng trên tập Train.

Albumentations được sử dụng để cập nhật Bounding Box sau các phép biến đổi hình học, đảm bảo nhãn YOLO tương ứng với vị trí đối tượng trong ảnh mới.

### Chạy chương trình

Từ thư mục gốc dự án:

```bash
python scripts/preprocessing_yolo.py
```

### Kết quả đầu ra

Sau khi chạy thành công, chương trình tạo thư mục `preprocessing_output/`, bao gồm:

- `processed/`: Ảnh sau tiền xử lý.
- `augmented/`: Ảnh sau tăng cường dữ liệu.
- `classification/`: Các vùng ROI được cắt từ Bounding Box, phục vụ hướng phân loại ảnh.
- `visualization/`: Ảnh so sánh trước và sau xử lý.
- `split_dataset/`: Danh sách ảnh Train, Validation và Test.
- `yolo_final/`: Dataset YOLO tổng hợp phục vụ huấn luyện.
- `data.yaml`: File cấu hình dataset YOLO.

### Huấn luyện YOLOv8n

Sau khi tải và tiền xử lý dữ liệu, chạy huấn luyện bằng cấu hình `preprocessing_output/data.yaml`:

```bash
python -m pip install -r requirement.txt
python scripts/train_yolo.py --epochs 20 --imgsz 640 --batch 12 --workers 2
```

Script đánh giá checkpoint tốt nhất trên tập test và xuất `backend/models/best.pt` cùng `backend/models/metrics.json`. Checkpoint đi kèm được huấn luyện cho 52 lớp và đạt mAP@50 **97,57%**, mAP@50–95 **72,22%** trên 639 ảnh test.

## 7. Các tham số cấu hình

Các thông số có thể được điều chỉnh trực tiếp trong `preprocessing_yolo.py`.

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---:|---|
| `IMG_SIZE` | 640 | Kích thước ảnh đầu ra |
| `VAL_RATIO` | 0.15 | Tỷ lệ Validation |
| `AUGMENT_COPIES` | 2 | Số ảnh tăng cường bổ sung |
| `LANGUAGE` | `"vie"` | Ngôn ngữ hiển thị tên lớp |
| `RANDOM_SEED` | 42 | Seed chia dataset |

Để hiển thị tên biển báo bằng tiếng Anh:

```python
LANGUAGE = "en"
```

Để hiển thị bằng tiếng Việt:

```python
LANGUAGE = "vie"
```

## 8. Lưu ý khi làm việc nhóm

- Không chỉnh sửa trực tiếp dataset gốc.
- Không commit dataset lớn hoặc thư mục kết quả sinh tự động lên GitHub nếu không cần thiết.
- Các thành viên cần sử dụng cùng phiên bản thư viện trong `requirements.txt`.
- Giữ nguyên thứ tự Class ID giữa các file tên lớp.
- Không sử dụng dữ liệu augmentation cho Validation và Test.
- Mỗi thành viên cần kiểm tra lại đường dẫn dataset trên máy của mình.
- `data.yaml` có thể được tạo lại trên từng máy do đường dẫn phụ thuộc môi trường chạy.

## 9. Thành viên thực hiện

| STT | Họ và tên | MSSV | Nhiệm vụ |
|---|---|---|---|
| 1 | ... | ... | ... |
| 2 | ... | ... | ... |
| 3 | ... | ... | ... |
| 4 | ... | ... | ... |

---

**Project:** Vietnamese Traffic Sign Recognition  
**Dataset:** Vietnamese Traffic Signs – Kaggle  
**Task:** Image Preprocessing & Augmentation  
**Language:** Python
