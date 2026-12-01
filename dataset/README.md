# Quản lý Bộ Dữ liệu (`dataset/`)

Thư mục này quản lý bộ dữ liệu **Vietnamese Traffic Signs Dataset** phục vụ tiền xử lý (`scripts/preprocessing_yolo.py`) và huấn luyện mô hình YOLOv8 (`scripts/train_yolo.py`).

## Nguồn dữ liệu chính thức

- **Kaggle:** `maitam/vietnamese-traffic-signs` (Version 8)
- **Quy mô:** 3.216 ảnh đường phố thực tế tại Việt Nam (RGB JPEG, phổ biến `960×540` và `1920×1080`)
- **Định dạng nhãn YOLO:** `class_id x_center y_center width height` (chuẩn hóa trong đoạn `[0, 1]`)

## Cấu trúc thư mục khi tải về

```text
dataset/
└── maitam/
    └── vietnamese-traffic-signs/
        └── versions/
            └── 8/
                └── archive/
                    ├── images/
                    ├── labels/
                    ├── split_dataset/
                    │   ├── train_files.txt
                    │   └── test_files.txt
                    ├── classes.txt
                    ├── classes_en.txt
                    └── classes_vie.txt
```

Chạy `scripts/download_dataset.py` để tải tự động qua `kagglehub`, sau đó chạy `scripts/preprocessing_yolo.py` để tạo tập `preprocessing_output/yolo_final/` và tệp `data.yaml`.
