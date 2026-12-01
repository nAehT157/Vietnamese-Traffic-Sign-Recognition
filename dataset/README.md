# Quản lý Bộ Dữ liệu (`dataset/`)

Thư mục này quản lý bộ dữ liệu **Vietnamese Traffic Signs Dataset** phục vụ tiền xử lý (`scripts/preprocessing_yolo.py`) và huấn luyện mô hình YOLOv8 (`scripts/train_yolo.py`).

## Nguồn dữ liệu chính thức

- **Nguồn:** [Vietnam Traffic Signs, bản 8](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/versions/8), do [maitam](https://www.kaggle.com/maitam) công bố trên Kaggle.
- **Giấy phép của dữ liệu:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Quy mô:** 3.216 ảnh đường phố thực tế tại Việt Nam (RGB JPEG, phổ biến `960×540` và `1920×1080`)
- **Định dạng nhãn YOLO:** `class_id x_center y_center width height` (chuẩn hóa trong đoạn `[0, 1]`)

Tệp trong `archive/` được giữ nguyên từ bản Kaggle, gồm ảnh gốc, nhãn, danh sách chia tập và tên lớp.

## Cấu trúc thư mục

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

Sau khi clone đầy đủ repo, chạy `scripts/preprocessing_yolo.py` để tạo tập `preprocessing_output/yolo_final/` và tệp `data.yaml`. Nếu chưa có `archive/`, chạy `scripts/download_dataset.py` để tải lại bản Kaggle.
