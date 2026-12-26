# VN-TSR · Nhận diện biển báo giao thông Việt Nam

Đồ án **Nhận diện biển báo giao thông Việt Nam** ứng dụng các kỹ thuật xử lý ảnh số và học sâu nhằm phát hiện, định vị và phân loại 52 loại biển báo giao thông trong hình ảnh. Hệ thống sử dụng mô hình YOLO11m kết hợp với các phương pháp tiền xử lý ảnh để hỗ trợ nhận diện biển báo trong nhiều điều kiện ánh sáng, khoảng cách và môi trường khác nhau.

## Chạy giao diện Flask

Các lệnh dưới đây dùng PowerShell tại thư mục gốc của dự án với Python 3.10 trở lên. Để xem giao diện, bạn chỉ cần Flask.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "Flask>=3.1,<4"
python main.py
```

Mở [http://127.0.0.1:5050](http://127.0.0.1:5050). Nhấn `Ctrl+C` trong cửa sổ PowerShell để dừng máy chủ.

## Huấn luyện trên Kaggle

1. Nhập [Train_Notebook.ipynb](notebooks/Train_Notebook.ipynb) vào Kaggle và bật **Internet**.
2. Giữ `RUN_TRAIN = False` và chọn **Run All** để tự tải, xử lý và kiểm tra dữ liệu. Notebook đã chứa mã nguồn và cấu hình cần thiết.
3. Khi muốn huấn luyện, chọn một GPU, đổi thành `RUN_TRAIN = True` ở bước 4 và chạy lại notebook.
4. Tải `vn_tsr_results.zip` trong **Output**. Gói kết quả gồm báo cáo chia tập, mã nguồn và cấu hình. Sau khi huấn luyện, gói có thêm trọng số, chỉ số theo epoch và biểu đồ.

## Chuẩn bị dữ liệu và huấn luyện trên máy

Tải [Vietnam Traffic Signs của maitam, phiên bản 8](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/versions/8) theo giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Giải nén và đặt nội dung thư mục vào `dataset/raw/` để có cấu trúc sau.

```text
dataset/raw/
├── images/
├── labels/
├── split_dataset/
├── classes.txt
├── classes_en.txt
└── classes_vie.txt
```

Trong môi trường Python đã kích hoạt, cài các thư viện và chạy lần lượt các lệnh sau. Nếu muốn huấn luyện bằng GPU, hãy cài [PyTorch và torchvision hỗ trợ CUDA](https://pytorch.org/get-started/locally/) trước khi cài `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
python scripts/analyze_dataset.py
python scripts/prepare_dataset.py
python scripts/preview_augmentation.py
python scripts/train.py
```

Script chuẩn bị dữ liệu giữ nguyên ảnh gốc, loại ảnh có nhãn rỗng, chỉnh hộp vượt biên, xoay ảnh và nhãn tương ứng, rồi chia tập theo nhóm ảnh gần trùng và các chuỗi cùng cảnh đã xác minh. Nếu đã có dữ liệu trong `dataset/processed/` hoặc đã có `outputs/eda/split/`, script sẽ dừng để tránh ghi đè.

| Tập | Ảnh | Hộp | Lớp có nhãn |
|---|---:|---:|---:|
| Train | 2.553 | 6.651 | 52 |
| Validation | 319 | 843 | 48 |
| Test | 319 | 840 | 48 |

Các lớp 21, 44, 47 và 51 chỉ có trong train. Xem báo cáo tại `outputs/eda/` và ảnh minh họa tại `outputs/preprocessing/report.html`.

Mặc định, `python scripts/train.py` chỉ kiểm tra dữ liệu và cấu hình. Để huấn luyện trên một GPU CUDA, kiểm tra [cấu hình](configs/train.yaml) rồi chạy lệnh dưới đây. Có thể giảm `--batch` nếu thiếu bộ nhớ GPU.

```powershell
python scripts/train.py --train --batch 8
```

Mỗi lần huấn luyện tạo một thư mục trong `outputs/training/`. Thư mục `weights/` chứa `best.pt` và `last.pt`. Xem chỉ số theo từng epoch trong `results.csv` và biểu đồ trong `results.png`, `validation_curves.png`.

## Đọc kết quả trên tập validation

Precision, Recall và F1-score (Macro) dùng chung ngưỡng tin cậy do YOLO chọn ở mỗi epoch. Macro F1 là trung bình F1 của 48 lớp có nhãn trong tập validation.

Các cột `fixed/` dùng ngưỡng tin cậy 0,25 và IoU ≥ 0,5. Chương trình ghép một-một các hộp theo vị trí trước khi kiểm tra lớp. Đọc Accuracy và Mean IoU cùng số cặp khớp (`matched`) vì hai chỉ số này bỏ qua các biển bị bỏ sót.
