# VN-TSR · Nhận diện biển báo giao thông Việt Nam

Đồ án môn Xử lý ảnh sử dụng YOLO11m để định vị và phân loại 52 loại biển báo giao thông Việt Nam. Mô hình được huấn luyện một lần trên ảnh gốc. Bảy cấu hình E0–E6 dùng chung bộ trọng số để đo ảnh hưởng của tiền xử lý và suy luận theo vùng (SAHI) đến độ chính xác và tốc độ nhận diện.

## Chạy giao diện Flask

Để nhận diện ảnh hoặc dùng webcam, bạn chỉ cần Python 3.10 trở lên và trọng số `models/best.pt` khớp với 52 lớp trong [dataset.yaml](configs/dataset.yaml). Nếu đã có trọng số, bạn có thể bỏ qua phần tải dữ liệu và huấn luyện.

Mở PowerShell tại thư mục gốc của dự án và chạy hai lệnh sau.

```powershell
pip install -r requirements.txt
python main.py
```

Mở [http://127.0.0.1:5050](http://127.0.0.1:5050). Nhấn `Ctrl+C` trong cửa sổ PowerShell để dừng máy chủ.

| Tab | Cách sử dụng |
|---|---|
| [Nhận diện](http://127.0.0.1:5050/#detect) | Chọn, kéo thả, dán ảnh bằng `Ctrl+V` hoặc chụp từ camera. Chọn hộp trên ảnh để xem chi tiết biển báo. Nhấn **Tải S4** để lưu ảnh có đánh dấu. |
| [Phân tích](http://127.0.0.1:5050/#pipeline) | Chọn **Giữ kết quả làm mốc**, đổi cấu hình rồi nhấn **Chạy nhận diện**. So sánh hai ảnh song song hoặc bằng thanh trượt, xem từng bước xử lý và histogram kênh L. |
| [Webcam](http://127.0.0.1:5050/#webcam) | Nhấn **Bật webcam** và cấp quyền camera. Tab này dùng E0, hiển thị hộp, độ tin cậy, thời gian suy luận và FPS. Camera tự tắt khi rời tab. |

## Kết quả thực nghiệm

Trên 319 ảnh test, **E0 đạt mAP50–95 và Macro F1 cao nhất**, đồng thời xử lý nhanh nhất. Với 399 biển nhỏ, E0 nhận đúng 396 biển, E5 nhận đúng 375 và E6 nhận đúng 378.

| Mã | Phương pháp | mAP50–95 | Macro F1 | Recall biển nhỏ | FPS |
|---|---|---:|---:|---:|---:|
| E0 | Ảnh gốc, toàn ảnh | 79,04% | 96,08% | 99,25% | 29,63 |
| E1 | Bilateral | 78,72% | 95,33% | 99,25% | 23,00 |
| E2 | CLAHE trên kênh L của ảnh LAB | 78,09% | 95,14% | 95,99% | 21,52 |
| E3 | Gamma 0,8 | 78,57% | 95,84% | 99,25% | 26,43 |
| E4 | Bilateral rồi CLAHE | 78,07% | 94,97% | 96,49% | 14,91 |
| E5 | Ảnh gốc + SAHI | 67,05% | 82,74% | 93,98% | 8,57 |
| E6 | Gamma 0,8 + SAHI | 67,18% | 81,19% | 94,74% | 8,41 |

- **Thiết bị** — NVIDIA GeForce RTX 4060 Laptop GPU, `imgsz=960`, batch 1. FPS trong bảng tính cả tiền xử lý và ghép hộp, chưa tính truyền hình ảnh qua trình duyệt hay hiển thị webcam.
- **Độ chính xác** — mAP dùng dự đoán từ confidence 0,001. Macro F1 và Recall biển nhỏ dùng confidence 0,25 và IoU ≥ 0,5. Biển nhỏ có diện tích hộp dưới 1.024 px² trên ảnh gốc.
- **SAHI** — Cạnh vùng tối đa 640 px, chồng lấn yêu cầu 20%. Trên validation, Gamma 0,8 đạt mAP50–95 cao nhất trong nhóm E1–E4. Với E5, ngưỡng ghép 0,65 cho kết quả nhỉnh hơn ngưỡng 0,50 nên E5 và E6 cùng dùng 0,65. IoU NMS của YOLO là 0,70.

## Huấn luyện trên Kaggle

1. Nhập [Train_Notebook.ipynb](notebooks/Train_Notebook.ipynb) vào Kaggle và bật **Internet**.
2. Giữ `RUN_TRAIN = False` và chọn **Run All** để tự tải, xử lý và kiểm tra dữ liệu. Notebook đã chứa mã nguồn và cấu hình cần thiết.
3. Khi muốn huấn luyện, chọn một GPU, đổi thành `RUN_TRAIN = True` ở bước 4 và chạy lại notebook.
4. Tải `vn_tsr_results.zip` trong **Output**. Gói kết quả gồm báo cáo chia tập, mã nguồn và cấu hình. Sau khi huấn luyện, gói có thêm trọng số, chỉ số theo epoch và biểu đồ.
5. Giải nén và sao chép `training/weights/best.pt` vào `models/best.pt` để dùng với Flask và các script thực nghiệm.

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

Huấn luyện trên máy yêu cầu một GPU CUDA. Hãy cài [PyTorch và torchvision hỗ trợ CUDA](https://pytorch.org/get-started/locally/) nếu bạn dự định huấn luyện.

```powershell
pip install -r requirements.txt
python scripts/analyze_dataset.py
python scripts/prepare_dataset.py
```

Script chuẩn bị dữ liệu giữ nguyên ảnh gốc, loại ảnh có nhãn rỗng, chỉnh hộp vượt biên, xoay ảnh và nhãn tương ứng, rồi chia tập theo nhóm ảnh gần trùng và các chuỗi cùng cảnh đã xác minh. Nếu đã có dữ liệu trong `dataset/processed/` hoặc đã có `outputs/eda/split/`, script sẽ dừng để tránh ghi đè.

| Tập | Ảnh | Hộp | Lớp có nhãn |
|---|---:|---:|---:|
| Train | 2.553 | 6.651 | 52 |
| Validation | 319 | 843 | 48 |
| Test | 319 | 840 | 48 |

Các lớp 21, 44, 47 và 51 chỉ có trong train. Xem báo cáo tại `outputs/eda/`.

Nếu chỉ cần chạy thực nghiệm với `best.pt` có sẵn, đến đây bạn có thể chuyển sang mục [Chạy thực nghiệm E0–E6](#chạy-thực-nghiệm-e0e6). Để xem trước các phép tăng cường ảnh và kiểm tra cấu hình huấn luyện, chạy thêm hai lệnh sau.

```powershell
python scripts/preview_augmentation.py
python scripts/train.py
```

Xem ảnh minh họa tại `outputs/preprocessing/report.html`.

Mặc định, `python scripts/train.py` chỉ kiểm tra dữ liệu và cấu hình. Để huấn luyện trên một GPU CUDA, kiểm tra [cấu hình](configs/train.yaml) rồi chạy lệnh dưới đây. Có thể giảm `--batch` nếu thiếu bộ nhớ GPU.

```powershell
python scripts/train.py --train --batch 8
```

Mỗi lần huấn luyện tạo một thư mục trong `outputs/training/`. Thư mục `weights/` chứa `best.pt` và `last.pt`. Xem chỉ số theo từng epoch trong `results.csv` và biểu đồ trong `results.png`, `validation_curves.png`.

Để sử dụng mô hình vừa huấn luyện, sao chép `weights/best.pt` của lần chạy đó vào `models/best.pt` rồi khởi động lại Flask.

### Đọc kết quả validation theo epoch

Precision, Recall và F1-score (Macro) dùng chung ngưỡng tin cậy do YOLO chọn ở mỗi epoch. Macro F1 là trung bình F1 của 48 lớp có nhãn trong tập validation.

Các cột `fixed/` dùng ngưỡng tin cậy 0,25 và IoU ≥ 0,5. Chương trình ghép một-một các hộp theo vị trí trước khi kiểm tra lớp. Đọc Accuracy và Mean IoU cùng số cặp khớp (`matched`) vì hai chỉ số này bỏ qua các biển bị bỏ sót.

## Chạy thực nghiệm E0–E6

Cần có `models/best.pt` cùng ảnh và nhãn validation, test trong `dataset/processed/`. Kiểm tra [experiment.yaml](configs/experiment.yaml) rồi chạy từ thư mục gốc.

```powershell
python scripts/experiment.py
```

Script chọn bộ lọc cho E6 và ngưỡng ghép vùng trên validation, lưu lựa chọn vào `frozen.json` trước khi chấm test. PSNR và SSIM được đo riêng bằng cách thêm nhiễu Gaussian với σ bằng 5, 10 và 20, sau đó so sánh ảnh nhiễu và ảnh qua Bilateral với cùng ảnh gốc.

Mỗi lần chạy tạo một thư mục trong `outputs/experiments/`. Khi thực nghiệm hoàn tất, dùng đường dẫn thư mục mà script đã in ra để tạo báo cáo.

```powershell
$run = Read-Host "Nhập đường dẫn thư mục kết quả"
python scripts/analyze_results.py "$run"
Invoke-Item "$run/analysis/report.html"
```

Nếu bị gián đoạn, dùng `python scripts/experiment.py --resume "$run"` để tiếp tục. Để tính lại chỉ số từ dự đoán test đã lưu, dùng `python scripts/evaluate.py "$run"`.

| Tệp trong thư mục kết quả | Nội dung |
|---|---|
| `protocol.md`, `frozen.json`, `environment.json` | Quy trình đo, cấu hình đã chốt, thiết bị và mã kiểm tra trọng số |
| `val/summary.csv`, `test/summary.csv` | Chỉ số phát hiện, phân loại, Recall theo nhóm và tốc độ |
| `test/E0/` đến `test/E6/` | Dự đoán, điểm theo lớp, ma trận nhầm lẫn và dữ liệu đường cong PR, F1 |
| `quality.csv`, `quality_per_image.csv` | PSNR và SSIM theo mức nhiễu và từng ảnh |
| `analysis/report.html` | Báo cáo mở ngoại tuyến, gồm biểu đồ, ma trận nhầm lẫn và ảnh minh họa lỗi trên tập test |
