# Kịch bản Trình diễn Bảo vệ Đồ án (`DEMO_RUNBOOK.md`)

Tài liệu hướng dẫn trình diễn trực tiếp trong buổi chấm đồ án môn **Xử lý ảnh số** (bám sát thang điểm trong `docs/course-materials/19. Ứng dụng nhận dạng biển báo gia.txt` và `YeuCau_DoAn_XuLyAnh.pdf`).

## Bước 1: Khởi động Hệ thống (10 giây)

Chạy tệp `run_demo.bat` ở thư mục gốc hoặc lệnh:

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Mở trình duyệt tại `http://127.0.0.1:5050`.

## Bước 2: Chứng minh Pipeline Xử lý ảnh Trung gian (Mục 1.1, 1.2, 1.5)

1. Tại tab **Phòng thí nghiệm Pipeline**, nhấp chọn cảnh **Chiều tối: Cấm dừng đỗ & Cấm rẽ trái** ở kệ mẫu dưới cùng.
2. Bấm lần lượt từng nút trên dải **S0 → S1 → S2 → S3 → S4** và kéo rèm so sánh ở giữa màn hình:
   - **S1 (Bilateral Filter):** Chỉ ra nền đường giảm nhiễu nhưng viền tròn biển báo không bị nhòe như lọc Gaussian thông thường (`PSNR > 35 dB`).
   - **S2 (LAB-CLAHE):** Quan sát biểu đồ **Histogram** bên dưới giãn đều sang vùng sáng, giúp biển báo tối hiện rõ mà không làm biến dạng sắc độ đỏ/xanh.
   - **S3 (HSV + Morphology + Canny):** Minh họa mặt nạ tách màu đỏ/xanh/vàng và biên Canny.
   - **S4 (Nhận dạng):** Đối chiếu vùng ROI cắt thực tế với mẫu chuẩn QCVN 41:2019 bên cột phải.

## Bước 3: Thí nghiệm Loại bỏ Thành phần & Độ bền vững (Ablation & Robustness — Mục 2.4, 2.5)

1. Tắt ô kiểm **Bật cân bằng LAB-CLAHE** trên cảnh chiều tối để hội đồng thấy ngay độ tương phản RMS sụt giảm.
2. Chuyển sang tab tham số **Độ bền vững (2.5)**, kéo thanh **Nhiễu Gaussian (σ = 20)** và **Góc nghiêng (θ = 8°)** để chứng minh hệ thống vẫn định vị và phân loại chính xác biển báo.
3. Chuyển hộp chọn **Phương pháp suy luận** giữa **Kết hợp YOLO + OpenCV**, **Thuần Ultralytics YOLO (.pt)** (có thể bấm **Thử yolov8n.pt** hoặc nạp `best.pt`) và **Baseline OpenCV HSV**.

## Bước 4: Nhận diện trên Video, Webcam & Hành trình Giả lập (Mục mở rộng)

Chuyển sang tab **Video, Webcam & Hành trình**:
- Bấm **Tải Video (.mp4)** để chạy nhận diện biển báo trên tệp video giao thông thực tế, hoặc
- Bấm **Mô phỏng Hành trình Xe** để trình diễn luồng khung hình xe đang di chuyển kèm tốc độ FPS và nhật ký biển báo thời gian thực.
