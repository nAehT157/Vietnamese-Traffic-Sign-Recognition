# Thư mục Trọng số Mô hình (`models/`)

Đặt các tệp trọng số sau khi huấn luyện vào thư mục này để ứng dụng Web Demo tự động kích hoạt chế độ học sâu:

- `best.pt`: Trọng số mô hình **Ultralytics YOLOv8** huấn luyện theo cấu hình `preprocessing_output/data.yaml`.
- `metrics.json` *(tùy chọn)*: Tệp JSON chứa kết quả đánh giá thực nghiệm trên tập Test (`accuracy`, `precision`, `recall`, `f1`, `map50`, `map50_95`) để hiển thị tự động trên tab **Thực nghiệm & Tập dữ liệu**.

Khi chưa đặt `best.pt`, ứng dụng mặc định vận hành bằng **Pipeline Xử lý ảnh số OpenCV + Đối sánh đặc trưng QCVN 41:2019** để mọi chức năng tiền xử lý, phân đoạn màu HSV, trích biên Canny và nhận dạng biển báo đều hoạt động trực tiếp.
