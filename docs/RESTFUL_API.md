# Đặc tả RESTful API v1 (`docs/RESTFUL_API.md`)

Tất cả endpoint của tầng `backend/` được định tuyến dưới tiền tố `/api/v1` và hỗ trợ CORS cho tầng `frontend/`.

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái hoạt động của dịch vụ và trọng số YOLO đang nạp. |
| `GET` | `/api/v1/bootstrap` | Trả về danh mục 18 biển báo QCVN 41:2019, 6 cảnh mẫu, thông số dataset và kết quả xử lý khởi tạo. |
| `POST` | `/api/v1/process` | Thực thi toàn bộ 5 bước xử lý ảnh (S0..S4), tính PSNR/Histogram và nhận diện biển báo từ tệp ảnh (`multipart/form-data`), chuỗi `image_base64` hoặc `scene_id`. |
| `POST` | `/api/v1/dashcam` | Sinh và xử lý khung hình thứ `step` của luồng camera hành trình giả lập. |
| `POST` | `/api/v1/models` | Tải tệp trọng số `.pt` mới lên `backend/models/` hoặc kích hoạt mô hình theo tên (`yolov8n.pt`, `best.pt`). |
