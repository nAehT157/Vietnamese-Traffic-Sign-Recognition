# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python Flask + HTML/CSS/JS (chạy trực tiếp bằng `python app.py`, tích hợp pipeline xử lý ảnh OpenCV ở backend).

## Users

- **Sinh viên thực hiện đồ án môn Xử lý ảnh số**: dùng ứng dụng để thực nghiệm tiền xử lý, kiểm thử độ bền vững của thuật toán dưới nhiễu/mờ/thay đổi ánh sáng, và trình diễn trực tiếp trong buổi bảo vệ cuối kỳ.
- **Giảng viên hướng dẫn & hội đồng chấm đồ án**: quan sát trực tiếp luồng xử lý từ ảnh đầu vào qua từng bước trung gian đến kết quả nhận dạng, đồng thời kiểm tra khả năng giải thích tham số (Bilateral Filter, CLAHE, phân đoạn màu/biên) ngay trên giao diện.

## Product Purpose

Ứng dụng Web Demo nhận dạng và phân loại biển báo giao thông đường bộ Việt Nam (đề tài số 19), đóng vai trò vừa là chương trình demo nhận dạng thực tế (ảnh tải lên, camera trực tiếp, giả lập camera hành trình), vừa là phòng thí nghiệm trực quan hóa từng bước xử lý ảnh số và tổng hợp kết quả thực nghiệm của đồ án.

## Positioning

Thay vì hoạt động như một hộp đen chỉ trả nhãn dự đoán cuối cùng, ứng dụng hiển thị tường minh toàn bộ chuỗi biến đổi ảnh trung gian (Ảnh gốc → Giả lập suy giảm chất lượng → Khử nhiễu bảo toàn biên Bilateral → Cân bằng tương phản cục bộ CLAHE trên không gian LAB + biểu đồ Histogram → Phân đoạn màu HSV & trích xuất biên/vùng ROI → Khoanh vùng Bounding Box & phân loại biển báo Việt Nam) kèm thanh trượt tinh chỉnh tham số theo thời gian thực.

## Operating Context

- Trình diễn trực tiếp trên máy tính Windows trong phòng học/hội trường bảo vệ đồ án môn Xử lý ảnh số (có máy chiếu hoặc màn hình lớn, ánh sáng phòng học).
- Đối chiếu trực tiếp với bộ tiêu chí chấm điểm trong `19. Ứng dụng nhận dạng biển báo gia.txt` và `YeuCau_DoAn_XuLyAnh.pdf`.
- Đồng bộ thông số kỹ thuật với script tiền xử lý hiện có của nhóm (`Vietnamese-Traffic-Sign-Recognition-main/Vietnamese-Traffic-Sign-Recognition-main/scripts/preprocessing_yolo.py`: `IMG_SIZE = 640`, Bilateral Filter `d=5, sigmaColor=40, sigmaSpace=40`, CLAHE `clipLimit=2.0, tileGridSize=(8,8)`, letterbox padding `(114, 114, 114)`, chia tập `VAL_RATIO = 0.15`, `RANDOM_SEED = 42`).

## Capabilities and Constraints

- **Ba chế độ đầu vào**: (1) Tải ảnh từ máy tính hoặc chọn nhanh bộ mẫu biển báo giao thông Việt Nam dựng sẵn, (2) Chụp/quét từ Webcam trực tiếp trên trình duyệt, (3) Chế độ giả lập camera hành trình xe máy/ô tô theo chuỗi khung hình.
- **Pipeline xử lý ảnh chạy thật bằng OpenCV**: Thực thi trực tiếp các phép biến đổi ảnh số, tính chỉ số chất lượng ảnh thực tế trên từng lần chạy (PSNR, độ tương phản RMS, entropy, thời gian xử lý ms/FPS, phân bố Histogram RGB/Luminance), trích xuất vùng nghi ngờ biển báo bằng phân đoạn không gian màu HSV (đỏ, xanh dương, vàng) kết hợp hình thái học (Morphology) và phân tích đặc trưng hình học contour/mẫu chuẩn để phân loại biển báo ngay khi chưa có file trọng số học sâu.
- **Sẵn sàng gắn mô hình YOLO/CNN**: Hỗ trợ tự động phát hiện và nạp file trọng số `.pt` (Ultralytics YOLO) hoặc `.onnx` trong thư mục `models/` để chuyển đổi mượt mà giữa chế độ Classical CV Pipeline và Deep Learning Pipeline (hoặc kết hợp cả hai để so sánh baseline theo mục 1.4 & 2.4 của đề cương).
- **Phòng thí nghiệm tham số & kiểm thử độ bền vững (Robustness Lab)**: Cho phép điều chỉnh trực tiếp tham số Bilateral Filter, CLAHE và thêm nhiễu Gaussian, làm mờ Gaussian, thay đổi độ sáng/tương phản, góc xoay để minh họa mục 1.2 và 2.5 ngay khi vấn đáp.
- **Khu vực Dataset & Đánh giá thực nghiệm**: Trình bày chính xác thông tin bộ dữ liệu Kaggle `maitam/vietnamese-traffic-signs` (3.216 ảnh RGB JPEG, nhãn YOLO, cấu trúc phân chia Train/Val/Test), danh mục các nhóm biển báo theo QCVN 41:2019/BGTVT, và bảng đối sánh phương pháp (ghi rõ đâu là số liệu đo trực tiếp trên phiên chạy, đâu là cấu hình/khung đánh giá chờ cập nhật kết quả train cuối cùng).

## Evidence on Hand

- Đặc tả đề tài và thang điểm: `19. Ứng dụng nhận dạng biển báo gia.txt`, `YeuCau_DoAn_XuLyAnh.pdf`.
- Mã nguồn và tài liệu tiền xử lý hiện có: `Vietnamese-Traffic-Sign-Recognition-main/Vietnamese-Traffic-Sign-Recognition-main/README.md` và `scripts/preprocessing_yolo.py`.
- Chưa có bộ ảnh Kaggle tải sẵn trên ổ đĩa và chưa có file trọng số `.pt`/`.onnx` đã huấn luyện; tuyệt đối không bịa đặt số liệu thực nghiệm huấn luyện như kết quả đã đo đạc xong.

## Product Principles

1. **Tường minh thuật toán**: Mọi bước tiền xử lý và phân đoạn đều phải nhìn thấy được bằng ảnh trung gian, biểu đồ histogram và chỉ số định lượng thực tế.
2. **Chạy được ngay trong một cú nhấp**: Luôn có sẵn các mẫu thử biển báo Việt Nam và kịch bản camera hành trình để trình diễn tức thì không cần chuẩn bị file ngoài.
3. **Trung thực học thuật**: Chỉ số nào tính thật bằng OpenCV trên ảnh đang chạy thì hiển thị số thật; bảng kết quả huấn luyện mô hình khi chưa nạp file trọng số phải ghi rõ trạng thái mẫu/chờ nạp kết quả thực nghiệm của nhóm.
4. **Hỗ trợ tối đa khi vấn đáp**: Giao diện rõ ràng trên máy chiếu, điều khiển tham số phản hồi nhanh và giải thích ngắn gọn lý do chọn từng kỹ thuật xử lý ảnh.
