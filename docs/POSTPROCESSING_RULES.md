# Hậu xử lý nhãn: thiếu lớp, biển số, CLS-37 và chồng nhãn

Cập nhật 04/12/2026.

Tài liệu mô tả 4 lỗi thực tế gặp trên ảnh bảng thông tin / ảnh đường và cách
xử lý ở tầng hậu xử lý (không train lại).

---

## 1. Biển thiếu lớp bị ép sang P.106a

### Hiện tượng

Model 82 lớp không có P.110a, P.111a, P.112. Khi gặp biển "cấm xe gắn máy"
(P.111a) hoặc "hạn chế chiều cao 4,2 m" (P.117), YOLO vẫn trả P.106a với
độ tin cậy 91–97%. Trước đây hệ thống giữ nhãn YOLO và chỉ gắn cờ "cần kiểm
tra", nên kết quả hiển thị sai bản chất.

### Cách xử lý

Thêm 3 tầng kiểm tra cho nhóm dễ nhầm:

1. **Classifier QCVN 257 lớp** (`best_cls257.pt`) chạy trên ROI đã chuẩn hoá,
   kể cả khi YOLO rất tự tin. Nếu điểm ≥ 0,60 và hơn mẫu kế tiếp ≥ 0,20 thì
   ghi đè.
2. **Đối chiếu toàn bộ mẫu cấm** (`prohibitory_matcher.py`):
   - chuẩn hoá crop và 75 mẫu QCVN nhóm cấm về 128×128;
   - so khớp grayscale chuẩn hoá (TM_CCOEFF_NORMED, tương đương cosine sau
     khi trừ trung bình) + Dice trên mask đỏ/xanh/đen/trắng;
   - nếu mẫu tốt nhất ≥ 0,55, hơn điểm của nhãn YOLO ≥ 0,06 và hơn mẫu kế
     tiếp ≥ 0,02 → ghi đè.
3. **Không đoán bừa:** nếu cả hai tầng đều không đủ chắc và điểm của nhãn
   YOLO < 0,55 → trả `P.UNK` — "Biển báo cấm (chưa xác định)" thay vì
   P.106a.

Nhóm dễ nhầm gồm: P.104, P.110a, P.111a, P.112, P.103a/c, P.105, P.106a/b,
P.117 và mọi lớp `CLS-*` thuộc nhóm cấm.

### Kết quả

- Cột 4 biển trong `dataset/hard_cases_84`: trước trả `CLS-37` cho biển
  trên cùng, nay trả **P.104 100%**; P.110a/P.111a nhận đúng.
- Bảng thử 8 biểu tượng (P.111a, P.110a, P.112, P.104, P.117, P.118,
  P.127-30, P.115): nhận đúng **8/8**.

## 2. Nhầm biển số: P.127 (tốc độ) vs P.115/P.117/P.118

### Hiện tượng

"30t" (P.115) bị đọc thành P.127-30 100%; "4,2m" (P.117) và "3,2m" (P.118)
cũng bị đọc thành biển tốc độ. Khác biệt chỉ là ký tự nhỏ "t"/"m" và các tam
giác đen.

### Cách xử lý

`sign_number_refiner.py` — không cần OCR nặng:

1. Chuẩn hoá về 160×160, cắt sát vòng đỏ, lấy vùng trong.
2. Tìm các thành phần đen **chạm mép** vùng trong:
   - tam giác chạm mép trên/dưới → **P.117** (hạn chế chiều cao);
   - tam giác chạm mép trái/phải → **P.118** (hạn chế chiều ngang).
3. Nếu không có tam giác, tìm cụm đen nhỏ, hẹp ở nửa trên bên phải (chữ "t")
   → **P.115** (hạn chế trọng tải).
4. Không có các dấu hiệu trên → giữ **P.127-XX**.

Chỉ chạy cho nhóm P.127/P.115/P.117/P.118, nên không ảnh hưởng biển khác.

### Kết quả

- P.115.png → P.115; P.117.png → P.117; P.118.png → P.118.
- P.127-30, P.127-50, P.127-80 → giữ nguyên.

## 3. Lỗi nhãn thô CLS-37

Trước đây `sign_registry.py` để lớp "Cấm xe hai và ba bánh" (class 37) chưa có
mã QCVN. QCVN không có một mã duy nhất cho "hai và ba bánh"; các mã gần nhất là
P.104, P.111a, P.111b/c.

Cách xử lý hiện tại: **mọi lớp của best.pt đều có mã QCVN gần nhất**, nên không
còn nhãn `CLS-xx`. Class 37 được ánh xạ cơ sở về **P.104** (Cấm xe máy); sau đó:

- classifier 257 / matcher toàn bộ mẫu cấm có thể tinh chỉnh sang P.111a/b/c
  nếu cấu trúc biển thể hiện rõ;
- nếu không đủ chắc, kết quả vẫn giữ mã cơ sở kèm `needs_review=true` thay vì
  hiển thị `CLS-37`.

Trên ảnh cột 4 biển, class 37 được classifier nhận đúng **P.104**.

## 4. Chồng nhãn trên cụm biển / bảng lưới

### Giao diện ảnh kết quả

- Không vẽ tên mã + độ tin cậy lên ảnh nữa.
- Mỗi box chỉ có **badge số thứ tự nhỏ** (`#1`, `#2`, …) ở góc trên-trái.
- Tên mã, độ tin cậy và nguồn đã có trong danh sách bên phải.

### Phát hiện bảng thông tin

`_detect_sign_board` gom các box cùng cỡ, xếp thành ≥ 2 hàng, mỗi hàng ≥ 2
box, nằm trong một vùng nhỏ so với ảnh. Khi phát hiện:

- vẽ **một khung** quanh bảng + nhãn "BẢNG THÔNG TIN · N biểu tượng";
- các biểu tượng bên trong có box mảnh + badge số nhỏ (không tên/độ tin cậy);
- mọi detection trên bảng bị gắn `board=true`, `verified=false`,
  `needs_review=true`;
- thêm cảnh báo cấp kết quả: đây là biểu tượng trên bảng, không phải biển
  thực địa.

Biển thật đứng riêng (ví dụ biển 60 km/h dưới bảng) vẫn được giữ riêng.

### Hover qua lại

- Mỗi dòng trong danh sách có `data-det-index` và badge `#N`.
- Hover dòng → box tương ứng trên ảnh sáng lên (viền vàng).
- Hover box trên ảnh → dòng tương ứng được highlight.
- Overlay chỉ hiện khi bước đang chọn là **S4 — Khoanh vùng & Phân loại**.

## 5. File thay đổi

| File | Vai trò |
|---|---|
| `backend/app/services/prohibitory_matcher.py` | Đối chiếu toàn bộ mẫu cấm (grayscale + Dice) |
| `backend/app/services/sign_number_refiner.py` | Phân biệt P.127 / P.115 / P.117 / P.118 |
| `backend/app/services/vision_engine.py` | Gate nhóm dễ nhầm, unknown fallback, board, badge |
| `backend/app/services/prohibitory_verifier.py` | Thêm P.104/P.110a/P.111a/P.112 làm mẫu đối chứng |
| `frontend/src/components/detectionLedger.js` | Badge #N + sự kiện hover |
| `frontend/src/features/pipelineLab.js` | Overlay box + highlight hai chiều |
| `frontend/src/styles/components.css` | Style overlay/badge |

## 6. Giới hạn còn lại

- P.116 (hạn chế tải trọng trên trục) có chữ "t" giống P.115; hiện chưa phân
  biệt được nếu thiếu ký hiệu trục xe. Cần bổ sung mẫu hoặc OCR.
- Bảng thông tin có bố cục không theo lưới (so le, xoay) có thể không được
  phát hiện; khi đó vẫn hiển thị từng biểu tượng như trước.
- Việc ghi đè dựa trên mẫu QCVN có thể sai nếu ảnh quá mờ; vì vậy ngưỡng
  được giữ bảo thủ và các ca không chắc trả `P.UNK` thay vì đoán.

## 7. Kiểm thử

```powershell
.\.venv\Scripts\python.exe backend\tests\test_postprocessing.py
.\.venv\Scripts\python.exe backend\tests\test_vision_api.py
```

`test_postprocessing.py` kiểm tra matcher (P.111a/P.110a/P.112/P.104 hơn
P.106a ≥ 0,06), bộ phân biệt biển số (P.127/P.115/P.117/P.118) và phát hiện
bảng lưới 2×4 (bỏ qua hàng đơn / cột dọc).

