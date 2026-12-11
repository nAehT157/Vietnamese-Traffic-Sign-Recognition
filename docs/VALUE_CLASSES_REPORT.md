# Báo cáo nâng cấp VN-TSR: lớp giá trị số, mẫu QCVN và hover frontend

## 1. Classifier trực tiếp theo từng mức số

- Model: `backend/models/best_cls257.pt` (v5)
- Số lớp: **317** = 257 mẫu + 6 mã ngoài index + 53 lớp giá trị + `background`
- Train: 20.689 ảnh, `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `plots=True`
- Val nội bộ: **top-1 95,06% · top-5 99,24%**
- Crop thật official82/val: **top-1 94,07% · top-5 98,40%**

### Lớp giá trị đã thêm
- `P.127-*`: 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 110, 120 — cả kiểu chỉ số và kiểu `20 / km/h`
- `R.306-*`: 30, 40, 50, 60, 70, 80
- `P.115-*`: 1.5t … 30t, cả dấu phẩy và dấu chấm
- `P.116-*`: 4t … 12t
- `P.117-*`: 2.0m … 5.0m
- `P.118-*`: 2.0m … 3.5m
- Augmentation mờ/downscale 24–44 px mạnh riêng cho nhóm số.

### So sánh crop thật (v4 → v5)

| Mã | v4 | v5 |
|---|---:|---:|
| W.201a | 0.846 | **1.000** |
| W.201b | 0.526 | **0.737** |
| I.409 | 1.000 | **1.000** |
| P.117 | 1.000 | 0.941 |
| P.124a | 0.867 | 0.733 |
| P.124b | 0.857 | 0.571 |
| P.124c | 0.966 | 0.966 |
| P.124d | 0.900 | 0.800 |
| **Tổng top-1** | 0.9366 | **0.9407** |

## 2. Sửa mẫu QCVN

- `_qcvn_template_url`: luôn ưu tiên PNG trong `backend/app/assets/qcvn/` (composite alpha lên nền trắng), chỉ fallback mẫu thủ công nền đen.
- `W.225`: giờ lấy PNG nền trắng chuẩn.
- `R.411`: thêm `R.411.png` + index + catalog + 4 biến thể mũi tên (thẳng+phải, thẳng+trái, 2 làn, 3 làn).
- `P.113`: thêm 2 biến thể ghép xích lô + xe lam; classifier được quyền ghi đè khi YOLO đoán P.104/P.105 với conf < 0.80.
- `W.247`: thay mẫu tam giác rỗng bằng mẫu có biểu tượng; thêm guard `_triangle_core_ink` loại mọi tam giác vàng không có cụm pixel tối trong lõi (không chỉ W.247).

## 3. Ưu tiên classifier cho nhóm số

- Khi classifier trả lớp giá trị (`P.127-20`, `P.115-10t`, `P.117-3.3m`, `R.306-60`), engine dùng trực tiếp, bỏ qua OCR/refiner số.
- Guard hình học chỉ sửa **họ biển** khi classifier nhầm `P.115/P.117/P.118` thành `P.127-*` (hoặc ngược lại), không đổi mức số classifier đã chọn.
- RapidOCR chỉ còn bổ trợ cho biển phụ chữ tự do `S.508*` và trường hợp classifier không có lớp giá trị.

## 4. Frontend hover

- Overlay bám đúng ảnh kể cả `object-fit: contain`.
- Hover/focus dòng `.detection-row` → box vàng `#FFD600`, glow, nhãn mã, làm mờ nhẹ vùng khác.
- Hover/click box trên ảnh → highlight và mở dòng kết quả tương ứng.
- Áp dụng cho trang `#detect` và bàn soi S4 ở `#pipeline`.

## 5. Kiểm thử

Đã pass:
- `test_postprocessing.py`
- `test_sign_segmentation.py`
- `test_recognition_cases.py` (thêm 20 km/h → P.127-20, P.117-3.3m, P.115-10t, R.306-60, R.411≠R.420, P.113, W.225 nền trắng, tam giác rỗng≠W.247)
- `test_vision_api.py` (12/12 scene, 0 clutter FP, upload OK)

## 6. Kiểm tra live trên server 5050

- `highway_speed60_curve` (hybrid): `P.127-60` (value_text `60 km/h`) + `W.201a` — đã sửa lỗi fallback nhầm `P.115-6t`.
- Upload `20 km/h`: trả `P.127-20`, value_text `20 km/h` (nguồn `YOLO+QCVN257`).
- Upload `R.411`: trả `R.411`.
- Upload `P.113-combo1`: trả `P.113`.
- Upload `W.225`: trả `W.225`.
- Upload tam giác vàng rỗng: không trả box nào (không còn `W.247`/`W.202b` bừa).
- Health: `classifier_num_classes=317`, `yolo_num_classes=82`.
- Frontend: `/` trả 200, có `detectBoxOverlay`; `/src/components/boxOverlay.js` trả 200.

## 7. Artifact

- Metrics: `preprocessing_output/qcvn257_cls_real_metrics.json`
- Biểu đồ classifier: `runs/vn_qcvn257_cls_v5/results.png`, `runs/vn_qcvn257_cls_v5/confusion_matrix.png`
- Backup v4: `backend/models/best_cls257_v4.pt`
- Template giá trị: `backend/app/assets/qcvn_values/`
