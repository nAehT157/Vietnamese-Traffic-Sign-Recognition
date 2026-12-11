# Báo cáo đánh giá trên ảnh thật

- Thời điểm: `2026-12-04T17:06:42`
- Model: `D:\Downloads\Project\Xử lý ảnh số\backend\models\best.pt`
- Tham số: `{"detector_mode": "hybrid", "yolo_conf": 0.4, "yolo_imgsz": 1024, "enable_tiling": true, "max_side": 1600, "review_conf": 0.55}`
- Ảnh: **6** · nhãn: **7** · dự đoán: **5**
- Ảnh đã dùng để chỉnh code (seen): **2** / 6

## 1. Tổng quan

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| Detection recall | **0.714** | Tỉ lệ biển được khoanh box (bất kể đúng lớp) |
| Classification acc | **1.000** | Trong số biển đã khoanh, tỉ lệ đúng lớp |
| End-to-end recall | **0.714** | Tỉ lệ biển vừa khoanh vừa đúng lớp |
| Precision (mọi box) | **1.000** | Trong số box trả ra, tỉ lệ đúng |
| Macro F1 | **0.714** | Trung bình đều theo lớp |

**Phân rã lỗi:** đúng 5 · sai lớp 0 · bỏ sót 2 · box rác 0.

Cách đọc:
- `detection_recall` thấp → lỗi **tìm biển** (xử lý ảnh / độ phân giải / box filter).
- `classification_acc` thấp → lỗi **phân loại** (dữ liệu / lớp thiếu / domain shift).
- `end_to_end_recall` là chỉ số quan trọng nhất với người dùng cuối.

## 2. Chế độ chỉ nhận kết quả chắc chắn

| Chỉ số | Giá trị |
|---|---:|
| Số box được nhận (verified, không cần kiểm tra) | 5 |
| Precision của box được nhận | **1.000** |
| Coverage (biển đúng được nhận) | **0.714** |

Đây là cam kết "không khẳng định bừa": chỉ box vừa `verified=True` vừa
không bị gắn cờ `needs_review` mới được coi là câu trả lời chắc chắn;
coverage thấp nghĩa là hệ thống thà bỏ trống còn hơn đoán sai.

## 3. Theo từng lớp

| Mã | Hỗ trợ | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P.106a` | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| `P.125` | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| `R.122` | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| `R.303` | 1 | 0 | 0 | 1 | 0.00 | 0.00 | 0.00 |
| `W.202b` | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| `W.211a` | 1 | 0 | 0 | 1 | 0.00 | 0.00 | 0.00 |
| `W.245a` | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |

## 4. Chi tiết lỗi từng ảnh

### `Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG`

- Nhãn 1 · dự đoán 0 · đúng 0 · sai lớp 0 · sót 1 · rác 0
- ⬜ bỏ sót: `R.303`

### `w211a-thuc-te (2).jpg` (seen)

- Nhãn 2 · dự đoán 1 · đúng 1 · sai lớp 0 · sót 1 · rác 0
- ⬜ bỏ sót: `W.211a`

## 5. Cách dùng vòng lặp

1. Copy ảnh thật mới vào `dataset/real_eval/images/`.
2. `.venv\Scripts\python.exe scripts\real_eval_propose.py` — sinh đề xuất.
3. `.venv\Scripts\python.exe scripts\real_eval_review.py` — dựng `review.html`.
4. Mở `review.html`, sửa đủ mọi biển, bấm **Xuất nhãn**, lưu
   `labels_bundle.json` vào `dataset/real_eval/labels/`.
5. `.venv\Scripts\python.exe scripts\real_eval_run.py` — đo lại.

Quy tắc: chỉ deploy thay đổi nếu `end_to_end_recall` trên nhóm **chưa từng thấy**
(`seen=false`) tăng, và `precision` không giảm.
