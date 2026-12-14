# Backend — thay đổi độ chính xác & xử lý "không đoán đại"

> **Tài liệu lịch sử (03/12/2026).** Các số liệu trong file này không phải kết quả official82/test hiện tại và không dùng để hiển thị độ chính xác model. Nguồn số hiện tại: `docs/EVALUATION_PROTOCOL.md`.

## 1. Những gì đã sửa

### 1.1. Nhận ảnh đúng

`backend/app/api/v1_routes.py`

- Giải mã ảnh bằng PIL: xoay theo **EXIF** (ảnh chụp điện thoại bị quay),
  chuyển RGB, hỗ trợ PNG trong suốt/ảnh xám.
- Không còn phụ thuộc `cv2.imdecode` cho ảnh tải lên.
- Ảnh lỗi trả về 400 rõ ràng.

### 1.2. Giữ độ phân giải + suy luận theo tile

`backend/app/services/vision_engine.py`

- Mặc định giữ cạnh dài tới **1600 px** (trước đây 960 px).
- YOLO chạy ở `imgsz` mặc định **1024**, gồm:
  - 1 lượt toàn ảnh;
  - 4 tile (2×2) phủ overlap 14% (3×3 nếu ảnh ≥ 2200 px);
  - gộp box và NMS class-agnostic.
- Mục đích: bắt biển nhỏ/ở xa mà một lượt 640 px bỏ sót.

### 1.3. Lọc box rác

- Cạnh nhỏ nhất **30 px** (trước 10 px).
- Tỷ lệ khung **0.50–2.00** (trước 0.28–3.2).
- Độ lệch chuẩn vùng cắt ≥ 8.
- **Tỷ lệ pixel đỏ/xanh/vàng ≥ 6%** — biển thật luôn có mảng màu đặc trưng.
- Loại box chiếm > 60% ảnh.

### 1.4. Map đúng tên lớp 52/82 lớp

`backend/app/domain/sign_registry.py`

- Bảng ánh xạ tên lớp → mã QCVN, nhóm biển, mô tả.
- Không còn vòng lặp so khớp chuỗi con dễ gán sai (`P.10` nằm trong `P.104`).
- Lớp chưa có trong bộ mẫu QCVN của hệ thống:
  - giữ **nguyên nhãn gốc** của mô hình;
  - `verified: false`;
  - ghi rõ "nhãn mô hình, chưa kiểm chứng".
- Không còn gán mọi lớp lạ vào `category: informatory`.

### 1.5. Không đoán đại

Mỗi detection có thêm:

```json
{
  "confidence_band": "high|medium|low",
  "needs_review": true,
  "verified": false,
  "note": "…",
  "limitations": ["…"]
}
```

- `needs_review = confidence < review_conf` (mặc định 0.55).
- Nếu mô hình thiếu P.110a/P.111a/P.112:
  - cảnh báo ở cấp kết quả;
  - các box thuộc nhóm xe hai bánh/người đi bộ bị gắn cờ **bắt buộc**;
  - ghi rõ có thể bị gán nhầm sang lớp khác.
- Không tự thêm dự đoán OpenCV khi YOLO đã chạy.
  OpenCV chỉ chạy khi chọn chế độ `opencv` hoặc bật `allow_opencv_fallback`.
- Khi không có box vượt ngưỡng: trả về "không phát hiện", không gợi ý bừa.

### 1.7. Tầng 2: đối chiếu icon QCVN chính thức

`backend/app/services/icon_verifier.py` + `backend/app/assets/sign_icons/`

- Tải icon chính thức P.104 / P.110a / P.111a / P.112 (giấy phép MIT/CC0,
  nguồn Hugging Face `ghbihuy/vietnam_traffic_sign`).
- Với mỗi box đủ lớn (≥ 36 px, khung 0.65–1.55):
  1. Tìm vòng tròn đỏ, warp về 256×256.
  2. Tách hình vẽ đen (bỏ viền đỏ và gạch chéo).
  3. So khớp Dice với 11 icon (4 biển mục tiêu + 7 biển đối chứng:
     P.106a, P.123a, P.102, P.125, P.131a, P.103a, P.130).
  4. Chỉ ghi đè khi điểm ≥ 0.32 và hơn mẫu kế tiếp ≥ 0.025.
  5. Nếu box bị cắt đỉnh/đáy, thử nới dọc 2–12 px rồi đối chiếu lại.
  6. Crop < 50 px phải có margin ≥ 0.06 mới được ghi đè.
- Không ghi đè nếu mẫu thắng là biển đối chứng (xe tải, mũi tên, tốc độ…).
- Box phải có tỷ lệ khung 0.65–1.55 (biển tròn), tránh biển chữ nhật.
- Kết quả ghi đè có `source_engine: "YOLO + QCVN icon"`, `verified: true`,
  kèm `verification: {code, score, margin, runner_up}`.

Kết quả trên ảnh cột 4 biển: **4/4 đúng** (P.104, P.111a, P.110a, P.112)
với cả ảnh gốc 1600×1066 và bản 960×639, ở cả mô hình 52 lớp và 82 lớp.

**Cảnh mẫu tổng hợp** (sample scene / dashcam) tự động dùng pipeline
OpenCV-QCVN thay vì YOLO, vì ảnh tổng hợp khác phân bố với ảnh train.

### 1.8. Nạp đúng mô hình

- Ưu tiên `backend/models/best.pt`.
- Bỏ qua file backup (`*before-sync*`), classifier (`*_cls*`, `mobilenet*`).
- Từ chối file không phải mô hình `detect`.
- Endpoint mới: `GET /api/v1/models` trả `class_count`, `class_names`,
  `missing_qcvn_classes`.

### 1.9. Thư viện mẫu QCVN đầy đủ

- `backend/app/assets/qcvn/`: **257 mẫu PNG** + `index.json`.
- 245 mẫu lấy từ `ghbihuy/vietnam_traffic_sign` (MIT), phần lớn là SVG chính thức.
- 12 mẫu tốc độ P.127-10 … P.127-120 được sinh cục bộ vì bộ nguồn chỉ có P.127-50.
- Endpoint: `GET /api/v1/qcvn` trả `{count, items:[{code,name,category,thumb_url}]}`.
- Giao diện: tab **Thực nghiệm & QCVN** → **Thư viện mẫu QCVN đầy đủ** → **Tải thư viện**.
- Kết quả nhận dạng: cột **Mẫu QCVN** dùng thư viện cho mọi mã, không chỉ 18 mẫu cũ.
- Các mã chưa có trong bộ nguồn: `P.111`, `P.133`, `R.301i` → hiển thị "Chưa có mẫu".

### 1.10. Giao diện

- Thẻ **"Cần kiểm tra"** trên detection có độ tin cậy thấp/nhóm dễ nhầm.
- Ghi chú giới hạn ngay dưới kết quả.
- Banner cảnh báo phía trên danh sách kết quả.
- Badge đếm: `N biển báo · M cần kiểm tra`.
- Box "cần kiểm tra" vẽ màu hổ phách và có dấu `?` trên ảnh S4.

### 1.11. Verifier mẫu QCVN cho biển cảnh báo và biển cấm tròn

- `backend/app/services/warning_verifier.py` — 7 mẫu tam giác:
  W.202a, W.202b, W.210, W.211a, W.211b, W.224, W.225.
- `backend/app/services/prohibitory_verifier.py` — 12 mẫu cấm tròn
  (P.102, P.103a/c, P.106a/b, P.125, P.130, P.131a, P.123a/b, P.124a/b)
  + 12 mẫu tốc độ P.127 làm đối chứng.
- Chỉ chạy khi box đủ lớn và YOLO không chắc; ghi đè khi điểm/margin đạt ngưỡng.
- Kết quả: `W_202b.jpg` → W.202b; `w211a-thuc-te (2).jpg` → P.106a + W.211a.
- `backend/app/services/stop_verifier.py` — biển **Dừng lại (STOP, R.122)**:
  QCVN chỉ có một biển bát giác. Điều kiện: redfill ≥ 0,58 và 2–6 cụm trắng
  ở giữa (chữ STOP). Tách được khỏi P.102 (nền đỏ nhưng chỉ 1 thanh trắng)
  và biển cấm tròn (redfill 0,32–0,49). `duong-sat.jpg`: trước là `CLS-03`,
  giờ là **R.122** (`YOLO + QCVN STOP`).

### 1.12. Ảnh close-up

Nếu một biển chiếm ≥ 6% diện tích ảnh, engine bỏ các box YOLO nằm lọt bên
trong biển và chạy OpenCV + verifier QCVN trên toàn biển. Sửa được ca ảnh
cận cảnh P.102 (trước đó bị bắt thành P.103c 100%).

Chỉ chạy OpenCV close-up cho vùng **chưa được box YOLO phủ** (IoU ≤ 0,40).
Trước đây ảnh có hai biển cấm lớn bị OpenCV sinh thêm box trùng và đoán
sai thành R.122.

### 1.13. Đo trên ảnh thật (vòng lặp dữ liệu)

- `scripts/real_eval_propose.py` → `real_eval_review.py` → `real_eval_run.py`.
- `scripts/real_eval_crossroute.py` đo trên tuyến khác.
- Chi tiết & baseline: `docs/HARD_CASE_TEST_REPORT.md` mục 12–13.

Kết quả cross-route (15 lớp trùng tên, tuyến khác): **mAP@0.5 0,906** so với
**0,963** cùng tuyến. Detector tổng quát hoá được với lớp đã học; lỗi thực tế
tập trung ở lớp chưa có và ảnh close-up/infographic.

### 1.14. Phân vùng đúng viền + chuẩn hoá + làm nét trước phân loại

`backend/app/services/sign_segmentation.py`

Box YOLO trước đây được đưa thẳng vào classifier, nên cùng một biển có thể cho
đầu vào khác nhau giữa các lần (box cắt thiếu viền / ôm nền / lệch cỡ). Tầng
mới sửa đúng khâu này:

1. **Phân vùng:** mask HSV (đỏ/xanh/vàng) trong cửa sổ box nới 22%; chọn
   contour theo diện tích, solidity, aspect và độ trùng box.
2. **GrabCut fallback:** nếu contour màu dính cột sơn đỏ / biển bên cạnh, tách
   lại bằng GrabCut khởi tạo từ mask màu; cắt kết quả theo box ưu tiên.
3. **Warp:** biển 4 cạnh thật → nắn phối cảnh theo 4 đỉnh; tam giác/tròn/bát
   giác → bounding box thẳng (tránh xoay pictogram). Kết quả 224×224, biển
   chiếm 78% khung.
4. **Làm nét có kiểm soát:** bilateral → CLAHE kênh L → gamma (nếu tối) →
   unsharp mask → tăng bão hoà nhẹ. **Không** dùng gray-world vì sẽ kéo biển
   đỏ về xám.
5. **Ý kiến thứ hai:** classifier chạy trên ảnh warp; nếu top1 < 0,45 mới chạy
   thêm trên ảnh đã làm nét và chỉ chọn khi cao hơn ≥ 0,04.

Kết quả trên `dataset/real_eval` (6 ảnh, 7 biển, cùng model 82):

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Classification accuracy | 0,800 | **1,000** |
| End-to-end recall | 0,571 | **0,714** |
| Precision (mọi box) | 0,667 | **0,833** |
| Box sai lớp | 1 | **0** |

Lỗi còn lại là **detector bỏ sót** R.303 và W.211a (detection recall giữ
0,714), không phải lỗi cắt viền hay phân loại. Chi tiết và thí nghiệm
cắt/làm nét riêng: `docs/SEGMENTATION_AND_ENHANCEMENT.md`.

Ảnh cột biển 5 ô trong `dataset/hard_cases_84`: P.110a và P.111a trước bị trả
`CLS-37`, nay nhận đúng nhờ ROI được chuẩn hoá trước khi phân loại.

## 2. Tham số mới của `/api/v1/process`

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `max_side` | 1600 | Cạnh dài tối đa của ảnh xử lý |
| `yolo_imgsz` | 1024 | Kích thước suy luận YOLO |
| `enable_tiling` | true | Bật suy luận theo tile |
| `review_conf` | 0.55 | Ngưỡng gắn cờ cần kiểm tra |
| `allow_opencv_fallback` | false | Cho OpenCV bổ sung box khi YOLO không có kết quả |
| `yolo_pad_pct` | 0.0 | Pad viền xám trước khi chạy YOLO (0–0.20), dùng cho biển sát mép |

## 3. Điều backend **không thể** sửa

Nếu mô hình chưa học một lớp (ví dụ W.211a, W.245a, R.303, R.122), backend
không thể tạo ra lớp đó từ hư không. Cách duy nhất là bổ sung dữ liệu thật và
train lại (hoặc phủ bằng bộ so khớp 257 mẫu). Backend đã được sửa để **không
khẳng định sai** trong trường hợp này.

Đo trên tuyến dashcam khác cho thấy với 15 lớp đã học, detector vẫn đạt
mAP@0.5 0,906 (so với 0,963 cùng tuyến). Vì vậy vấn đề chính là **độ phủ lớp**
và **kiểu ảnh**, không phải bản thân detector.

Ngoài ra, **50/127 lớp** trong `sign_registry.py` từng chưa có mã QCVN. Nhiều
lớp trong số đó có tên trùng khớp tuyệt đối với thư viện 257 mẫu (ví dụ `Cầu
hẹp` → W.212, `Đường trơn` → W.222a, `Đi chậm` → W.245b). Đã nối tự động các
tên trùng khớp duy nhất + map thủ công 25 lớp đã đối chiếu mẫu thật: còn
**14/127** lớp chưa có mã, và số lớp của model 82 được map lên mã QCVN tăng
từ ~18 lên **70/82**.
