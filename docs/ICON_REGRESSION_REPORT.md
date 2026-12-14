# Báo cáo hồi quy biểu tượng và bảng nhiều biển

- Ngày: 2026-12-14
- Phạm vi: backend inference, ProhibitoryMatcher, ánh xạ 82 lớp, giao diện kết quả, test hồi quy.
- Không train lại, không thay checkpoint, không sửa/xóa ảnh hoặc nhãn.
- Không chạy lại benchmark 685/581 ảnh. Các số mAP/cũ không được dùng làm số đo của bản sửa này.
- Thiết bị: CPU (`VISION_DEVICE=cpu`).

## 1. Tái hiện và kết quả hiện tại

Ảnh người dùng nằm trong `%LOCALAPPDATA%/Temp`. Không đưa ảnh, đường dẫn cá nhân hay thông tin trình duyệt vào git. ROI chẩn đoán chỉ giữ cục bộ.

Bảng dưới dùng vùng bảng 2×4 (không dùng nhãn S4, không dùng mẫu đối chiếu làm đầu vào). Cột “Trước” là baseline người dùng cung cấp; cột “Sau” là probe chạy lại trên mã hiện tại.

| Ô | Kỳ vọng | Trước 316×166 | Sau 316×166 | Trước 700×367 | Sau 700×367 |
|---|---|---|---|---|---|
| 1 | W.208 | W.208 | **W.208** | mất box | **W.208** |
| 2 | R.308b | R.308b | **R.308b** | R.308b | **R.308b** |
| 3 | P.106a | P.106a | **P.106a** | P.106a | **P.106a** |
| 4 | R.122 | R.122 | **R.122** | R.122 | **R.122** |
| 5 | W.201a | W.203c | **W.201a** | W.203c | **W.201a** |
| 6 | W.210 | W.210 | **W.210** | W.210 | **W.210** |
| 7 | R.303 | R.303 | **R.303** | R.303 | **R.303** |
| 8 | P.139 | P.136 | **P.139** | P.136 | **P.139** |

Kết quả probe hiện tại:

- 316×166: **8 box, 8/8 đúng mã**; board 2×4; tất cả `board=true`, `needs_review=true`, `verified=false`.
- 700×367: **8 box, 8/8 đúng mã**; board 2×4; tất cả `board=true`, `needs_review=true`, `verified=false`.
- Cả bốn chế độ `default`, `yolo_only`, `current`, `conservative` đều cho cùng 8/8 mã ở cả hai kích thước.
- Không có box thứ chín từ mép đỏ bị cắt ở phải.
- Điểm/nguồn từng ô bản 700×367 (nguồn quyết định trong ngoặc): W.208 0.99 (`yolo`); R.308b 0.99 (`face_check`); P.106a 0.974 (`yolo`); R.122 0.923 (`stop_verifier`); W.201a 0.963 (`face_check`); W.210 0.99 (`yolo`); R.303 0.99 (`yolo`); P.139 0.72 (`matcher`).
- P.139 giữ `needs_review=true`, lý do `classifier_disagrees`. Classifier top-1 vẫn là P.136 0.995; điểm 0.995 được giữ ở ứng viên P.136, **không** gán cho P.139. P.139 chỉ nhận 0.72 từ matcher.
- W.201a giữ review vì bảng minh họa; box không bị verified sai.

### ROI đơn

| ROI | Classifier top-1 | Mã cuối hiện tại | Ghi chú |
|---|---|---|---|
| W.201a | W.201a 0.7407 | W.201a | Đường cong một nét; không phải W.203c |
| R.308b | R.308b 0.9998 | R.308b | Blue disc; không phải I.408 |
| P.138 (nhánh trái) | P.138 0.9299 | P.138 | Nhánh trái, giữ P.138 |
| P.139 (nhánh phải) | P.136 0.995 (sai) | P.139 | Face/matcher phát hiện nhánh phải; review |

Ba thumbnail cũ hiển thị W.203c 51%, I.408 46%, P.136 96% là điểm classifier trên ảnh thu nhỏ, không phải mã cuối. Giao diện mới lấy mã/mẫu cuối và hiển thị “Cần kiểm tra”, không khẳng định hành động khi chưa chắc.

### Trạng thái từng biểu tượng

| Biểu tượng | Kiểm tra | Kết quả hiện tại |
|---|---|---|
| W.208 | asset 48–135 px, bảng 316/700, fallback, tam giác ngược | **Đạt**; tam giác rỗng đỉnh trên bị loại |
| W.201a/W.201b | asset, bảng, classifier/face | **Đạt**; không đổi thành W.203c |
| W.203a/W.203b/W.203c | asset 96 px, hướng thu hẹp | **Đạt**; W.203b có thể review khi YOLO lệch |
| W.202a/W.202b | asset 64/96 px | **Đạt**, giữ W.202 |
| W.247 giả / tam giác rỗng | negative | **Loại**; trường hợp YOLO W.201a rất chắc giữ box nhưng review |
| P.136/P.138/P.139 | asset, matcher, face, xung đột nguồn | **Đạt**; P.139 không bị đổi thành P.136 |
| P.137 | asset 64/96 px | 64 px đạt; 96 px review do classifier bất đồng |
| P.123a/P.123b/P.124a/P.124c/P.124d | asset 64/96 px | **Đạt**, không bị promote thành P.138 |
| I.408/R.308b | asset 64/96 px, bảng | **Đạt**; crop 64 px R.308b có thể review |
| R.308a/R.301f | asset 64/96 px | **Đạt**; 64 px review, 96 px verified |
| P.106a/R.122/W.210/R.303 | bảng 316/700 + ảnh phố | **Đạt** |

## 2. Nguyên nhân và sửa

### 2.1. Ánh xạ P.138/P.139 và tên tiếng Việt

- Detector ID 25 “Cấm đi thẳng và rẽ phải” phải là **P.139** (nhánh phải), không phải P.138.
- P.138 = “Cấm đi thẳng và rẽ trái”; P.139 = “Cấm đi thẳng và rẽ phải”. Đã bỏ tên thừa “rẽ đi thẳng” trong `index.json` và metadata.
- Đã kiểm tra 82 lớp: `resolve_class(name, id)` và `resolve_yolo_label(name)` trả cùng mã; 82/82 round-trip tên → mã → mã ổn định. Các cặp W.203a/b/c, R.301/R.302, P.123a/b, P.124a/c/d được kiểm tra riêng.
- Không hoán đổi toàn bộ đầu ra classifier P.138→P.139. Chỉ đổi khi **nhánh phải nhìn thấy** được xác nhận bởi face evidence/matcher; nếu không đủ bằng chứng thì giữ mã và đánh dấu cần kiểm tra.

### 2.2. Dữ liệu classifier P.138 bị gán nhầm trái/phải

Manifest: `preprocessing_output/qcvn257_p138_p139_manifest.json` (không sửa dữ liệu).

- 218 file P.138/P.139 trong train/val.
- 156 file `_r`/`_d` của P.138 được truy ngược về GT class 25 (“Cấm đi thẳng và rẽ phải”) của official82/external; đề xuất **relabel P.139**, không xóa.
- 31 file synthetic P.138 giữ nguyên (mẫu P.138 nhánh trái); 31 file synthetic P.139 giữ nguyên (mẫu P.139 nhánh phải).
- 36 nhóm hash trùng, 72 file trùng; không tự xóa.
- Nguồn: 50 box class 25 official82 train, 19 val, 58 external train. Tất cả `_r`/`_d` đã được trace theo thứ tự builder.
- Trọng số classifier hiện tại vẫn được train từ thư mục cũ; không retrain. Inference dùng face evidence + matcher để phân xử; crop mờ/nhỏ không đủ bằng chứng sẽ review.

### 2.3. W.208

- `empty_warning_triangle` từng loại W.208 vì lõi vàng trống.
- Đã thêm kiểm tra hình học tam giác **ngược**: hai đỉnh trên, một đỉnh dưới gần tâm, viền đỏ khép kín, lõi vàng, không cần mực đen.
- W.208 được chấp nhận ở 24/32/48/64/96/135 px trong test trực tiếp và ở cả hai bảng 316×166, 700×367; fallback cũng chấp nhận.
- Tam giác rỗng **đỉnh trên** bị loại; W.247 giả bị loại. Tam giác rỗng đỉnh trên nhưng có YOLO W.201a rất chắc vẫn giữ box nhưng bị đánh dấu `empty_warning_core` và `needs_review=true`, không verified.

### 2.4. W.201a ↔ W.203c và W.203a/b/c

- Face evidence tách một nét cong (W.201a/b) khỏi hai nét thu hẹp (W.203a/b/c).
- Với W.203a/b/c, classifier mạnh + shape “warning” được phép sửa hướng/kiểu; nếu YOLO mạnh trái kết quả thì box bị `source_disagreement`, review, không verified.
- Đối chứng W.202a/b vẫn giữ W.202a/b, không bị đổi thành W.201a/b.

### 2.5. I.408 ↔ R.308b

- Face evidence phân biệt **blue panel** (ô vuông xanh, chữ P) với **blue disc** (tròn xanh, mũi tên).
- I.408 giữ I.408; R.308b giữ R.308b; R.308a/R.301f cũng giữ đúng.
- Khi YOLO trả DP.135 cho ô vuông P, face panel + classifier I.408 sửa lại I.408; không dùng điểm mẫu cấm khác để xác nhận.
- Ở crop 64 px, một số ca bị `source_disagreement` và review; không verified sai.

### 2.6. ProhibitoryMatcher

- Matcher từng trả P.136 cho P.139 vì cùng vòng đỏ/mũi tên.
- Đã thêm rerank theo nhánh ngang **chỉ trong họ P.136/P.138/P.139**. Không promote P.123a/P.124a/P.124c/P.124d.
- Kết quả test: P.136→P.136, P.138→P.138, P.139→P.139; P.123a→P.123a, P.124a→P.124a.
- Điểm P.139 trên bảng tăng từ 0.58 lên ~0.72 nhưng vẫn review do classifier/YOLO bất đồng.

### 2.7. Confidence, review và giao diện

- Confidence gắn với nguồn thực sự quyết định: face/matcher/yolo/classifier. Không lấy `max(yolo_conf, matcher_score)` của mã đã bị thay; không dùng best_score của mẫu khác mã.
- Khi nguồn mạnh bất đồng: `verified=false`, `needs_review=true`, lý do `classifier_disagrees`, `source_disagreement`, `empty_warning_core`, `sign_board` hoặc `low_confidence`.
- `detectionLedger.js`: badge **Cần kiểm tra** ngay trên dòng; chi tiết có Trạng thái, Lý do, Nguồn, Nguồn mã, Bảng minh họa; khi review chỉ hiện “Mẫu dự kiến” và thay hành động bằng cảnh báo kiểm tra.
- `detectPage.js`: tách **số vùng phát hiện**, **số xác minh**, **số cần kiểm tra**; cảnh báo bảng minh họa.
- Làm tròn thống nhất half-up ở S4 và thẻ (98/99 không lệch).
- Không có classifier: nguồn mã hiển thị YOLO/hậu xử lý, không gắn nhãn QCVN257 giả.

## 3. Kiểm thử

Command:

```powershell
$env:VISION_DEVICE='cpu'
.venv\Scripts\python.exe backend\tests\test_icon_regression.py
node --test frontend\tests\detectionLedger.test.mjs
```

Kết quả:

- `test_icon_regression.py`: pass toàn bộ — mapping class 25, round-trip 82 lớp, face evidence, matcher, bảng 316×166 và 700×367 (8/8 ô), xung đột nguồn, W.208 cả hai chiều, W.203a/b/c, 6 ảnh đường phố, debug on/off.
- `detectionLedger.test.mjs`: pass 3/3 — `requiresReview`, tách verified/needs_review, làm tròn 98/99, nhãn nguồn mã.
- Các test cũ liên quan: `test_recognition_cases.py`, `test_vision_api.py`, `test_postprocessing.py`, `test_bbox_and_pipeline.py` đều pass.
- 6 ảnh đường phố vẫn đúng: P.125, R.303, R.122 (STOP), W.245a, W.202b, P.106a + W.211a.

### Đối chứng 150 ảnh val cố định

Chạy lại đúng danh sách 150 ảnh val (seed 42) bằng `eval_upload_pipeline_ablation.py`, cùng tham số với lần lưu trước, không dùng tập test và không tối ưu ngưỡng:

```powershell
$env:VISION_DEVICE='cpu'
.venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py `
  --split val --limit 150 --seed 42 `
  --out-json preprocessing_output\_val150_icon_after.json
```

| Chỉ số | Trước bản sửa icon | Sau bản sửa icon |
|---|---|---|
| Ảnh | 150 | 150 |
| GT box | 441 | 441 |
| Detection sau merge | 308 | 308 |
| Ghép GT | 297 | 297 |
| TP | 276 | 276 |
| Sai mã | 21 | 21 |
| Box thừa | 11 | 11 |
| **Verified-only: det / matched / TP** | **140 / 133 / 129** | **121 / 116 / 113** |

- Kết quả phát hiện cuối **không đổi** trên mẫu cố định; không có box nào mất thêm.
- Verified-only giảm 140→121. Trong 19 box bớt verified: 10 `classifier_disagrees`, 8 `empty_warning_core`, 2 `unconfirmed_mapping`, 1 `low_confidence`; 2 box `raw_and_segmentation_disagree` trước review nay verified. 156 box quá nhỏ vẫn review như trước.
- 40 box có bit `empty_core_review`; 40/40 vẫn đúng mã cuối. Phần lớn trong số này đã là review vì lý do khác (quá nhỏ/không đủ bằng chứng); 8 box nhận lý do `empty_warning_core`. Đây là chủ ý thận trọng, không phải mất nhận dạng.
- 6 ảnh đổi mã hiển thị: 4 ảnh P.138→P.139 đúng nhánh phải (GT động cũng đổi theo mapping mới), 2 ảnh I.448→CLS-11 do lớp 11 chưa có mẫu QCVN xác nhận. TP cuối không đổi.
- Không chạy lại 685/581 ảnh; bảng này chỉ là đối chứng nhỏ, không phải benchmark.

## 4. Tệp đã sửa

| Tệp | Thay đổi |
|---|---|
| `backend/app/services/face_evidence.py` | Bằng chứng hình dạng/ký hiệu: nhánh P.138/P.139, cong/thu hẹp, W.208, blue disc/panel |
| `backend/app/services/vision_engine.py` | Dùng face evidence, sửa xung đột mã, W.208 inverted, empty core review, W.203 family, I.408 |
| `backend/app/services/prohibitory_matcher.py` | Rerank P.136/P.138/P.139 theo nhánh; không đụng P.123/P.124 |
| `backend/app/domain/catalog.py` | P.139 cho class 25, P.137 cho class 26, tên/hành động |
| `backend/app/assets/qcvn/index.json` | Tên P.138/P.139 đúng, bỏ “rẽ đi thẳng” |
| `frontend/src/components/detectionLedger.js` | Badge review, lý do/nguồn, mẫu dự kiến, không khẳng định hành động |
| `frontend/src/features/detectPage.js` | Tách vùng/xác minh/cần kiểm tra, cảnh báo bảng |
| `frontend/src/styles/components.css` | Viền dòng cần kiểm tra |
| `frontend/tests/detectionLedger.test.mjs` | Test UI logic |
| `backend/tests/test_icon_regression.py` | Test hồi quy biểu tượng/bảng |
| `scripts/_impl/audit_p138_p139.py` | Manifest P.138/P.139, không sửa dữ liệu |
| `docs/ICON_REGRESSION_REPORT.md` | Báo cáo này |

## 5. Lệnh tái hiện probe

```powershell
$env:VISION_DEVICE='cpu'
$env:CUDA_VISIBLE_DEVICES='-1'
$IMG = "path\to\local-preview.png"   # ảnh chụp cục bộ, không commit
.venv\Scripts\python.exe -c "import sys,cv2,numpy as np; from pathlib import Path; sys.path.insert(0,'backend'); from app.services.vision_engine import TrafficSignVisionEngine; eng=TrafficSignVisionEngine(Path('backend/models'),Path('.')); shot=cv2.imread(r'$IMG'); prev=shot[287:453,37:353]; print([(d['code'],d['confidence'],d['needs_review']) for d in eng.process_frame(prev,dict(detector_mode='yolo',yolo_conf=.45,yolo_iou=.45,yolo_imgsz=640,agnostic_nms=True))['detections']])"
```

Không đưa ảnh `codex-clipboard-*.png` vào git.

## 6. Rủi ro và ca chưa đạt

1. Trọng số classifier cũ vẫn được train với thư mục P.138 chứa crop thật nhánh phải. Không retrain; inference dùng face/matcher. Crop quá mờ/nhỏ có thể vẫn trả P.138/P.136 và được đánh dấu review thay vì sửa bừa.
2. P.137 chưa có bộ tách ký hiệu riêng; ở crop 96 px có thể review vì classifier bất đồng.
3. W.208 dưới ~32 px hoặc viền đỏ thiếu cấu trúc có thể không đủ bằng chứng; bảng 316×166/700×367 đạt.
4. W.203b/W.203c hướng thu hẹp phụ thuộc classifier + shape; nếu YOLO mạnh trái kết quả thì review, không verified.
5. I.408/R.308b crop 64 px có thể review; 96 px và bảng đúng.
6. Tam giác rỗng đỉnh trên có YOLO W.201a rất chắc vẫn giữ box nhưng `needs_review=true` (`empty_warning_core`); không verified. W.208 sai hướng và W.247 giả bị loại.
7. Bảng test là bảng dựng từ asset QCVN, không phải ảnh chụp màn hình; ảnh người dùng chỉ dùng probe cục bộ.
8. Không chạy lại benchmark 685/581. Các số mAP/recall cũ không đại diện cho bản sửa icon này.
9. Điểm classifier/face/matcher không cùng thang xác suất; UI gọi là “Điểm nhận dạng”, không khẳng định xác suất.
