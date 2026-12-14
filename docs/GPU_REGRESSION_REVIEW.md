# Rà soát hồi quy sau bản GPU (VN-TSR)

- Ngày: 2026-12-14 (ngày làm việc 2026-12-14; JSON ghi `generated_at` theo giờ máy).
- Phạm vi: sửa lỗi hậu xử lý sau bản GPU cho toàn bộ đường upload YOLO/QCVN fallback; kiểm tra ảnh người dùng, ROI đơn, bảng dựng, 6 ảnh `dataset/real_eval`, 6 ảnh `0388–0395 + 0617`, val150 cố định, S7→S8, sign-only, UI upload/clipboard/camera/fast_stream.
- Ràng buộc đã giữ: không train, không thay checkpoint, không sửa ảnh/nhãn nguồn, không sửa báo cáo/số liệu cũ, không commit/reset, không dừng server/tiến trình khác. Giữ nguyên toàn bộ công việc chưa commit trước đó.
- Checkpoint (đã kiểm tra lại bằng SHA256, không đổi):
  - `backend/models/best.pt`: `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC`
  - `backend/models/best_cls257.pt`: `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6`
- Thiết bị thực tế khi chạy val150/acceptance: GPU `0` — NVIDIA GeForce RTX 2050 4GB (CUDA khả dụng); `inference_errors=0`, `fallback_used=false` ở tất cả lần chạy mới. Test backend chạy CPU (`VISION_DEVICE=cpu`) để tái hiện đường CPU deterministic.
- Phiên bản mã kiểm tra: HEAD `c0d97fc424675268b497a5b8266b17d336732bfa` + working tree dirty (toàn bộ sửa đổi đang để uncommitted).
- Phiên bản server đã kiểm tra: **Flask test client trong process** (current working tree, `create_app()`), gọi đúng multipart `POST /api/v1/process` với tham số upload mặc định của frontend. Một listener cũ đang chạy tại `127.0.0.1:5050` được giữ nguyên, không dừng/không khởi động lại; chỉ đọc `/api/v1/health` (trả `detector_device="0"`, `classifier_device="0"`) và **không dùng** server 5050 cho số liệu mới vì không chắc nó đã nạp mã working tree cuối.
- JSON tổng hợp mới: `preprocessing_output/gpu_regression_2026-12-14/gpu_regression_review.json` (hash checkpoint, cấu hình, manifest 19 file acceptance + manifest val150/full, logs, commands, số liệu tóm tắt). Các JSON chi tiết nằm cùng thư mục.

## 1. Tái hiện trước khi sửa và kết quả sau sửa

Ảnh người dùng ở `%LOCALAPPDATA%/Temp` **không đưa vào git**. Chỉ lưu cục bộ các crop cần thiết tại `preprocessing_output/gpu_regression_2026-12-14/` (`preview_316x166.png`, `preview_700x367.png`, `roi_W201a.png`, `roi_R308b.png`, `roi_P138.png`). Đầu vào được tạo đúng từ `codex-clipboard-9ff751e8-fee1-4777-8d37-f11ba37ce458.png`: `_preview = shot[287:453, 37:353].copy()`, 316×166 và `cv2.resize(preview, (700, 367), interpolation=cv2.INTER_CUBIC)`; không chạy trên toàn màn hình, không dùng box S4.

Tham số thật khi tái hiện qua multipart upload: `detector_mode="yolo"`, `yolo_conf=0.45`, `yolo_iou=0.45`, `yolo_imgsz=640`, `agnostic_nms=true`, `fast_stream=false`, preprocessing mặc định như `frontend/src/core/appState.js`; không truyền override nội bộ (`enable_fallback`, `code_override_mode`, `refiner_min_side` để mặc định của `process_frame`).

### 1.1. Bảng minh họa từ screenshot — trước / sau

| Đầu vào | Trước sửa (lap lai qua POST `/api/v1/process`) | Sau sửa (process_frame + Flask test client multipart) |
|---|---|---|
| 316×166 | 6 box: R.303, W.208, W.210, P.106a, W.201a, P.139; **thiếu R.308b, R.122**; `board=None`; W.201a bị verified khi chưa có cờ bảng | **8/8 box đúng mã**: W.208, R.308b, P.106a, R.122 / W.201a, W.210, R.303, P.139; `board={rows:2, cols:4, count:8, bbox_px:[12,15,306,154]}`; **tất cả `board=true`, `verified=false`, `needs_review=true`**; không có box thứ 9 từ viền đỏ |
| 700×367 | 7 box (thiếu R.308b); `board={rows:2, cols:4, count:7}`; các box có cờ bảng | **8/8 box đúng mã**; `board={rows:2, cols:4, count:8, bbox_px:[27,32,678,340]}`; tất cả `board=true`, `verified=false`, `needs_review=true`; không có box thứ 9 |

Đối chiếu từng vị trí trên cả hai kích thước (sau sửa): hàng trên `W.208, R.308b, P.106a, R.122`; hàng dưới `W.201a, W.210, R.303, P.139`. Mã nguồn quyết định bám theo bằng chứng thực: R.308b = `face_check` (0.99, `cls257,face_check`), R.122 = `stop_verifier` (0.99/0.923, có `matcher,stop_verifier`), W.201a = `face_check` (0.854/0.964), P.139 = `matcher` (0.717/0.72, `classifier_disagrees`, không mượn điểm classifier P.136), các ô còn lại = YOLO. Trên 316, R.122 và P.139 có `review_reason=classifier_disagrees`, còn lại `sign_board`/`classifier_disagrees`; tất cả vẫn `verified=false`, `needs_review=true`. Không có suy diễn ô trống thành biển thứ 9.

Hashes đầu vào cục bộ (SHA256): preview 316 `99b2c0a5...981e84`; preview 700 `34e648ab...c1a2eb3`; ROI W.201a `b6933796...c89779`; ROI R.308b `882da1a3...224c4`; ROI P.138 `c8f3a484...7a794a` (đầy đủ trong JSON).

### 1.2. Ba ROI đơn

| ROI (105×105) | Trước sửa | Sau sửa | Ghi chú |
|---|---|---|---|
| W.201a | `[]` (YOLO `P.127-20` bị `color_gate_hopeless`; 2 fallback classifier W.201a đều bị `fallback_no_verifier`) | **W.201a** 0.922, verified=true, `cls257,face_check` | Chạy đủ pipeline `process_frame` + POST multipart, không chỉ gọi classifier |
| R.308b | R.308b 0.99 | **R.308b** 0.99, verified=true, `cls257,face_check` | Không thành I.408/I.409 trên nền sáng |
| P.138 | P.138 0.87 | **P.138** 0.87, verified=true, `matcher` | Nhánh trái P.138 của ROI đơn được giữ, phân biệt với P.139 nhánh phải trên bảng (P.139 = matcher 0.72, review do classifier P.136 bất đồng) |

### 1.3. Kiểm thử bền vững bổ sung (không dùng tọa độ/tên file/mã ảnh test trong logic)

- `backend/tests/test_icon_regression.py`:
  - `test_board_2x4_both_sizes`: 2×4 dựng từ asset, 316/700, đúng 8 ô, board/needs_review/verified false.
  - `test_board_variants_generalize`: bảng **đổi thứ tự ô**, kích thước 480×260, contrast 0.85, JPEG q90; bảng **nền tối** 420×220, JPEG q75 — vẫn 8/8 đúng mã, `board=true`, `needs_review=true`, `verified=false`.
  - `test_w201a_single_wrong_yolo_family`: W.201a với YOLO sai sang `P.127-20` vẫn ra W.201a.
  - `test_face_evidence_symbols`: W.201a/b nhận nét cong đơn; W.202a/b, W.203a/b/c giữ `warning` generic; W.208 = `inverted_triangle`; I.408 = `blue_panel`; R.308b = `blue_disc`.
  - `test_detector_class_mapping`: kiểm tra ID22 → `W.209` không `non_sign`, còn ID54/55 (`Đèn xanh`/`Đèn đỏ`) có `non_sign=true` (không gộp ID22 vào ignore 54/55).
- `backend/tests/test_upload_pipeline_regressions.py`: thêm mock proposal/nhiều kích thước/nguồn; `source_min_side` cho 640×480, 1280×720, 1920×1080 (working 1280×720), 1080×1920 dọc (working 720×1280), box chạm biên, tile offset; kiểm tra cờ review dùng nguồn gốc trước padding; value guard chuyển đủ 10/20/70/90/100/110/120, chặn mức ngoài detector, chặn nhầm đơn vị/họ, bất đồng mạnh → review, không mượn điểm mã cũ; P.130/P.107/P.124a/P.124d/P.112 chỉ đổi khi có bằng chứng ký hiệu/matcher độc lập; `refiner_min_side=48` so trên `source_min_side` chưa đệm; fallback STOP trong/ngoài ngữ cảnh; S.508 cần chuỗi giờ hợp lệ; reject debug có lý do + điểm theo mã; `0617.jpg` sub-20 px P.130 review.
- `backend/tests/test_vision_api.py`: giữ tương thích API; multipart upload, fast_stream, debug on/off cho cùng detections và payload mặc định không lộ debug.
- `frontend/tests/sourceFlow.test.mjs`: file/clipboard/camera đều chọn đường upload YOLO, multipart POST `/api/v1/process` đúng params frontend (không tự bật fast_stream).

## 2. Các sửa đổi chính trong backend

1. **`_fallback_context_decision` — STOP trước chặn danh mục:** kiểm tra `R.122/P.122` + `stop_verifier` trước `category`, yêu cầu classifier ủng hộ đúng `R.122/P.122` (score ≥ 0.60), giữ kiểm tra hình học bát giác/tỷ lệ/`stop_verifier` và vị trí gần YOLO. Không nhận đốm đỏ/logo.
2. **R.308b ngoài bảng / bảng minh họa:** `_detect_sign_board` vẫn chạy **sau merge**; fallback context tách ngữ cảnh bảng bằng `_looks_like_board_layout` (≥2 hàng có ≥2 box và ≥3 cột; tối thiểu 6 box bố cục đều) + gần YOLO + `face_shape=="blue_disc"` cho `R.308a/b/R.301f`. Không mở fallback hàng loạt trên đường phố; không suy diễn ô trống; R.308b không bị biến thành I.408.
3. **W.201a / face evidence:** nhận nét cong đơn W.201a/b bằng ngưỡng nét cong thấp hơn + mật độ mực ≤ 0.052 (không hạ ngưỡng toàn cục); W.202a/b, W.203a/b/c giữ generic warning; W.208 tam giác ngược giữ; tam giác rỗng đỉnh trên bị loại/review. Classifier sai họ (`P.127-20`) trên nền W.201a không còn bị chặn bởi `color_gate_hopeless`/`fallback_no_verifier` khi face evidence + classifier đồng thuận.
4. **Nhất quán fallback & debug:** khi có YOLO, chỉ giữ box fallback cảnh báo/cấm khi `matcher_code == cls_code == code`, matcher ≥0.65 và cls ≥0.75; loại guide/ocr-only khi chưa có bằng chứng; S.508 cần chuỗi giờ regex `\d{1,2}\s*[:hH]\s*\d{2}` và đúng vị trí dưới biển YOLO; `_analyze_crop` ghi `reject_context` (YOLO, cls_best, matcher scores, face, color_gate, stop_probe, top-raw/seg) trước mọi `return reject`, caller fallback ghi thêm cls/matcher/code lý do.
5. **`source_min_side` về ảnh gốc trước padding:** cả YOLO và fallback tính `int(min((x2-x1)*sx, (y2-y1)*sy))` từ bbox trên khung phát hiện so với `classify_src` gốc; truyền vào `cls257_value`, `refiner_min_side` (sign symbol + number refiner + value-family guard), và cờ `_make_detection` review. `refiner_min_side` so trên `source_min_side` chưa đệm, không dùng crop đã pad; debug lưu `source_min_side`, `crop_shape`, `touches_edge`.
6. **Tập tốc độ động + họ giá trị:** `_detector_value_codes()` lấy từ `yolo_model.names` thực đang nạp; tách lớp detector hỗ trợ (P.127-10..120 có trong YAML) với mức classifier-only; `_value_base` phân biệt P.127, P.115–119, R.306. Khi YOLO tự tin là tốc độ, chỉ đổi sang mức có trong detector, crop ≥28 px, score ≥0.78, margin ≥0.25; mức ngoài detector bị chặn; các bước number_refiner/OCR/value guard không lách đổi họ; P.130/P.107/P.124a/P.124d/P.112 giữ mã YOLO nếu không có bằng chứng ký hiệu độc lập, bất đồng mạnh → `needs_review`, confidence không lấy điểm mã bị thay.
7. **Khôi phục cổng màu có điều kiện:** nhánh `prohibitory_red_cls_evidence` chỉ khi YOLO + classifier cùng đúng mã, red core ≥0.18, cls score ≥0.60, margin≥0.20, white core≥0.08, không phải ô vuông đỏ; gắn `color_gate_review`, `needs_review=true`, `detection_reason=color_gate_review`; không tắt gate. Các negative controls (bảng chữ, tán cây, lá vàng, xe/logo đỏ) vẫn bị loại (test pass).
8. **Sign-only / S7→S8:** thêm `scripts/_impl/eval_sign_only.py` (ghép GT 1-1 toàn bộ trước, sau đó ignore ID54/55 cả GT lẫn detection khớp chúng, giữ ID22) và `scripts/_impl/analyze_s7_s8_loss.py` + trace proposal_id (mở rộng `eval_upload_pipeline_ablation.py` với `--trace-json`).

## 3. Val150 cố định trước/sau (cùng ảnh, cùng seed 42, GPU)

Nguồn: `preprocessing_output/upload_ablation_stage_gpu_final.json` (trước, 150 ảnh cố định) và `preprocessing_output/gpu_regression_2026-12-14/val150_final.json` (sau). Manifest val150: 150 ảnh/150 nhãn, SHA256 `f18c0934b40e03e5d509855dcf2a78af930fa59b0215091abdeb158e18d62a1d`. Đây là mẫu cố định duy nhất được chạy lại; **không chạy lại full 685/581** cho bản mới.

| Chỉ số (all-GT) | Trước | Sau | Δ |
|---|---:|---:|---:|
| Ảnh / GT | 150 / 441 | 150 / 441 | 0 |
| Dự đoán / khớp box | 293 / 286 | 297 / 290 | +4 / +4 |
| TP | 280 | **288** | **+8** |
| Sai mã | 6 | **2** | **-4** |
| Sót | 155 | 151 | -4 |
| Dư | 7 | 7 | 0 |
| Detection recall | 0.6485 | 0.6576 | +0.0091 |
| Classification acc | 0.9790 | 0.9931 | +0.0141 |
| E2E recall | 0.6349 | **0.6531** | **+0.0182** |
| Precision | 0.9556 | **0.9697** | **+0.0141** |
| Verified (det / TP / sai mã / dư) | 125 / 121 / 3 / 1 | 124 / 121 / 2 / 1 | det -1, TP 0, sai -1 |
| Verified precision / recall | 0.9680 / 0.2744 | **0.9758 / 0.2744** | +0.0078 / 0 |
| Tỷ lệ cần duyệt | 168/293 = 0.5734 | 173/297 = 0.5825 | +0.0091 |
| Độ trễ | — | 791.4 ms/ảnh (GPU 0) | — |

Sign-only cùng mẫu (ignore ID54/55 động sau ghép; ignored_gt=20, ignored_det=0): trước TP 280/wrong 6/missed 135/E2E 0.6651; sau **TP 288/wrong 2/missed 131/E2E 0.6841**, precision 0.9697; verified precision 0.9758, recall 0.2874.

Các ca thay đổi cụ thể trên val150 (không mượn điểm mã cũ):
- `0269.jpg`: P.123a review (sai, refiner cũ trên crop nhỏ) → **P.124c** verified (đúng nhờ `source_min_side`/refiner gate).
- `0601.jpg`: P.115-2.5t verified (sai) → **P.117** đúng nhưng review `classifier_disagrees` (không còn lấy điểm classifier P.115-2.5t).
- `1543.jpg`, `1544.jpg`: P.117 sai → **P.127-50** đúng (review do vùng quá nhỏ).
- `1420.jpg` (P.127-40), `2095.jpg`/`2390.jpg`/`2395.jpg` (P.104): thêm 4 box đúng qua nhánh phục hồi `color_gate_review`, tất cả needs_review.
- `3136.jpg`: P.131a đúng chuyển verified → review `colour_gate_review` (conservative, ưu tiên không verified oan).
- Nguồn sau: YOLO 292 det / TP 283 / precision .9692; YOLO + postprocess 5 det / TP 5 / precision 1.0; fallback 0.

## 4. Điều tra hụt recall S7→S8 trên JSON GPU đã lưu

Không chạy lại full 685/581; đọc `upload_ablation_val_gpu_final.json` / `upload_ablation_test_gpu_final.json` đã lưu (bản GPU baseline trước task) và ghép GT 1-1 toàn ảnh; trace proposal_id chi tiết chạy kèm val150 final.

| Split (baseline đã lưu) | S7 TP / det | S8 TP / det | Mất box (S7 khớp→S8 không khớp) | Mất TP ròng |
|---|---:|---:|---:|---:|
| val (685 ảnh) | 1662 / 1853 | 1329 / 1380 | 347 | **333** (=1662−1329) |
| test (581 ảnh) | 1478 / 1648 | 1255 / 1321 | 238 | **223** (=1478−1255) |

Phân nhóm S7→S8 mất TP theo kích thước GT (cạnh ngắn):

| Split | <12 px | 12–<20 px | 20–<30 px | ≥30 px |
|---|---:|---:|---:|---:|
| val | 183 | 70 | 65 | 15 |
| test | 107 | 71 | 18 | 27 |

Top lớp mất TP — val: P.104 54, P.127-60 49, P.130 48, P.127-80 26, R.302a 23, P.102 21, P.127-40 19, P.107 11, P.117 11, P.124a 10. Test: P.127-60 32, P.127-80 28, P.127-50 27, P.127-40 20, P.123b 18, P.124a 15, R.302a 15, P.102 12, P.107 11, P.104 7. Đây là chênh lệch ròng qua nhiều bước lọc/cổng màu và tập trung ở box nhỏ, không quy cho một ngưỡng HSV đơn lẻ.

Trace proposal_id trên val150 final (68 GT mất TP, 48 ảnh, 68 cặp ảnh–proposal_id duy nhất; proposal_id lưu trong `val150_s7_s8_trace.json`):
- 100% bị loại ở S8 với `reject_reason=color_gate_hopeless`; gate reason: `no_independent_evidence` 56, `colour_evidence_insufficient` 12.
- Kích thước: <12 px 39, 12–<20 px 25, 20–<30 px 2, ≥30 px 2. Lớp mất nhiều: P.127-60 12, R.302a 8, P.102 8, P.130 7, P.104 6, P.127-80 5, P.127-40 4, P.124a 4, P.124b 4...
- Ví dụ trace đầy đủ: `0445.jpg` GT `W.203c` 13.81 px → proposal_id 2, YOLO `W.203c` 0.5627, crop_shape [19,23], source_min_side 11 → `color_gate_hopeless/no_independent_evidence`; `0506.jpg` GT `R.302a` 11.03 px proposal_id 1 và `P.102` 11.03 px proposal_id 2 đều bị loại cùng lý do.

Áp dụng phục hồi thận trọng: chỉ nhận lại khi YOLO + classifier cùng mã và có red/white core đủ + không phải ô vuông đỏ, luôn `color_gate_review` + `needs_review=true`; trên val150 giúp +4 box đúng (P.104 ×3, P.127-40 ×1) mà không tăng dư (spurious giữ 7), precision tăng; không tắt lọc màu. Các ca còn lại vẫn bị loại vì thiếu bằng chứng độc lập (chủ yếu crop <20 px).

## 5. Sign-only so với all-GT (JSON full đã lưu, không phải điểm bản mới)

Quy ước `eval_sign_only.py`: ghép 1-1 toàn bộ GT hợp lệ trước, sau đó ignore GT ID54/55 (`Đèn xanh`/`Đèn đỏ`) khỏi mẫu số/phân loại và loại detection khớp chúng khỏi spurious/precision; giữ nguyên ID22 (`Giao nhau với đèn giao thông` → W.209), không dùng resolver làm chuẩn duy nhất (đã kiểm tra trực tiếp YAML + registry, test khẳng định ID22 khác 54/55). Trên official82 val/test: ID54/55 có 105/15 box; ID22 có 0 box trong hai split này; val có 1 detection khớp GT bị ignore → `ignored_det=1`, nhờ đó spurious giữ 38 thay vì 39.

| Split / cách tính (JSON GPU baseline đã lưu) | GT | Det | Khớp | TP | Sai mã | Sót | Dư | Precision | E2E recall | Verified det/TP/precision | Tỷ lệ review |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| val all-GT | 2090 | 1388 | 1350 | 1329 | 21 | 740 | 38 | 0.9575 | 0.6359 | 623 / 605 / 0.9711 | 0.5512 |
| val sign-only (ignore 54/55) | 1985 | 1388 (1387 scored) | 1349 | 1329 | 20 | 636 | 38 | 0.9582 | 0.6695 | 623 / 605 / 0.9711 | 0.5512 |
| test all-GT | 1712 | 1324 | 1273 | 1255 | 18 | 439 | 51 | 0.9479 | 0.7331 | 531 / 514 / 0.9680 | 0.5989 |
| test sign-only (ignore 54/55) | 1697 | 1324 | 1273 | 1255 | 18 | 424 | 51 | 0.9479 | 0.7395 | 531 / 514 / 0.9680 | 0.5989 |

Ghi chú: báo cáo all-GT được giữ nguyên ở các JSON cũ; sign-only nằm ở `sign_only_val.json` / `sign_only_test.json`. Không dùng điểm full cũ này để công bố bản mới; bản mới chỉ có val150 + acceptance.

## 6. Nghiệm thu tách riêng từng nhóm (Flask test client multipart, GPU 0)

### 6.1. Bảng dựng 2×4 (constructed, khác screenshot)

| Kích thước | Đúng mã | Board count | board=true / verified=false / needs_review=true |
|---|---|---:|---|
| 316×166 | 8/8 | 8 (2×4) | Tất cả |
| 700×367 | 8/8 | 8 (2×4) | Tất cả |

### 6.2. Ảnh người dùng / ROI (local-only)

Kết quả sau: 316×166 **8/8**, 700×367 **8/8**, board 2×4 count 8, không box thứ 9; tất cả thoả `board=true`, `verified=false`, `needs_review=true`. Ba ROI: W.201a 0.922; R.308b 0.99; P.138 0.87 (P.139 chỉ xuất hiện trên bảng, không lẫn sang ROI P.138). Bảng chi tiết từng vị trí/bbox/review ở Mục 1 và `acceptance.json`.

### 6.3. Sáu ảnh `dataset/real_eval` (nhãn bundle, 7 GT / 8 det)

| Ảnh | seen | GT | Kết quả sau (mã / nguồn / trạng thái) | TP / sai / sót / dư |
|---|---|---:|---|---|
| 2021_...IMG_4997...jpg | false | P.125 | P.125 0.967 YOLO verified | 1 / 0 / 0 / 0 |
| Road_sign,_Tran_Hung_Dao...JPG | false | R.303 | R.303 0.99 YOLO verified (box nhỏ lệch IoU<.5); **I.452 0.75** guide_rule review `colour_rule_without_classifier_support` | 0 / 0 / 1 / 2 |
| duong-sat.jpg | false | R.122 | R.122 0.925 stop_verifier, **needs_review `classifier_disagrees`** (classifier P.103a 0.736) | 1 / 0 / 0 / 0 |
| bienbao-1-1493093381.jpg | false | W.245a | W.245a 0.967 face_check verified | 1 / 0 / 0 / 0 |
| Bien-bao-cho-ngoat-phai-W_202b.jpg | true | W.202b | W.202b 0.99 cls257 verified | 1 / 0 / 0 / 0 |
| w211a-thuc-te (2).jpg | true | P.106a, W.211a | P.106a 0.99 YOLO verified; W.211a 0.99 verifier verified | 2 / 0 / 0 / 0 |

Tổng 6 ảnh: GT 7, det 8, khớp 6, TP 6, sai mã 0, sót 1, dư 2, detection recall .8571, E2E .8571, precision .7500; verified 6 det / TP 5 / precision .8333 / verified recall .7143; review 2 det (25%): I.452 guide và R.122 STOP (do bất đồng classifier mạnh). Nhóm unseen 4 ảnh: GT4, TP3, det5, precision .6000, E2E .7500. So với báo cáo trước, các box đúng vẫn giữ; R.122 không bị mất box nhưng được chuyển sang review vì bất đồng mạnh (đúng tinh thần không báo xác minh chắc chắn). Không có ảnh nào bị sửa.

### 6.4. Sáu ảnh focus `0388/0389/0390/0391/0395/0617`

| Ảnh | GT | Kết quả sau | TP/sai/sót/dư | Review |
|---|---|---|---|---|
| 0388 | W.246a | W.246a 0.974 YOLO | 1/0/0/0 | needs_review `classifier_disagrees` |
| 0389 | W.246a | W.246a 0.957 YOLO | 1/0/0/0 | needs_review `classifier_disagrees` |
| 0390 | W.246a | W.246a 0.921 YOLO | 1/0/0/0 | needs_review `classifier_disagrees` |
| 0391 | W.246a | W.246a 0.969 YOLO | 1/0/0/0 | needs_review `classifier_disagrees` |
| 0395 | W.246a | W.246a 0.959 YOLO | 1/0/0/0 | needs_review `classifier_disagrees` |
| 0617 | P.124d, P.127-40, P.130 | P.124d 0.99 verified; P.127-40 0.656, P.130 0.99 review nhỏ | 3/0/0/0 | 2 review do vùng nhỏ |

Tổng 6 ảnh: 8 GT / 8 det / 8 TP, 0 sai/sót/dư; **E2E recall 1.0, precision 1.0**; verified 1/8, review 7/8. Lưu ý riêng W.245a/W.246a chưa thống nhất nhãn: 0388–0395 có GT W.246a, detector trả W.246a nên tính TP theo GT, nhưng classifier đọc W.245a nên bị review (không tuyên bố verified, không dùng 5 ảnh này để chọn ngưỡng).

### 6.5. Debug, fast_stream, UI upload/clipboard/camera

- Debug bật/tắt qua multipart API: detections giống nhau tuyệt đối (code, bbox, confidence, verified, needs_review, review_reason, source_engine, code_source); payload bật có debug, tắt không có. Test `test_vision_api.py` và `test_upload_pipeline_regressions.py` đều pass. Debug reject ghi `reject_context` trước mọi reject.
- fast_stream trên frame thật 960×540 JPEG q82 (cùng ảnh `2021...jpg`, GPU 0): full wall median 632.2 ms (server 550.3 ms, stages 5, histograms 5, mã P.125) → fast_stream **152.2 ms** (server **90.9 ms**, stages 0, histograms 0, cùng 1 detection P.125). Backend `fast_stream=true` ép `max_side≤960`, `yolo_imgsz≤640`, tắt tiling/multiscale/fallback, `ocr_max_calls=1`, bỏ render S0–S4/histogram → không bật OCR/multiscale trên mọi frame. `test_vision_api.py` xác nhận stages/histograms rỗng, resolution giữ nguyên, detections khớp full ở cảnh mẫu, và wall fast < full.
- UI: `detectionLedger.js` hiển thị nguồn điểm tách biệt (`Detector YOLO`, `Bộ phân loại`, `Mẫu QCVN`, `Bộ xác minh`, `Hình dạng/ký hiệu`, `Fallback QCVN`, `Hậu xử lý`); badge “Cần kiểm tra”, trạng thái, lý do, “Mẫu dự kiến”, ẩn hướng dẫn hành động chắc chắn khi review. `dashcamPage.js` dùng chung `requiresReview`/`isConfirmedDetection`: chỉ đọc cảnh báo bằng giọng nói/alert khi `verified===true` và không board/needs_review; log/summary hiển thị nguồn điểm; overlay canvas vẽ nhãn `?` + nguồn điểm cho box review; `overlayGeometry` map box theo resolution API sau resize (test riêng 960×540→1280×720, 480×270 lệch, malformed).
- Upload/clipboard/camera frontend: `selectFile` với origin `file`/`paste`/`camera` chọn `detector_mode="yolo"` và gửi multipart đúng params mặc định (Node test mới); `cameraCapture.js`/paste handler giữ nguyên luồng; ảnh upload/clipboard/camera không bật fast_stream. Không chạy browser/Playwright thật với webcam/clipboard phần cứng — ghi rõ chưa chạy.
- API tương thích: giữ các trường cũ `resolution`, `detections` (thêm/giữ `source_engine`, `code_source`, `review_reason`, `board`), `stages`, `histograms`, `timing`, `inference`, `engine_mode`, `detector_mode`, `fast_stream`; `test_vision_api.py` kiểm tra các khóa này và 12/12 cảnh mẫu, 0 FP clutter, multipart upload.

## 7. Kiểm thử đã chạy

- 13/13 file backend test pass trên CPU (`preprocessing_output/gpu_regression_2026-12-14/tests_backend_cpu.log`):
  - `test_bbox_and_pipeline.py`, `test_data_integrity.py`, `test_eval_target.py`, `test_icon_regression.py`, `test_inference_device.py`, `test_metrics_provenance.py`, `test_postprocessing.py`, `test_real_eval_partition.py`, `test_recognition_cases.py`, `test_sign_segmentation.py`, `test_train_safety.py`, `test_upload_pipeline_regressions.py`, `test_vision_api.py`.
- Node: **11/11 pass** (`tests_node.log`) gồm `detectionLedger.test.mjs`, `overlayGeometry.test.mjs`, `sourceFlow.test.mjs` (9 test cũ + test mới cho nguồn điểm, review voice guard, luồng file/clipboard/camera).
- Tái hiện lỗi trước khi sửa đã lưu ở `before_post.json` (POST multipart: screenshot 316 thiếu R.308b/R.122/board=None, 700 thiếu R.308b, ROI W.201a rỗng; ROI R.308b/P.138 đúng); sau sửa toàn bộ test mới và acceptance pass. `before_process_frame.json` hiện là kết quả probe sau sửa vì `_repro.py` được chạy lại để lưu đối chiếu sau.
- Test chưa chạy: không chạy lại full 685/581 cho bản mới (theo yêu cầu); không chạy browser/Playwright phần cứng camera/clipboard; không chạy training; không kiểm tra server 5050 với code cuối (chỉ test client).

## 8. Lỗi còn lại / hạn chế

- Trên baseline full đã lưu, cổng màu vẫn làm mất 333 TP val / 223 TP test (chủ yếu box <20 px; trên val150 final còn 68 TP, tất cả `color_gate_hopeless` với 56 `no_independent_evidence` + 12 `colour_evidence_insufficient`). Không tắt gate; các ca thiếu bằng chứng độc lập vẫn bị loại.
- Probe ngoài bộ nghiệm thu (không đưa vào test pass): bảng nền xanh dương bão hoà có thể làm YOLO/classifier đổi R.308b thành I.409; nền sáng/tối trung tính, đổi thứ tự, giảm tương phản, JPEG pass 8/8. Ghi nhận là hạn chế còn lại.
- 6 ảnh `real_eval`: còn 1 sót box R.303 nhỏ trên ảnh `Road_sign...` độ phân giải thấp và 2 dư (R.303 lệch IoU, I.452 review); R.122 đúng mã nhưng review do classifier bất đồng mạnh. 0388–0395 vẫn là ca nhãn W.246a/W.245a chưa thống nhất (review).
- Không có tập test độc lập mới cho các lớp hiếm/ảnh chưa gán nhãn; không kết luận tổng quát hoá ngoài các nhóm đã đo.
- 20 ảnh `dataset/real_eval` còn lại không có nhãn đầy đủ nên không dùng để chấm precision/recall.

## 9. Tệp đã sửa trong task này

- Backend: `backend/app/services/vision_engine.py`, `backend/app/services/face_evidence.py` (giữ các thay đổi trước trong working tree).
- Test backend: `backend/tests/test_upload_pipeline_regressions.py`, `backend/tests/test_icon_regression.py`, `backend/tests/test_vision_api.py` (+ các test cũ đang có).
- Frontend: `frontend/src/components/detectionLedger.js`, `frontend/src/features/dashcamPage.js`, `frontend/src/styles/components.css`, `frontend/tests/detectionLedger.test.mjs`, `frontend/tests/sourceFlow.test.mjs`.
- Công cụ: `scripts/_impl/eval_upload_pipeline_ablation.py` (thêm `--trace-json`), `scripts/_impl/eval_sign_only.py`, `scripts/_impl/analyze_s7_s8_loss.py`, `scripts/_impl/eval_gpu_regression_acceptance.py`, `scripts/_impl/make_gpu_regression_review.py`.
- Không sửa `dataset/`, ảnh/nhãn nguồn, checkpoint, báo cáo cũ. Artifact kiểm thử chỉ ở `preprocessing_output/gpu_regression_2026-12-14/` (cục bộ, không commit ảnh screenshot).

## 10. Lệnh chạy và log

```powershell
# Val150 cố định + trace proposal_id (GPU)
$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'
.venv\Scripts\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --limit 150 --seed 42 `
  --out-json preprocessing_output/gpu_regression_2026-12-14/val150_final.json `
  --trace-json preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json `
  > preprocessing_output/gpu_regression_2026-12-14/val150_final.log 2>&1

# Nghiệm thu bảng dựng / screenshot / ROI / real_eval 6 / focus 6 / debug / fast_stream (GPU, Flask test client)
.venv\Scripts\python.exe scripts/_impl/eval_gpu_regression_acceptance.py `
  --out-json preprocessing_output/gpu_regression_2026-12-14/acceptance.json `
  > preprocessing_output/gpu_regression_2026-12-14/acceptance.log 2>&1

# Sign-only từ JSON full đã lưu; phân tích S7->S8 + trace150
.venv\Scripts\python.exe scripts/_impl/eval_sign_only.py --eval-json preprocessing_output/upload_ablation_val_gpu_final.json --out-json preprocessing_output/gpu_regression_2026-12-14/sign_only_val.json
.venv\Scripts\python.exe scripts/_impl/eval_sign_only.py --eval-json preprocessing_output/upload_ablation_test_gpu_final.json --out-json preprocessing_output/gpu_regression_2026-12-14/sign_only_test.json
.venv\Scripts\python.exe scripts/_impl/analyze_s7_s8_loss.py --trace preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json --out preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json

# Test backend 13 file (CPU) + Node
$env:VISION_DEVICE='cpu'; $env:CUDA_VISIBLE_DEVICES='-1'
# chạy lần lượt backend/tests/test_*.py -> tests_backend_cpu.log
node --test frontend/tests/detectionLedger.test.mjs frontend/tests/overlayGeometry.test.mjs frontend/tests/sourceFlow.test.mjs > preprocessing_output/gpu_regression_2026-12-14/tests_node.log

# Tổng hợp JSON review
.venv\Scripts\python.exe scripts/_impl/make_gpu_regression_review.py
```

Artifact/log chính trong `preprocessing_output/gpu_regression_2026-12-14/`: `before_post.json` (trước sửa qua multipart), `after_post_testclient.json`, `before_process_frame.json` (đã ghi đè bởi probe sau sửa), `val150_final.json`, `val150_final.log`, `val150_before_after.json`, `val150_s7_s8_trace.json`, `s7_s8_loss.json`, `acceptance.json`, `acceptance.log`, `sign_only_val.json`, `sign_only_test.json`, `tests_backend_cpu.log`, `tests_node.log`, `tests_status.json`, `gpu_regression_review.json`.
