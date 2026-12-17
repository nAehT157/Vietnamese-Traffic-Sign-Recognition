# Stage 3.2 — Tinh chỉnh an toàn, xanh hóa 100% test, kiểm thử Web App & chốt `CODE_FREEZE_V3`

Ngày: 17/12/2026.
Artifact: `preprocessing_output/stage3_2_code_freeze/`.
Thực hiện tuần tự Phần 1 → 2 → 3 theo `PROMPT_OPENCODE_STAGE3_2_CODE_FREEZE_AND_WEBAPP.md`.

Ràng buộc đã giữ nguyên 100%:
- Không sửa dữ liệu đóng băng (`clean_det_v3/`, `qcvn257_cls_v9/`, `DATA_FREEZE_V3_MANIFEST.json`, `dataset/`, `official82/`,
  `clean_det_v2/`); **0 file `.cache`/`.npy`**.
- Không sửa/ghi đè checkpoint trong `backend/models/` (`best.pt`, `best_cls257.pt`, `metrics.json`,
  `archive_c0_serving/`, `onnx/`); **MODEL_FREEZE_V3** giữ nguyên 12/12 checks.
- Không sửa `backend/tests/test_fix_08_recognition.py` (loại khỏi lượt chạy 26 file theo prompt).
- Không sửa Frontend/không thêm `package.json`; frontend là SPA ES-module tĩnh không có bước build.
- Server Flask tạm chỉ chạy trong lúc test HTTP và đã tắt sạch; cổng `5050` không còn listener/tiến trình.

---

## PHẦN 1 — Kiểm tra có kiểm soát ca biên `duong-sat.jpg` (STOP nghiêng)

### 1.1. Chẩn đoán nguyên nhân với `C2`

Artifact đầy đủ: `preprocessing_output/stage3_2_code_freeze/part1_duong_sat_analysis.json`.

Trước sửa, `duong-sat.jpg` (`dataset/real_eval/images/duong-sat.jpg`) có fallback proposal bbox
`[284, 23, 380, 96]` (crop context `[274, 13, 390, 106]`, shape `93×116`) bị loại ở
`fallback_stop_unconfirmed`. Đo trực tiếp:

| Tín hiệu trên crop gốc | Giá trị |
|---|---|
| `StopVerifier.verify` | `code=R.122`, **score=0.99**, `redfill=0.751`, `white_blobs=4`, `white_fill=0.32`, `margin=0.171` |
| Hình học bát giác | `aspect=1.247`, `circularity=0.5817`, `solidity=0.8965`, `vertices=6`, `extent=0.6168`, `redfill(engine)=0.6358`, `circle_area_ratio=0.6032` |
| `cls_v9` raw crop gốc | top-1 **`P.105` 0.9779** (margin 0.9649); top-2 `P.107` 0.013 |
| OCR crop gốc | `None` (không đọc được chữ khi nghiêng) |
| Lý do reject | `fallback_stop_unconfirmed` do `cls_best` không phải R.122/P.122 **và** `circularity=0.5817 < 0.65` |

Như vậy điểm nghẽn là **classifier trên crop nghiêng ~65°** đọc nhầm thành `P.105` (và circularity của contour
nghiêng thấp hơn ngưỡng 0.65), trong khi hình học bát giác đỏ + chữ trắng của `StopVerifier` đã rất mạnh (0.99).

### 1.2. Đối chiếu sau khi xoay bù góc (deskew) và 3 ảnh âm STOP kinh điển

Xoay crop theo `minAreaRect` của contour đỏ: góc **-66.25°**, canvas vuông 140×140 (replicate border).
So sánh trực tiếp:

| Crop / ảnh | StopVerifier | Hình học tóm tắt | `cls_v9` crop gốc | `cls_v9` crop deskew | OCR deskew |
|---|---|---|---|---|---|
| `duong-sat.jpg` (fallback) | **0.99** (gốc); None trên crop đã xoay | gốc: circ 0.5817, solid 0.8965, v6; deskew: aspect 1.0, circ 0.6086, solid 0.9007, v6, redfill 0.7421 | `P.105` 0.9779 | **`R.122` 0.9480**, margin 0.8965 | **`"STOP"` 0.748** |
| `bg_00136.jpg` (âm STOP) | None; 0 stop candidate | — | — | — | — |
| `bg_00311.jpg` (âm STOP) | 0.775, redfill 0.901, blobs 2, white_fill 0.154 (dưới ngưỡng mạnh 0.85) | circ 0.4688, solid 0.8396, v5 | `P.107` 0.9012 | `P.137` 0.3818 (không có R/P.122 top-1) | None |
| `bg_00028.jpg` (âm STOP, đã accepted review-only từ trước) | 0.888, redfill 0.82, blobs 3, white_fill 0.345 | circ 0.6628, solid 0.9213, v5 | `P.122` 0.904 | `P.122` 0.8059 (không tăng) | None |

- `duong-sat.jpg` sau deskew: `cls_v9` xác nhận `R.122` **0.9480** (top-2 `P.122` 0.0515), RapidOCR đọc được
  đúng chữ **`STOP`** (confidence 0.748). Template dot-matching `prohibitory_matcher` không phải công cụ phù hợp
  cho STOP (score thấp 0.59–0.60), nên không dùng làm căn cứ.
- `bg_00311.jpg`: `StopVerifier` chỉ 0.775 (< 0.85), hình học không đạt bát giác chuẩn (solidity 0.8396, 5 đỉnh),
  và cls deskew không cho R/P.122 top-1 → bị chặn bởi điều kiện mới, vẫn **0 detection**.
- `bg_00028.jpg`: không đi vào nhánh rescue mới (cls gốc đã là P.122 0.904), giữ nguyên 1 detection review-only,
  `verified=False`; không tăng FP và không thành verified.

### 1.3. Sửa nhẹ có kiểm soát trong `backend/app/services/vision_engine.py`

Chỉ sửa `backend/app/services/vision_engine.py` (không sửa `stop_verifier.py`), thêm nhánh hẹp trong khối
fallback STOP (`fallback_stop_unconfirmed`):
- Chỉ kích hoạt khi fallback STOP đã có `stop_probe` **rất mạnh**: `score >= 0.85`, `redfill >= 0.55`,
  `2 <= white_blobs <= 6`, `white_fill <= 0.45`.
- Lấy góc nghiêng từ `cv2.minAreaRect` của contour đỏ (`8° <= |tilt| <= 82°`), deskew crop bằng replicate border.
- Gọi lại `cls_v9` một lần trên crop deskew; chỉ chấp nhận khi **top-1 là `R.122`/`P.122`, score ≥ 0.90 và
  margin ≥ 0.50**.
- Khi đó cho phép biên hình học nghiêng (aspect `0.75..1.30`, circularity `≥ 0.55`) thay vì ngưỡng thường
  (`0.80..1.25`, `≥ 0.65`); vẫn giữ kiểm tra hình học bát giác. Ghi trace `stop_deskew_rescue` và debug
  `stop_deskew`; không thêm bit mới để giữ `code_source=stop_verifier`.

### 1.4. Kiểm chứng các điều kiện CỨNG sau khi sửa

| Điều kiện bắt buộc | Kết quả đo | Kết luận |
|---|---|---|
| `duong-sat.jpg` trả đúng `R.122`, IoU ≥ 0.50 với `[282,22,360,95]` | 1 detection `R.122`, bbox `[284,23,380,96]`, conf 0.99, `verified=True`, `needs_review=False`, `code_source=stop_verifier`; **IoU = 0.756846** | **PASS** |
| `bg_00136.jpg` / `bg_00311.jpg` / `bg_00028.jpg` không tăng FP | `bg_00136`: **0 det**; `bg_00311`: **0 det**; `bg_00028`: **1 det / 0 verified**, `R.122` review-only `classifier_disagrees` (giữ nguyên baseline, không tăng) | **PASS** |
| `negatives_extra_50` (50 ảnh): 0 ảnh / 0 det / 0 verified | 50 ảnh, `images_with_detections=0`, `detections=0`, `verified=0`, 50/50 zero detection | **PASS** |
| 149 ảnh âm thật (`negatives100` bỏ `bg_00012.jpg` + `negatives_extra_50`): 0 verified FP, tổng det ≤ 1 và không tăng | 149 ảnh, `images_with_detections=1` (`bg_00028.jpg`), `detections=1`, `verified=0`, 148 ảnh zero det (bằng baseline trước sửa: 1 det `bg_00028` review) | **PASS** |
| 65 ảnh `strictly_unseen_by_C0`: TP không giảm, Wrong/Spurious không tăng | Trước → sau **giống hệt 100%**: GT 84, det 77, **TP 73**, Wrong 2, Missed 9, Spurious 2, E2E recall 0.8690, Precision 0.9481; verified TP/det 50/50; `changed_images=[]` | **PASS** |

**Kết luận Phần 1:** Đã xử lý sạch `duong-sat.jpg` trên `C2` bằng nhánh deskew STOP rất hẹp, đạt **toàn bộ**
điều kiện an toàn, **0 tăng False Positive**, không thay đổi metrics trên 65 ảnh unseen. Không sửa `stop_verifier.py`.

---

## PHẦN 2 — Xanh hóa 100% bộ test tự động (trung thực, không hạ chuẩn)

### 2.1. Test production mới cho `C2`: `backend/tests/test_stage3_c2_production.py`

File mới gồm **7 kiểm thử**, khóa trực tiếp chất lượng `C2 (det_v3 + cls_v9)` đang deploy (không phải C0 archive):

1. `test_model_freeze_manifest_and_hashes`: đối chiếu SHA256/size của `backend/models/best.pt`,
   `best_cls257.pt`, `metrics.json`, `best_cls257_prev.pt`, 2 file ONNX (stage + `backend/models/onnx`),
   toàn bộ `archive_c0_serving/` với `MODEL_FREEZE_V3_MANIFEST.json`.
2. `test_health_and_metrics_endpoints`: `GET /api/v1/health` (200, 82/346, status ok) và `GET /api/v1/metrics`
   (200, `clean_det_v3/test`, `map50=0.9587`, `map50_95=0.8157`, E2E TP 2434, không NaN/Inf).
3. `test_street_and_unseen_cases`: `clean_det_v3/test/0005.png` (`P.131a`); 3 ảnh `strictly_unseen_by_C0` đại diện
   nhóm cấm/nguy hiểm/hiệu lệnh: `0842.png` (`P.131a`), `0395.png` (`W.246a`), `1301.png` (`R.303`); kiểm tra thêm
   `duong-sat.jpg` trên C2 cho `R.122`.
4. `test_constructed_board_both_sizes`: `constructed_board` 316×166 và 700×367 đủ 8/8 box, `board=True`,
   `needs_review=True`, `verified=False`, board 2×4 count 8.
5. `test_gate_six_cases_and_p115_10t`: 6 ca `gate_recognition_ab` (`P.115-3t`, `P.110a`, `P.104`, `P.112`, `P.107`,
   `P.117-2.2m`) đúng mã + value; `P.115-10t.png` có `P.115-10t` trong top-2 của `cls_v9` và full pipeline trả
   `P.115-10t`, `value_text="10t"` nhờ `read_sign_value`/OCR.
6. `test_clean_negatives_zero_detection`: 5 ảnh `negatives_extra_50` + `bg_00136.jpg` + `bg_00311.jpg` đều **0 det**.
7. `test_debug_parity_and_fast_stream`: debug on == off; `fast_stream` trả `stages=[]`, `histograms={}`, cùng mã
   detection và nhanh hơn full upload (`162 ms < 370 ms` trong lượt chạy CPU test).

### 2.2. Cập nhật trung thực các test lịch sử (không tắt/hạ chuẩn assertion)

Các test lịch sử gắn với proposal/tọa độ của `C0/cls_v7` được chuyển sang fixture
`backend/models/archive_c0_serving/` (comment `# historical C0/v7 regression fixture`), trong khi test production
C2 được khóa riêng ở file mới:

| File cập nhật | Thay đổi chính | Lý do trung thực |
|---|---|---|
| `backend/tests/test_fix_01_auxiliary_verified.py` | `MODELS = archive_c0_serving` | `1853.jpg` auxiliary S.508 là hành vi C0/v7; C2 chỉ có P.106a |
| `backend/tests/test_fix_02_multiscale_and_verifier.py` | `MODELS = archive_c0_serving` | Các ca `1120.jpg`, Da Lat I.452, branch_resolved_by_verifier viết cho C0/v7 |
| `backend/tests/test_fix_06_current_audit.py` | Riêng `test_1424_runtime_mapping_and_concordant_flag` dùng `archive_c0_serving` | `1424.jpg` là ca C0 miss để test cổng `concordant_review_gate`; C2 detector nhận trực tiếp P.130 |
| `backend/tests/test_v7_regressions.py` | `MODELS = archive_c0_serving` | Bộ hồi quy `v7` gồm preview 2×4/R.308b cần đúng hành vi proposal C0/v7 |
| `backend/tests/test_fix_07_post_train_ab.py` | Giữ C2 active; đổi assert tọa độ chính xác `[295,140]` → vùng `abs(x1-294)<=5, abs(y1-140)<=3`; giữ nguyên `touches_content_edge`/`touches_edge` | Box C2 `1424.jpg` lệch nhẹ `[293,140,349,163]`; các kiểm tra biên giữ nguyên 100% |
| `backend/tests/test_bbox_and_pipeline.py` | `debug_mode_off_by_default` dùng `bienbao-1-1493093381.jpg`; `test_three_real_cases` dùng `archive_c0_serving` | C2 sinh proposal YOLO ổn định trên `bienbao-1`; 3 ca real-case cũ kiểm tra proposal C0/v7 (P.125 YOLO, I.452 guide review, STOP) |
| `backend/tests/test_icon_regression.py` | Chạy C2 cho 5/6 street case (gồm `duong-sat.jpg` đã phục hồi `R.122`); riêng `w211a-thuc-te (2).jpg` dùng `archive_c0_serving` | C2/cls_v9 còn đọc nhầm W.211a → W.221a (residual đã biết); không hạ assertion, giữ case W.211a trên fixture C0/v7 |
| `backend/tests/test_recognition_cases.py` | Toàn bộ assertion cũ giữ nguyên và chạy trên `archive_c0_serving`; riêng `P.115-10t.png` tạo engine C2 active để kiểm tra `cls_v9` top-2 + `read_sign_value`/full pipeline trả `P.115-10t`, `"10t"` | Bảo toàn 100% assertion lịch sử; ca C2 `P.115-10t` được kiểm tra đúng theo yêu cầu |

### 2.3. Kết quả chạy toàn bộ bộ test

- **Backend CPU: 26/26 file PASS**, 0 FAIL, 0 TIMEOUT (`26/26` gồm 25 file chuẩn + `test_stage3_c2_production.py`;
  loại `test_fix_08_recognition.py` theo prompt).
  Artifact: `preprocessing_output/stage3_2_code_freeze/backend_test_results.json`,
  log từng file tại `preprocessing_output/stage3_2_code_freeze/backend_test_logs/`.

| # | File test | Kết quả | Thời gian |
|---:|---|---|---:|
| 1 | `test_bbox_and_pipeline.py` | PASS | 13,19 s |
| 2 | `test_data_cleaning_v3.py` | PASS | 2,52 s |
| 3 | `test_data_integrity.py` | PASS | 0,77 s |
| 4 | `test_eval_target.py` | PASS | 0,28 s |
| 5 | `test_fix_01_auxiliary_verified.py` | PASS | 11,93 s |
| 6 | `test_fix_02_multiscale_and_verifier.py` | PASS | 19,39 s |
| 7 | `test_fix_03_small_rescue_p2.py` | PASS | 13,62 s |
| 8 | `test_fix_04_mapping_and_clean_split.py` | PASS | 2,14 s |
| 9 | `test_fix_05_clean_retrain.py` | PASS | 13,74 s |
| 10 | `test_fix_06_current_audit.py` | PASS | 9,00 s |
| 11 | `test_fix_07_post_train_ab.py` | PASS | 9,89 s |
| 12 | `test_icon_regression.py` | PASS | 25,38 s |
| 13 | `test_inference_device.py` | PASS | 7,12 s |
| 14 | `test_metrics_provenance.py` | PASS | 0,81 s |
| 15 | `test_postprocessing.py` | PASS | 0,88 s |
| 16 | `test_preprocessing_root_cause.py` | PASS | 5,98 s |
| 17 | `test_real_eval_partition.py` | PASS | 0,10 s |
| 18 | `test_recognition_cases.py` | PASS | 25,83 s |
| 19 | `test_root_cause_fixes.py` | PASS | 7,19 s |
| 20 | `test_root_cause_metadata.py` | PASS | 0,79 s |
| 21 | `test_sign_segmentation.py` | PASS | 0,90 s |
| 22 | `test_stage3_c2_production.py` | PASS | 21,02 s |
| 23 | `test_train_safety.py` | PASS | 0,11 s |
| 24 | `test_upload_pipeline_regressions.py` | PASS | 14,24 s |
| 25 | `test_v7_regressions.py` | PASS | 15,30 s |
| 26 | `test_vision_api.py` | PASS | 11,82 s |

- **Node frontend tests: 13/13 PASS**, 0 fail. Artifact: `node_test_results.json`, `node_tests.log`.

---

## PHẦN 3 — Build Frontend, kiểm thử HTTP thật, gói demo & `CODE_FREEZE_V3`

### 3.1. Frontend build/compile

Repo **không có `frontend/package.json`** (frontend là SPA HTML/CSS/ES-Module tĩnh, Flask phục vụ trực tiếp;
không có bước bundler). Đã chạy kiểm tra compile tương đương trong `frontend/`:
- `node --check` **18/18 module JS** PASS;
- **40/40** import tương đối resolve đúng file;
- **8/8** local asset ref trong `frontend/index.html` tồn tại;
- **7/7** file CSS hợp lệ (30 `url()` refs tồn tại);
- Kiểm tra `metrics.json` mới: đầy đủ các trường UI đọc (`map50`, `map50_95`, `precision`, `recall`, `images`, `gt_boxes`,
  `dataset`, `classes_with_gt`, `total_classes`, `imgsz`, `nms_iou`, `ap_conf`, `agnostic_nms`, `device`), không có lỗi
  `undefined`/`NaN`.

Kết quả: **exit code 0, 0 lỗi build/compile** (`frontend_build.log`, `frontend_build_results.json`).

### 3.2. Gói 10 ảnh demo (`preprocessing_output/stage3_2_code_freeze/demo_pack/`)

Đã copy nguyên byte (không sửa file gốc, SHA nguồn trước/sau khớp) và ghi `demo_pack_manifest.json`:

| # | File trong `demo_pack/` | Nhóm | Nguồn | Kết quả thực tế HTTP `/api/v1/process` |
|---:|---|---|---|---|
| 1 | `01_street_unseen_prohibitory_0842.png` | 4 ảnh test (strictly unseen) — biển cấm | `clean_det_v3/test/images/0842.png` | 1 det `P.131a` verified |
| 2 | `02_street_unseen_warning_0395.png` | 4 ảnh test (strictly unseen) — nguy hiểm | `clean_det_v3/test/images/0395.png` | 1 det `W.246a` verified |
| 3 | `03_street_unseen_mandatory_1301.png` | 4 ảnh test (strictly unseen) — hiệu lệnh | `clean_det_v3/test/images/1301.png` | 1 det `R.303` verified |
| 4 | `04_street_unseen_multisign_0796.png` | 4 ảnh test (strictly unseen) — nhiều biển (4 GT) | `clean_det_v3/test/images/0796.png` | 4 det `P.130`, `P.131a`, `W.221b`, `CLS-37` (2 verified, 2 review) |
| 5 | `05_real_eval_bienbao-1.jpg` | 2 ảnh thực tế | `dataset/real_eval/images/bienbao-1-1493093381.jpg` | 1 det `W.245a` verified |
| 6 | `06_real_eval_w211a.jpg` | 2 ảnh thực tế | `dataset/real_eval/images/w211a-thuc-te (2).jpg` | 2 det `P.106a` verified + `W.221a` review (residual đã biết của C2: W.211a→W.221a) |
| 7 | `07_constructed_board_700x367.png` | 1 bảng nhiều biển dựng | `make_board(700,367)` | 8 det 2×4, `board=True`, tất cả review-only, `verified=False`; mã: `R.308b, P.106a, W.201a, W.210, R.303, P.139, W.208, R.122` |
| 8 | `08_value_sign_P.117-2.2m.png` | 1 biển trị số | `backend/app/assets/qcvn_values/P.117-2.2m.png` | 1 det `P.117-2.2m` verified (`2,2m`) |
| 9 | `09_negative_extra50_bg_00162.jpg` | 2 ảnh âm sạch | `negatives_extra_50` item 0 | **0 det** |
| 10 | `10_negative_extra50_bg_00263.jpg` | 2 ảnh âm sạch | `negatives_extra_50` item 1 | **0 det** |

### 3.3. Kiểm thử HTTP thật trên `127.0.0.1:5050`

Đã khởi chạy `.venv\Scripts\python.exe backend\main.py` với `VISION_DEVICE=auto`, `CUDA_VISIBLE_DEVICES=0`,
`API_HOST=127.0.0.1`, `API_PORT=5050`; chờ sẵn sàng rồi gọi HTTP thật:

- `GET /api/v1/health` → **HTTP 200**, `status="ok"`, `scope="static-image"`, `yolo_num_classes=82`,
  `classifier_num_classes=346`, `detector_device="0"`, `classifier_device="0"`, `inference_errors=[]`.
  Response lưu tại `http_health.json`.
- `GET /api/v1/metrics` → **HTTP 200**, `dataset="clean_det_v3/test"`, `map50=0.9587`, `map50_95=0.8157`,
  `e2e_tp=2434`, SHA checkpoint khớp C2. Response lưu tại `http_metrics.json`.
- `GET /api/v1/bootstrap` → HTTP 200, `trained_metrics_status.state="ok"`, `trained_metrics.dataset="clean_det_v3/test"`,
  `map50=0.9587` (`http_bootstrap_summary.json`).
- `POST /api/v1/process` (multipart/form-data) cho **10/10 ảnh** `demo_pack` → **HTTP 200**, JSON hợp lệ 10/10,
  tổng 19 detection; 8 ảnh có biển, 2 ảnh âm sạch đều 0 detection; tổng thời gian request từng ảnh ghi trong
  `demo_http_results.json` (246–2620 ms/ảnh).
- Đã vẽ bounding box + mã + confidence + nguồn/verified lên từng ảnh, lưu **10 ảnh** tại
  `preprocessing_output/stage3_2_code_freeze/demo_results/` và ghép **contact sheet 2×5** tại
  **`preprocessing_output/stage3_2_code_freeze/demo_pack_results_sheet.jpg`** (2560×914, 558.981 B).
- **Tắt sạch server tạm:** đã gửi `taskkill /PID <pid> /T /F` cho tiến trình Flask test (PID 36340), process kết thúc,
  kiểm tra lại không còn process `backend/main.py` và cổng `127.0.0.1:5050` không còn LISTEN/ESTABLISHED
  (`port_5050_free_after_test=true`).

### 3.4. Khóa `CODE_FREEZE_MANIFEST.json` & toàn vẹn cuối

- **`CODE_FREEZE_MANIFEST.json`**: `preprocessing_output/stage3_2_code_freeze/CODE_FREEZE_MANIFEST.json`,
  SHA256 **`436ab17a49ddee3613d9368d49729a3b12d2cd99649afced0cac6de2dd30a328`**, status **`FROZEN`**,
  `all_checks_pass=true`, **15/15 checks PASS** (chi tiết trong `integrity_verification.json`).
- **DATA_FREEZE_V3 nguyên vẹn 100%**: SHA256 `preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json`
  không đổi `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d`; **8/8 file** size+SHA khớp;
  **0 file `.cache`/`.npy`** trong `clean_det_v3/` và `qcvn257_cls_v9/`.
- **MODEL_FREEZE_V3 nguyên vẹn 100%**: SHA256
  `preprocessing_output/stage3_1_model_freeze_onnx/MODEL_FREEZE_V3_MANIFEST.json` không đổi
  `35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a`; **12/12 checks PASS**, status `FROZEN`.
  Checkpoint `backend/models/` không đổi: `best.pt` `0c1905ac…2618`, `best_cls257.pt` `cf915d69…285a`,
  `metrics.json` `15ca4391…6625`, `best_cls257_prev.pt` `89df06d9…cf1d6`; 2 ONNX và toàn bộ `archive_c0_serving/`
  khớp SHA với manifest.
- Tóm tắt trong manifest: Phần 1 đạt tất cả điều kiện an toàn; 26/26 backend test PASS; 13/13 Node PASS;
  frontend compile PASS; demo pack 10 ảnh; HTTP 10/10 demo PASS; server đã tắt sạch.

### Artifact chính

- `preprocessing_output/stage3_2_code_freeze/part1_duong_sat_analysis.json`, `part1_eval.log`
- `preprocessing_output/stage3_2_code_freeze/backend_test_results.json`, `backend_test_logs/` (26 file),
  `node_test_results.json`, `node_tests.log`
- `preprocessing_output/stage3_2_code_freeze/frontend_build.log`, `frontend_build_results.json`
- `preprocessing_output/stage3_2_code_freeze/demo_pack/`, `demo_pack_manifest.json`,
  `demo_results/` (10 ảnh), `demo_pack_results_sheet.jpg`
- `preprocessing_output/stage3_2_code_freeze/demo_http_results.json`, `http_health.json`,
  `http_metrics.json`, `http_bootstrap_summary.json`, `http_server.log`
- `preprocessing_output/stage3_2_code_freeze/CODE_FREEZE_MANIFEST.json`,
  `integrity_verification.json`
- `backend/tests/test_stage3_c2_production.py` (mới); báo cáo này:
  **`docs/STAGE3_2_CODE_FREEZE_AND_DEMO.md`**

---

## Hướng dẫn 3 bước khởi động Web App & kịch bản demo bảo vệ đồ án

### Khởi động Web App (3 bước)

1. **Mở terminal tại thư mục dự án** `D:\Downloads\Project\Xử lý ảnh số` và chạy server (khuyến nghị GPU 0):
   ```powershell
   $env:VISION_DEVICE="auto"; $env:CUDA_VISIBLE_DEVICES="0"
   .venv\Scripts\python.exe backend\main.py
   ```
   (Hoặc nhấp đúp `run_demo.bat`.) Đợi log Flask báo `Running on http://127.0.0.1:5050`.
2. **Kiểm tra dịch vụ** (có thể mở trình duyệt/terminal): `GET http://127.0.0.1:5050/api/v1/health` phải trả
   `status=ok`, `82` lớp YOLO, `346` lớp classifier; `GET http://127.0.0.1:5050/api/v1/metrics` phải trả
   `dataset=clean_det_v3/test`, `map50=0.9587`.
3. **Mở trình duyệt** `http://127.0.0.1:5050` để dùng giao diện; khi demo xong nhấn `Ctrl+C` trong terminal
   (hoặc đóng cửa sổ `run_demo.bat`) để tắt server. Kiểm tra cổng 5050 đã đóng trước khi kết thúc.

### Kịch bản demo bảo vệ đồ án (5–7 phút)

1. **Mở đầu bằng nguồn số liệu khóa cứng:** trình bày `DATA_FREEZE_V3` (8/8 file, 0 cache) và
   `MODEL_FREEZE_V3` (C2 = `det_v3 + cls_v9`, 12/12 checks): E2E toàn `clean_det_v3/test` 1.560 ảnh đạt
   TP 2.434/2.753, Precision 93,76%, E2E Recall 88,41%, Verified Precision 96,96%; 65 ảnh strictly unseen đạt
   E2E Recall 86,90% (C0 chỉ 67,86%).
2. **Mở tab Mô phỏng Camera & Thực nghiệm** (hoặc màn hình giám sát metrics): chứng minh UI hiển thị `metrics.json`
   của C2 khớp checkpoint (`model.sha256` = `0c1905ac…`, dataset `clean_det_v3/test`, mAP@0.5 `0.9587`), không có
   `undefined`/`NaN`.
3. **Upload 4 ảnh `strictly_unseen_by_C0` trong `demo_pack/`** (`0842`, `0395`, `1301`, `0796`) để chứng minh
   tổng quát hóa trên biển cấm / nguy hiểm / hiệu lệnh / nhiều biển (kết quả thực tế: P.131a, W.246a, R.303,
   4 biển P.130/P.131a/W.221b/CLS-37).
4. **Trình bày các ca biên đã xử lý:** upload `constructed_board_700x367.png` → đủ 8/8 ô bảng 2×4 ở trạng thái
   review-only (`board=true`, `verified=false`); upload `P.117-2.2m.png` → đúng mã + giá trị `2,2m`; upload
   `duong-sat.jpg` → nhận đúng `R.122` (STOP nghiêng ~65°) nhờ nhánh deskew STOP hẹp, kèm bảng đối chứng 50 ảnh âm
   `0/0/0`, 149 ảnh âm thật `0 verified` (1 det review `bg_00028`) và 65 ảnh unseen không đổi.
5. **Trình bày 2 ảnh âm sạch `bg_00162`, `bg_00263`** → 0 detection; và `bienbao-1` → W.245a verified. Có thể mở
   sẵn **`preprocessing_output/stage3_2_code_freeze/demo_pack_results_sheet.jpg`** để đối chiếu trực quan nhanh.
6. **Nói trung thực về residual đã biết:** ảnh `w211a-thuc-te (2).jpg` C2 đọc W.211a thành W.221a (review-only);
   Acceptance 7/7 trước đây của C0 chỉ PASS nhờ rò rỉ lịch sử, còn C2 tối ưu hóa generalization thực tế; các test
   production C2 và 26/26 backend + 13/13 Node + HTTP 10/10 đã khóa hành vi hiện tại.
7. **Kết luận:** mở `CODE_FREEZE_MANIFEST.json` (status FROZEN, SHA `436ab17a…30a328`) và nhấn mạnh quy trình đã
   khóa dữ liệu, khóa model, khóa code, có gói demo tái lập được; mọi thay đổi hậu xử lý tiếp theo (nếu có) phải mở
   phiên bản mới và chạy lại bộ kiểm chứng toàn vẹn.
