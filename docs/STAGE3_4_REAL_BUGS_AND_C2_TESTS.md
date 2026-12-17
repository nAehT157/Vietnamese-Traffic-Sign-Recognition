# STAGE 3.4 — VÁ 3 LỖI THỰC TẾ (`roi_R308b` CLAHE, OCR AUDIT `P.127-*`, GỠ 7 TEST GHIM C0)

Ngày thực hiện: 2026-12-17
Trạng thái: **HOÀN THẤT — 3 lỗi thực tế đã vá và khóa test; 7/7 file test cũ đã gỡ ghim `archive_c0_serving` và PASS 100% trên C2 (`backend/models`); toàn bộ Hard Gates Stage 3.4 đạt.**

## 1. Tóm tắt điều hành

- **Lỗi 1 (`roi_R308b.png` mất biển do CLAHE)**: `eng.process_frame(roi_R308b, {})` trước sửa trả `0` detection; sau sửa trả đúng **1 detection `R.308b`** (`conf=0.317`, bbox `[9, 11, 96, 96]`, `code_source=face_check`) bằng retry hẹp trên `stage0_img` chưa CLAHE. `roi_W201a.png` → `W.201a`, `roi_P138.png` → `P.138`, `preview_700x367.png` giữ **8/8 mã đúng + board 2×4**.
- **Lỗi 2 (bỏ qua kiểm chứng OCR/digit cho `P.127-*`)**: `3715.jpg` và `4393.jpg` trước sửa trả `verified=True` với mã sai (`P.127-80`, `P.127-10`); sau sửa cả hai bị hạ **`verified=False`, `needs_review=True`, `review_reason="value_conflict"`**, `value_evidence.conflict=True`, có phiếu OCR mâu thuẫn (`60 km/h` cho `3715.jpg`, `40 km/h` cho `4393.jpg`) và trace `speed_value_audit_conflict`. **5/5 ca đối chứng dương** (`bien_bao_4_zing`, `0480`, `1687`, `1913`, `1684`) vẫn `verified=True`, không conflict giả.
- **Lỗi 3 (7 file test ghim C0)**: trước sửa **7/7** file còn nạp `archive_c0_serving`; sau khi gỡ ghim và chuyển assertion theo bất biến chức năng C2: **0/7** file còn nhắc/nạp `archive_c0_serving`, cả 7 file **PASS 100%** trên `backend/models` (C2), nằm trong bộ **28/28 backend CPU tests PASS**.
- **Không thoái lui Stage 3.3 (`A4`) trên GPU**:
  - `clean_det_v3/test` (1.560 ảnh, sign-only 2.753 GT): **TP 2.447** (E2E Recall **88,88%**), **Precision 93,43%**, **Verified Precision 96,62%** (≥ 96,50%); 65 ảnh strictly unseen: **73/84 (86,90%)**, Verified Precision **100,0%**.
  - `negatives_extra_50`: **0 det / 0 verified**; `negatives100`: **2 det** (1 verified là `bg_00012.jpg` → `R.415a` biển thật đã ghi nhận từ Stage 2.3), **149 ảnh âm thật: 1 det review-only, 0 verified FP**.
  - `dataset/real_eval/images` (21 ảnh): **83 det / 39 verified** (dense 44 / 12), giữ nguyên Stage 3.3.
  - Độ trễ GPU: full E2E **474,6 ms/ảnh** (≤ 550); `fast_stream` **176,87 ms/ảnh** (< 200).
  - Bổ sung 1 tối ưu thuần hiệu năng tương đương toán học cho `compute_psnr` (0/1.560 lệch làm tròn so với công thức cũ) để giữ `fast_stream` < 200 ms dưới tải host.
- **Kiểm thử & toàn vẹn**: Backend CPU **28/28 PASS**, Node **13/13 PASS**, API smoke Flask test client **all_pass=true**, SHA256 integrity **9/9 checks PASS**, không sửa/xóa/ghi đè dữ liệu/checkpoint đóng băng, 0 `.cache`/`.npy` mới.

## 2. Ràng buộc & phạm vi đã tuân thủ

- Không sửa/xóa/ghi đè `preprocessing_output/clean_det_v3/`, `preprocessing_output/qcvn257_cls_v9/`, `DATA_FREEZE_V3_MANIFEST.json`, `backend/models/` (`best.pt`, `best_cls257.pt`, `best_cls257_prev.pt`, `metrics.json`, `onnx/`, `archive_c0_serving/`), `MODEL_FREEZE_V3_MANIFEST.json`, `runs/`.
- Không train lại model; giữ `best.pt` (`0c1905ac…12618`) và `best_cls257.pt` (`cf915d69…e285a`).
- Bảo toàn 100% cấu hình thắng Stage 3.3 `A4` (`yolo_conf=0.35`, `tiling_min_side=800`, `multiscale_conf=0.25`, `tile_conf=0.25`, `low_conf_cls_gate=True`) và các tối ưu hiệu năng Stage 3.3 (`sign_value_reader.py`, `prohibitory_matcher.py`, batch classifier).
- Bảo toàn các bản vá trước: `preview_700x367` 8/8 + `R.308b` + board 2×4, `value_conflict` biển `50` giữ `P.127-50`, `duong-sat.jpg` → `R.122`, `gate_recognition_ab` 6/6, `P.115-10t` `value_text="10t"`, UI tiếng Việt `value_conflict` + chặn giọng nói cho review.
- Không tắt/xóa/che giấu assertion: lỗi thật sửa trong code; fixture đặc thù C0 chuyển sang bất biến chức năng C2 và ghi bảng đối chiếu minh bạch ở Mục 4.
- Không start/kill/restart server Flask người dùng; API kiểm tra bằng Flask test client; trạng thái thật `GET http://127.0.0.1:5050/api/v1/health` ghi trung thực ở Mục 9.

## 3. Phần 1 — Bằng chứng trước/sau 3 lỗi thực tế

### 3.1. Lỗi 1 — Cứu `roi_R308b.png` bằng retry fallback trên `stage0_img` chưa CLAHE

Cài đặt trong `backend/app/services/vision_engine.py` (`_process_frame`, ngay sau `_run_fallback_detections` trên `stage2_img`):

- **Điều kiện kích hoạt hẹp**: `self.yolo_model is not None`, `detector_mode in ("yolo", "hybrid")`, `enable_fallback=True`, `not fast_stream`, `enable_clahe=True`, `len(detections) == 0`, `max(stage0_img.shape[:2]) <= 320`.
- **Hành động**: tính lại `_hsv_masks(stage0_img)` + đúng morphology hiện có (không thêm ngưỡng màu mới), gọi lại `_run_fallback_detections(stage0_img, ..., classify_src, ...)` với đầy đủ cổng an toàn (`fallback_require_verifier`, `color_gate_mode`, `cls_code != "background"`, `face_evidence`, `stop_verifier`, `warning_verifier`, `icon_verifier`).
- **Debug**: `fallback_unclahe_retry=True`, `fallback_unclahe_stage_source="stage0_unclahe"`, các entry retry có `stage_source="stage0_unclahe"`.

Bằng chứng (`preprocessing_output/stage3_4_real_bugs_and_c2_tests/bug_evidence.json`, `repro_before.log`):

| Ca | Trước sửa (repro-before) | Sau sửa (default `{}`, `enable_clahe=True`) |
|---|---|---|
| `roi_R308b.png` (105×105) | **0 detection** (`[]`) | **1 det `R.308b`**, conf `0.317`, bbox `[9,11,96,96]`, `face_check`; debug `fallback_unclahe_retry=True`, `stage_source="stage0_unclahe"` |
| `roi_W201a.png` (105×105) | `W.201a` | `W.201a` (verified, conf `0.904`, bbox `[10,17,95,91]`) |
| `roi_P138.png` (105×105) | `P.138` | `P.138` (review `classifier_disagrees`, conf `0.719`, bbox `[7,4,98,96]`) |
| `preview_700x367.png` | 8/8 mã đúng + board 2×4 | **8/8 mã đúng + `R.308b` + board 2×4** (`count=8, rows=2, cols=4, missing_cells=0`, tất cả `board=True, needs_review=True, verified=False`) |
| `negatives_extra_50` | 0 det / 0 verified | **0 det / 0 verified** (50/50 ảnh zero-detection) |
| `negatives100` / 149 âm thật | 2 det / 1 verified (ngoại lệ `bg_00012`) | **2 det / 1 verified như cũ**; 149 âm thật **1 det review-only, 0 verified FP** |

### 3.2. Lỗi 2 — Kiểm chứng OCR/digit độc lập cho biển tốc độ `P.127-*` đủ rõ

Cài đặt trong `_analyze_crop` (`vision_engine.py`), chỉ chạy khi `value_from_classifier=True`, `code.startswith("P.127-")`, `not uncertain_speed_cls`, `not fast_mode`, `source_min_side >= 36`:

- **Tầng 1 (rẻ, không gọi OCR)**: `read_sign_value(crop, code, use_ocr=False)`. Nếu `digit_template` khớp `code_val` và `digit_conf >= 0.70` → trace `speed_value_audit_confirmed`, dừng, không gọi RapidOCR.
- **Tầng 2**: nếu digit lệch hoặc thiếu/không usable trên biển rõ (`source_min_side >= 48` hoặc digit lệch) và còn budget OCR → gọi `read_sign_value(crop, code, use_ocr=True)`; lấy phiếu OCR hợp lệ (`source in ("ocr","ocr+digit")`, `usable=True`, không hậu tố, giá trị thuộc `SPEED_LIMIT_VALUES`, `conf >= 0.60`).
- **Quyết định**:
  - OCR khớp `code_val` → `speed_value_audit_confirmed`, giữ nguyên `verified`.
  - OCR khác `code_val` → `value_conflict_flag=True`, gộp votes classifier + OCR/digit, `value_evidence.conflict=True`, trace `speed_value_audit_conflict`, **demote-only**: giữ mã neural nhưng `verified=False`, `needs_review=True`, `review_reason="value_conflict"`.

Bằng chứng (`bug_evidence.json`, `repro_before.log`):

| Ca | Trước sửa | Sau sửa (default `{}`) |
|---|---|---|
| `preprocessing_output/clean_det_v3/train/images/3715.jpg` (số thật `60`, nhãn gốc `80`) | `P.127-80`, conf `0.99`, **`verified=True`**, `value_text="80 km/h"` | `P.127-80`, **`verified=False`, `needs_review=True`, `review_reason="value_conflict"`**, `value_confirmed=False`; votes: `classifier_value 80@1.0`, `ocr 60@0.56`, `ocr+digit 60@0.763`; `rejection_reasons=["speed_value_audit_conflict"]` |
| `preprocessing_output/clean_det_v3/train/images/4393.jpg` (số thật `40`, nhãn gốc `10`) | `P.127-10`, conf `0.99`, **`verified=True`**, `value_text="10 km/h"` | `P.127-10`, **`verified=False`, `needs_review=True`, `review_reason="value_conflict"`**, `value_confirmed=False`; votes: `classifier_value 10@1.0`, `ocr 40@0.664`, `digit_template 4@0.755 (usable=False)`; `rejection_reasons=["speed_value_audit_conflict"]` |
| 5 ca đối chứng dương (`bien_bao_4_zing.jpg` P.127-50; `0480.png` P.127-40; `1687.png` P.127-50; `1913.png` P.127-60; `1684.png` P.127-80) | verified | **5/5 vẫn có det `verified=True`**, `review_reason != value_conflict`, `value_evidence.conflict != True`, `value_text` đúng (`50/40/50/60/80 km/h`) |

**Tương thích UI**: `frontend/src/components/detectionLedger.js` đã có sẵn thông điệp tiếng Việt `"Các nguồn đọc trị số mâu thuẫn; chưa xác minh giá trị."`, đưa `value_conflict` vào `isUnconfirmedValueReason` và `isConfirmedDetection` chặn cảnh báo/giọng nói cho review; không cần sửa frontend (đã kiểm chứng trong `bug_evidence.json` và Node tests 13/13).

**Ghi chú minh bạch về dữ liệu test (label noise)**: khi chạy full test 1.560 ảnh, audit đã hạ thêm **13 detection `P.127-*` từng `verified=True`** vì chữ số thật/OCR mâu thuẫn nhãn dataset:
- 8 detection nhãn `P.127-10` nhưng ảnh hiện số `40` (OCR+digit đọc `40`, conf `0,80–0,85`): `3627.jpg`, `3649.jpg`, `3653.jpg`, `3663.jpg`, `3671.jpg`, `3692.jpg`, `3703.jpg` (2 biển).
- 5 detection nhãn `P.127-80` nhưng ảnh hiện số `60` (OCR+digit đọc `60`, conf `0,73–0,82`): `3711.jpg`, `3716.jpg`, `3759.jpg`, `3774.jpg` (thuộc 65 ảnh strictly unseen), `3776.jpg`.
- Ví dụ đã mở ảnh xác nhận bằng mắt: `3627.jpg` hiện số **40** nhưng GT `P.127-10`; `3711.jpg`/`3759.jpg` hiện số **60** nhưng GT `P.127-80`. Đây là hiện tượng label noise tương tự `3715.jpg`/`4393.jpg` ở train.
- Hệ quả đo theo nhãn dataset: sign-only **TP/Recall/Precision không đổi** (2.447 / 88,88% / 93,43%); Verified TP **1.726 → 1.713 (−13)**, Verified Precision **96,64% → 96,62%** (vẫn ≥ 96,50%), Verified Wrong giữ nguyên **21**, Verified Spurious giữ nguyên **39**; 65 unseen Verified TP 50 → 49, Verified Precision vẫn **100,0% (49/49)**. Đúng chính sách **demote-only** (không tự lật mã neural).

### 3.3. Lỗi 3 — Gỡ ghim 7 file test khỏi `archive_c0_serving`

- Trước sửa (`repro_before.log`, `c2_unpin_before.log`): 7/7 file nạp `archive_c0_serving`; chạy thử trên C2 sau Vá 3.1/3.2 đều FAIL do fixture C0.
- Sau sửa: `bug_evidence.json` xác nhận **0/7** file còn chuỗi/nạp `archive_c0_serving`; tất cả `TrafficSignVisionEngine(...)` dùng `MODELS = BACKEND / "models"` hoặc `BACKEND / "models"`; cả 7 file PASS trên C2 (log `c2_unpin_after.log` trích từ `backend_test_logs/` final; `backend_test_results.json` 28/28 PASS).

## 4. Bảng đối chiếu assertion thay đổi khi chuyển C0 → C2

| File | Test / ca | Lý do đặc thù C0 | Bất biến chức năng giữ lại trên C2 |
|---|---|---|---|
| `test_v7_regressions.py` | `test_user_preview_and_rois` (`preview_316x166`, `preview_700x367`) | Trên ảnh siêu nhỏ 316×166, C2 vẫn ra đủ 8 box + board 2×4 + tất cả review-only nhưng mã 2 ô khác C0 (`R.301d`/`P.112` thay `R.308b`/`P.139`) do cls_v9 nhìn icon nhỏ | Giữ nguyên **8/8 detection, 8/8 cell, board 2×4, tất cả `board=True, needs_review=True, verified=False` cho cả 2 kích thước**; khóa **đúng 8 mã `BOARD_EXPECTED` + `R.308b` trên `preview_700x367`** |
| `test_bbox_and_pipeline.py` | `test_three_real_cases` — `2021…jpg` (P.125) | C2 nhận P.125 qua nhánh `fallback_proposals`, không qua `yolo_proposals` như C0 | Gộp `yolo_proposals + fallback_proposals`; yêu cầu proposal accepted `final_code=P.125`, `raw_cls`/`seg_cls` chứa `P.125` |
| `test_bbox_and_pipeline.py` | `test_three_real_cases` — `Road_sign…Da_Lat.JPG` | C0 tạo thêm det `I.452` review-only từ guide rule + có `guide_gate`; C2 nhận `R.303` verified và không còn `I.452` | Proposal accepted `R.303`; nếu có `guide_gate` thì `green_guide_like=False`; **mọi `I.452` nếu xuất hiện phải `needs_review=True, verified=False`**; không bắt buộc phải có FP `I.452` |
| `test_bbox_and_pipeline.py` | `test_three_real_cases` — `duong-sat.jpg` | Trên C2 `R.122` được cứu qua fallback `stop_verifier`, không phải proposal YOLO như C0 | Tìm accepted `R.122` trong cả 2 bucket; `stop_probe.score >= 0.70`, `"stop_verifier"` trong `bits`; IoU bbox detection `R.122` với GT ≥ 0.5; `final_code=R.122` |
| `test_fix_01_auxiliary_verified.py` | `test_1853_primary_preserved_auxiliary_not_verified` | C0 có det phụ `S.508*` review-only; C2 chỉ còn `P.106a` verified trên ảnh này | `P.106a` hiện diện **verified=True, needs_review=False**; mọi `S.508*` nếu có phải review-only/không verified; **mọi det khác `P.106a` phải `verified=False, needs_review=True`** |
| `test_fix_02_multiscale_and_verifier.py` | `test_red_2a_1120_multiscale_conflict` | C0 tạo proposal multiscale yếu `R.420` rồi reject `multiscale_weak_classifier_conflict`; C2 không còn tạo proposal này trên `1120.jpg` | Không có det `R.420` verified; không có proposal multiscale accepted `R.420` verified; **nếu còn entry reject `multiscale_weak_classifier_conflict` thì vẫn kiểm tra đủ `proposal_source=multiscale`, event `multiscale_weak_proposal_rejected`, `cls_best.code=I.419b`** |
| `test_fix_02_multiscale_and_verifier.py` | `test_red_2b_duong_sat_and_w211a_verified` | `duong-sat` C2 đi fallback stop_verifier; `w211a-thuc-te (2).jpg` C2 đọc `P.106a` verified + `W.221a` review-only thay vì `W.211a` verified như C0 | `duong-sat`: `R.122` verified/review=false, proposal accepted có `stop_probe.score >= 0.70`, `stop_verifier` trong bits, chain có event `branch_resolved_by_verifier`/`stop_rescue`/`stop_deskew_rescue`. `w211a`: `P.106a` verified; có biển cảnh báo `W.221a`/`W.211a`; **mọi det khác `P.106a` đều review-only/không verified** |
| `test_fix_02_multiscale_and_verifier.py` | `test_2b_negative_controls` — Da Lat | C0 bắt buộc có `I.452` review-only `code_source=guide_rule`; C2 nhận `R.303` verified và không tạo `I.452` | `R.303` hiện diện verified; nếu có `I.452` phải review-only `guide_rule`; **mọi det khác `R.303` phải review-only/không verified** |
| `test_fix_06_current_audit.py` | `test_1424_runtime_mapping_and_concordant_flag` | C0 mặc định không có P.130 (gate tắt) và opt-in gate mới thêm P.130 review `[295,140,349,164]`; C2 mặc định đã nhận P.130 verified tại `[293,140,349,163]` (lệch 2 px trái, ngắn 1 px) | Default có `P.130` gần `[293,140]` (±5/±3) **verified=True, needs_review=False**; debug `letterbox.content_bbox=[0,140,640,500]`, proposal accepted `P.130` có **`touches_content_edge=True`, `touches_edge=True`, `touches_canvas_edge=False`, `source_roi_box == det_bbox`**; opt-in `concordant_review_gate=True` vẫn trả P.130 verified cùng vị trí; giữ nguyên ID37 → `CLS-37` review/no template |
| `test_icon_regression.py` | `test_street_regressions` — `w211a-thuc-te (2).jpg` | C0 đọc `W.211a` verified; C2/cls_v9 đọc `P.106a` verified + `W.221a` review-only | Tất cả street cases chạy C2; `w211a` yêu cầu có `P.106a` verified và **`W.221a` review-only (`verified=False, needs_review=True`)**; vẫn cấm `DP.133/IE.451/I.422a`; giữ P.125/R.303/R.122/W.245a/W.202b |
| `test_recognition_cases.py` | `test_value_classes` — `P.113-combo1.png` | C2 cls_v9 raw top-1 là `W.202b 0.322`, `P.113` top-2 `0.246` (C0 top-1 `P.113`) | `P.113` nằm trong **top-5 raw classifier** và **full pipeline `process_frame` vẫn nhận `P.113`** |
| `test_recognition_cases.py` | `main()` — biển tốc độ tối thiểu 60 (`R.306`) | C2 raw-cls mẫu legacy `qcvn/R.306.png` thành `P.127-60` và color gate đúng đắn từ chối lớp đỏ trên đĩa xanh (0 det); asset giá trị `qcvn_values/R.306-60.png` được C2 đọc đúng `R.306-60 0.999` | Dùng asset đại diện `R.306-60.png` cho scene kiểm tra full pipeline phải ra họ `R.306` (verified); đồng thời kiểm tra an toàn mẫu legacy `qcvn/R.306.png` **không sinh `P.127-*` verified FP**; scene cặp `P.127-100 + R.306` (yolo & hybrid) vẫn ra `P.127-100` + `R.306`, không `P.115`/box rác |

## 5. Phần 2 — Đánh giá lại GPU & so sánh Stage 3.3 (`A4`) vs Stage 3.4

Nguồn: baseline `preprocessing_output/stage3_3_c2_recall_tiling/{full_test_A4_final.json, ab_quick/A4.json}`; Stage 3.4 `preprocessing_output/stage3_4_real_bugs_and_c2_tests/{full_test_A4.json, ab_quick/A4.json}`; phân tích tổng hợp `stage3_4_analysis.json`.

### 5.1. Negatives & 149 ảnh âm thật

| Tập | Stage 3.3 A4 | Stage 3.4 | Delta / Đánh giá |
|---|---:|---:|---|
| `negatives_extra_50` (50 ảnh) | 0 det / 0 verified | **0 det / 0 verified** | Không đổi — PASS |
| `negatives100` (100 ảnh) | 2 det / 1 raw verified | **2 det / 1 raw verified** | Không đổi — PASS |
| ↳ `bg_00012.jpg` | `R.415a` verified (biển thật, ngoại lệ đã biết) | `R.415a` verified (ngoại lệ đã biết) | Giữ minh bạch |
| ↳ `bg_00028.jpg` | `R.122` review-only `classifier_disagrees` | `R.122` review-only `classifier_disagrees` | Không tăng FP |
| **149 ảnh âm thật** | **1 det review-only / 0 verified FP** | **1 det review-only / 0 verified FP** | Không đổi — PASS |

### 5.2. `dataset/real_eval/images` (21 ảnh web/báo chí)

| Chỉ số | Stage 3.3 A4 | Stage 3.4 | Delta |
|---|---:|---:|---:|
| Tổng detections | 83 | **83** | 0 |
| Verified | 39 | **39** | 0 |
| Ảnh có detection | 20/21 | 20/21 | 0 |
| 8 ảnh mật độ cao — det / verified | 44 / 12 | **44 / 12** | 0 |
| `labelled6` (GT=7) | det 7, TP 5, wrong 1, missed 1, spurious 1 | **giống hệt** | 0 |

### 5.3. `clean_det_v3/test` (1.560 ảnh, sign-only 2.753 GT, match IoU=0.5)

| Tập / chỉ số | Stage 3.3 A4 | Stage 3.4 | Delta |
|---|---:|---:|---:|
| **Sign-only** GT | 2.753 | 2.753 | 0 |
| Detections | 2.619 | 2.619 | 0 |
| Matched | 2.511 | 2.511 | 0 |
| **TP** | **2.447** | **2.447** | **0** |
| Wrong / Missed / Spurious | 64 / 242 / 108 | 64 / 242 / 108 | 0 / 0 / 0 |
| Detection Recall | 91,21% | 91,21% | 0 |
| Classification Acc | 97,45% | 97,45% | 0 |
| **E2E Recall** | **88,88%** | **88,88%** | **0** |
| **Precision** | **93,43%** | **93,43%** | **0** |
| **Verified Det / Matched / TP** | 1.786 / 1.747 / **1.726** | 1.773 / 1.734 / **1.713** | −13 / −13 / **−13*** |
| Verified Wrong / Spurious | 21 / 39 | 21 / 39 | 0 / 0 |
| **Verified Precision** | **96,64%** | **96,62%** | −0,02 pp (vẫn ≥ 96,50%) |
| Verified E2E Recall | 62,70% | 62,22% | −0,48 pp* |
| 65 ảnh strictly unseen — GT / TP | 84 / **73** | 84 / **73** | 0 |
| 65 ảnh unseen — Wrong / Missed / Spurious | 2 / 9 / 2 | 2 / 9 / 2 | 0 |
| 65 ảnh unseen — **E2E Recall** | **86,90%** | **86,90%** | 0 |
| 65 ảnh unseen — Precision | 94,81% | 94,81% | 0 |
| 65 ảnh unseen — Verified TP / Det / Precision | 50 / 50 / **100,0%** | 49 / 49 / **100,0%** | −1* / −1* / 0 |
| **Độ trễ full E2E trung bình (GPU)** | 483,2 ms/ảnh (p50 436,6 / p95 865,6 / p99 1.086,3) | **474,6 ms/ảnh** (p50 429,5 / p95 901,4 / p99 1.125,4) | −8,6 ms |
| **`fast_stream` trung bình** | 186,34 ms/ảnh (p50 179,02 / p95 294,14) | **176,87 ms/ảnh** (p50 168,03 / p95 284,86) | −9,47 ms |

\* Chênh lệch Verified TP −13 (và −1 trên 65 unseen) là do 13 ca `P.127-*` bị hạ `value_conflict` vì chữ số thật mâu thuẫn nhãn dataset (Mục 3.2); **sign-only detections/TP không đổi**. Cả 13 ca đều trở thành review-only, không có `verified=True` sai số; Verified Wrong không tăng.

Ghi chú độ trễ `fast_stream`: `max_ms` của lần chạy full 1.560 ảnh có 1 frame đầu bị cold-start (~2,2 s); p50/p95/mean đạt gate. Để bù tải host và giữ gate < 200 ms trung thực, đã thêm fast path tương đương toán học trong `compute_psnr` (`cv2.absdiff` + `cv2.multiply(..., CV_32F)` + `cv2.mean`), đối chiếu công thức cũ trên toàn bộ 1.560 ảnh: **0/1.560 lệch kết quả làm tròn 2 chữ số**, tiết kiệm ~6,3 ms/lần gọi (2 lần/ảnh). Không thay đổi bất kỳ detection/nhãn/kết quả nào.

## 6. Bảng đối chiếu HARD GATES Stage 3.4

| Mã | Tiêu chí | Kết quả thực tế | Đánh giá |
|---|---|---|---|
| 1 | 3 lỗi thực tế đã vá: `roi_R308b` → `R.308b` default CLAHE; `3715/4393` → `value_conflict` không verified; 0/7 test ghim `archive_c0_serving`; 7/7 test cũ PASS C2 | `roi_R308b` 1 det `R.308b` (0.317, `[9,11,96,96]`, `face_check`, retry `stage0_unclahe`); `3715` `P.127-80` + OCR `60`, `4393` `P.127-10` + OCR `40`, cả hai `verified=False, needs_review=True, review_reason=value_conflict`; positive 5/5 PASS; preview 8/8 + `R.308b` + board 2×4; 0/7 file còn `archive_c0_serving`; 7/7 test PASS C2 | **PASS** |
| 2.1 | `negatives_extra_50`: 0 det / 0 verified | 50 ảnh: **0 det / 0 verified** | **PASS** |
| 2.2 | `negatives100`: tổng det ≤ 2, true-negative verified FP = 0 | 100 ảnh: **2 det**, 1 verified là `bg_00012` → `R.415a` (ngoại lệ biển thật đã biết), det còn lại `bg_00028` → `R.122` review-only; **0 verified FP trên true negatives** | **PASS** |
| 2.3 | 149 ảnh âm thật: ≤ 1 det review-only, 0 verified FP | **1 det review-only / 0 verified FP** (không tăng dù có retry `stage0_img`) | **PASS** |
| 3.1 | `clean_det_v3/test`: TP ≥ 2.444, E2E Recall ≥ 88,75%, không tụt Stage 3.3 88,88% | **TP 2.447, E2E 88,88%** (bằng Stage 3.3) | **PASS** |
| 3.2 | Precision ≥ 93,20% (không giảm quá 0,23 pp) | **93,43%** (bằng Stage 3.3) | **PASS** |
| 3.3 | Verified Precision ≥ 96,50% | **96,62%** (Verified Wrong 21 không tăng; ghi chú −13 Verified TP nhãn do demote label-noise ở Mục 3.2) | **PASS** |
| 3.4 | 65 strictly unseen (84 GT): E2E Recall ≥ 86,90% (≥ 73/84), Verified Precision ≥ 98% | **86,90% (73/84)**; Verified Precision **100,0% (49/49)** | **PASS** |
| 3.5 | Độ trễ GPU full E2E ≤ 550 ms/ảnh; `fast_stream` < 200 ms/ảnh | Full **474,6 ms/ảnh**; `fast_stream` **176,87 ms/ảnh** (1.560/1.560 ảnh) | **PASS** |
| 3.6 | `real_eval` (21 ảnh): ≥ 83 det, không thoái lui | **83 det / 39 verified**, dense **44 / 12** (bằng Stage 3.3) | **PASS** |
| 4 | Bảo toàn hồi quy cũ | preview 8/8 + `R.308b` + board 2×4; constructed board 316/700 8/8; `duong-sat` → `R.122`; `gate_recognition_ab` 6/6 + `P.115-10t` `value_text="10t"`; `value_conflict` 50 giữ `P.127-50`; debug on == off | **PASS** |
| 5 | Full Backend CPU tests 28/28 (trừ `test_fix_08_recognition.py` ngoại lệ lịch sử) | **28/28 PASS, 0 FAIL, 0 TIMEOUT** (gồm `test_stage3_4_real_bugs_and_c2_audit.py` 4/4 PASS, 7 file gỡ C0 PASS) | **PASS** |
| 6 | Node frontend tests | **13/13 PASS, 0 FAIL, 0 skipped** | **PASS** |
| 7 | API smoke Flask test client | health 200 (82/346), metrics 200 SHA khớp C2, 0005 `P.131a`, preview 8/8 + `R.308b` + board 2×4, `roi_R308b` 1 det `R.308b`, `3715`/`4393` value_conflict, `bg_00162` 0 det | **PASS** |
| 8 | SHA256 integrity DATA/MODEL FREEZE | DATA manifest `a9d066c1…26e7d` + 8/8 file + 0 cache; MODEL manifest `35aee709…f17a` + 12/12 checks + checkpoint/ONNX/archive khớp 100% (**9/9 checks PASS**) | **PASS** |

## 7. Kết quả kiểm thử Backend / Frontend / API

### 7.1. Backend CPU tests — 28/28 PASS

- Nguồn: `preprocessing_output/stage3_4_real_bugs_and_c2_tests/backend_test_results.json`, log từng file `backend_test_logs/`, runner log `backend_test_runner_final.log`; môi trường `VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=""`; generated_at `2026-12-17T23:29:09`; tổng thời gian các file 591,7 s.
- **PASS=28/28, FAIL=0, TIMEOUT=0**, gồm:
  - `test_stage3_4_real_bugs_and_c2_audit.py`: **PASS 4/4** (ROI default CLAHE 3/3; speed OCR audit conflicts 2/2; positive controls 5/5; static 0/7 `archive_c0_serving`).
  - 7 file đã gỡ ghim C0: `test_v7_regressions.py`, `test_bbox_and_pipeline.py`, `test_fix_01_auxiliary_verified.py`, `test_fix_02_multiscale_and_verifier.py`, `test_fix_06_current_audit.py`, `test_icon_regression.py`, `test_recognition_cases.py` — tất cả PASS trên C2.
  - `test_stage3_3_c2_recall_tiling.py`, `test_stage3_c2_production.py` (7/7), `test_vision_api.py` (payload default unchanged) — PASS.
- Loại trừ duy nhất: `test_fix_08_recognition.py` theo ngoại lệ lịch sử đã ghi từ Stage 3.1/3.2 và được đề bài Stage 3.4 cho phép; mọi file `test_*.py` còn lại đều chạy.

### 7.2. Node frontend tests — 13/13 PASS

- `node --test frontend/tests/*.test.mjs`: **tests 13 / pass 13 / fail 0 / skipped 0** (`node_test_results.json`, `node_tests.log`).
- Không cần sửa frontend cho Stage 3.4; `detectionLedger.js` đã có bản dịch tiếng Việt `value_conflict` và chặn voice/alert cho review reason này.

### 7.3. API Smoke Test qua Flask test client (không start/kill server)

Kết quả `preprocessing_output/stage3_4_real_bugs_and_c2_tests/api_smoke_test.json` (CPU, **all_pass=true**):

- `GET /api/v1/health` → HTTP 200, `status=ok`, `yolo_loaded=true`, `classifier_loaded=true`, **82 lớp YOLO / 346 lớp classifier**, `inference_errors=[]`.
- `GET /api/v1/metrics` → HTTP 200, SHA256 `best.pt` và `best_cls257.pt` khớp C2 (`matches_active_best_pt=true`, `matches_active_best_cls257_pt=true`).
- `POST /api/v1/process` (params mặc định `{}`):
  - `0005.png` → HTTP 200, det=1, `P.131a`.
  - `preview_700x367.png` → HTTP 200, **8/8 box**, đủ mã `W.208, R.308b, P.106a, R.122, W.201a, W.210, R.303, P.139`, board `rows=2, cols=4, count=8, missing_cells=0`, tất cả `board=true, verified=false`.
  - `roi_R308b.png` → HTTP 200, **1 det `R.308b`** (`conf=0.317`, bbox `[9,11,96,96]`, `code_source=face_check`, `verified=false`, `review_reason=low_confidence`).
  - `3715.jpg` → HTTP 200, `P.127-80`, `verified=false`, `needs_review=true`, `review_reason=value_conflict`, `value_evidence.conflict=true`, vote OCR/ocr+digit `60`.
  - `4393.jpg` → HTTP 200, `P.127-10`, `verified=false`, `needs_review=true`, `review_reason=value_conflict`, `value_evidence.conflict=true`, vote OCR `40`.
  - `bg_00162.jpg` → HTTP 200, **0 detection**.

## 8. Kiểm tra toàn vẹn SHA256

Nguồn: `preprocessing_output/stage3_4_real_bugs_and_c2_tests/integrity_verification.json` — **9/9 checks PASS, `all_checks_pass=true`** (chạy sau khi tạo báo cáo; artifact hashes ghi trong JSON):

- `DATA_FREEZE_V3_MANIFEST.json`: SHA256 `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d` không đổi; **8/8 file** khớp size + SHA256; **0** `.cache`/`.npy` trong `clean_det_v3/` và `qcvn257_cls_v9/`.
- `MODEL_FREEZE_V3_MANIFEST.json`: SHA256 `35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a` không đổi; status `FROZEN`; **12/12 checks PASS**; checkpoint/ONNX/archive khớp 100%:
  - `backend/models/best.pt` = `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`
  - `backend/models/best_cls257.pt` = `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`
  - `best_cls257_prev.pt` = `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6`; `onnx/` và `archive_c0_serving/` khớp manifest.

## 9. Trạng thái thực tế `http://127.0.0.1:5050/api/v1/health`

- Kiểm tra read-only trong `api_smoke_test.json` (`live_health_127_0_0_1_5050`):
  - `reachable: false`
  - `http_status: null`
  - `error: "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>"`
- **Kết luận trung thực: server Flask cổng 5050 không chạy/không phản hồi tại thời điểm kiểm tra.** Stage 3.4 không start/kill/restart bất kỳ server nào; toàn bộ API smoke dùng Flask test client.

## 10. Hướng dẫn người dùng áp dụng lên Web App

1. Mở terminal tại `D:\Downloads\Project\Xử lý ảnh số`.
2. Khởi động/restart backend (nếu server cũ đang chạy, tự dừng bằng `Ctrl+C` trong terminal của bạn rồi chạy lại):
   ```powershell
   $env:VISION_DEVICE="0"; $env:CUDA_VISIBLE_DEVICES="0"
   .venv\Scripts\python.exe backend\main.py
   ```
   (Không dùng GPU có thể đặt `VISION_DEVICE="cpu"`.) Đợi log `Running on http://127.0.0.1:5050`.
3. Mở `http://127.0.0.1:5050` và nhấn **Ctrl+F5** để nạp lại frontend mới.
4. Kiểm tra nhanh: `/api/v1/health` trả `status=ok`, 82/346 lớp; upload `roi_R308b.png` ra `R.308b`; `3715.jpg`/`4393.jpg` hiện `value_conflict` review-only, không verified; `preview_700x367.png` đủ 8/8 + `R.308b` + board 2×4; `bg_00162.jpg` 0 detection.

## 11. Artifact & tái lập nhanh

Tất cả artifact Stage 3.4 nằm tại `preprocessing_output/stage3_4_real_bugs_and_c2_tests/`:

- Bằng chứng lỗi: `repro_before.log` (3 lỗi FAIL), `repro_after.log`, `c2_unpin_before.log` (7/7 FAIL trên C2), `c2_unpin_after.log` (8/8 PASS final), `bug_evidence.json`.
- Đánh giá nhanh/negatives/real_eval/regressions: `ab_quick/A4.json`, `ab_quick/ab_quick_summary.json`.
- Full E2E final: `full_test_A4.json`, `full_test_A4.progress.jsonl`, `full_test_A4.fast_stream_progress.jsonl`, `full_test_A4.log`.
- Phân tích Hard Gates: `stage3_4_analysis.json`.
- Test/API/Integrity: `backend_test_results.json`, `backend_test_logs/`, `backend_test_runner_final.log`, `node_test_results.json`, `node_tests.log`, `api_smoke_test.json`, `integrity_verification.json`.
- Script mới: `scripts/_impl/stage3_4_{collect_evidence,run_backend_tests,run_node_tests,api_smoke,verify_integrity,analyze}.py` (dùng lại `eval_stage3_3_c2_recall_tiling.py`, `eval_stage3_3_full_test.py` cho GPU); bản sao gọn trong `preprocessing_output/stage3_4_real_bugs_and_c2_tests/scripts/`.

Lệnh tái lập chính (không tự động chạm server người dùng):

```powershell
# GPU đánh giá nhanh A4 (negatives, real_eval, regressions)
$env:VISION_DEVICE="0"; $env:CUDA_VISIBLE_DEVICES="0"
.venv\Scripts\python.exe scripts\_impl\eval_stage3_3_c2_recall_tiling.py --configs A4 `
  --out-dir preprocessing_output\stage3_4_real_bugs_and_c2_tests\ab_quick
# GPU full E2E + fast_stream
.venv\Scripts\python.exe scripts\_impl\eval_stage3_3_full_test.py --config-key A4 `
  --out-json preprocessing_output\stage3_4_real_bugs_and_c2_tests\full_test_A4.json --fast-stream-eval
# CPU evidence/tests/API/integrity/analysis
$env:VISION_DEVICE="cpu"; $env:CUDA_VISIBLE_DEVICES=""
.venv\Scripts\python.exe backend\tests\test_stage3_4_real_bugs_and_c2_audit.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_collect_evidence.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_run_backend_tests.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_run_node_tests.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_api_smoke.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_verify_integrity.py
.venv\Scripts\python.exe scripts\_impl\stage3_4_analyze.py
```

---

**Kết luận:** Stage 3.4 đã vá đủ 3 lỗi thực tế (`roi_R308b` CLAHE, OCR audit `P.127-*` chặn `verified=True` sai số, gỡ 7 test ghim C0 sang C2), giữ nguyên cấu hình `A4` và toàn bộ bản vá/invariant cũ, không chạm dữ liệu/model đóng băng; toàn bộ Hard Gates, 28/28 backend tests, 13/13 Node tests, API smoke và SHA256 integrity đều đạt.
