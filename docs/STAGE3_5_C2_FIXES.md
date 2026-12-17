# STAGE 3.5 — KHẮC PHỤC LỖI C2: P0 XÁC MINH TỐC ĐỘ, P1 ROI/PHÂN XỬ MÃ, P2 DANH SÁCH DUYỆT

## 1. Tóm tắt điều hành

Đợt Stage 3.5 xử lý ba nhóm yêu cầu trên phiên bản C2 đang triển khai (YOLOv8s v3 82 lớp + YOLO11s-cls v9 346 lớp), **không train lại, không thay checkpoint, không sửa dữ liệu/nhãn đã đóng băng, không khởi động/dừng server Flask**. Toàn bộ thư mục đầu ra mới nằm trong `preprocessing_output/stage3_5_c2_audit_fixes/`; báo cáo này là `docs/STAGE3_5_C2_FIXES.md`.

Kết quả chính:

- **P0 — chặn xác minh sai trị số:** 5 ca mục tiêu `3706, 3717, 3741, 3753, 3755` (ảnh hiện 60, trước đây verified `P.127-80`, score 0.99) nay đều `verified=false`, `needs_review=true`, `review_reason=value_conflict`, `value_confirmed=false`; API/UI trả tên chung `Giới hạn tốc độ · Chưa xác định trị số`, `display_code=P.127`, `value_display_state=undetermined`, vẫn giữ phiếu ứng viên và điểm nguồn trong chi tiết. Trên 36 ảnh chẩn đoán: số box `37→37` (không xóa box), verified `5→0`, `value_conflict` tới 31/37 box. Trên `val_fixed` (364 ảnh, 772 GT): TP `637→637`, sai mã `14→14`, sót `121→121`, dư `24→24`, verified TP `341→340`, verified sai `5→5`, review rate `0.4741→0.4756`; chỉ 1 box đúng bị đẩy sang review (`4580.jpg`, P.127-10, do digit đọc 40 lệch mã 10 và OCR yếu); 0 box bị xóa.
- **P1 — ROI và phân xử mã:** `preview_316x166.png` đúng `6/8→8/8` ô, `preview_700x367.png` giữ `8/8`; cả hai đều board 2×4, 8 box, `missing_cells=0`, review-only, không sinh ô giả. Ô `R.308b` và `P.139` của bản 316 được phân xử trong cùng họ bằng bằng chứng hình dạng/ký hiệu + classifier/matcher/icon; ROI đơn `R.308b`, `W.201a`, `P.138`, STOP `duong-sat` và biển sát biên `1424 P.130` được giữ nguyên. `w211a-thuc-te (2).jpg` (GT `P.106a` + `W.211a`) vẫn còn sai mã `W.211a→W.221a` (review-only) — **đã tách assertion an toàn khỏi đúng mã, đưa vào báo cáo như lỗi tồn đọng, không sửa GT**.
- **P2 — danh sách duyệt & dữ liệu:** tạo `review_v2.csv/json/html` (kèm 2 file CSV tách riêng) gồm 48 nguồn tốc độ (36 train · 5 val · 7 test) tách khỏi 21 box test khác nhãn (19 ảnh), giữ nguyên mọi dòng/ID cũ (47 dòng ID 41 + 1 dòng ID 57), không dùng dự đoán làm nhãn, bổ sung SHA nguồn thực, crop, cluster, chỉ số box, mã hiện tại, ghi chú và augmentation/output bị ảnh hưởng. Các lớp `R.308b`, `W.211a`, `P.136`, `P.138`, `R.301a/b/c/f/g/h`, `R.308a`, `W.201c/d` (và các biến thể trị số `R.306*`, `P.115*`, `P.118*`) hiện **không có crop thật nào** trong `qcvn257_cls_v9` train/val (chỉ synthetic compose), kèm kế hoạch bổ sung theo cảnh độc lập tránh rò rỉ và giữ riêng test.
- **Kiểm thử & toàn vẹn:** <!--PENDING_TESTS_SUMMARY--> chi tiết ở mục 6–8.

## 2. Bảo toàn mốc so sánh & tuân thủ

- **Checkpoint C2 xác nhận SHA256:** `backend/models/best.pt` = `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`; `backend/models/best_cls257.pt` = `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`. Không thay checkpoint/ONNX/`archive_c0_serving`.
- **Preset & thiết bị:** cùng preset upload A4 (`yolo_conf=0.35`, `yolo_iou=0.45`, `yolo_imgsz=640`, tiling/multiscale/fallback bật, CLAHE bật, `color_gate_mode=graded`, `keep_edge_clipped=true`, `fallback_require_verifier=true`, `code_override_mode=yolo_only`, `refiner_min_side=48`, `min_box_side=8`, `review_conf=0.55`, `fast_stream=false` cho đánh giá chính) và cùng thiết bị GPU `yolo=0 cls=0` cho baseline/trước/sau; CPU chỉ dùng cho unit test/API test client. Cấu hình chi tiết lưu trong `start_snapshot.json`/`end_snapshot.json`.
- **Snapshot code đầu/cuối:** `preprocessing_output/stage3_5_c2_audit_fixes/start_snapshot.json` (00:38, trước baseline) và `end_snapshot.json` (sau hoàn tất, ghi hash code/model/config đầu–cuối, danh sách file đổi hash so với đầu, hash manifest data/model và hash bằng chứng cũ). <!--PENDING_CHANGED_FILES_SUMMARY-->
- **Không chạm dữ liệu/nhãn/manifest/báo cáo cũ:** không sửa `preprocessing_output/clean_det_v3/`, `qcvn257_cls_v9/`, `DATA_FREEZE_V3_MANIFEST.json`, `backend/models/`, `MODEL_FREEZE_V3_MANIFEST.json`, `runs/`, `review.csv`/`review.html` cũ hay báo cáo Stage 3.4. Kiểm tra toàn vẹn cuối ở mục 8.
- **Không chạy test để chọn ngưỡng/thêm luật:** các thay đổi P0/P1 là quy tắc hợp đồng/bằng chứng trong cùng họ, không thêm nhánh theo tên tệp/hash/tọa độ/thứ tự ô; `val_fixed` và negatives sau thay đổi giữ nguyên metrics phát hiện (chỉ 1 box verified đúng bị hạ review do P0).
- **Không start/kill/restart server Flask:** mọi kiểm tra API dùng Flask test client; trạng thái thực `GET http://127.0.0.1:5050/api/v1/health` được ghi trung thực ở mục 7.4.

## 3. P0 — Ngăn xác minh sai trị số

### 3.1. Nguyên nhân & thay đổi

- **Nguyên nhân (bằng chứng `readback34.json`, `speed_train34.json`, `review.csv`):** với 5 ca `3706, 3717, 3741, 3753, 3755`, digit/chữ số có bằng chứng hợp lệ đọc `60` mâu thuẫn trị số model `80`; OCR trống/yếu không phân xử được nên audit rơi vào `inconclusive` nhưng nhánh xác minh vẫn giữ `verified=true`. Các ca `3715`/`4393` đã có OCR bất đồng rõ và bị `value_conflict`.
- **Sửa trong `backend/app/services/vision_engine.py` (P0 speed audit + finalize payload):**
  - Mở rộng audit tốc độ: chuẩn hóa chữ số có dấu phân cách `6.0→60` **chỉ để phát hiện mâu thuẫn** với `digit_template` (không tự lật mã neural, không tự lấy số OCR/chữ số từ một phiếu yếu); xác định `digit_evidence_valid`, `ocr_status` phân biệt rõ `not_called | budget_exhausted | error | empty | weak | confirmed | opposed`, `conflict_trigger` (`ocr_opposed | digit_template_contradicts_ocr_unresolved`), giữ đủ phiếu (classifier_value, digit_template, OCR, ocr+digit, raw/normalized, usable/accepted/reason/confidence) và lý do.
  - Khi chữ số hợp lệ mâu thuẫn trị số model và OCR không xác nhận → khóa `verified=false`, `needs_review=true`, `review_reason=value_conflict`, `value_confirmed=false`, `value_conflict=true`; **OCR confirmed vẫn giữ verified**; OCR opposed cũng thành conflict; giữ nguyên giới hạn OCR/thời lượng và `fast_stream`; không coi YOLO+classifier là hai phép đọc số độc lập (chỉ classifier_value là nguồn model, digit_template/OCR là nguồn đọc thêm).
  - `_finalize_detection_payload`: giữ khóa API cũ (`code`, `value_text`, `value_evidence`, `name_vi/name_en/action_vi`… cho tương thích ngược ở mức dữ liệu) đồng thời thêm `display_code`, `display_name_vi`, `value_display_state`, `candidate_code`, `candidate_value_text`; tên chung cho họ trị số: `Giới hạn tốc độ · Chưa xác định trị số` (P.127), `Tốc độ tối thiểu · Chưa xác định trị số` (R.306), `Giới hạn tải trọng · Chưa xác định trị số` (P.115/P.116), `Giới hạn chiều cao/chiều rộng/chiều dài · Chưa xác định trị số` (P.117/P.118/P.119); `action_vi` của box chưa xác định không nêu trị số; giá trị ứng viên chỉ nằm trong chi tiết bằng chứng.
  - Các tệp backend khác có hash đổi so với snapshot đầu trong quá trình chuẩn bị P0 (`sign_value_reader.py`, `sign_symbol_refiner.py`) được giữ nguyên theo trạng thái làm việc, không hoàn nguyên; kiểm thử hồi quy xác nhận không đổi hành vi val/negatives ngoài phạm vi mong đợi.
- **Frontend (`frontend/src/components/detectionLedger.js`, `boxOverlay.js`, `features/dashcamPage.js`, `tests/detectionLedger.test.mjs`):**
  - Thêm `displayCode`, `displayName`, `displayAction`, `isUndeterminedValue`, `valueEvidenceRows`, `referenceTemplateUrl` chặn mẫu QCVN khi giá trị chưa xác định/`value_confirmed=false`; dashboard/dashcam/overlay dùng tên chung và mã họ `P.127` thay vì số chưa xác nhận; overlay aria-label dùng `displayCode`/`displayName`; danh sách nhật ký dashcam dùng `displayCode(detection)`; giọng nói/cảnh báo chỉ phát cho `isConfirmedDetection` và đọc tên chung; phần chi tiết vẫn hiển thị mã ứng viên + trị số ứng viên + bảng phiếu nguồn. Các tệp `detectPage.js`, `appState.js`, `index.html` cũng có hash khác snapshot đầu trong working tree (không mới sửa bởi đợt P0 này; giữ nguyên thay đổi sẵn có của người dùng, không chứa logic generic trị số mới).
- **Kiểm thử P0 mới:** `backend/tests/test_stage3_5_p0_speed_contract.py` (4/4 pass) gồm:
  1. Giả lập phiếu cho đủ trạng thái `empty/weak/error/budget_exhausted/not_called/confirmed/opposed/agreement`, kiểm tra không hạ tràn lan biển tốc độ, xử lý `6.0→60`, votes đầy đủ; ca `ocr_confirmed` vẫn verified.
  2. 5 ảnh thật `3706/3717/3741/3753/3755`: không còn verified `P.127-80`, `value_conflict`, có votes + generic display + candidate fields.
  3. `3715/4393` giữ conflict; đối chứng dương asset `P.127-50/80/100`, `R.306-60`, `P.115-3t`, `P.118-3.0m` không bị conflict oan.
  4. API Flask test client debug bật/tắt: parity dữ liệu, giữ khóa cũ + khóa generic/ứng viên; 3706 generic `P.127`/tên chung, vẫn có `code=P.127-80`, `value_text=80 km/h`, candidate diagnostics.
- **Node tests:** `node --test frontend/tests/*.test.mjs` **14/14 pass** (trước 13 test; thêm test generic/conflict/evidence/legacy fallback, bảo vệ `requiresReview`/`isConfirmedDetection`/voice/alerts/template).

### 3.2. 5 ca mục tiêu (ảnh train chẩn đoán, GPU A4)

| Ảnh | Trước (baseline) | Sau (final) | Phiếu/trạng thái OCR ghi nhận |
|---|---|---|---|
| `3706.jpg` | P.127-80 verified 0.99 | P.127-80 review `value_conflict`, `value_confirmed=false`, `display_code=P.127`, tên chung `Giới hạn tốc độ · Chưa xác định trị số`, `value_display_state=undetermined` | classifier_value=80 (1.0) mâu thuẫn digit_template=60 (0.741); OCR weak (`OCR text` yếu/không đủ phân xử) |
| `3717.jpg` | P.127-80 verified 0.99 | như trên | classifier_value=80, digit_template=60 (0.865), ocr=60 conf 0.533 (không dùng usable); OCR weak |
| `3741.jpg` | P.127-80 verified 0.99 | như trên | classifier_value=80 (0.996), digit_template=60 (0.801 raw `6.0`→normalized `60`, normalized_from_separator=true, usable=false); OCR weak |
| `3753.jpg` | P.127-80 verified 0.99 | như trên | classifier_value=80, digit_template=60 (0.757 raw `6.0`→normalized `60`), ocr=60 conf 0.595; OCR weak |
| `3755.jpg` | P.127-80 verified 0.99 | như trên | classifier_value=80 (1.0), digit_template=60 (0.763); OCR weak |

Kiểm tra thêm: `3715.jpg` và `4393.jpg` giữ `value_conflict` (votes classifier_value=80/10 + OCR 60 conf 0.560/40 conf 0.664 + digit/ocr+digit); tất cả 5 ca mục tiêu + 3715/4393 đều không verified, không hiển thị số ứng viên trong tiêu đề/hành động/mẫu/overlay/giọng nói/cảnh báo (API smoke/test client và Node test xác nhận), nhưng chi tiết vẫn có candidate code/value + bảng phiếu nguồn.

### 3.3. Đủ 36 ảnh nghi vấn (diag_train_speed36)

Nguồn `review.csv` section 0 train: 35 ảnh nhãn `P.127-80` + 1 ảnh `P.127-10` (`4393.jpg`), 48 nguồn tốc độ tách ở P2. Kết quả GPU A4 trước→sau (chi tiết từng ảnh: `final_diag36.csv`, `final_analysis.json`):

- Tổng box `37→37` (không xóa box); verified `5→0`; tất cả box đều review (`review_rate 0.8649→1.0`); `value_conflict` 31/37 box; 0 box verified sai.
- 5 ca mục tiêu đều chuyển từ verified `P.127-80` sang review `value_conflict` (bảng 3.2).
- 26 box khác **đã** `value_conflict` từ baseline (giữ nguyên); 5 box còn lại đã review từ trước và không verified: `3719.jpg`→`P.118` (`classifier_disagrees`), `3736.jpg`→`P.115`, `3738.jpg`/`3778.jpg`→`P.118`, `3731.jpg`→`P.127-80` (`colour_gate_review`); `3772.jpg` có thêm box phụ `R.306-60` review `low_yolo_conf_review` (không verified).
- Sau sửa, phân bố mã trên 37 box: 31 `P.127-80`, 1 `P.127-10`, 3 `P.118`, 1 `P.115`, 1 `R.306-60` — các ca model đọc nhầm họ vẫn được giữ review, không bị ép về số mới.

Bảng 36 dòng (mã sau sửa · V=verified/R=review · lý do · VC=value_conflict):

| Ảnh | Nhãn nguồn | Sau sửa |
|---|---|---|
| 3705.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3706.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3707.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3712.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3715.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3717.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3719.jpg | P.127-80 | P.118 · R · classifier_disagrees · VC=False |
| 3720.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3721.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3723.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3725.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3728.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3730.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3731.jpg | P.127-80 | P.127-80 · R · colour_gate_review · VC=False |
| 3733.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3736.jpg | P.127-80 | P.115 · R · classifier_disagrees · VC=False |
| 3737.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3738.jpg | P.127-80 | P.118 · R · classifier_disagrees · VC=False |
| 3741.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3743.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3747.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3748.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3751.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3753.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3754.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3755.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3762.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3763.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3764.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3767.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3770.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3771.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3772.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True; thêm R.306-60 · R · low_yolo_conf_review · VC=False |
| 3775.jpg | P.127-80 | P.127-80 · R · value_conflict · VC=True |
| 3778.jpg | P.127-80 | P.118 · R · classifier_disagrees · VC=False |
| 4393.jpg | P.127-10 | P.127-10 · R · value_conflict · VC=True |

### 3.4. Đối chứng dương (giữ verified đúng, không tạo conflict oan)

Trên **val_fixed ảnh thật** (GT gốc, cùng GPU A4, baseline→final):

| Mã GT | GT | Khớp/TP trước→sau | Sai mã | Sót | Verified TP trước→sau | Verified sai |
|---|---:|---:|---:|---:|---:|---:|
| P.127-10 | 16 | 14→14 (TP 14) | 0→0 | 2→2 | 1→0 (chỉ `4580.jpg` bị hạ review do digit 40 vs mã 10, OCR yếu) | 0→0 |
| P.127-40 | 26 | 18→18 (TP 18) | 0→0 | 8→8 | 6→6 | 0→0 |
| P.127-50 | 21 | 18→18 (TP 17, wrong 1) | 1→1 | 3→3 | 8→8 | 0→0 |
| P.127-60 | 35 | 30→30 (TP 30) | 0→0 | 5→5 | 4→4 | 0→0 |
| P.127-80 | 18 | 16→16 (TP 16) | 0→0 | 2→2 | 6→6 | 0→0 |
| P.127-100 | 10 | 10→10 (TP 10) | 0→0 | 0→0 | 10→10 | 0→0 |
| P.127-120 | 10 | 10→10 (TP 10) | 0→0 | 0→0 | 10→10 | 0→0 |

Đối chứng biển dễ nhầm trên fixture asset (`p0_controls`, synthetic single-sign, baseline→final giống nhau về mã): `R.306-60` verified `60 km/h`; `P.115-3t` verified `3t`; `P.118-3.0m` verified `3,0m`; `P.115-10t` đúng mã `10t` review `classifier_disagrees` (không conflict). Không ca nào bị conflict oan. Lưu ý: 3 fixture asset tốc độ `p0_speed_40/60/120` bị model đọc sai từ baseline (asset synthetic không dùng làm đối chứng dương; đối chứng dương tốc độ dùng GT thật ở bảng trên). (Test P0 còn kiểm trực tiếp engine với asset `P.127-50/80/100`, `R.306-60`, `P.115-3t`, `P.118-3.0m` đều không conflict.)

### 3.5. Kiểm soát ca đúng bị review, box bị xóa, OCR, độ trễ

- **Ca đúng bị đẩy sang review:** trên toàn bộ các set có GT (`val_fixed`, `real_eval_labelled`) chỉ **1** box verified đúng bị hạ: `val_fixed/4580.jpg` (`P.127-10`, digit đọc 40 mâu thuẫn, OCR weak `4C`/không phân xử) → review `value_conflict`; 0 ca ở `real_eval_labelled`; các ca verified sai khác không tăng (`verified_wrong` val 5→5, real 0→0). Trên 36 ảnh chẩn đoán (không dùng làm GT), 5 verified sai mục tiêu bị hạ, không hạ verified đúng nào khác.
- **Box bị xóa:** `det` giữ nguyên trên mọi set (diag `37→37`, val `675→675`, `p0_controls 11→11`, `p1_confusable 19→19`, `p1_fixtures 105→105`, real_labelled `7→7`, real_unlabelled `76→76`, negatives100 `2→2`, negatives_extra50 `0→0`) → **0 box bị xóa**.
- **OCR calls:** diag `36→36`; val_fixed `139→136` (0.382→0.374/ảnh); negatives100 `18→18`; negatives_extra50 `7→7`; real_unlabelled `21→20`; `real_eval_labelled 0→0`; p0_controls `4→4`. Giới hạn ngân sách OCR/fast_stream được giữ nguyên; test mocked xác nhận `budget_exhausted`/`not_called` không gọi OCR và không hạ tràn lan.
- **Độ trễ (ms/ảnh, GPU A4, đơn luồng, baseline→final):** val_fixed `607.57→464.79`; diag `770.91→595.69`; negatives100 `549.42→487.35`; negatives_extra50 `386.79→579.36`; real_unlabelled `451.59→912.78`; real_labelled `335.09→636.17`; p0_controls `592.02→273.94`; p1_fixtures `941.51→407.62`; p1_confusable `482.21→236.64`. Thời gian GPU dao động đáng kể giữa các lần chạy (p0_all cùng code P0 chạy val 502.39 ms/ảnh, final 464.79 ms/ảnh; real_unlabelled 916.94 vs 912.78 ms/ảnh) nên **không có khác biệt thuật toán làm chậm đáng kể**; các phép kiểm tra thêm chỉ thao tác trên kết quả audit/vote đã có. Full test fast_stream được đo riêng ở mục 6.
- **Hợp đồng API cũ:** test P0 + API smoke xác nhận response vẫn có `code`, `value_text`, `value_evidence`, `verified`, `needs_review`, `confidence`, `name_vi`, v.v.; bên gọi cũ đọc được; bên mới dùng `display_code`/`display_name_vi`/`value_display_state`/`candidate_*` để không phát số chưa xác nhận.

## 4. P1 — Cắt ROI & phân xử mã

### 4.1. Thay đổi mã & nguyên tắc phân xử

Trong `backend/app/services/vision_engine.py`, chỉ mở rộng các nhánh phân xử **trong cùng họ** dựa trên bằng chứng cấu trúc/ký hiệu + classifier/matcher/icon, không so điểm thô khác thang đo, không hạ cổng face 0.60 chung, không tắt global fallback/CLAHE/color gate:

1. **Họ mũi tên xanh `R.301*/R.308*`:** `blue_disc_family_consensus` yêu cầu `face.shape=blue_disc`, `face.symbol ∈ {R.308a,R.308b,R.301f}`, classifier/yolo/code thuộc `{R.301d,R.301e,R.301f,R.308a,R.308b}` và symbol cấu trúc bằng classifier top-1 **hoặc** có trong top-5 classifier (score≥0.02). Khi đó dùng `face.symbol` (ví dụ ô 316: YOLO `R.301d` 0.7002, classifier `R.301f` 0.9435, face `R.308b` → chọn `R.308b`), không mở cho toàn bộ vocab và không đổi trường hợp face không khớp.
2. **Họ mũi tên cấm `P.136/P.138/P.139` khi matcher đã đổi mã:** `matcher_symbol_consensus` yêu cầu `face.symbol` trong 3 mã, `face.shape=red_ring`, matcher best đúng symbol, score matcher ≥0.55 & ≥score của cùng symbol, symbol nằm top-2 classifier (score≥0.30), `cls_score≥0.35`, `cls_margin>0`. Áp dụng cho ô P.139 nhỏ khi classifier top-1 bị `P.106a`/khác lấn, matcher + face cùng `P.139`.
3. **Chặn icon_verifier họ người đi bộ/vehicle đổi nhãn họ mũi tên:** `strong_arrow_consensus` giữ ngưỡng cũ; bổ sung `small_arrow_consensus` yêu cầu `face.symbol ∈ {P.136,P.138,P.139}`, `face.shape=red_ring`, classifier top-1 đúng symbol **hoặc** code hiện tại đúng symbol & symbol trong top-2 classifier (score≥0.30), `cls_score≥0.35`, `cls_margin>0`, matcher best đúng symbol score≥max(0.50, icon score). Ô 316 P.139 có classifier 0.4214 margin 0.0589, matcher P.139 0.717, face P.139, icon_verifier P.112 0.465 margin 0.132 → giữ `P.139`, không bị đổi `P.112`.
- **Không tạo ô giả:** logic board chỉ đánh dấu/cảnh báo `missing_cells` như cũ, không sinh detection cho ô trống; `preview_*_missing_cell` vẫn 7 box đúng, `missing_cells=1`.
- **Kiểm thử P1 mới:** `backend/tests/test_stage3_5_p1_roi_arbitration.py` gồm 5 test: preview 316/700 đúng 8/8 board 2×4 review-only; bằng chứng phân xử 316 (R.308b từ face/blue-disc family consensus, P.139 không bị icon P.112 ghi đè); ROI R.308b/W.201a/P.138 + biên P.130; w211a safety invariants; **w211a GT code accuracy known residual** (fail chủ ý: GT W.211a chưa nhận, hiện `W.221a`, xem 4.4). Kết quả 4/5 pass, 1 fail tồn đọng ghi rõ.
- **Cập nhật test cũ:** `backend/tests/test_v7_regressions.py` nâng preview 316 lên kiểm đúng 8/8 mã như 700 (bỏ nới lỏng C2); `backend/tests/test_icon_regression.py` và `backend/tests/test_fix_02_multiscale_and_verifier.py` tách assertion an toàn w211a (P.106a verified, các box khác review-only, không đổi GT, không chấp nhận W.221a là đúng mã) khỏi đánh giá đúng mã GT `W.211a`.

### 4.2. `preview_316x166.png`, `preview_700x367.png` và biến thể

Đo đúng từng mã theo ô (trước = `p0_all_summary.json` sau P0 trước P1; sau = `final_summary.json`):

| Fixture | Trước (đúng ô / pass) | Sau (đúng ô / pass) | Ghi chú |
|---|---|---|---|
| `preview_316_original` | 6/8 FAIL (`R.301d`, `P.112` thay vì `R.308b`, `P.139`) | **8/8 PASS** | 8 box, board 2×4 missing 0, review-only, mã [`W.201a,R.303,W.208,R.122,W.210,P.106a,P.139,R.308b`] |
| `preview_700_original` | 8/8 PASS | **8/8 PASS** | 8 box, board 2×4 missing 0, review-only |
| `roi_R308b`, `roi_W201a`, `roi_P138` | 3/3 PASS | 3/3 PASS | đơn box đúng mã |
| `constructed_316_original`, `constructed_700_original` | 8/8 PASS | 8/8 PASS | bảng dựng từ asset |
| `constructed_700_shuffled` | 8/8 PASS | 8/8 PASS | bảng dựng đổi thứ tự ô (asset) |
| `preview_316_missing_cell` | 6/7 FAIL (`P.112`) | **7/7 PASS** | `missing_cells=1`, không sinh ô R.308b giả |
| `preview_700_missing_cell` | 7/7 PASS | 7/7 PASS | `missing_cells=1`, không sinh ô giả |
| `preview_316_jpeg60` | 4/8 FAIL (6 box; `0:3 P.102`, `1:0 W.233`; thiếu R.308b/R.303) | 4/8 FAIL (giữ nguyên) | **tồn đọng**: nén JPEG q60 cực nhỏ làm board grid không kích hoạt nhánh fallback R.308b (cls 0.5565/face R.308b bị reject `fallback_category_with_yolo`); R.122 bị `P.102` matcher; không hạ ngưỡng toàn cục vì val/neg không ủng hộ |
| `preview_700_jpeg60` | 6/8 FAIL (`R.301d`,`P.112`) | **8/8 PASS** | |
| `preview_316_bg_gray` | 7/8 FAIL (`R.301d`) | **8/8 PASS** | nền xám khác |
| `preview_700_bg_blue` | 7/8 FAIL (`R.301d`) | **8/8 PASS** | nền xanh khác |
| `preview_316_shuffled` | 6/8 FAIL (7 box, thiếu `0:0`) | 7/8 (7 box) | Fixture đổi ô bằng cắt tile từ screenshot gốc: ô `P.139` nằm sát mép phải ảnh nên khi đổi vào góc bị cắt mất một phần (lỗi tạo fixture, không phải ca thật); box còn lại `R.308b` đã đúng thay `R.301d`; báo cáo không che |
| `preview_700_shuffled` | 5/8 FAIL (7 box, thiếu `0:0`, `W.233`) | 6/8 (7 box) | Tương tự: `P.139` bị cắt khi dời tile; `R.308b` đã đúng; `W.201a`→`W.233` review-only trên tile bị cắt |
| `edge_1424_P130` | PASS có `P.130` | PASS có `P.130` | biển sát biên giữ |

- **Bằng chứng 316:** ô `R.308b`: YOLO `R.301d` 0.7002, classifier `R.301f` 0.9435, face symbol `R.308b`, top-2 classifier có `R.308b` 0.053 → phân xử trong họ mũi tên xanh sang `R.308b`. Ô `P.139`: classifier `P.139` 0.4214 margin 0.0589, matcher `P.139` 0.717, face symbol `P.139`, icon_verifier `P.112` 0.465 margin 0.132 → `small_arrow_consensus` chặn ghi đè icon; test P1 kiểm decision chain không có event icon_verifier `to=P.112`.
- **Lưu ý fixture shuffle:** `preview_*_shuffled` được tạo bằng cắt theo lưới đều trên ảnh chụp UI có bo góc và biển `P.139` sát mép; phép cắt tile làm đứt biển khi đổi vị trí. Bảng dựng đổi thứ tự từ asset (`constructed_700_shuffled`) đạt 8/8; các fixture gốc 316/700 và biến thể nền/JPEG/missing đạt mục tiêu. Không dùng kết quả 2 fixture lỗi cắt để che lỗi 316 gốc (đã 8/8).

### 4.3. Các cặp đối chứng dễ nhầm (asset single-sign và ROI)

- **21 ca `p1_confusable_controls`:** đúng mã 13/21 trước và 13/21 sau (không hồi quy). Đúng: `R.301d`, `R.301f`, `R.301g` (review), `R.308a`, `R.308b`, `P.136`, `P.138`, `P.139`, `R.122`, `W.201a`, `W.201b`, `W.203a`, `W.203b`. Sai/không thấy đều là các lớp **không có crop thật trong train/val cls_v9** (chỉ synthetic compose): `R.301a`→`R.301d` review `classifier_disagrees`; `R.301b` không detection; `R.301c`→`DP.135`; `R.301e`→`R.301d`; `R.301h`→`R.301d`; `W.201c` không detection; `W.201d`→`W.220`; `W.203c`→`W.233` — tất cả review-only, không verified sai. Ghi nhận là giới hạn phủ lớp của model hiện tại, không sửa luật theo fixture.
- **Ba ROI đơn** `R.308b`, `W.201a`, `P.138` đều 1 box đúng mã sau sửa; **STOP đường sắt** `duong-sat.jpg` R.122 verified; **biển sát biên** 1424 P.130 giữ; các cặp `P.136/P.138/P.139`, `R.301d/e/f` + `R.308a/b`, `W.201a/b` + `W.203a/b` đều qua đối chứng asset/ROI; các lớp `R.301a/b/c/h`, `W.201c/d`, `W.203c` còn tồn đọng do thiếu dữ liệu thật (mục 5).

### 4.4. `w211a-thuc-te (2).jpg` (GT `P.106a` + `W.211a`)

- Kết quả final: `P.106a` verified 0.99 + `W.221a` review-only 0.559 `classifier_disagrees`. GT là `W.211a` (giao đường sắt không rào chắn) → **sai mã `W.211a→W.221a` ngay cả khi review**.
- Đã tách assertion an toàn trong `test_icon_regression.py` và `test_fix_02_multiscale_and_verifier.py` (chỉ khẳng định `P.106a` verified + các box khác review-only, không chấp nhận `W.221a` là đúng GT; in rõ mã thực tế); test mới `test_w211a_gt_code_accuracy_known_residual` giữ kỳ vọng đúng `W.211a` và fail chủ ý 1/5 test P1 để không che lỗi. Không đổi GT thành `W.221a`.
- Trong `real_eval_labelled` (6 ảnh GT, 7 box): metrics giữ `TP=5`, sai mã `1` (`W.211a>W.221a`), sót `1`, dư `1` (box `R.303` của ảnh `Road_sign...` lệch vị trí GT so với khung ảnh — pre-existing; `verified_spurious=1` nên verified precision 0.8333), verified TP 5/7, verified sai 0, review rate 0.1429; 5 ảnh đơn còn lại đều verified đúng (`P.125`, `W.202b`, `W.245a`, `R.122`, `R.303` nội dung đúng mã).
- Nguyên nhân tồn đọng: `W.211a` không có crop thật trong cls_v9 train/val (0 real, chỉ 130 synthetic train + 6 synthetic val), nên classifier đọc tam giác cảnh báo giống sang `W.221a`; chưa có bằng chứng val/âm đủ để thêm luật hình học riêng, và không được sửa nhãn/ghép ca test thành luật. Ghi rõ là lỗi còn lại cần dữ liệu thật/bổ sung crop (mục 5).

### 4.5. Thống kê biển nhỏ theo nhóm kích thước (val_fixed, debug A4, GPU 0/0)

Nguồn: `small_bins_debug_summary.json` (chạy debug trên đúng 364 ảnh/772 GT val_fixed, cùng preset A4; GT/proposal khớp IoU≥0.5; số `loại` là số entry bị reject khớp GT, nên NMS gồm fallback trùng box YOLO; màu = 0 reject trên GT-khớp, shape/classifier 1/1 ở ≥30; context/other ngoài 4 nhóm chính).

| Nhóm (min side GT) | GT | Proposal thô khớp GT (YOLO) | Fallback khớp GT | Có proposal thô khớp | Loại kích thước (`box_too_small`) | NMS/overlap | Màu | Classifier | Shape | Mã cuối khớp | TP | Sai mã | Sót | Verified TP | Verified sai | Box khớp bị review |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <8 px | 72 | 40 | 0 | 40 | 40 | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 56 | 0 | 0 | 16 |
| 8–<12 px | 120 | 106 | 0 | 106 | 2 | 0 | 0 | 0 | 0 | 103 | 103 | 0 | 17 | 0 | 0 | 103 |
| 12–<20 px | 162 | 158 | 1 | 158 | 0 | 1 | 0 | 0 | 0 | 150 | 150 | 0 | 12 | 10 | 0 | 140 |
| 20–<30 px | 123 | 121 | 27 | 121 | 0 | 27 | 0 | 0 | 0 | 108 | 105 | 3 | 15 | 98 | 1 | 9 |
| ≥30 px | 295 | 288 | 137 | 288 | 0 | 141 | 0 | 1 | 1 | 274 | 263 | 11 | 21 | 232 | 4 | 38 |
| **Tổng** | **772** | **713** | **165** | **713** | **42** | **169** | **0** | **1** | **1** | **651** | **637** | **14** | **121** | **340** | **5** | **306** |

Đối chiếu: `final_matched_gt=651`, `TP=637`, `wrong=14`, `missed=121` trùng khớp hoàn toàn `final_summary.json` val_fixed; `verified_tp=340`, `verified_wrong=5` trùng khớp. Nhóm `<8` bị loại kích thước 40 box (`box_too_small`), không có box nào được verified; nhóm `8–<12` bị loại kích thước 2, còn lại chủ yếu review/không verified. Stage 3.5 **không đổi ngưỡng lọc kích thước/NMS/màu/classifier** toàn cục; các thay đổi P1 chỉ phân xử mã trong cùng họ nên phân bố trên giữ nguyên và val/negatives ủng hộ việc giữ nguyên (không có verified sai mới).

## 5. P2 — Dữ liệu: danh sách duyệt v2, crop thật còn thiếu & kế hoạch bổ sung

### 5.1. Đầu vào & đầu ra mới

- Đọc `preprocessing_output/codex_audit_20261217/review.csv` (69 dòng: section 0 = 48 nguồn tốc độ gồm 36 train + 5 val + 7 test; section 1 = 21 box test khác nhãn thuộc 19 ảnh; ID cũ 47 dòng `41` + 1 dòng `57`; 48 dòng có crop path, tất cả `pending`) và `review.html` (workbench cũ 48 ảnh/21 box, chưa có checkbox duyệt). Không sửa 2 file cũ.
- Tạo mới trong `preprocessing_output/stage3_5_c2_audit_fixes/`:
  - `review_v2.csv/.json/.html`: **danh sách duyệt phiên bản mới** đủ 69 dòng/box, HTML chia 2 mục rõ ràng (A. 48 nguồn tốc độ; B. 21 box test khác nhãn), ảnh nguồn + crop, không có nút tự duyệt.
  - `review_v2_speed_sources.csv` (48 dòng) và `review_v2_test_mismatch_boxes.csv` (21 dòng): tách riêng hoàn toàn.
  - `p2_crop_coverage.json`: thống kê crop thật/synthetic/augmentation theo lớp từ `qcvn257_cls_v9/_crop_provenance.jsonl` + `_build_manifest.json`.
  - `p2_supplement_plan.json`: kế hoạch bổ sung theo cảnh độc lập, chống rò rỉ, giữ riêng test.
- Mỗi dòng `review_v2` có: `group` (`speed_source`/`test_label_mismatch_box`), `split`, tên file, `source_path`, `source_sha256` (từ review gốc) + `source_sha256_actual` (hash file `clean_det_v3` thực, **69/69 khớp**), `cluster`, `box_index` (`gt_index`), `current_code` (mã/nhãn hiện tại, không đổi), `old_id`, `old_prediction_reference_only` (chỉ tham khảo, **không dùng làm nhãn**), `note`, `crop` + `crop_exists`, `affected_augmentations` (`cls_v9_outputs_total`, `by_kind`, `by_code`, `old80_link_outputs_total`, ghi chú train/val kế thừa nhãn nguồn, test không có output cls_v9), `box_norm_xywh`, `review_status=pending`, `gt_was_modified=false`, `prediction_used_as_label=false`.
- **Tách nhóm:** 48 nguồn tốc độ: 36 train + 5 val + 7 test; mã hiện tại 47 `P.127-80` + 1 `P.127-10` (`4393.jpg`); ID cũ 41 (47 dòng) + 57 (1 dòng) được giữ riêng từng dòng, **không gộp/xóa toàn bộ ID 41**. 21 box test khác nhãn: 100% split `test`, 19 ảnh, mã hiện tại 7 `W.202b`, 7 `P.123b`, 3 `P.117`, 2 `W.201a`, 1 `P.131b`, 1 `P.130`; không có crop/không nằm trong manifest cls_v9 train/val (giữ kín test).
- **Ảnh hưởng augmentation (48 nguồn tốc độ):** 30/48 nguồn (25 train + 5 val) có output trong `qcvn257_cls_v9` provenance: 85 output gồm 26 `real`, 40 `augmented_weak_small`, 11 `augmented_degrade`, 8 `background`; 26 nguồn có crop thật tồn tại (25 train + 5 val? tổng 26 dòng speed có crop tồn tại), 18 nguồn train không có output v9 (trong đó 3 ca mục tiêu `3706/3717/3741` không nằm trong v9 provenance; `3753/3755` mỗi ca 3 output real/weak_small). Theo `classifier.json.old80_links` (chỉ nguồn ID 41): 29 nguồn → 83 output (25 real, 40 weak_small, 10 degrade, 8 background); chênh lệch so với provenance-index là `4393.jpg` (ID 57, P.127-10) có 1 real + 1 degrade ngoài old80_links. 7 nguồn test tốc độ không có output cls_v9.

### 5.2. Crop thật còn thiếu cho R.308b, W.211a và lớp dễ nhầm

Từ `p2_crop_coverage.json` (train_real / val_real là crop thật `kind=real`, không tính synthetic compose/augmentation; clusters là số cluster của crop thật):

| Lớp | Train real | Val real | Cluster thật train/val | Synthetic train/val | Augment degrade train | Augment weak_small train | Kết luận |
|---|---:|---:|---:|---:|---:|---:|---|
| **R.308b** | **0** | **0** | 0 / 0 | 130 / 6 | 0 | 0 | **Thiếu hoàn toàn crop thật** (chỉ synthetic compose) |
| **W.211a** | **0** | **0** | 0 / 0 | 130 / 6 | 0 | 0 | **Thiếu hoàn toàn crop thật** (chỉ synthetic compose) |
| P.136 | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| P.138 | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| P.139 | 53 | 14 | 34 / 5 | 25 / 6 | 30 | 0 | Có thật nhưng ít; đã sửa phân xử icon |
| R.301a | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.301b | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.301c | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.301d | 40 | 10 | 8 / 2 | 25 / 6 | 22 | 0 | Có thật, ít cluster |
| R.301e | 44 | 6 | 13 / 2 | 25 / 6 | 30 | 0 | Có thật, ít cluster val |
| R.301f | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.301g | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.301h | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| R.308a | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| W.201a | 150 | 47 | 64 / 12 | 40 / 6 | 90 | 300 | Có thật tốt |
| W.201b | 150 | 34 | 52 / 10 | 70 / 6 | 89 | 0 | Có thật tốt |
| W.201c | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| W.201d | 0 | 0 | 0 / 0 | 130 / 6 | 0 | 0 | Thiếu hoàn toàn crop thật |
| W.203a | 100 | 19 | 48 / 9 | 25 / 6 | 47 | 0 | Có thật tốt |
| W.203b | 73 | 12 | 18 / 4 | 25 / 6 | 42 | 0 | Có thật khá |
| W.203c | 115 | 27 | 53 / 9 | 25 / 6 | 54 | 0 | Có thật tốt (nhưng asset đơn vẫn nhầm W.233) |

- Ngoài bảng trên: `R.122` chỉ synthetic compose (130 train/6 val) trong cls_v9; các biến thể trị số `R.306*` (gồm `R.306-60`), `P.115*` (gồm `P.115-3t`), `P.118*` (gồm `P.118-3.0m`) cũng chỉ synthetic compose 130 train/6 val mỗi lớp, không có crop thật. `classes_missing_data.train_no_real_crop` của manifest cls_v9 có 268 lớp; val_no_real_crop 268 lớp (chỉ synthetic compose/synthetic khác).
- Các lớp `R.308b`, `W.211a` và 13 lớp nhóm `<zero-real>` ở trên là gốc của lỗi P1 còn lại (`w211a`→W.221a; asset `R.301a/b/c/e/h`, `W.201c/d`, `W.203c`); cần dữ liệu thật, không thể sửa bền bằng luật theo fixture.

### 5.3. Đề xuất kế hoạch bổ sung (trong `p2_supplement_plan.json`)

- **Chính sách:** không sửa GT/CSV cũ; mọi quyết định duyệt ghi danh sách mới; không dùng prediction làm nhãn; không gộp/xóa ID 41; chia split theo SHA ảnh nguồn + cluster nội dung (cùng cảnh/augmentation chỉ vào một split); giữ kín test; không chọn ngưỡng từ test.
- **Giai đoạn A — duyệt người 48 nguồn tốc độ:** mở `review_v2.html`/CSV, duyệt từng dòng trong 36 train + 5 val + 7 test ở độ phân giải gốc; chọn `confirm GT` / `cần kiểm tra box` / `cách ly nguồn` (ghi file quyết định mới, không sửa review cũ). Với 30 nguồn có output cls_v9, liệt kê đủ output/augmentation bị ảnh hưởng trước khi rebuild; không train trên nguồn bị cách ly. 7 nguồn test tốc độ và toàn bộ 21 box test khác nhãn giữ kín, không đưa vào train/val. Không áp prediction cũ làm nhãn; nếu xác nhận nhãn sai phải có người duyệt ghi rõ.
- **Giai đoạn B — duyệt 21 box test khác nhãn (19 ảnh):** kiểm tra 7 `W.202b`, 7 `P.123b`, 3 `P.117`, 2 `W.201a`, 1 `P.131b`, 1 `P.130`; nếu phát hiện GT test sai, ghi **test erratum riêng** (file mới), không sửa âm thầm test và không dùng để tinh chỉnh ngưỡng; giữ nguyên artifact test gốc.
- **Giai đoạn C — thu crop thật cho lớp thiếu/ít:** mỗi lớp zero-real (`R.308b`, `W.211a`, `P.136`, `P.138`, `R.301a/b/c/f/g/h`, `R.308a`, `W.201c/d`, và các lớp giá trị `R.306*`, `P.115*`, `P.118*`) thu tối thiểu ~30 cảnh độc lập/lớp (≥10 cluster khác nhau; đa dạng ánh sáng, góc, khoảng cách, kích thước nhỏ, điều kiện nén/che khuất; có crop gốc chưa augment + mask). Với lớp đã có thật nhưng ít cluster (`R.301d` 8 cluster train/2 val, `R.301e` 13/2, `P.139` 34/5) bổ sung cảnh mới từ cluster chưa có, không nhân bản cảnh cũ. Tách train/val theo nhóm SHA/cluster mới; giữ test riêng; không trộn ảnh test/21 box vào train. Chỉ sau khi có crop thật + val độc lập mới cân nhắc train lại/đánh giá model mới (ngoài phạm vi Stage 3.5 — **không train trong đợt này**).

## 6. Bàn giao: so sánh trước/sau trên cùng tập & full test

### 6.1. Các tập cố định (baseline → final, GPU A4, cùng thiết bị 0/0)

Nguồn: `baseline_summary.json` → `final_summary.json` (`p0_all_summary.json` là mốc giữa sau P0 trước P1; các metrics phát hiện của p0_all trùng final). Diag = 36 ảnh train chẩn đoán (nhãn nguồn không dùng làm GT); val_fixed = 364 ảnh/772 GT; real_labelled = 6 ảnh/7 GT; real_unlabelled = 15 ảnh chưa GT; negatives100/extra50 là ảnh âm.

| Tập | Ảnh | Det trước→sau | Verified trước→sau | Review rate trước→sau | OCR calls trước→sau | ms/ảnh trước→sau | GT metrics trước→sau |
|---|---:|---:|---:|---:|---:|---:|---|
| `diag_train_speed36` (train chẩn đoán) | 36 | 37→37 | 5→0 | 0.8649→1.0000 | 36→36 | 770.91→595.69 | Không chấm GT (nhãn nghi vấn); 37 box đều review, 31 value_conflict |
| `val_fixed` (val cố định) | 364 | 675→675 | 355→354 | 0.4741→0.4756 | 139→136 | 607.57→464.79 | GT 772; TP 637→637; wrong 14→14; missed 121→121; spurious 24→24; recall 0.8251→0.8251; precision 0.9437→0.9437; vTP 341→340; vWrong 5→5; vPrecision 0.9606→0.9605; vRecall 0.4417→0.4404 |
| `real_eval_labelled` (ảnh thật có GT) | 6 | 7→7 | 6→6 | 0.1429→0.1429 | 0→0 | 335.09→636.17 | GT 7; TP 5→5; wrong 1→1 (W.211a>W.221a); missed 1→1; spurious 1→1; recall 0.7143; precision 0.7143; vTP 5→5; vWrong 0→0; vPrecision 0.8333; vRecall 0.7143 |
| `real_eval_unlabelled` (ảnh thật chưa GT) | 15 | 76→76 | 35→35 | 0.5395→0.5395 | 21→20 | 451.59→912.78 | Không có GT; ghi det/verified/review |
| `negatives100` (âm khó) | 100 | 2→2 | 1→1 | 0.5000→0.5000 | 18→18 | 549.42→487.35 | 2 det là `bg_00012 R.415a` verified (ngoại lệ thật đã biết) + `bg_00028 R.122` review `classifier_disagrees`; 0 verified FP mới |
| `negatives_extra50` (âm bổ sung) | 50 | 0→0 | 0→0 | 0.0→0.0 | 7→7 | 386.79→579.36 | 0 det, 0 verified |
| `p0_controls` (asset) | 11 | 11→11 | 7→7 | 0.3636→0.3636 | 4→4 | 592.02→273.94 | 8/11 code khớp asset (3 asset tốc độ baseline đọc sai); không conflict mới |
| `p1_confusable_controls` (asset) | 21 | 19→19 | 11→11 | 0.4211→0.4211 | 0→0 | 482.21→236.64 | 13/21 code khớp trước/sau (8 lớp zero-real còn thiếu) |
| `p1_fixtures` (bảng/ROI/biến thể) | 17 | 105→105 | 3→3 | 0.9714→0.9714 | 0→0 | 941.51→407.62 | 14/17 PASS sau sửa (trước 9/17); chi tiết 4.2 |

Ghi chú độ trễ: các lần chạy GPU dao động theo tình trạng máy (cùng code P0: val p0_all 502.39 ms/ảnh vs final 464.79 ms/ảnh); không có bằng chứng tăng chi phí thuật toán; fast_stream/full test ở 6.2. Không có box nào bị xóa; chỉ 1 box verified đúng ở val bị hạ review (4580 P.127-10) và 5 verified sai ở diag bị chặn.

### 6.2. Full test held-out `clean_det_v3/test` (1.560 ảnh, sign-only 2.753 GT, match IoU=0.5)

<!--PENDING_FULL_TEST-->

## 7. Kiểm thử Backend / Frontend / API

### 7.1. Backend CPU tests

<!--PENDING_BACKEND_TESTS-->

### 7.2. Node frontend tests

`node --test frontend/tests/*.test.mjs`: **14/14 pass, 0 fail** (`node_test_results.json`, `node_tests.log`). Trước Stage 3.5 là 13/13; thêm test P0 generic/conflict/evidence/legacy và template/voice guard trong `detectionLedger.test.mjs`.

### 7.3. API smoke qua Flask test client (không start/kill server)

<!--PENDING_API_SMOKE-->

### 7.4. Trạng thái thực `GET http://127.0.0.1:5050/api/v1/health`

<!--PENDING_LIVE_HEALTH-->

## 8. Kiểm tra toàn vẹn hash model & dữ liệu cuối

Nguồn: `preprocessing_output/stage3_5_c2_audit_fixes/integrity_verification.json`, `end_snapshot.json`, `start_snapshot.json`. **9/9 check PASS** (`all_checks_pass=true`):

- **DATA_FREEZE_V3:** SHA256 manifest `preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json` = `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d` (đúng expected, không đổi); 8/8 file trong manifest khớp cả SHA256 và kích thước; `clean_det_v3/` và `qcvn257_cls_v9/` có **0** file `.cache`/`.npy`; quét toàn bộ `preprocessing_output/`, `backend/`, `frontend/`, `scripts/`, `dataset/`: **0 file `.cache`/`.npy` mới tạo/ghi đổi từ mốc start_snapshot** (14 file cache cũ từ 10–15/12/2026 có sẵn trước Stage 3.5 được ghi nhận riêng, không do đợt này tạo).
- **MODEL_FREEZE_V3:** SHA256 manifest `preprocessing_output/stage3_1_model_freeze_onnx/MODEL_FREEZE_V3_MANIFEST.json` = `35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a` (đúng expected, không đổi), status `FROZEN`, 12/12 check pass; checkpoint triển khai khớp tuyệt đối SHA256:
  - `backend/models/best.pt`: `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`
  - `backend/models/best_cls257.pt`: `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`
  - `backend/models/best_cls257_prev.pt`: `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6`
  - ONNX files khớp `MODEL_FREEZE_V3_MANIFEST` (stage = backend_models); `archive_c0_serving` khớp manifest; `best.pt`/`best_cls257.pt`/`metrics.json` không đổi hash so với `start_snapshot.json`.
- **Mốc code đầu/cuối:** `start_snapshot.json` (gồm `a4_params`, hash 22 tệp code/model/config) và `end_snapshot.json` (cùng khóa + `changed_vs_start`, hash script/test mới, hash checkpoint/manifest, hash bằng chứng cũ `review.csv`, `review.html`, `stage3_4.../full_test_A4.json`, `docs/AUDIT_C2_2026-12-17.md`, `docs/STAGE3_4_REAL_BUGS_AND_C2_TESTS.md`). 9 tệp code có hash khác snapshot đầu: `backend/app/services/vision_engine.py`, `sign_value_reader.py`, `sign_symbol_refiner.py`, `frontend/src/components/detectionLedger.js`, `boxOverlay.js`, `frontend/src/features/dashcamPage.js`, `detectPage.js`, `frontend/src/core/appState.js`, `frontend/index.html`; không có model/dữ liệu/manifest nào đổi.

## 9. Thay đổi tệp & artifact

### 9.1. Mã/kiểm thử/cấu hình đã thay đổi trong Stage 3.5

- `backend/app/services/vision_engine.py`: P0 speed value audit đầy đủ trạng thái OCR/phiếu/mâu thuẫn + generic display/candidate payload; P1 phân xử trong họ `R.301*/R.308*`, `P.136/P.138/P.139`, chặn icon_verifier họ khác; giữ nguyên các bản vá Stage 3.3/3.4.
- `frontend/src/components/detectionLedger.js`: helper `displayCode/displayName/displayAction/isUndeterminedValue/valueEvidenceRows`, chặn template khi giá trị chưa xác định, hiển thị bảng ứng viên/phiếu trong chi tiết, giữ generic name/status.
- `frontend/src/components/boxOverlay.js`, `frontend/src/features/dashcamPage.js`: dùng `displayCode`/`displayName` cho overlay/log/alert/voice; voice/alert chỉ cho confirmed; chi tiết evidence không nêu số chưa xác nhận.
- `frontend/tests/detectionLedger.test.mjs`: thêm test P0 generic/conflict/evidence/legacy fallback.
- `backend/tests/test_stage3_5_p0_speed_contract.py` (mới): mocked audit statuses/votes + 5 ảnh thật + 3715/4393 + asset positives + API debug on/off/legacy.
- `backend/tests/test_stage3_5_p1_roi_arbitration.py` (mới): preview 316/700 8/8, decision evidence, ROI/edge, w211a safety + known residual.
- `backend/tests/test_icon_regression.py`, `backend/tests/test_v7_regressions.py`, `backend/tests/test_fix_02_multiscale_and_verifier.py`: tách assertion an ninh w211a khỏi đúng mã; strict 8/8 cả 316 và 700.
- Các tệp có hash khác snapshot đầu cần ghi nhận trung thực: `backend/app/services/sign_value_reader.py`, `backend/app/services/sign_symbol_refiner.py`, `frontend/src/features/detectPage.js`, `frontend/src/core/appState.js`, `frontend/index.html` (thay đổi sẵn có/chuẩn bị P0 trong working tree; không hoàn nguyên; kiểm thử chuỗi đầy đủ xác nhận tương thích; `end_snapshot.json` ghi đủ before/after hash). Cùng 9 tệp đổi hash so với start_snapshot gồm 4 tệp đã nêu ở 3.1 + 5 tệp này; không có tệp model/dữ liệu/manifest nào đổi.
- Scripts mới: `scripts/_impl/stage3_5_core.py`, `stage3_5_prepare_baseline.py`, `stage3_5_run_eval.py`, `stage3_5_analyze.py`, `stage3_5_small_bins.py`, `stage3_5_p2_review.py`, `stage3_5_run_backend_tests.py`, `stage3_5_run_node_tests.py`, `stage3_5_verify_integrity.py`, `stage3_5_api_smoke.py`.
- Báo cáo mới: `docs/STAGE3_5_C2_FIXES.md`.

### 9.2. Artifact trong `preprocessing_output/stage3_5_c2_audit_fixes/`

`sets_manifest.json`, `start_snapshot.json`, `end_snapshot.json`, `fixtures/`, `baseline_predictions.jsonl`, `baseline_summary.json`, `baseline_run.log`, `p0_all_predictions.jsonl`, `p0_all_summary.json`, `p0_all_run.log`, `p0_all_analysis.json`, `p0_all_diag36.csv`, `final_predictions.jsonl`, `final_summary.json`, `final_run.log`, `final_analysis.json`, `final_diag36.csv`, `small_bins_debug_summary.json`, `small_bins_run.log`, `review_v2.*`, `p2_crop_coverage.json`, `p2_supplement_plan.json`, `backend_test_results.json`, `backend_test_logs/`, `node_test_results.json`, `node_tests.log`, `api_smoke_test.json`, `integrity_verification.json`, `full_test_A4.json` + log/progress (nếu có).

### 9.3. Tái lập nhanh

```powershell
# GPU: baseline đã lưu, đánh giá lại fixed sets bằng tag final (cùng A4, device 0)
$env:VISION_DEVICE='0'; $env:CUDA_VISIBLE_DEVICES='0'
.venv\Scripts\python.exe scripts\_impl\stage3_5_run_eval.py --tag final --sets all
.venv\Scripts\python.exe scripts\_impl\stage3_5_small_bins.py
.venv\Scripts\python.exe scripts\_impl\eval_stage3_3_full_test.py --config-key A4 --out-json preprocessing_output\stage3_5_c2_audit_fixes\full_test_A4.json --tag stage3_5_final --fast-stream-eval
# CPU: phân tích/P2/tests/API/integrity
.venv\Scripts\python.exe scripts\_impl\stage3_5_analyze.py --tag final
.venv\Scripts\python.exe scripts\_impl\stage3_5_p2_review.py
.venv\Scripts\python.exe scripts\_impl\stage3_5_run_backend_tests.py
.venv\Scripts\python.exe scripts\_impl\stage3_5_run_node_tests.py
.venv\Scripts\python.exe scripts\_impl\stage3_5_api_smoke.py
.venv\Scripts\python.exe scripts\_impl\stage3_5_verify_integrity.py
```

## 10. Phần chưa thử / tồn đọng & kết luận trung thực

- **Chưa thử:** server Flask đang chạy thật (không start/kill; chỉ test client + ghi trạng thái health), trình duyệt/UI E2E thủ công, camera/dashcam thời gian thực, GPU khác/model fallback CPU so với GPU (tests CPU riêng), nén ảnh/video ngoài các fixture, train lại model (bị cấm trong đợt này).
- **Tồn đọng đã biết:** (1) `w211a-thuc-te (2).jpg` vẫn sai mã `W.211a→W.221a` review-only và test P1 residual fail chủ ý 1/5; (2) các lớp zero-real `R.308b`, `W.211a`, `P.136`, `P.138`, `R.301a/b/c/f/g/h`, `R.308a`, `W.201c/d`, các biến thể `R.306*/P.115*/P.118*` và `R.122` cls_v9 chỉ synthetic compose → asset đơn `R.301a/b/c/e/h`, `W.201c/d`, `W.203c` vẫn sai/không detect (review-only); (3) `preview_316_jpeg60` còn 4/8 ô đúng (6 box) do nén q60 + ngưỡng board grid hiện tại; không hạ ngưỡng toàn cục vì val/neg không ủng hộ; (4) `preview_316_shuffled`/`preview_700_shuffled` là fixture cắt tile làm đứt biển `P.139` sát mép nên chưa 8/8 (bảng dựng shuffled từ asset đạt 8/8); (5) `val_fixed/4580.jpg` P.127-10 đúng bị hạ review (1 ca đánh đổi P0); (6) `Road_sign...` R.303 box lệch GT vị trí (pre-existing, verified_spurious 1); (7) backend test P1 có 1 test residual fail chủ ý (không phải test bị che).
- **Kết luận:** P0 đã chặn xác minh sai ở cả 5 ca mục tiêu và giữ đối chứng dương/val/negatives ổn định (chỉ 1 ca đúng bị hạ review, 0 box xóa); P1 đạt 8/8 cho cả `preview_316x166` và `preview_700x367` (board 2×4, review-only, không ô giả), giữ ROI/STOP/edge, nhưng còn tồn đọng dữ liệu/mã nêu trên; P2 đã tạo danh sách duyệt v2 tách nhóm, không sửa GT, và chỉ rõ lớp crop thật còn thiếu cùng kế hoạch bổ sung. Không tuyên bố hết lỗi chỉ vì test pass; các giới hạn chưa thử được liệt kê rõ.
