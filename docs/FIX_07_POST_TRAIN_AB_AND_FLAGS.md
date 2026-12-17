# Fix 07 — Kiểm chứng GPU từng cờ tiền/hậu xử lý và A/B detector sạch

Ngày: 16/12/2026. Artifact: `preprocessing_output/fix_07_post_train_ab/`.
Thực hiện tuần tự Phần A → B → C → D. Không train lại, không sửa/xóa ảnh hay nhãn nguồn, không
dùng `official82/test` để chọn cờ/ngưỡng, không tự restart server `127.0.0.1:5050`, không ghi đè
`backend/models/` (4 checkpoint được kiểm SHA256 cuối phiên, không đổi).

## 0. Tiền điều kiện

- `precondition.json`: không có tiến trình Python/train đang chạy; GPU RTX 2050 rảnh (`nvidia-smi`
  2 MiB dùng / 3964 MiB trống, 0% util; chỉ Steam idle không chiếm compute); `runs/vn_traffic_yolov8s_clean_v2/results.csv`
  hoàn tất epoch 70/70, không OOM/crash.
- `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt` tồn tại, SHA256
  `1ee5d923dfff6e08bf00791bbd19c8237d5ff1752e2cb6e11dafaaa4493b30ff` — khác bản staging cũ
  `8752a0752c4e34d7c6bbf3279350ed72060233a82dd5714c22782f89a2dd33bd`.
- GET `http://127.0.0.1:5050/api/v1/health` tại mốc kiểm tra: **không kết nối được** (connection refused,
  không có HTTP 200) → server không được báo là đang chạy; Fix 07 không restart/start server.
- Mọi so sánh A/B đều qua `scripts/_impl/fix06_compare_eval.py` với `--allow-param-diff` hoặc
  `--allow-context-diff` khai báo rõ (xem file `compare_*.json`).

## Phần A — Vá code tiền/hậu xử lý + rerun đủ test CPU

### A1. `touches_content_edge` theo `content_bbox`

- `backend/app/services/vision_engine.py`: thêm `_touches_content_edge()` (dòng 1120), tính
  `touches_canvas_edge` và `touches_content_edge` cho cả proposal YOLO (dòng ~3856) và fallback
  (dòng ~4316); `touches_edge` hiệu lực = canvas-edge **hoặc** content-edge khi
  `detect_letterbox_content().applied` là true. `content_bbox` và `letterbox_applied` được truyền vào
  `_run_yolo_detections` / `_run_fallback_detections` (dòng 6416–6445). Hệ tọa độ canvas gốc giữ nguyên,
  không crop/shift ảnh; debug ghi `touches_edge`, `touches_canvas_edge`, `touches_content_edge`, `content_bbox`.
- Test đỏ trước sửa: `backend/tests/test_fix_07_post_train_ab.py` — `repro_before.log` 3/3 FAIL (thiếu
  `touches_content_edge`/helper). Sau sửa: `repro_after.log` 3/3 PASS:
  - `1424.jpg` proposal `[295,140,349,164]` (`content_bbox=[0,140,640,500]`): `touches_content_edge=True`,
    `touches_edge=True`, `source_bbox_raw=[295.0,140.0,...]`.
  - Đối chứng ảnh không viền `clean_det_v2/val/3612.jpg`: `applied=False`, `content_bbox=[0,0,640,640]`,
    mọi proposal `touches_content_edge=False`.
  - Đối chứng ảnh đêm thật `clean_det_v2/val/3226.jpg` (mean gray 34, không viền nhân tạo):
    `applied=False`, `content_bbox=[0,0,640,640]`; helper không tạo touch giả khi `letterbox_applied=False`.

### A2. Thứ tự ưu tiên `relative_classifier_crop` > `small_raw_pad`

- Thêm `_raw_classifier_crop_mode()` (`vision_engine.py` dòng 1149): trả
  `relative_classifier_crop` nếu cờ relative bật (kể cả khi `small_raw_pad=True`), `small_raw_pad` chỉ
  khi relative tắt và `9 <= source_min_side < 32`, còn lại `exact_only`; proposal bị loại sớm ghi
  `not_reached`. Debug mỗi proposal có `raw_classifier_crop_mode` và `raw_classifier_padding.mode`.
- `_analyze_crop` không còn ghi đè metadata padding chi tiết bằng mode chung; test
  `test_raw_classifier_crop_priority_mode` bật cả 2 cờ trên 1424, monkeypatch xác nhận helper
  `_relative_padded_raw_crop` **không được gọi**, mode là `relative_classifier_crop` /
  `relative_12pct_per_dim_min1`.

### A3. Test CPU trước Phần B

- Toàn bộ `backend/tests/test_*.py` (24 file, gồm `test_fix_07_post_train_ab.py`): **24/24 PASS**,
  tổng 256,52s (`partA_backend_tests.json`, log từng file `test_logs/`).
- Node: `node --test frontend\tests\*.test.mjs`: **12/12 PASS** (0,32s, `partA_node_tests.log`).

## Phần B — Baseline GPU và A/B từng cờ (serving models, GPU 0)

Serving: `backend/models/best.pt` (`a57ea692…94ec`) + `backend/models/best_cls257.pt` v7 (`09b5bd8d…90e6`).
Mọi so sánh qua `fix06_compare_eval.py --allow-param-diff <flag>` đều `ok=true`.

### B0 — Baseline cả 5 cờ mặc định TẮT

- `val685_b0_baseline.json` (`metrics_val685_b0.json`):
  - **all-GT** (GT 2090): det 1503, matched 1467, **TP 1463**, **wrong 4**, missed 623, spurious 36,
    precision **0,9734**, detection recall 0,7019, classification acc 0,9973, E2E recall **0,7000**.
  - **sign-only** (bỏ ID54/55 sau ghép, GT 1985): det 1502, matched 1466, **TP 1463**, **wrong 3**,
    missed 519, spurious 36, precision **0,9740**, detection recall 0,7385, E2E recall **0,7370**.
  - **verified**: det 624, matched 619, TP 618, wrong 1, spurious 5, **verified_errors 6**,
    verified precision **0,9904**; 0 detection có confidence 0,0; val685 có 0 GT `IE.*`.
  - Latency 685 ảnh: mean **480,56 ms**, p50 **364,4 ms**, p95 **1236,38 ms**.
- `acceptance_b0.json` (`metrics_acceptance_b0.json`): **OVERALL PASS 7/7**; constructed_board 8/8 cả
  2 kích thước; user_screenshot_rois PASS (preview 8/8 board, ROI đúng); real_eval_6 PASS (TP 6, wrong 0,
  missed 1, spurious 2; verified TP 6); official82_focus_6 PASS 8/8; gate_recognition_ab_6 PASS;
  negatives100 **0 ảnh có det / 0 det / 0 verified**; debug_parity 5/5 equal. Wall p50 292,55 ms / p95 864,29 ms;
  fast_stream median 108,2 ms (1 det P.125) vs full 286,6 ms.

### B1–B4 — Bảng kết quả từng cờ một (so trực tiếp B0)

| Cờ | val685 all-GT TP / wrong / spurious / precision / E2E | val685 sign-only TP / wrong / precision / E2E | Verified TP/det, errors, precision | Acceptance | Cổng cứng | Quyết định |
|---|---|---|---|---|---|---|
| **B0** baseline | 1463 / 4 / 36 / 0,9734 / 0,7000 | 1463 / 3 / 0,9740 / 0,7370 | 618/624, 6, 0,9904 | PASS 7/7; neg 0/0; real 6/0 | — | — |
| **B1** `green_guide_require_cls=true` | 1463 / 4 / 36 / 0,9734 / 0,7000 (không đổi) | 1463 / 3 / 0,9740 / 0,7370 | 618/624, 6, 0,9904 | PASS 7/7; neg 0/0; real 6/0 | **PASS** | **BẬT mặc định** |
| **B2** `concordant_review_gate=true` | 1466 / 4 / 36 / 0,9734 / 0,7014 | 1466 / 3 / 0,9741 / 0,7385 | 618/624, 6, 0,9904 | **FAIL 6/7**; negatives100 **1 ảnh/1 det / 0 verified: `bg_00012.jpg`→R.415a** | **FAIL** (`acceptance_overall_pass`, `negatives100_strict_zero`) | **TẮT** |
| **B3** `relative_classifier_crop=true` | 1537 / 4 / 51 / 0,9655 / 0,7354 | 1537 / 3 / 0,9661 / 0,7743 | 615/621, 6, 0,9903 | PASS 7/7; neg 0/0; real 6/0 | **FAIL** (precision giảm 0,79 pp > 0,35 pp ở cả 2 bảng; verified TP 618→615) | **TẮT** |
| **B4** `letterbox_trim=true` | 1489 / **5** / 44 / 0,9681 / 0,7124 | 1489 / **4** / 0,9688 / 0,7501 | 620/629, **9**, **0,9857** | PASS 7/7; neg 0/0; real 6/0 | **FAIL** (wrong tăng; precision giảm 0,53 pp; verified_errors 6→9; verified precision 0,9904→0,9857) | **TẮT** |

- Chi tiết B1: latency val685 mean 465,0 ms / p50 349,0 / p95 1185,1 (dao động GPU); acceptance PASS 7/7,
  negatives100 0/0, real_eval_6 TP6/wrong0, debug parity PASS; fast_stream 117,7 vs full 288,3 ms.
  val685 và acceptance không có GT `IE.*` (0 GT) nên điều kiện “không mất TP IE.* thật” thỏa mãn trivially;
  bằng chứng bảo toàn IE thật nằm ở helper test Fix06 (`_green_guide_classifier_supported`) và việc v8
  negatives100 về 0/0 (mục C1); cần bổ sung ca IE thật vào vòng xác nhận sau.
- Chi tiết B2: latency mean 562,91 / p50 351,9 / p95 1442,48; `bg_00012.jpg` sinh 1 detection `R.415a`
  (review, verified=0) đủ làm FAIL strict-zero.
- Chi tiết B3: TP +74, missed 623→549, nhưng precision 0,9734→0,9655 (all-GT) và 0,9740→0,9661 (sign-only)
  = giảm 0,79 pp; latency mean 437,37 / p50 344,5 / p95 1079,32; acceptance vẫn PASS. Không đủ cổng precision.
- Chi tiết B4: TP +26 nhưng wrong all-GT 4→5, sign-only 3→4; verified wrong 1 + spurious 8 = 9 lỗi
  (thêm 3 verified spurious); latency mean 448,23 / p50 334,3 / p95 1187,12; acceptance PASS nhưng fail cổng val.
- **Tổ hợp cờ:** chỉ **1/4 cờ** đạt đủ cổng cứng (B1), ít hơn điều kiện ≥2 nên **không chạy lượt tổ hợp**
  (đúng prompt); không có xung đột tương tác cần kiểm.
- **Mặc định cuối Phần B** (`vision_engine.py` dòng 61–69, `fix06_eval_context.py` dòng 82;
  `partB_decisions.json`): `green_guide_require_cls=True`; `relative_classifier_crop=False`;
  `concordant_review_gate=False`; `letterbox_trim=False`; `small_raw_pad=False`.
  Test Fix06 cập nhật kỳ vọng mặc định mới (dòng 150, 253).

## Phần C — A/B detector công bằng trên cùng code & cờ chốt

Staging tạm (chỉ copy, không sửa `backend/models/`): `staging_manifest.json`
- `S_serving`: `best.pt` (`a57ea692…`) + v7 (`09b5bd8d…`).
- `S_det_clean_v7`: `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt` (`1ee5d923…`) + v7 (`09b5bd8d…`).
- `S_serving_v8`: `best.pt` (`a57ea692…`) + v8 (`1148b703…`).

### C1. Kiểm tra lại v8 với `green_guide_require_cls=true`

`v8_acceptance_green_guide.json` / `v8_recheck_summary.json` (context validate `ok=true`):
- **negatives100: PASS 0 ảnh có det / 0 det / 0 verified** (cờ green đã diệt bug 7 IE.451 của v8).
- **real_eval_6: vẫn FAIL** — TP 5, wrong 1, missed 1, spurious 3; verified TP 4, spurious 1.
  `bienbao-1-1493093381.jpg`: GT `W.245a` → `W.246a` (conf 0.704, review `classifier_weak_support`) +
  spurious `I.408` `[225,306,242,322]` (review); overall **FAIL 6/7**.
- Theo prompt: **dừng đánh giá v8 tại đây**, kết luận chưa dùng v8, giữ v7 cho mọi bước C2 (không chạy
  clean-val cho v8).

### C2 Bộ 1 — `clean_det_v2/val` (1.526 ảnh), `--save-detections`

Context compare `compare_detector_clean_val.json` `ok=true`, `--allow-context-diff detector_sha256`
(chỉ khác detector hash; classifier/code/manifest/params giống hệt). Minh bạch rò rỉ: `best.pt` từng thấy
**1.223/1.526** ảnh clean val; `clean_v2` chưa từng thấy ảnh nào (**0 SHA256 / 0 dHash ≤ 6**).

**Bảng chính (all-GT, sign-only, verified)**

| Bảng | Chỉ số | `S_serving` (best.pt+v7) | `S_det_clean_v7` (clean_v2+v7) | Δ |
|---|---|---:|---:|---:|
| all-GT (GT 2429) | det / matched / missed / spurious | 1953 / 1879 / 550 / 74 | 2070 / 1991 / 438 / 79 | +117 / +112 / −112 / +5 |
| all-GT | **TP** / **wrong** | 1824 / 55 | **1902** / **89** | **+78 / +34** |
| all-GT | precision / E2E recall / class acc | 0,9339 / 0,7509 / 0,9707 | 0,9188 / 0,7830 / 0,9553 | −1,51 pp / +3,21 pp / −1,54 pp |
| sign-only (GT 2282) | det / matched / missed / spurious | 1953 / 1879 / 403 / 74 | 2070 / 1991 / 291 / 79 | +117 / +112 / −112 / +5 |
| sign-only | **TP** / **wrong** | 1824 / 55 | **1902** / **89** | **+78 / +34** |
| sign-only | precision / E2E recall / detection recall | 0,9339 / 0,7993 / 0,8234 | 0,9188 / 0,8335 / 0,8725 | −1,51 pp / +3,42 pp / +4,91 pp |
| verified all-GT | det / matched / TP / wrong / spurious | 1370 / 1347 / 1321 / 26 / 23 | 1401 / 1387 / 1362 / 25 / 14 | +31 / +40 / +41 / −1 / −9 |
| verified | precision / errors (wrong+spurious) | 0,9642 / **49** | 0,9722 / **39** | +0,80 pp / −10 |
| verified sign-only | TP / wrong / spurious / E2E recall | 1321 / 26 / 23 / 0,5789 | 1362 / 25 / 14 / 0,5968 | +41 / −1 / −9 / +1,79 pp |

Cả hai detector có `zero_confidence_detections=0`; latency clean val: serving mean 424,11 ms / p50 334,35 /
p95 1081,10; clean_v2 mean 412,92 / p50 319,60 / p95 1073,03 (khác biệt chủ yếu dao động thiết bị, không
tuyên bố tăng tốc thuật toán).

**4 nhóm kích thước — all-GT (matched / TP / wrong / missed) và sign-only (matched / TP / wrong / missed)**

| Kích thước | serving all-GT | clean_v2 all-GT | serving sign-only | clean_v2 sign-only |
|---|---|---|---|---|
| `<12` px (GT all 345 / sign 298) | 106 / 106 / 0 / 239 | **139 / 139 / 0 / 206** | 106 / 106 / 0 / 192 | **139 / 139 / 0 / 159** |
| `12-<20` px (GT all 360 / sign 305) | 273 / 272 / 1 / 87 | 276 / 275 / 1 / 84 | 273 / 272 / 1 / 32 | 276 / 275 / 1 / 29 |
| `20-<30` px (GT all 281 / sign 271) | 255 / 252 / 3 / 26 | 251 / 246 / 5 / 30 | 255 / 252 / 3 / 16 | 251 / 246 / 5 / 20 |
| `>=30` px (GT all 1443 / sign 1408) | 1245 / 1194 / 51 / 198 | 1325 / **1242** / **83** / 118 | 1245 / 1194 / 51 / 163 | 1325 / 1242 / **83** / 83 |

Clean_v2 cải thiện rõ nhóm `<12 px` (+33 TP, −33 missed) nhưng tăng wrong ở nhóm `>=30 px` (51→83).

**Nhóm biển định hướng (sign-only, 10 mã; GT 209)**

| Mã | GT | serving matched/TP/wrong/missed, E2E | clean_v2 matched/TP/wrong/missed, E2E |
|---|---:|---|---|
| P.123a | 20 | 18/18/0/2, 0,9000 | 19/19/0/1, **0,9500** |
| P.123b | 58 | 39/39/0/19, 0,6724 | 47/47/0/11, **0,8103** |
| P.124c | 1 | 1/0/1/0, 0,0000 | 1/0/1/0, 0,0000 |
| P.124d | 1 | 1/1/0/0, 1,0000 | 1/1/0/0, 1,0000 |
| W.201a | 60 | 53/49/4/7, 0,8167 | 55/55/0/5, **0,9167** |
| W.201b | 21 | 12/12/0/9, 0,5714 | 15/**8**/**7**/6, **0,3810** |
| W.202a | 0 | 0/0/0/0 | 0/0/0/0 |
| W.202b | 47 | 39/38/1/8, 0,8085 | 43/38/**5**/4, 0,8085 |
| P.138 | 0 | 0/0/0/0 | 0/0/0/0 |
| P.139 | 1 | 1/1/0/0, 1,0000 | 1/1/0/0, 1,0000 |
| **Tổng nhóm** | **209** | 164/158/6/45, **0,7560** | 182/169/13/27, **0,8086** |

Tắt `fliplr=0.5` giúp recall P.123b/W.201a/P.123a nhưng **làm xấu rõ W.201b** (classification acc 1,0→0,5333,
TP 12→8, wrong 0→7) và tăng wrong W.202b (1→5) dù cùng TP 38 — cần bổ sung dữ liệu/kiểm tra nhãn hướng.

**Tập con sạch hoàn toàn ngoài cụm nguồn cũ (`holdout_subsets.json`, đối chiếu `leakage_audit.json`)**

| Tập con | Detector | all-GT TP/wrong/missed/spurious, precision, E2E | sign-only TP/wrong, precision, E2E | verified TP/det, errors, precision |
|---|---|---|---|---|
| 103 ảnh (138 box, 32/82 lớp; sign GT 113) | serving | 73/9/56/8, 0,8111, 0,5290 | 73/9, 0,8111, 0,6460 | 44/48, 3+1=4, 0,9167 |
| 103 ảnh | clean_v2 | **90**/10/38/3, **0,8738**, **0,6522** | **90**/10, **0,8738**, **0,7965** | **56**/59, 3+0=3, **0,9492** |
| 85 ảnh (109 box, 26/82 lớp; sign GT 85) | serving | 50/9/50/7, 0,7576, 0,4587 | 50/9, 0,7576, 0,5882 | 32/36, 3+1=4, 0,8889 |
| 85 ảnh | clean_v2 | **67**/10/32/3, **0,8375**, **0,6147** | **67**/10, **0,8375**, **0,7882** | **44**/47, 3+0=3, **0,9362** |

Lưu ý: hai tập con chỉ phủ **32/26 lớp** (không đại diện đủ lớp), không dùng để tuyên bố độc lập toàn diện.

**Điểm lỗi đáng chú ý trên clean val (by-class)**
- Clean_v2 tăng TP mạnh ở họ tốc độ: P.127-120 +21 TP (missed 22→0), P.127-100 +11, P.127-70 +11,
  P.127-50 +9 (wrong −4), P.127-80 +9 (wrong +7); P.123b +8; P.130 +4; W.201a +6 (wrong −4).
- Clean_v2 tăng wrong nhiều nhất: **W.224 +9 wrong** (TP +1), P.127-80 +7, **W.201b +7** (TP −4),
  P.128 +5 (TP −3), W.205a +5 (TP −5), W.202b +4, W.203c +3 (TP −14), và mất TP DP.135 −11 (missed +11).

### C2 Bộ 2 — Acceptance (7/7 nhóm + fast_stream)

`compare_detector_acceptance.json` `ok=true` (`--allow-context-diff detector_sha256`).

| Nhóm | S_serving | S_det_clean_v7 |
|---|---|---|
| constructed_board | PASS 8/8 cả 316×166 & 700×367 | PASS 8/8 cả 2 |
| user_screenshot_rois | **PASS** preview 8/8 board, ROI đúng | **FAIL** preview_316: 5 box/5 đúng nhưng **board=None**; preview_700: 4 box/4 đúng, board=None; 3 ROI đơn PASS |
| real_eval_6 | **PASS**: det 8, TP 6, wrong 0, missed 1, spurious 2; verified TP 6/7 | **FAIL**: det 6, TP 4, wrong 1, missed 2, spurious 1; verified TP 4/5, spurious 1. Lỗi: `w211a-thuc-te (2).jpg` ra `W.205a` (wrong 1, missed 1); `Da_Lat` trượt GT R.303 (missed 1, detection R.303 unmatched) |
| official82_focus_6 | PASS 8/8 | PASS 8/8 |
| gate_recognition_ab_6 | PASS (`P.115-3t/P.110a/P.104/P.112/P.107/P.117`) | PASS (6/6) |
| negatives100 strict-zero | **PASS 0 ảnh/0 det/0 verified** | **FAIL 2 ảnh/2 det/1 verified**: `bg_00012.jpg`→**R.415a verified**; `bg_00377.jpg`→P.124a review |
| debug_parity | PASS 5/5 equal | PASS 5/5 equal |
| fast_stream | full 284,9 ms (P.125, 1 det) / fast 104,8 ms | full **1387,1 ms** (0 det, no_sign) / fast 94,3 ms (0 det) |
| Kết quả chung | **OVERALL PASS 7/7** | **OVERALL FAIL 4/7** |

Latency acceptance `result_meta.wall_ms`: serving mean 444,57 / p50 339,15 / p95 998,53 ms; clean_v2
mean 454,30 / p50 246,20 / p95 1807,10 ms (đuôi p95 và full frame xấu hơn rõ).

### C2 Bộ 3 — 50 ảnh âm bổ sung độc lập (chạy 1 lần sau khi chốt cờ)

`extra50_serving.json` / `extra50_det_clean_v7.json`, compare `compare_detector_extra50.json` `ok=true`
(`--allow-context-diff detector_sha256 --allow-context-diff split`; split chỉ khác tag
`extra_negative_50_serving` vs `extra_negative_50_det_clean_v7`; bản compare đầu bị chặn bởi khác tag được
lưu `compare_detector_extra50_initial_split_mismatch.json` trước khi khai báo allow rõ ràng).

| Detector | images | missing | images_with_detections | detections | verified | zero_detection_images |
|---|---:|---:|---:|---:|---:|---:|
| S_serving | 50 | 0 | **0** | **0** | **0** | 50 |
| S_det_clean_v7 | 50 | 0 | **0** | **0** | **0** | 50 |

Không dùng kết quả này để chỉnh lại cờ (đã chốt ở Phần B).

### C2 Bộ 4 — Đối chiếu val685 cho clean_v2 (tùy chọn)

**Không chạy** (đúng tùy chọn, vì val685 không công bằng để xếp hạng hai detector):
- `best.pt` từng thấy **539/685** ảnh `official82/val` trùng nguồn train cũ (cả ảnh và nhãn, theo
  `official82_legacy` trong leakage audit).
- Clean_v2 có **506** ảnh nguồn `official82/val` nằm trong clean train mới (manifest Fix04), nên val685
  cũng không phải thước đo độc lập cho clean_v2.
- Kết luận xếp hạng chỉ dựa clean val + tập con sạch 103/85 + acceptance/negatives/extra50.

## Phần D — Chốt kiểm thử cuối, checkpoint/health và báo cáo quyết định

### D1. Test cuối sau khi chốt cờ mặc định

- Toàn bộ `backend/tests/test_*.py` (24 file, gồm `test_fix_07_post_train_ab.py`, `test_fix_06_current_audit.py`
  đã cập nhật default `green_guide_require_cls=True`): **24/24 PASS**, tổng **195,82s**
  (`partD_backend_tests.json`, log từng file `partD_test_logs/`).
- Node `node --test frontend\tests\*.test.mjs`: **12/12 PASS** (0,21s, `partD_node_tests.log`).

### D2. SHA256 checkpoint cuối (`checkpoint_sha256_final.json`)

| Checkpoint | SHA256 | Trạng thái |
|---|---|---|
| `backend/models/best.pt` | `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` | không đổi |
| `backend/models/best_cls257.pt` | `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` | không đổi |
| `backend/models/best_cls257_prev.pt` | `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6` | không đổi |
| `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt` | `1ee5d923dfff6e08bf00791bbd19c8237d5ff1752e2cb6e11dafaaa4493b30ff` | không đổi |

### D3. Health server 5050 (`health_check_final.json`)

GET `http://127.0.0.1:5050/api/v1/health`: **không kết nối được** — `URLError [WinError 10061] connection
refused`, không có HTTP 200. **Server không được báo là đang chạy**; Fix07 không restart/không start server.

### D4. Khuyến nghị thay detector

**KHUYẾN NGHỊ: CHƯA NÊN thay `backend/models/best.pt` bằng `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt`.**

Lý do chính (dựa bằng chứng cùng code, cùng cờ default cuối):
1. **Acceptance FAIL 4/7** so với serving PASS 7/7: vỡ nhận dạng bảng trên ảnh chụp màn hình
   (`preview_316x166` 5/8 box, `preview_700x367` 4/8 box, board=None; dù constructed_board pass), vỡ
   `real_eval_6` (TP 6→4, wrong 0→1 do `w211a` ra `W.205a` thay vì `W.211a`, thêm missed ở Đà Lạt),
   và **negatives100 có 1 verified FP** (`bg_00012.jpg`→R.415a verified) + 1 review (`bg_00377.jpg`→P.124a),
   không đạt strict-zero. Fast_stream full frame cũng tệ hơn (0 det, 1387 ms vs P.125 1 det, 285 ms).
2. **Clean val 1.526 ảnh:** clean_v2 tăng TP +78 và E2E recall (+3,21 pp all-GT; +3,42 pp sign-only) nhưng
   **wrong tăng 55→89 (+34)**, precision giảm 0,9339→0,9188 (−1,51 pp), classification acc giảm
   0,9707→0,9553; nổi bật W.224 +9 wrong, W.201b +7 wrong (TP −4), P.127-80 +7, P.128 +5/W.205a +5,
   W.202b +4, W.203c +3 (TP −14), DP.135 missed +11. Tập hướng tổng E2E tăng nhưng W.201b xấu rõ.
3. **Điểm tích cực nhưng chưa đủ:** clean_v2 cải thiện trên tập sạch 103/85 ảnh (TP 73→90 và 50→67,
   precision/verified tốt hơn), verified errors 49→39, extra50 0/0 cả hai, focus6/gate/debug parity giữ;
   đây là ứng viên tiềm năng sau khi sửa lỗi bảng/screenshot, verified FP negatives và các lớp wrong.
4. `v8` vẫn fail `real_eval_6` (W.245a→W.246a+I.408) dù green fix làm negatives100 về 0/0 → tiếp tục **không
   dùng v8** cho mọi bước.

**Lệnh deploy thủ công (KHÔNG chạy trong Fix07 — chỉ để người dùng tự quyết định sau khi chấp nhận rủi ro):**

```powershell
# SAO LƯU trước, không ghi đè trực tiếp không backup
Copy-Item backend\models\best.pt backend\models\best.pt.bak_before_clean_v2 -Force
Copy-Item runs\vn_traffic_yolov8s_clean_v2\weights\best.pt backend\models\best.pt -Force
# Cập nhật thủ công backend/models/metrics.json (bắt buộc để metrics provenance khớp hash mới):
#  - model.sha256 = "1EE5D923DFFF6E08BF00791BBD19C8237D5FF1752E2CB6E11DAFAAA4493B30FF"
#  - evaluation.dataset = "preprocessing_output/clean_det_v2/val"; images=1526; labels=1526; gt_boxes=2429;
#    precision=0.872; recall=0.808; map50=0.871; map50_95=0.732 (từ train_det_v2_resume3.log);
#    source/log ghi rõ clean_v2 val; note rõ đây là detector-only val, KHÔNG phải E2E upload;
#    giữ classifier.sha256 hiện tại 09B5BD8D...90E6; sau đó chạy lại acceptance + upload pipeline trước khi mở dịch vụ.
#  - Không tự sửa metrics.json bằng script trong Fix07; giữ lịch sử trong metrics.json như hiện tại.
```

### D5. Bước tiếp theo cho vòng classifier v9 / dữ liệu

1. Duyệt thủ công `preprocessing_output/fix_06/20261216_current_audit/review_queue/review_queue_fix06.csv`
   (12 ca yêu cầu gồm 0241/0602/1121/Đà Lạt/0388–0395 + 89 nhóm xung đột nhãn) trước khi sửa nhãn/train;
   duyệt riêng ID31/37/11 và không tự lấy prediction làm GT.
2. Thu thập thêm ảnh/crop thật cho **268 mã classifier chỉ có mẫu tổng hợp**, lớp hiếm detector (ID77/11/58/59/31/61...)
   và các lớp sai nhiều ở clean val: W.224, W.201b, W.202b, P.127-80/120/100/70/50, P.128, W.205a, W.203c, DP.135;
   bổ sung hard negatives `bg_00012.jpg`, `bg_00377.jpg`, bảng chụp màn hình (preview 316/700), ảnh lớn/biển nhỏ.
3. Giữ `fliplr=0` cho detector; kiểm tra lại nhãn hướng trái/phải và thêm ca W.201b/W.202b trước khi train v9;
   chỉ train v9 sau khi chốt mapping ID31/37, rồi chạy lại đúng bộ cổng Fix07 (acceptance strict-zero,
   val685, clean val 1526, subset 103/85, negatives_extra50) trước khi xét deploy.

## 6. File sửa chính và artifact

- `backend/app/services/vision_engine.py`: dòng 61–69 (default cờ chốt), 1120–1180 (`_touches_content_edge`,
  `_raw_classifier_crop_mode`), ~3856/4316 (`touches_content_edge` proposal), ~3924/4387
  (`raw_classifier_crop_mode` + ưu tiên relative), ~1510 (giữ metadata padding chi tiết), 6416–6445
  (truyền `content_bbox`/`letterbox_applied`).
- `backend/tests/test_fix_07_post_train_ab.py` (mới: test đỏ trước/sửa + đối chứng 3612/3226 + ưu tiên crop);
  `backend/tests/test_fix_06_current_audit.py` (dòng 150, 253 cập nhật default green=True).
- `scripts/_impl/eval_gpu_regression_acceptance.py` (dòng 118 `apply_param_overrides`, 478 `--negatives-list`,
  488 `--set`, context ghi `param_overrides`/list hash); `scripts/_impl/fix06_eval_context.py` (dòng 82
  default green=True; `recompute_context_for_payload` hỗ trợ acceptance/negatives); `scripts/_impl/eval_clean_holdout_fix05.py`
  (dòng 340 thêm `elapsed_ms`); các script mới `fix07_eval_negatives.py`, `fix07_eval_summary.py`,
  `fix07_holdout_subsets.py`, `fix07_stage_models.py`.
- Artifact chính trong `preprocessing_output/fix_07_post_train_ab/`: `precondition.json`, `repro_before.log`,
  `repro_after.log`, `test_logs/`, `partA_backend_tests.json`, `partA_node_tests.log`, `val685_b0_baseline.json`,
  `acceptance_b0.json`, `val685_b1..b4_*.json`, `acceptance_b1..b4_*.json`, `metrics_*.json`,
  `compare_b0_b*_*.json`, `gate_b1..b4_*.json`, `partB_decisions.json`, `staging_manifest.json`,
  `v8_acceptance_green_guide.json`, `v8_recheck_summary.json`, `clean_val_serving.json`,
  `clean_val_det_clean_v7.json`, `metrics_ab_clean_val.json`, `holdout_subsets.json`,
  `acceptance_serving_final.json`, `acceptance_det_clean_final.json`, `metrics_acceptance_serving_final.json`,
  `metrics_acceptance_det_clean_final.json`, `extra50_serving.json`, `extra50_det_clean_v7.json`,
  `compare_detector_*.json`, `partC_summary.json`, `partD_backend_tests.json`, `partD_test_logs/`,
  `partD_node_tests.log`, `checkpoint_sha256_final.json`, `health_check_final.json`.
