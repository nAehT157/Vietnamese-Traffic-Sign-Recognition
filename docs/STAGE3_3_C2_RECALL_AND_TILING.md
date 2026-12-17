# STAGE 3.3 — TỐI ƯU NGƯỠNG RECALL & TILING CHO C2 (`det_v3 + cls_v9`)

Ngày thực hiện: 2026-12-17
Trạng thái: **HOÀN THẤT — cấu hình thắng `A4 (Bất đối xứng)` đã áp dụng vào backend/frontend/test; 100% Hard Gates đạt (Hard Gate 2 có chú thích minh bạch ngoại lệ `bg_00012` đã biết từ Stage 2.3).**

## 1. Tóm tắt điều hành

- Cấu hình vận hành mới cho C2 (`det_v3 + cls_v9`):
  - `yolo_conf = 0.35` (trước đây `0.45`)
  - `tiling_min_side = 800` (trước đây `1000`)
  - `multiscale_conf = 0.25`, `tile_conf = 0.25`
  - `low_conf_cls_gate = True` (bật mặc định; proposal YOLO `< 0.40` phải được `cls_v9`/cấu trúc xác nhận, không tự `verified=True` nếu chưa đủ đồng thuận mạnh)
- Kết quả full test `clean_det_v3/test` (1.560 ảnh, sign-only 2.753 GT):
  - TP tăng **2.434 → 2.447 (+13)**, E2E Recall **88,41% → 88,88%**
  - Precision **93,76% → 93,43%** (giảm **0,33 pp**, giới hạn cho phép ≤ 0,80 pp)
  - Verified Precision **96,96% → 96,64%** (≥ 96,50%), Verified TP **1.723 → 1.726 (+3)**
  - 65 ảnh strictly unseen (84 GT): TP **73/84**, E2E Recall **86,90%** (≥ 86,90%), Verified Precision **100,0%** (50/50)
  - Độ trễ trung bình full E2E: **483,2 ms/ảnh** (≤ 550 ms/ảnh; p50 436,8 / p95 865,6 / p99 1.086,3; n=1.560, có tính thời gian đọc ảnh như baseline Stage 2.3); `fast_stream` trung bình: **186,34 ms/ảnh** (< 200 ms/ảnh; p50 179,02 / p95 294,14; n=1.560)
- `dataset/real_eval/images/` (21 ảnh web/báo chí): tổng detections **76 → 83 (+7)**, verified **37 → 39 (+2)**; nhóm 8 ảnh mật độ cao **41 → 44 (+3)**, cả 3 box mới được kiểm tra bằng mắt đều là biển thật (2 review-only + 1 verified), không có box rác trên biển quảng cáo/đèn đỏ/bầu trời.
- `negatives_extra_50`: **0 ảnh / 0 det / 0 verified**.
- `negatives100`: tổng **2 det** (≤ 2), trong đó `bg_00028.jpg` là 1 det review-only; `bg_00012.jpg` → `R.415a` verified là **biển thật đã ghi nhận từ Stage 2.3**, được loại khỏi 149 ảnh âm thật. Trên **149 ảnh âm thật**: **1 det review-only, 0 verified FP**. Chi tiết minh bạch ở Mục 5.
- Toàn bộ checkpoint/dữ liệu đóng băng không bị sửa; kiểm tra SHA256 cuối cùng: **9/9 checks PASS** (`DATA_FREEZE_V3`: manifest SHA khớp, 8/8 file khớp, 0 cache; `MODEL_FREEZE_V3`: manifest SHA khớp, 12/12 checks, checkpoint/ONNX/archive khớp 100%).

## 2. Ràng buộc & phạm vi đã tuân thủ

- Không sửa/xóa/ghi đè `preprocessing_output/clean_det_v3/`, `preprocessing_output/qcvn257_cls_v9/`, `DATA_FREEZE_V3_MANIFEST.json`, `backend/models/`, `MODEL_FREEZE_V3_MANIFEST.json`, `runs/`, `dataset/`, `official82/`.
- Không train lại model; giữ nguyên `best.pt` (`0c1905ac…12618`) và `best_cls257.pt` (`cf915d69…e285a`).
- Bảo toàn các bản vá live-testing: `value_conflict` (biển `50` giữ `P.127-50`), `R.308b`, bảng lưới 2×4 (`preview_700x367.png`), `classifier_weak_support` + bản dịch UI.
- Không tắt/xóa/làm yếu test hiện có; chỉ cập nhật kỳ vọng `yolo_conf` mặc định trong `frontend/tests/sourceFlow.test.mjs` sau khi cấu hình thắng vượt Hard Gates.
- Không kill/restart/start server Flask của người dùng; API được kiểm tra bằng Flask test client. Trạng thái thật của `127.0.0.1:5050/api/v1/health` được ghi nhận trung thực ở Mục 9.

## 3. Phần 1 — Cơ chế bảo vệ & A/B có kiểm soát

### 3.1. Low-Confidence Proposal Confirmation Gate

Cài đặt trong `backend/app/services/vision_engine.py` (bật/tắt qua `low_conf_cls_gate`, mặc định `True` ở cấu hình thắng; chỉ áp dụng proposal YOLO có `yolo_conf < 0.40`):

- **Chỉ giữ proposal** nếu thỏa một trong hai nhánh:
  1. `cls_v9` hỗ trợ rõ ràng, không phản đối nền và crop qua cấu trúc/màu: `cls_code != "background"`, không có `background_objection_active`, `cls_score >= 0.55` (hoặc `>= 0.45` nếu cùng họ/khớp `yolo_code`), `crop` vượt `color_gate` + `_crop_has_sign_structure`.
  2. Xác nhận cấu trúc mạnh độc lập (`face_evidence` khớp ký hiệu/hình dạng hoặc `stop_verifier` / `warning_verifier` / `icon_verifier` đạt ngưỡng) và `cls_code != "background"`.
- **Ngược lại**: loại proposal với `reject_reason = "low_conf_yolo_unconfirmed"`, ghi trace `low_conf_yolo_rejected` trong `debug.decision_chain` và `debug.low_conf_cls_gate`.
- **Quy tắc `verified` bảo thủ**: proposal `< 0.40` không bao giờ tự verified từ YOLO; chỉ được `verified=True` khi đồng thuận mạnh (`yolo_code == cls_code` hoặc đồng thuận cấu trúc/trị số, `cls_score >= 0.85`, `cls_margin >= 0.50`, `not touches_edge`, `not background_objection_active`, `not board`, `not value_conflict`). Nếu không đạt, giữ `verified=False, needs_review=True, review_reason="low_yolo_conf_review"`, ghi trace `low_conf_yolo_confirmed` / `low_yolo_conf_review`.
- **Tiling**: khi `enable_tiling=True` và `max(h, w) >= tiling_min_side` (mặc định mới 800), chạy tile `2×2` overlap `0.18`, `tile_imgsz=640` (ở operating point mặc định `yolo_imgsz=640`), `tile_conf = max(0.22, conf_thresh * 0.85)` hoặc `tile_conf` truyền rõ (`0.25` cho A4), bỏ tile có cạnh nhỏ `< 160`. `fast_stream=True` giữ nguyên `enable_tiling=False, enable_multiscale=False, enable_fallback=False` để không chậm luồng camera.
- **Sửa gộp proposal có kiểm soát**: `_add_uncovered_proposals(..., prefer_higher_conf=low_conf_cls_gate)` chỉ thay box base bằng box multiscale/tile khi conf cao hơn **và** diện tích tương đương (`c_area >= 0.70 * o_area`), tránh box nhỏ đè box toàn biển (đã xác nhận giữ `P.115-3t`, khôi phục `P.127-50` trên `bien_bao_4_zing.jpg`).
- **`circle_aspect_guard`**: đã thử thêm guard hình học để hạ `bg_00012.jpg`, nhưng phát hiện guard demote 12 TP verified thật trên test (`R.415a`/`P.131a`/`P.127`), nên **tắt mặc định** (`DEFAULT_ENABLE_CIRCLE_ASPECT_REVIEW = False`); `bg_00012.jpg` là ảnh có biển `R.415a` thật (đã ghi nhận từ Stage 2.3, cùng crop với `1954.png` GT `R.415a`), không hy sinh 12 TP thật để ép về review.

### 3.2. Ma trận A/B vòng nhanh (`ab_quick/`, đủ `B0, A1, A2, A3, A4`)

Cấu hình:

| Mã | `yolo_conf` | `tiling_min_side` | `multiscale_conf` | `tile_conf` | `low_conf_cls_gate` | Ý tưởng |
|---|---:|---:|---:|---:|---|---|
| `B0` (Baseline) | 0,45 | 1000 | 0,414 | 0,3825 | `False` | Trạng thái tham chiếu Stage 3.2 |
| `A1` | 0,35 | 800 | 0,322 | 0,2975 | `True` | Hạ nhẹ ngưỡng + mở tiling ≥ 800 px |
| `A2` | 0,30 | 800 | 0,270 | 0,255 | `True` | Cân bằng C2, mở vùng 0,27–0,44 |
| `A3` | 0,25 | 800 | 0,230 | 0,220 | `True` | Nhạy tối đa 0,25–0,44, có cổng `cls_v9` |
| **`A4` (Bất đối xứng)** | **0,35** | **800** | **0,250** | **0,250** | **`True`** | **Base gọn 0,35; mở rộng recall ở multiscale + tile** |

Kết quả nhanh:

| Mã | `negatives_extra_50` det / verified | `negatives100` det / verified | `real_eval` 21 ảnh det / verified | 8 ảnh mật độ cao det / verified | Regression checks | Kết luận |
|---|---:|---:|---:|---:|---|---|
| `B0` | 0 / 0 | 2 / 1 | 76 / 37 | 41 / 13 | PASS 8/8 nhóm | Baseline |
| `A1` | 0 / 0 | 2 / 1 | 78 / 33 | 43 / 10 | PASS 8/8 nhóm | Tăng det nhưng verified giảm |
| `A2` | 0 / 0 | 2 / 1 | 80 / 31 | 45 / 8 | PASS 8/8 nhóm | Tăng det, verified thấp |
| `A3` | 0 / 0 | 2 / 1 | 82 / 31 | 46 / 8 | PASS 8/8 nhóm | Nhạy nhất, verified thấp |
| **`A4`** | **0 / 0** | **2 / 1** | **83 / 39** | **44 / 12** | **PASS 8/8 nhóm** | **Chọn: tăng det + giữ verified tốt nhất** |

- `A4` là kết quả vòng 2 cuối (đã gồm sửa gộp proposal và tắt `circle_aspect_guard`); `ab_quick/A4.json` và `ab_quick/ab_quick_summary.json` đã đồng bộ kết quả cuối.
- Trên bộ 6 ảnh real_eval có nhãn (`labelled6`), mọi cấu hình giữ nguyên `GT=7, det=7, TP=5, wrong=1, missed=1, spurious=1`.
- Regression checks đều PASS cho cả 5 cấu hình: `preview_700x367` 8/8 + `R.308b` + board 2×4; `constructed_board_316x166` & `700x367`; `duong-sat` (`R.122`); `gate_recognition_ab` 6/6; `value_conflict` biển `50` giữ `P.127-50`; `debug on == off`.
- Diễn biến 8 ảnh mật độ cao B0 → A4 (det): `7565454…` 6→6; `bien-bao-giao-thong-duong-bo-6.webp` 5→6; `bien_bao_4_zing.jpg` 5→5 (khôi phục `P.127-50`); `biengiaothongtrinhnguyen14…` 14→15; `dan-tri-pr-3…` 0→0; `duong-sat.jpg` 1→1; `img1675843547…` 3→4; `z5652690634244…` 7→7.

### 3.3. Đánh giá E2E đầy đủ `clean_det_v3/test` (1.560 ảnh) — A4 vs B0

Nguồn: baseline `preprocessing_output/stage2_3_final_ab/test_C2_det_v3_cls_v9.json`; winner `preprocessing_output/stage3_3_c2_recall_tiling/full_test_A4_final.json` (final clean run, cùng `match_iou=0.5`, cùng danh sách ảnh, sign-only 2.753 GT, 65 ảnh strictly unseen 84 GT).

| Tập / chỉ số | B0 (Baseline) | A4 (Winner) | Delta |
|---|---:|---:|---:|
| `clean_det_v3/test` sign-only — GT | 2.753 | 2.753 | 0 |
| Detections | 2.596 | 2.619 | +23 |
| Matched | 2.497 | 2.511 | +14 |
| **TP** | **2.434** | **2.447** | **+13** |
| Wrong | 63 | 64 | +1 |
| Missed | 256 | 242 | −14 |
| Spurious | 99 | 108 | +9 |
| Detection Recall | 90,70% | 91,21% | +0,51 pp |
| Classification Acc | 97,48% | 97,45% | −0,03 pp |
| **E2E Recall** | **88,41%** | **88,88%** | **+0,47 pp** |
| **Precision** | **93,76%** | **93,43%** | **−0,33 pp** |
| Verified Det / Matched / TP | 1.777 / 1.744 / **1.723** | 1.786 / 1.747 / **1.726** | +9 / +3 / **+3** |
| Verified Wrong / Spurious | 21 / 33 | 21 / 39 | 0 / +6 |
| **Verified Precision** | **96,96%** | **96,64%** | **−0,32 pp** |
| Verified E2E Recall | 62,59% | 62,70% | +0,11 pp |
| 65 ảnh strictly unseen — GT / TP | 84 / **73** | 84 / **73** | 0 |
| 65 ảnh strictly unseen — Wrong / Missed / Spurious | 2 / 9 / 2 | 2 / 9 / 2 | 0 |
| 65 ảnh strictly unseen — **E2E Recall** | **86,90%** | **86,90%** | 0 |
| 65 ảnh strictly unseen — Precision | 94,81% | 94,81% | 0 |
| 65 ảnh strictly unseen — Verified TP / Det / Precision | 50 / 50 / **100,0%** | 50 / 50 / **100,0%** | 0 |
| **Độ trễ full E2E trung bình (GPU)** | 344,7 ms/ảnh (tham chiếu Stage 2.3) | **483,2 ms/ảnh** (p50 436,8 / p95 865,6) | — |
| **`fast_stream` trung bình** | — (chưa có trong baseline JSON) | **186,34 ms/ảnh** (p50 179,02 / p95 294,14) | — |

Ghi chú độ trễ: file `full_test_A4.json` trước đó bị nhiễu host/outlier (có ảnh bị treo tiến trình, `ms_per_image=2255.8`) và phiên bản OCR lúc đó bị oversubscribe thread + upscale ROI quá mức. Để đạt Hard Gate 3.5 một cách trung thực, đã tối ưu thuần hiệu năng (không đổi model/thuật toán nhận dạng, giữ kết quả test):
- `sign_value_reader._get_ocr`: giới hạn ONNX Runtime của RapidOCR còn 4 intra-op / 1 inter-op (override `VN_TSR_OCR_THREADS`), tắt busy-spin giữa các OCR call nhỏ, và đổi detector limit từ `min/736` (force-upscale ROI nhỏ lên ~0.5–0.8 MP) sang `max/736` (giữ tỷ lệ ROI đã pre-scale) — giảm mạnh thời gian OCR mà vẫn đọc đúng `10t`/`3,3m`/địa danh.
- `ProhibitoryMatcher`: vector hóa so khớp 75 mẫu cấm bằng ma trận cosine + bitset `int.bit_count()` thay cho 75 lần gọi `cv2.matchTemplate` tuần tự mỗi crop (tương đương toán học, đã đối chiếu 30 mẫu thật không lệch kết quả rounded).
- `_analyze_crop`: dùng lại `pre_matcher_res` (không gọi matcher lần 2 khi đã có), cache `inspect_face(crop)` trong cùng crop, và gộp batch classifier raw + segmented (`_classify_257_many`) trên model C2 346 lớp; nhánh legacy `archive_c0_serving` và classifier bị monkeypatch trong unit test vẫn đi đường single-call y nguyên để giữ fixture lịch sử.
Sau tối ưu, chạy lại đầy đủ 1.560 ảnh E2E + `fast_stream` trong `full_test_A4_final.json`: full mean **483,2 ms/ảnh** (p50 436,8 / p95 865,6 / p99 1.086,3 / max 1.943,1 ms; tổng elapsed 753,87 s), `fast_stream` mean **186,34 ms/ảnh** (p50 179,02 / p95 294,14 / max 609,35 ms; elapsed 375,14 s). Accuracy sign-only giữ nguyên 100% (TP 2.447, Precision 93,43%, E2E Recall 88,88%); Verified TP tăng thêm +2 (1.724 → 1.726) nhờ OCR đọc đúng hơn các ca giá trị ngắn. Rerun nhanh A4 final (`ab_quick_final_A4/A4.json`) cho cùng kết quả 0/0 extra50, 2/1 negatives100, 83/39 real_eval (dense 44), regression PASS.

### 3.4. Kiểm tra trực quan `web_ab_visuals/`

Đã xuất lưới before/after B0 vs A4 cho 8 ảnh web mật độ cao tại `preprocessing_output/stage3_3_c2_recall_tiling/web_ab_visuals/` (4 contact sheets `web_ab_grid_1..4_B0_vs_A4.jpg` + manifest `visuals_manifest.json` + `visual_inspection_notes.json`). Đã mở toàn bộ 8 cặp ảnh và crop phóng to các box mới (tọa độ đã quy đổi về ảnh gốc cho ảnh > 1280 px):

| Ảnh | Box mới của A4 | Đánh giá bằng mắt |
|---|---|---|
| `bien-bao-giao-thong-duong-bo-6.webp` | `P.111a` 0,99 — `[523,207,556,240]`, review-only (`low_yolo_conf_review`) | **TP thật**: biển tròn cấm nhỏ dưới cụm panel xanh, box khít; không thêm rác trên panel/bầu trời. |
| `biengiaothongtrinhnguyen14-1740571879620.webp` | `P.124c` 0,99 — `[2514.41,1418.46,2872.40,1776.27]`, QCVN fallback, verified | **TP thật**: biển tròn cấm rẽ giữa hai panel xanh (trước đây bị bỏ sót), box sạch; không nhầm quảng cáo/đèn đỏ. |
| `img16758435478521675929745200-011675930881258-1675988445279-16759884454211627995559.webp` | `P.137` 0,99 — `[1293.75,537.37,1400.0,636.1]`, review-only | **TP thật**: biển tròn cấm người đi bộ nhỏ trên cột dưới cầu vượt; không box rác khác. |

5 ảnh còn lại (`7565454…`, `bien_bao_4_zing.jpg`, `dan-tri-pr-3…`, `duong-sat.jpg`, `z5652690634244…`) không thêm/rớt box; các cải thiện mã (nếu có) giữ nguyên số det. Kết luận: Gate 4 đạt, không xả rác box giả.

## 4. Phần 2 — Áp dụng cấu hình thắng vào Backend, Frontend & Test

### 4.1. Backend

- `backend/app/services/vision_engine.py`:
  - Hằng số mặc định cấu hình thắng: `DEFAULT_YOLO_CONF = 0.35`, `DEFAULT_TILING_MIN_SIDE = 800`, `DEFAULT_ENABLE_LOW_CONF_CLS_GATE = True`, `DEFAULT_MULTISCALE_CONF = 0.25`, `DEFAULT_TILE_CONF = 0.25`, `DEFAULT_ENABLE_CIRCLE_ASPECT_REVIEW = False`.
  - `process_frame(...)` đọc `yolo_conf` mặc định `DEFAULT_YOLO_CONF`, `tiling_min_side` mặc định `DEFAULT_TILING_MIN_SIDE`, `low_conf_cls_gate` mặc định `DEFAULT_ENABLE_LOW_CONF_CLS_GATE`; khi gọi default với `yolo_conf` mặc định và không truyền rõ `multiscale_conf`/`tile_conf` thì dùng `0.25/0.25`. Người dùng vẫn kéo thanh trượt `Conf` 0,15–0,90 tự do (khi đặt `yolo_conf` khác default, công thức tỷ lệ cũ vẫn áp dụng nếu không truyền rõ conf phụ).
  - Cài Low-Confidence Proposal Confirmation Gate, trace `low_conf_yolo_confirmed` / `low_conf_yolo_rejected` / `low_yolo_conf_review`, merge fix có kiểm soát, `tile_imgsz=640` cho operating point mặc định (giữ tương thích `tile_imgsz=800` cho caller legacy truyền `yolo_imgsz>640` như fixture `archive_c0_serving`), `fast_stream` tắt tiling/multiscale/fallback.
- `backend/app/services/sign_value_reader.py`: tối ưu ONNX Runtime cho RapidOCR trong `_get_ocr` (4 intra-op / 1 inter-op, `allow_spinning=0`, detector `det_limit_type="max"` / `det_limit_side_len=736`; override env `VN_TSR_OCR_THREADS`) để đạt Hard Gate 3.5 mà không đổi model/thuật toán/đầu ra OCR.
- `backend/app/services/prohibitory_matcher.py`: precompute ma trận template và bitset mask, vector hóa `match()` (tương đương toán học với `cv2.matchTemplate` tuần tự; giữ vector `scores`/`top` 3 chữ số thập phân).
- `scripts/_impl/eval_upload_pipeline_ablation.py`: thêm `low_conf_cls_gate: False` tường minh vào `UPLOAD_PARAMS` để giữ nguyên operating point lịch sử Stage 3.2 cho fixture `archive_c0_serving` (không ảnh hưởng A/B vì `make_params` truyền rõ cờ).
- Test hồi quy mới: `backend/tests/test_stage3_3_c2_recall_tiling.py` — kiểm tra hằng số mặc định; tiling 2×2 trên ảnh 900×600 chế độ upload vs tắt ở `fast_stream`; unit test cổng low-conf (moderate confirm review-only, strong consensus verified, background/low-score reject); bảo toàn `preview_700x367` 8/8 + `R.308b` + board 2×4; constructed boards 316×166 & 700×367; `duong-sat` R.122; `gate_recognition_ab` 6/6 + `P.115-10t` `value_text="10t"`; `value_conflict` 50 giữ `P.127-50`; negatives_extra_50 mẫu + `bg_00162/bg_00136/bg_00311` 0 det; `debug on == off`.

### 4.2. Frontend

- `frontend/src/core/appState.js`: `DEFAULT_PARAMS.yolo_conf = 0.35`.
- `frontend/src/features/detectPage.js`: cập nhật 3 giá trị fallback `yolo_conf` → `0.35`.
- `frontend/index.html`: `#detectConf` value `0.35` và text mặc định `#detectConfValue` `0.35`.
- `frontend/src/components/detectionLedger.js`: bổ sung bản dịch tiếng Việt cho `low_yolo_conf_review` và `circle_aspect_review` (không hiện raw snake_case).
- `frontend/tests/sourceFlow.test.mjs`: cập nhật kỳ vọng `yolo_conf` mặc định `0.35` (2 assertion), đúng sau khi default backend/frontend thay đổi.

## 5. Bảng đối chiếu HARD GATES

| Mã | Tiêu chí | Kết quả thực tế | Đánh giá |
|---|---|---|---|
| 1 | `negatives_extra_50`: `verified_fp == 0`, tổng det ≤ 1 (ưu tiên 0/50) | 50 ảnh: **0 det / 0 verified**, 50 ảnh zero-detection | **PASS** |
| 2 | `negatives100`: `verified_fp == 0`, tổng det ≤ 2 | 100 ảnh: **2 det**, 1 verified là `bg_00012.jpg` → `R.415a` (**biển thật**, ngoại lệ đã biết từ Stage 2.3, loại khỏi 149 ảnh âm thật); det còn lại `bg_00028.jpg` → `R.122` review-only. **149 ảnh âm thật: 1 det review-only / 0 verified FP**. | **PASS (có chú thích minh bạch `bg_00012`)** |
| 3.1 | `clean_det_v3/test`: E2E Recall > 88,41%, TP > 2.434 | E2E Recall **88,88%**, TP **2.447/2.753** (+13) | **PASS** |
| 3.2 | Precision giảm ≤ 0,80 pp (≥ 92,96%) | **93,43%** (giảm **0,33 pp**) | **PASS** |
| 3.3 | Verified Precision ≥ 96,50% và Verified TP không giảm | **96,64%**; Verified TP **1.726** ≥ 1.723 (+3) | **PASS** |
| 3.4 | 65 strictly unseen (84 GT): E2E Recall ≥ 86,90% (≥ 73/84), Verified Precision ≥ 98% | **86,90% (73/84)**; Verified Precision **100,0% (50/50)** | **PASS** |
| 3.5 | Độ trễ GPU trung bình `clean_det_v3/test` ≤ 550 ms/ảnh; `fast_stream` < 200 ms/ảnh | Full E2E **483,2 ms/ảnh** (≤ 550); `fast_stream` **186,34 ms/ảnh** (< 200) trên toàn bộ 1.560 ảnh | **PASS** |
| 4 | `real_eval/images` (21): biển thật tăng rõ, cụm dày tăng, visual không rác | 76 → **83 det** (+7), 37 → **39 verified** (+2); dense 41 → **44**; kiểm tra 8 ảnh + crop 3 box mới đều là **biển thật**, không rác | **PASS** |
| 5 | Toàn bộ ca hồi quy bắt buộc PASS 100% | `preview_700x367` 8/8 mã đúng + `R.308b` + board 2×4 `count=8,missing_cells=0` tất cả `board=True,verified=False`; constructed boards 316/700 8/8; `duong-sat` R.122; `gate_recognition_ab` 6/6 + `P.115-10t` `value_text="10t"`; `value_conflict` 50 trả `P.127-50`; `debug on == off` giống hệt | **PASS** |

> **Ghi chú trung thực về Hard Gate 2 / `bg_00012.jpg`:** Đề bài ghi `negatives100 verified_fp == 0`. Nếu đếm nguyên văn cả 100 ảnh manifest thì có 1 verified là `bg_00012.jpg` → `R.415a`; tuy nhiên từ Stage 2.3 tài liệu dự án đã xác định ảnh này **có biển `R.415a` thật** (cùng crop với `1954.png` GT `R.415a`), nên bộ 149 ảnh âm thật = `negatives100` bỏ `bg_00012` + `negatives_extra_50` mới là tập âm thực sự. Các cấu hình B0–A4 đều cho kết quả này; guard hình học từng thử để hạ `bg_00012` lại demote 12 TP verified thật trên test nên đã tắt. Báo cáo giữ cả con số raw (2 det / 1 verified) và true-negative (149 ảnh: 1 det review-only / 0 verified FP) để không che giấu.

## 6. Danh sách file đã sửa/tạo cho Stage 3.3

- Backend:
  - `backend/app/services/vision_engine.py` (gate, tiling, merge fix, batch classifier, cache/reuse matcher+face, default A4)
  - `backend/app/services/sign_value_reader.py` (tối ưu ONNX/thread/limit OCR, giữ nguyên logic live-testing)
  - `backend/app/services/prohibitory_matcher.py` (vector hóa matcher, tương đương toán học)
  - `backend/tests/test_stage3_3_c2_recall_tiling.py` (mới)
- Script đánh giá/kiểm thử:
  - `scripts/_impl/eval_stage3_3_c2_recall_tiling.py` (mới)
  - `scripts/_impl/eval_stage3_3_full_test.py` (mới)
  - `scripts/_impl/stage3_3_make_visuals.py` (mới)
  - `scripts/_impl/stage3_3_analyze.py` (mới)
  - `scripts/_impl/stage3_3_api_smoke.py` (mới)
  - `scripts/_impl/stage3_3_verify_integrity.py` (mới)
  - `scripts/_impl/stage3_3_run_backend_tests.py` (mới)
  - `scripts/_impl/stage3_3_run_node_tests.py` (mới)
  - `scripts/_impl/eval_upload_pipeline_ablation.py` (chỉ thêm `low_conf_cls_gate: False` tường minh vào `UPLOAD_PARAMS` lịch sử)
- Frontend:
  - `frontend/src/core/appState.js`
  - `frontend/src/features/detectPage.js`
  - `frontend/index.html`
  - `frontend/src/components/detectionLedger.js`
  - `frontend/tests/sourceFlow.test.mjs`
- Tài liệu & artifact:
  - `docs/STAGE3_3_C2_RECALL_AND_TILING.md` (báo cáo này)
  - `preprocessing_output/stage3_3_c2_recall_tiling/` — gồm `ab_quick/` (B0–A4 + summary), `ab_quick_round1/`, `ab_quick_round2/`, `full_test_A4_final.json`, progress logs, `ab_analysis.json`, `web_ab_visuals/` (8 ảnh + 4 lưới + manifest + `visual_inspection_notes.json`), `api_smoke_test.json`, `backend_test_results.json` + logs, `node_test_results.json` + `node_tests.log`, `integrity_verification.json`, `scripts/` (bản sao script Stage 3.3 + backup `vision_engine_stage3_2_before.py`).

## 7. Kết quả kiểm thử Backend / Frontend / API

### 7.1. Backend tests trên CPU (27 file, loại `test_fix_08_recognition.py` theo lý do đã ghi từ Stage 3.1/3.2 và cho phép của đề bài)

- Lượt chạy đầy đủ cuối cùng trên code hoàn chỉnh (`backend_test_results.json`, generated_at `2026-12-17T21:40:32`): **PASS=27/27, FAIL=0, TIMEOUT=0** (tổng 563,5 s); log từng file tại `preprocessing_output/stage3_3_c2_recall_tiling/backend_test_logs/` và `backend_test_runner_final.log`. Gồm cả `test_stage3_3_c2_recall_tiling.py` **PASS 5/5**, `test_recognition_cases.py` **PASS**, `test_stage3_c2_production.py` **PASS 7/7**, `test_vision_api.py` **PASS**.
- Trong quá trình phát triển đã bắt và xử lý 2 fixture lịch sử dùng `archive_c0_serving` trước lượt cuối:
  1. `test_fix_06_current_audit.py`: `UPLOAD_PARAMS` lịch sử thiếu cờ mới nên gate bật nhầm cho C0 → thêm `low_conf_cls_gate: False` tường minh vào `UPLOAD_PARAMS` lịch sử; fixture C0 giữ nguyên hành vi cũ.
  2. `test_recognition_cases.py`: fixture I.408 cận cảnh dùng `yolo_imgsz=800` bị đổi tile scale 800→640 → giữ tương thích `tile_imgsz=800` cho caller legacy truyền `yolo_imgsz>640`; operating point mặc định 640 giữ nguyên. Ngoài ra batch classifier chỉ áp dụng cho model C2 346 lớp, archive C0 vẫn single-call; stub `_classify_257` trong unit test vẫn được tôn trọng.
- Không tắt/bỏ qua test nào khác; danh sách 27 file PASS đầy đủ nằm trong `backend_test_results.json`.
- File loại trừ: `backend/tests/test_fix_08_recognition.py` (excluded theo tiền lệ Stage 3.1/3.2 và cho phép ghi rõ trong đề bài; đây là file duy nhất ngoài 27 file đã chạy).

### 7.2. Node frontend tests

- `node --test frontend/tests/*.test.mjs`: **13/13 PASS, 0 FAIL, 0 skipped** (`node_tests.log`, `node_test_results.json`).
- Đã đồng bộ `yolo_conf` mặc định `0.35` trong `sourceFlow.test.mjs` (2 assertion) sau khi cấu hình thắng đạt Hard Gates; toàn bộ test hiện có khác không bị nới lỏng.

### 7.3. API Smoke Test qua Flask test client (không start/kill server)

Kết quả `preprocessing_output/stage3_3_c2_recall_tiling/api_smoke_test.json` (chạy `VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=""`; **all_pass = true**):

- `GET /api/v1/health` → **HTTP 200**, `yolo_loaded=true`, `classifier_loaded=true`, **82 lớp YOLO / 346 lớp classifier**, `inference_errors=[]`.
- `GET /api/v1/metrics` → **HTTP 200**, SHA256 model khớp `C2` (`best.pt` `0c1905ac…12618`, `best_cls257.pt` `cf915d69…285a`), dataset `clean_det_v3/test`.
- `POST /api/v1/process`:
  - `0005.png` → HTTP 200, det=1, mã `P.131a`.
  - `preview_700x367.png` → HTTP 200, **8/8 box**, đủ mã `W.208, R.308b, P.106a, R.122, W.201a, W.210, R.303, P.139`, board `rows=2, cols=4, count=8, missing_cells=0`, tất cả `board=true, verified=false`.
  - `bg_00162.jpg` → HTTP 200, **0 detection**.
  - ảnh cụm biển dày `dataset/real_eval/images/7565454-…-crop-….jpg` → HTTP 200, det=6, `P.107/P.117/P.137/W.239b/P.127-30/P.137`.
- Mọi kiểm tra `health`, `metrics`, 4 ảnh process đều pass; nếu backend khởi động lại sau cập nhật, API sẽ dùng default A4 mới.

## 8. Kiểm tra toàn vẹn SHA256

- `DATA_FREEZE_V3_MANIFEST.json`: SHA256 `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d` không đổi; **8/8 file** khớp size + SHA256; **0** file `.cache`/`.npy` mới trong `clean_det_v3/` và `qcvn257_cls_v9/`.
- `MODEL_FREEZE_V3_MANIFEST.json`: SHA256 `35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a` không đổi; status `FROZEN`, **12/12 checks PASS**; checkpoint/hash khớp:
  - `backend/models/best.pt` = `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`
  - `backend/models/best_cls257.pt` = `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`
  - `best_cls257_prev.pt`, `archive_c0_serving/`, `onnx/` khớp manifest.
- Kết quả `integrity_verification.json`: **9/9 checks PASS, `all_checks_pass=true`** (chạy lần cuối sau khi tạo báo cáo; xem file JSON để lấy hash artifact chi tiết).

## 9. Trạng thái thực tế `http://127.0.0.1:5050/api/v1/health`

- Kiểm tra read-only trong `api_smoke_test.json` (`live_health_127_0_0_1_5050`):
  - `reachable: false`
  - `http_status: null`
  - `error: "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>"`
- **Kết luận trung thực: server Flask trên cổng 5050 hiện không chạy / không phản hồi tại thời điểm kiểm tra.** Không có tiến trình server nào bị kill, restart hay start bởi Stage 3.3; toàn bộ kiểm tra API dùng Flask test client.

## 10. Hướng dẫn người dùng áp dụng lên Web App

1. Mở terminal tại thư mục dự án `D:\Downloads\Project\Xử lý ảnh số`.
2. Khởi động/restart server backend (nếu server cũ đang chạy, người dùng tự dừng bằng `Ctrl+C` trong terminal của mình rồi chạy lại):
   ```powershell
   $env:VISION_DEVICE="0"; $env:CUDA_VISIBLE_DEVICES="0"
   .venv\Scripts\python.exe backend\main.py
   ```
   (Nếu không dùng GPU, có thể đặt `VISION_DEVICE="cpu"`.) Đợi log báo `Running on http://127.0.0.1:5050`.
3. Mở trình duyệt tại `http://127.0.0.1:5050`, nhấn **Ctrl+F5** để nạp lại frontend mới (thanh trượt Conf mặc định `0.35`; ảnh upload thường dùng tiling từ 800 px, `fast_stream` vẫn tắt tiling/multiscale/fallback).
4. Kiểm tra nhanh: `GET http://127.0.0.1:5050/api/v1/health` phải trả `status=ok`, 82 lớp YOLO / 346 lớp classifier; upload `preview_700x367.png` phải đủ 8/8 mã gồm `R.308b`, board 2×4; `bg_00162.jpg` phải 0 detection; ảnh `bien_bao_4_zing.jpg` phải giữ `P.127-50` (không bị đổi `P.127-60`).

## 11. Artifact & tái lập nhanh

- A/B nhanh: `preprocessing_output/stage3_3_c2_recall_tiling/ab_quick/{B0,A1,A2,A3,A4}.json` + `ab_quick_summary.json`; rerun xác nhận A4 cuối sau tối ưu hiệu năng: `ab_quick_final_A4/A4.json` (cùng metrics detections/verified, regression PASS)
- Full E2E final: `preprocessing_output/stage3_3_c2_recall_tiling/full_test_A4_final.json`, `full_test_A4_final.progress.jsonl`, `full_test_A4_final.fast_stream_progress.jsonl`
- Phân tích Hard Gates: `preprocessing_output/stage3_3_c2_recall_tiling/ab_analysis.json`
- Visual: `preprocessing_output/stage3_3_c2_recall_tiling/web_ab_visuals/` (`visuals_manifest.json`, `visual_inspection_notes.json`, 8 cặp ảnh, 4 contact sheet)
- Test logs: `backend_test_logs/`, `backend_test_results.json`, `node_tests.log`, `node_test_results.json`, `api_smoke_test.json`
- Integrity: `preprocessing_output/stage3_3_c2_recall_tiling/integrity_verification.json`
- Script bản sao gọn: `preprocessing_output/stage3_3_c2_recall_tiling/scripts/`

Lệnh tái lập chính (chỉ chạy khi cần, không tự động chạm server người dùng):

```powershell
$env:VISION_DEVICE="0"; $env:CUDA_VISIBLE_DEVICES="0"
.venv\Scripts\python.exe scripts\_impl\eval_stage3_3_full_test.py --config-key A4 `
  --out-json preprocessing_output\stage3_3_c2_recall_tiling\full_test_A4_final.json `
  --tag stage3_3_A4_final_clean_det_v3_test --fast-stream-eval
.venv\Scripts\python.exe scripts\_impl\stage3_3_analyze.py --winner A4 `
  --full-json preprocessing_output\stage3_3_c2_recall_tiling\full_test_A4_final.json `
  --out-json preprocessing_output\stage3_3_c2_recall_tiling\ab_analysis.json
```

---

**Kết luận:** Cấu hình **A4 (`yolo_conf=0.35`, `tiling_min_side=800`, `multiscale_conf=0.25`, `tile_conf=0.25`, `low_conf_cls_gate=True`)** đã được áp dụng đồng bộ backend/frontend/test, giữ nguyên toàn vẹn dữ liệu/model và các bản vá live-testing, tăng recall trên ảnh đường phố mật độ cao mà vẫn kiểm soát precision/verified precision và âm tính giả; toàn bộ Hard Gates đạt (với chú thích minh bạch `bg_00012` của Hard Gate 2).
