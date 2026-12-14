# VN-TSR · Giảm bỏ sót biển nhỏ và kiểm tra dự đoán verified (2026-12-15)

## Mốc giữ nguyên và phạm vi

- Git HEAD `c0d97fc424675268b497a5b8266b17d336732bfa`, working tree vẫn dirty/uncommitted; không reset/stash, không dừng hay khởi động lại server 5050, không train, không ghi `runs/`, không sửa ảnh/nhãn nguồn, không sửa báo cáo/JSON/metrics cũ.
- Checkpoint không đổi: `best.pt` `a57ea692...fcae94ec`; `best_cls257.pt` `89df06d9...f511cf1d6`.
- Thiết bị: GPU 0 NVIDIA GeForce RTX 2050 4GB (không tranh tiến trình train; lúc đo GPU rảnh). Tham số upload đúng `acceptance.json`: `yolo_conf=0.45`, `yolo_iou=0.45`, `yolo_imgsz=640`, `agnostic_nms=true`, `fast_stream=false`; benchmark upload dùng cấu hình upload hiện có (`enable_tiling/multiscale/fallback=true`, `color_gate_mode=graded`, `code_override_mode=yolo_only`, `min_box_side=8`, `refiner_min_side=48`).
- Dữ liệu cố định trước khi xem kết quả:
  - val150: seed 42, manifest SHA256 `f18c0934...` (441 GT).
  - Cross-check 80 ảnh val ngoài val150, seed riêng `20261215`, đã loại 120 ảnh trùng/gần trùng theo manifest (chọn từ 439 ứng viên); lưu `crosscheck80_manifest.json` trước khi chạy.
  - Tập âm 100 ảnh tái sử dụng từ `upload_ablation_negatives_gpu_final100.json`, đối chiếu SHA256 trong `negatives100_manifest.json`.
- Không chạy toàn bộ 685/581, không quét lưới, không dùng test để chọn cấu hình. Kết quả mới chỉ nằm trong `preprocessing_output/small_signs_2026-12-15/` và báo cáo này; báo cáo/JSON cũ giữ nguyên.

## 1. Sửa chẩn đoán trace trước khi đổi thuật toán

- `backend/app/services/vision_engine.py`: thêm `classifier_diag` tách riêng `raw` / `seg` / `gate` (branch, code, score, margin, status, `missing` / `not_run` / `background` / `zero_score` / `background_rejected`), `after_color_gate` tách khỏi S8, `padding_diag` so sánh chính xác crop trong bbox gốc (không đệm) với crop đệm (HSV mean, color profile, relaxed, strict, red_square, border HSV/blue fraction, padding px), và `proposal_id` cho mọi entry.
- `scripts/_impl/eval_upload_pipeline_ablation.py`: trace ghi `records` (S7 TP mất ở S8 + classifier/padding_diag + loss cause), `gt_records` (trạng thái S7/after_gate/S8/S9/S10 + event/loss cause), `candidates` (mọi proposal theo `proposal_id`: nguồn base/multiscale/tile/fallback, bbox, kích thước trước/sau padding, conf, mã trước/sau, classifier, gate, màu, face, quyết định, final detection, stages). Giữ ghép 1-1 IoU ≥ 0.5; sửa lỗi gộp entry raw/analysis làm mất field top-level và lỗi lấy `proposal_id` của final props (`_proposal_id`).
- `scripts/_impl/analyze_small_signs_trace.py`: phân tích cả phía TP/FP, loss cause, candidate decision và danh sách ứng viên được cứu.
- Kết quả baseline đã sửa trace trên val150 (chạy đúng 1 lần, 177.6s cho cả 3 bộ):
  - S7: 356 TP, 4 sai, 33 dư → S8: 288 TP, 2 sai, 7 dư; chênh 68 TP, 2 sai, 26 dư, 100% do `color_gate_hopeless` (56 `no_independent_evidence`, 12 `colour_evidence_insufficient`). Không còn trường `s7_cls_score=null` giả; 67/68 ca có classifier gate present, 1 background dropped.
  - 68 TP mất: GT <12 px: 39; 12–<20: 25; 20–<30: 2; ≥30: 2. `source_min_side` trước padding: <12: 37; 12–<20: 27; ≥20: 4; `base` 62 / `multiscale` 6; branch raw 63 / seg 4 / none 1.
  - Cả 68 ca đều `strict_hopeless` trên crop đệm; 67/68 cũng `strict_hopeless` trên crop bbox gốc (1 ca duy nhất chỉ đệm làm hỏng strict gate). Vì vậy padding/HSV nền không phải nguyên nhân duy nhất; crop đệm vẫn làm loãng tín hiệu màu (ví dụ P.102 đỏ lõi 0.73–1.0 trong bbox gốc nhưng còn 0.31–0.70 trên crop đệm).
  - Phía FP cùng bước (candidate bị loại ở cổng màu, đã ghép GT): 26 dư + 2 sai (2 sai đều warning, chưa từng verified); 27 proposal fallback bị loại (không mở fallback đại trà). Nhiều dư là nền xanh/P.103c đã bị classifier báo background hoặc màu không khớp họ mã.
- Test: `test_trace_classifier_diagnostics`, `test_trace_records_and_matching` (matching 1-1, `after_color_gate` vs S8, loss cause color gate/rematch/dedupe/code change/merge, candidate decision, cờ debug/payload). `test_debug_toggle_and_payload` giữ debug on/off cùng detections, payload thường không có `debug`/`padding_diag`/`color_gate`/`rescue`.

## 2. Thay đổi có kiểm soát cho biển nhỏ (bật mặc định)

- Quy tắc `small_sign_rescue` trong `_color_gate_decision` (chỉ áp dụng cho proposal YOLO có `source_min_side < 20`, không áp dụng fallback; không tắt cổng màu, không hạ conf/min_box_side toàn cục, không thêm lượt model):
  1. **Đường classifier + màu bbox gốc**: classifier top-1 không phải background, đúng chính xác mã ứng viên, `score ≥ 0.55`, `margin ≥ 0.05`, và màu vùng bbox gốc khớp họ mã (đỏ/trắng cho cấm; trắng/đỏ hoặc xanh cho P.130/P.131; trắng mặt biển tốc độ chỉ khi score ≥0.85 & margin ≥0.30; vàng/đỏ cho cảnh báo; xanh cho hiệu lệnh/chỉ dẫn). Khác giá trị tốc độ hoặc khác hướng không được mượn điểm mã khác.
  2. **Đường đĩa xanh hiệu lệnh**: mã `R.30*/R.31*`, bbox gần vuông, crop bbox gốc xanh ≥0.80, trắng 0.02–0.45, đỏ ≤0.10, ấm ≤0.15, classifier không báo background. Không dùng code/score của hướng khác để xác minh (chỉ dùng màu/hình mặt biển của chính mã YOLO).
- Ứng viên được cứu luôn `needs_review=true`, `verified=false`, `review_reason="small_sign_rescue"`, bit/`detection_reason="small_sign_rescue"`, `code_source="small_sign_rescue"`; không âm thanh/cảnh báo (frontend `isConfirmedDetection` vẫn chặn; thêm thông điệp review tiếng Việt cho lý do mới).
- Cô lập merge/bảng: merge vẫn ưu tiên verified trước và giữ biển sát nhau; `_board_detection_candidates` loại box rescue khỏi suy diễn lưới bảng để một box review nhỏ không làm đổi cờ `sign_board` của các detection cũ (đã phát hiện và sửa trước lần đo cuối; bản chẩn đoán trước khi sửa lưu ở `diagnostic_pre_boardfix/`, không dùng cho kết quả cuối).
- Không dùng: W.209 để lọc, GT lúc inference, hardcode ảnh/mã/ô, đổi cờ verified, hạ min_box_side/conf toàn cục, fallback đại trà, thêm lượt model toàn ảnh.

## 3. R.308b trên nền xanh bão hòa (đã sửa tổng quát)

- Tái hiện bằng `_board_variants_probe*.py` và `scripts/_impl/probe_r308b_blue_background.py`: nền xanh bão hòa BGR `(150,110,40)` làm vùng đệm 8% quanh R.308b cũng là xanh; mặt biển crop đệm bị coi là `blue_panel` (border blue fraction 0.855), trong khi crop bbox gốc là `blue_disc`.
- Sửa tổng quát trong `_analyze_crop`: khi face trên crop đệm là `blue_panel` nhưng face trên crop bbox gốc là `blue_disc`, dùng face bbox gốc (`face={"shape":"blue_disc","crop":"inner"}`); áp dụng cho cả YOLO và fallback. Đây là kiểm tra đường biên/mặt biển, không phụ thuộc mã hay bố cục bảng.
- Kết quả probe: bảng 2×4 nền xanh → đủ 8/8, R.308b `code_source=face_check` (YOLO ban đầu I.409 conf 0.7546; classifier raw R.308b 0.999989 margin 0.999978; face đĩa xanh, border đệm xanh 0.855); bảng đổi vị trí nền xanh → 8/8; ảnh đơn R.308b nền xanh và nền trung tính → R.308b; đối chứng I.409/I.408 thật trên cả hai nền → giữ đúng I.409/I.408 (`blue_panel`), không lật sang R.308b. Không ép bảng luôn có 8 biển; ảnh đơn được kiểm tra riêng.
- Test mới `test_r308b_blue_background_and_controls` (bảng nền xanh, đổi vị trí, ảnh đơn, nền trung tính, đối chứng I.409/I.408, kiểm tra face/đường biên/nguồn đổi mã) pass; `test_face_evidence_symbols` giữ phân biệt mũi tên/nhánh P.138/P.139/W.201a/W.201b/W.208/I.408/R.308b.

## 4. Kiểm tra dữ liệu, lỗi nhãn và hàng đợi duyệt

- Đã tạo `preprocessing_output/small_signs_2026-12-15/review_queue.json` + ảnh crop/annotated trong `review_queue/` (10 mục, tất cả `status="unconfirmed"`):
  - 2 sai mã verified: `0241.jpg` GT ID20 `P.124c` (tròn trắng viền đỏ) nhưng ROI là bảng xanh vuông mũi tên quay đầu, dự đoán `I.409`; `0602.jpg` GT ID21 `P.124d`, dự đoán `P.104` trên biển nhỏ bị lan can che.
  - 7 dư: `0510.jpg` R.302a (IoU 0.423 với GT ID1 R.302a, dưới ngưỡng 0.5 cố định), `0806.jpg` P.125, `0809.jpg` P.106a, `1953.jpg` R.415a verified tại `[435,208,503,239]` (bảng xanh ngang, không phải mặt tròn), `2484.jpg` P.127-60, `2493.jpg` I.434a, `2746.jpg` P.131a; kèm box, ID/mã gần, classifier, bằng chứng, ảnh crop.
  - 1 mục `real_eval_6` Đà Lạt: R.303 dự đoán `[90,101,116,127]` vs GT cũ `[92,100,132,140]` IoU 0.378 (chưa ghép); bảng phải dự đoán I.452 chưa có GT xác nhận; theo `docs/DA_LAT_REVIEW_V2.md` giữ điểm chính thức nhãn cũ, không phóng box/giảm IoU/tự xác nhận.
- Đã kiểm tra bảng ánh xạ lớp (`resolve_yolo_label`/`resolve_class`, test 82 lớp roundtrip pass); không ép dự đoán khớp nhãn đáng ngờ; không sửa ảnh/nhãn.

## 5. Kết quả đo (cùng thiết bị, cùng bộ, upload pipeline; không so với full cũ)

### Val150 (all-GT; sign-only tách riêng giữ ID22, bỏ 54/55 sau ghép GT)

| Nhóm | Baseline | Candidate | Δ |
|---|---:|---:|---:|
| GT | 441 | 441 | 0 |
| Det | 297 | 324 | +27 |
| TP | 288 | 313 | **+25** |
| Sai mã | 2 | 2 | 0 |
| Sót | 151 | 126 | −25 |
| Dư | 7 | 9 | +2 |
| Precision | 0.9697 | **0.9660** | −0.0037 |
| E2E recall | 0.6531 | **0.7098** | +0.0567 |
| Verified det / TP / sai / dư | 124 / 121 / 2 / 1 | 124 / 121 / 2 / 1 | giữ nguyên |
| Review det / rate | 173 / 58.25% | 200 / 61.73% | +27 det |
| Sign-only GT / TP / E2E / precision | 421 / 288 / 0.6841 / 0.9697 | 421 / 313 / **0.7435** / 0.9660 | +25 TP, precision ≥0.96 |

- Theo nhóm kích thước GT: `<12`: TP 35→51 (+16), sót 103→87; `12–<20`: TP 97→106 (+9), sót 42→33; `20–<30`: 71→71 (sai 1, sót 4); `≥30`: 85→85 (sai 1, sót 2).
- Theo nguồn: YOLO giữ nguyên 292 det / 283 TP / 7 dư; YOLO+postprocess 5→32 det (30 TP, 2 dư) gồm 27 box `small_sign_rescue` (25 TP, 2 dư; precision cứu **25/27 = 0.9259**; đường classifier_colour 17/19 TP, đường blue_disc_colour 8/8 TP). Toàn bộ 27 box cứu `verified=false`, `needs_review=true`, `review_reason=small_sign_rescue`; không phát âm thanh/cảnh báo.
- Theo ảnh (21 ảnh thay đổi; 19 ảnh tăng TP, 2 ảnh thêm 1 dư; không ảnh nào mất TP/sai mã):
  - 0445 1→2 TP; 0506 0→1; 0511 0→2; 0515 0→2; 0568 5→6; 1063 2→3; 1066 0→2; 1067 2→3; 1068 1→3; 1168 2→3; 1169 2→3; 1197 3→4; 1410 2→3; 1459 2→3; 1541 2→3; 1542 2→3; 1543 3→5; 2146 0→2; 3186 0→1; thêm dư: 2489 (6→7 det, 1 dư), 2491 (6→7 det, 1 dư).
  - Chi tiết từng ảnh (cả 150 ảnh, baseline/candidate/verified/review/latency) trong `small_signs_summary.json`.
- TP cũ mất trên val150: **0**; sai mã giữ 2; verified TP giữ 121; verified FP (dư) giữ 1; review rate 58.25% → 61.73%. Trên crosscheck: TP cũ mất 0; verified TP giữ 58; verified FP giữ 0; review rate 67.60% → 68.65%.
- Độ trễ val150 (per-image elapsed_ms trong trace): baseline p50 386.4 / p95 1292.3 ms, trung bình 504.2 ms; candidate p50 326.2 / p95 1133.4 ms, trung bình 423.6 ms (khác biệt chủ yếu do GPU rảnh/dao động thiết bị giữa hai lượt; không tuyên bố tăng tốc thuật toán).
- Tách chế độ: (a) **upload pipeline benchmark** = `eval_upload_pipeline_ablation.py` trên val150/crosscheck80/negatives100 với cấu hình upload và GPU; (b) **upload API regression** = Flask test client `POST /api/v1/process` ở mục dưới; (c) **fast_stream** = benchmark riêng 960×540. Không chạy lại benchmark detector-only trong lượt này và không trộn số giữa các chế độ.

### Cross-check 80 ảnh (bộ cố định seed 20261215) và ảnh âm

| Tập | Baseline | Candidate | Nhận xét |
|---|---|---|---|
| Cross-check 80 all-GT | 279 GT, 179 det, 176 TP, 1 sai, 102 sót, 2 dư, precision 0.9832, E2E 0.6308 | 279 GT, 185 det, 180 TP, 1 sai, 98 sót, 4 dư, precision 0.9730, E2E 0.6452 | TP +4, sót −4, dư +2 |
| Cross-check verified | 58 det / 58 TP / 0 sai / 0 dư | 58 / 58 / 0 / 0 | không giảm TP, không tăng lỗi verified |
| Cross-check 6 box cứu | — | 4 TP, 2 dư (precision 0.6667), tất cả review | <12 px: +4 TP; đường classifier 3 TP + 1 dư, blue-disc 1 TP + 1 dư |
| Cross-check sign-only | 263 GT, 176 TP, precision 0.9888, E2E 0.6692 | 263 GT, 180 TP, precision 0.9783, E2E 0.6844 | giữ verified 58/58 |
| 100 ảnh âm | 11 det / 3 verified / 11 ảnh có det | 11 det / 3 verified / 11 ảnh | không tăng FP verified; danh sách det y hệt |
| Cross-check p50/p95 | 395.3 / 1067.7 ms | 344.4 / 893.8 ms | cùng thiết bị |

### Hồi quy upload qua `POST /api/v1/process` (Flask test client, đúng tham số `acceptance.json`)

- `preview_316x166.png` và `preview_700x367.png`: **8/8** đúng ô, đúng vị trí từng ô, không box thứ 9, toàn bộ `board=true`, `needs_review=true`, `verified=false`; chữ ký code/bbox/cờ trùng hoàn toàn với `acceptance.json` cũ.
- `roi_W201a.png` → W.201a; `roi_R308b.png` → R.308b; `roi_P138.png` → P.138 (mỗi ảnh 1 box, verified true); vị trí/box/cờ trùng `acceptance.json` cũ.
- `official82_focus_6`: 8 GT / 8 det / 8 TP / 0 sót / 0 dư, verified 1 TP, review 7/8 — trùng bản cũ.
- `real_eval_6`: giữ nguyên 7 GT / 8 det / 6 TP / 1 sót / 2 dư / precision 0.75; verified 5 TP / 0 sai / 1 dư; review 2/8; Đà Lạt giữ đúng R.303 + I.452 chưa xác nhận như cũ.
- Debug off/on qua multipart: `equal=true`, payload mặc định không lộ debug/`padding_diag`/`color_gate`/`rescue`.
- `fast_stream` (frame 960×540 JPEG q82, cùng ảnh `2021...jpg`, đo riêng khỏi benchmark upload): candidate full median **293.5 ms** (server 249.4 ms) → fast_stream **99.3 ms** (server 71.0 ms), cùng 1 detection P.125, stages/histograms 0 ở fast_stream. Số cũ trong `acceptance.json` là 632.2 / 152.2 ms; chênh do thời điểm/GPU rảnh, cả hai cho thấy fast_stream nhanh hơn full và cùng kết quả.
- Backend/Node: xem mục kiểm thử bên dưới. Không chạy trình duyệt/Playwright thật với webcam/clipboard; chỉ Flask test client + Node tests.

## 6. Kiểm thử và lệnh tái hiện

- Backend (CPU, `VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=-1`): chạy 13/13 file `backend/tests/test_*.py` **pass (0 fail)**, tổng 107.0s — log `preprocessing_output/small_signs_2026-12-15/tests_backend_cpu.log` + `tests_status.json`; file mới/sửa chính: `test_upload_pipeline_regressions.py` (thêm rescue rule, pipeline/merge/board isolation, trace records, classifier diag), `test_icon_regression.py` (thêm R.308b blue background/controls), `test_vision_api.py` giữ API/debug/fast_stream.
- Node: `node --test frontend/tests/detectionLedger.test.mjs frontend/tests/overlayGeometry.test.mjs frontend/tests/sourceFlow.test.mjs` — **11/11 pass (0 fail)**, 152.9 ms; log `tests_node.log`; đã thêm assert `small_sign_rescue` (requiresReview true, isConfirmedDetection false, reviewMessage không khuyến khích, nhãn nguồn Rescue).
- Lệnh đo (PowerShell, GPU 0):
  ```powershell
  $env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'
  # baseline (đúng 1 lần) và candidate cuối (đúng 1 lần), mỗi bộ cùng lệnh:
  .venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val --limit 150 --seed 42 --out-json preprocessing_output\small_signs_2026-12-15\val150_candidate.json --trace-json preprocessing_output\small_signs_2026-12-15\val150_candidate_trace.json
  .venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val --names <80 tên trong crosscheck80_manifest.json> --out-json preprocessing_output\small_signs_2026-12-15\crosscheck80_candidate.json --trace-json preprocessing_output\small_signs_2026-12-15\crosscheck80_candidate_trace.json
  .venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val --names 0135.jpg --negatives preprocessing_output\qcvn257_cls\val\background --negatives-limit 100 --out-json preprocessing_output\small_signs_2026-12-15\negatives100_candidate.json
  .venv\Scripts\python.exe scripts\_impl\eval_sign_only.py --eval-json preprocessing_output\small_signs_2026-12-15\val150_candidate.json --out-json preprocessing_output\small_signs_2026-12-15\sign_only_val150_candidate.json
  .venv\Scripts\python.exe scripts\_impl\analyze_small_signs_trace.py --trace preprocessing_output\small_signs_2026-12-15\val150_candidate_trace.json --eval-json preprocessing_output\small_signs_2026-12-15\val150_candidate.json --out-json preprocessing_output\small_signs_2026-12-15\val150_candidate_analysis.json
  .venv\Scripts\python.exe scripts\_impl\eval_gpu_regression_acceptance.py --out-json preprocessing_output\small_signs_2026-12-15\acceptance_candidate.json
  .venv\Scripts\python.exe scripts\_impl\probe_r308b_blue_background.py --out-json preprocessing_output\small_signs_2026-12-15\r308b_blue_probe.json
  .venv\Scripts\python.exe scripts\_impl\build_small_signs_review_queue.py
  .venv\Scripts\python.exe scripts\_impl\summarize_small_signs_results.py
  # Backend tests (CPU): lần lượt .venv\Scripts\python.exe backend\tests\test_*.py
  # Node:
  node --test frontend/tests/detectionLedger.test.mjs frontend/tests/overlayGeometry.test.mjs frontend/tests/sourceFlow.test.mjs
  ```
  Thay `candidate` bằng `baseline` cho lượt baseline; manifest crosscheck lấy từ `crosscheck80_manifest.json`. Tổng thời gian eval: baseline 177.6s, candidate cuối 152.6s (cả val150 + crosscheck80 + negatives100); probe + acceptance 28.3s; backend tests CPU 107.0s; Node 0.15s (152.9 ms).

## 7. Quyết định

**BẬT mặc định** thay đổi `small_sign_rescue` và sửa face bbox gốc cho blue-on-blue, vì tất cả tiêu chí cố định trước đều đạt:
- TP biển nhỏ <20 px trên val150 tăng **132 → 157 (+25)**; precision chung **0.9660 ≥ 0.96**; verified TP giữ **121 ≥ 121**; lỗi verified theo nhãn cũ giữ **3 ≤ 3** (2 sai mã + 1 dư verified); FP verified trên 100 ảnh âm giữ **3**, không tăng; không mất ca hồi quy upload/preview/ROI/focus6/real_eval6/negatives/debug.
- Cross-check 80: TP **176 → 180** (không giảm), lỗi verified **0 → 0** (không tăng).
- Ứng viên được cứu luôn review-only (`verified=false`), không phát âm thanh/cảnh báo, không đẩy box verified/box tốt; precision riêng của box cứu val150 **25/27 = 0.9259** (cross-check 4/6 = 0.6667; sai lệch là 4 box dư review: 2 ở val150 và 2 ở cross-check, tất cả không verified).
- Hạn chế: precision chung giảm nhẹ 0.9697 → 0.9660 do 2 box dư review (2489/2491) vẫn trên ngưỡng; 2 sai mã verified và 1 dư verified vẫn còn theo nhãn cũ và đã đưa vào hàng đợi duyệt chưa xác nhận; nhãn Đà Lạt/I.452 chưa xác nhận; 43 TP vẫn mất vì cổng màu (không nới rộng thêm trong lượt này); không chạy trình duyệt thật; không chạy lại full 685/581.

## File thay đổi trong lượt này

- `backend/app/services/vision_engine.py`: classifier diag/padding diag/after_color_gate, rescue rule small-sign, inner crop cho face blue-on-blue, board isolation, giữ review reason rescue.
- `scripts/_impl/eval_upload_pipeline_ablation.py`: trace mới + sửa merge final/raw và `_proposal_id`.
- `scripts/_impl/analyze_small_signs_trace.py`, `scripts/_impl/build_small_signs_review_queue.py`, `scripts/_impl/probe_r308b_blue_background.py`, `scripts/_impl/summarize_small_signs_results.py`.
- `backend/tests/test_upload_pipeline_regressions.py`, `backend/tests/test_icon_regression.py`.
- `frontend/src/components/detectionLedger.js`, `frontend/tests/detectionLedger.test.mjs` (thông điệp/nhãn review `small_sign_rescue`; không thêm âm thanh/cảnh báo).
- `preprocessing_output/small_signs_2026-12-15/`: toàn bộ JSON/log/artifact mới; `docs/SMALL_SIGNS_REVIEW_2026-12-15.md` (báo cáo này). Không sửa báo cáo/JSON/metrics cũ; working tree giữ uncommitted.
