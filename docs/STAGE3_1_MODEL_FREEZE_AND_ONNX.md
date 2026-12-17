# Stage 3.1 — Chốt Model Freeze `C2 (det_v3 + cls_v9)`, cập nhật `metrics.json`, xuất ONNX & benchmark tốc độ

Ngày: 17/12/2026.
Artifact: `preprocessing_output/stage3_1_model_freeze_onnx/`.
Thực hiện tuần tự Phần 1 → 2 → 3 theo `PROMPT_OPENCODE_STAGE3_1_MODEL_FREEZE_AND_ONNX.md`.

Ràng buộc đã giữ nguyên:
- Không sửa/xóa/tạo file trong `preprocessing_output/clean_det_v3/`, `preprocessing_output/qcvn257_cls_v9/`,
  `DATA_FREEZE_V3_MANIFEST.json`, `dataset/`, `official82/`, `clean_det_v2/`; **0 file `.cache`/`.npy`**.
- Không train lại, không sửa `runs/vn_traffic_yolov8s_clean_v3/` và `runs/vn_qcvn257_cls_v9/`.
- Backup `C0` nguyên byte vào `backend/models/archive_c0_serving/` **trước khi** ghi đè `backend/models/`;
  giữ nguyên `backend/models/best_cls257_prev.pt` (`89df06d9…cf1d6`).
- Không sửa logic suy luận trong `backend/app/services/`; chỉ bổ sung 1 route đọc metrics còn thiếu trong
  `backend/app/api/v1_routes.py` (xem 1.4).
- Không làm yếu/bỏ qua assertion của bất kỳ test nào; chỉ cập nhật đúng 2 test metadata/provenance được phép.

---

## PHẦN 1 — Backup `C0`, deploy `C2`, cập nhật `backend/models/metrics.json`

### 1.1. Backup `C0` (`backend/models/archive_c0_serving/`)

Đã copy nguyên byte 3 file trước khi thay `backend/models/` và ghi `archive_manifest.json` (SHA256, thời điểm lưu trữ,
lệnh rollback 1 bước):

| File lưu trữ | Nguồn gốc | Bytes | SHA256 | Kiểm tra |
|---|---|---:|---|---|
| `backend/models/archive_c0_serving/best.pt` | `backend/models/best.pt` (C0) | 22.606.308 | `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` | Khớp `C0` 100% |
| `backend/models/archive_c0_serving/best_cls257.pt` | `backend/models/best_cls257.pt` (C0/cls_v7) | 11.925.204 | `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` | Khớp `C0` 100% |
| `backend/models/archive_c0_serving/metrics.json` | `backend/models/metrics.json` (C0) | 4.364 | `3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728` | Khớp `C0` 100% |
| `backend/models/archive_c0_serving/archive_manifest.json` | Manifest lưu trữ | 2.021 | `58056e25274919118b6752dd66d8e10d3c5e2d329be6e5aebe7262d2f397c3a5` | Có lệnh rollback |

Rollback 1 bước (PowerShell):
```powershell
Copy-Item -Force backend/models/archive_c0_serving/best.pt backend/models/best.pt
Copy-Item -Force backend/models/archive_c0_serving/best_cls257.pt backend/models/best_cls257.pt
Copy-Item -Force backend/models/archive_c0_serving/metrics.json backend/models/metrics.json
```

`backend/models/best_cls257_prev.pt` không bị chạm: 11.920.276 B, SHA256 `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6`.

### 1.2. Deploy `C2 (det_v3 + cls_v9)` vào `backend/models/`

| Đích | Nguồn | Bytes | SHA256 | Kiểm tra |
|---|---|---:|---|---|
| `backend/models/best.pt` | `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt` | 22.584.804 | `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618` | Khớp 100% |
| `backend/models/best_cls257.pt` | `runs/vn_qcvn257_cls_v9/weights/best.pt` | 11.926.036 | `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a` | Khớp 100% |

### 1.3. `backend/models/metrics.json` (schema v2, đã cập nhật trung thực)

SHA256 mới: `15ca439160937f5a99fb580babd127e2e504deddacd02e9bdbf88a9ece36625` (6.343 B).

- `model`: tên `"YOLOv8s 82 lớp (clean_det_v3 — Model Freeze C2)"`, checkpoint/sha detector `0c1905…2618` (82 lớp);
  classifier `"YOLO11s-cls QCVN257 v9 (346 lớp, không rò rỉ)"`, sha `cf915d…285a` (346 lớp).
- `evaluation`: `dataset="clean_det_v3/test"`, `split="test"`, `images=1560`, `labels=1560`, `gt_boxes=2871`,
  `sign_only_gt_boxes=2753`, `classes_with_gt=82`, `total_classes=82`, `imgsz=640`;
  detector-only 80-class sign-only: `precision=0.9560`, `recall=0.9261`, `map50=0.9587`, `map50_95=0.8157`;
  `raw_82_class`: `0.9327 / 0.9035 / 0.9353 / 0.7958`;
  `end_to_end_pipeline` (C2 sign-only): `tp=2434`, `gt=2753`, `wrong=63`, `missed=256`, `spurious=99`,
  `precision=0.9376`, `e2e_recall=0.8841`, `verified_tp=1723`, `verified_det=1777`, `verified_precision=0.9696`,
  `mean_ms_per_image=344.7`, `strictly_unseen_e2e_recall=0.8690` (73/84);
  `independence_warning`: `independent_clean_holdout=true`, `sha256_overlap_train_test=0`,
  `content_dhash_le6_overlap_train_test=0`, kèm message `DATA_FREEZE_V3`.
  Ghi chú nêu rõ ID 54/55 (Đèn xanh/Đèn đỏ) là non-sign bị loại chủ đích khỏi train (118 box test bị loại khỏi mẫu số sign-only).
- `training`: khớp `runs/vn_traffic_yolov8s_clean_v3/args.yaml` + checkpoint (`epochs=80`, `best_epoch=75`, `imgsz=640`,
  `batch=8`, `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `mosaic=0.85`, `close_mosaic=12`,
  `data="preprocessing_output/clean_det_v3/data.yaml"`, `init_weights="yolov8s.pt"`,
  `metadata_verified_against_checkpoint=true`, `independent_clean_holdout=true`, ...).
- `classifier_training`: khớp `runs/vn_qcvn257_cls_v9/args.yaml` (`epochs=18`, `imgsz=224`, `batch=32`, `scale=0.1`,
  `auto_augment=null`, `fliplr=0.0`, `data="preprocessing_output/qcvn257_cls_v9"`, `val_top1=0.9678`,
  `val_real_top1=0.9722`).
- `archive_c0_serving`: đường dẫn + SHA256 của 3 file C0 đã lưu trữ.
- `legacy`: giữ nguyên ghi chú bản ghi cũ `metrics_backup_old.json` (file này không hiện diện trong `backend/models/`);
  không tạo/không đụng tới.

### 1.4. Kiểm tra tương thích UI/API

- `frontend/src/features/modelsPage.js` đọc từ `/api/v1/bootstrap` → `trained_metrics.evaluation`:
  `map50`, `map50_95`, `precision`, `recall`, `images`, `gt_boxes`, `dataset`, `classes_with_gt`, `total_classes`,
  `imgsz`, `nms_iou`, `ap_conf`, `agnostic_nms`, `device`, `upload_conf`, `upload_threshold` (fallback `—`),
  `training.epochs/imgsz/batch`, `model.name/sha256`. Tất cả trường chính đều có giá trị; không có `undefined`/`NaN`;
  giá trị `null` duy nhất là `classifier_training.auto_augment=null` theo đúng yêu cầu prompt.
- Phát hiện repo **chưa có route** `GET /api/v1/metrics` (chỉ có `/health`, `/bootstrap`, `/process`, `/models`).
  Đã bổ sung route read-only tối thiểu vào `backend/app/api/v1_routes.py` dùng đúng `_load_trained_metrics(eng)`:
  trả về payload `metrics.json` (HTTP 200) khi SHA checkpoint khớp, HTTP 409 nếu không khớp. **Không sửa bất kỳ file nào
  trong `backend/app/services/`** hay logic suy luận.
- Kiểm tra nhanh: `/api/v1/metrics` → HTTP 200, `model.sha256` khớp `backend/models/best.pt`,
  `evaluation.dataset="clean_det_v3/test"`, `map50=0.9587`; `/api/v1/bootstrap` → `trained_metrics_status.state="ok"`.

---

## PHẦN 2 — Xuất ONNX, kiểm chứng độ khớp số học & benchmark tốc độ

### 2.1. Gói ONNX & cấu hình export

- `.venv`: đã cài `onnx 1.23.2` và `ml_dtypes 0.7.0` bằng `pip install --no-deps` (không nâng cấp đè
  `torch 2.6.0+cu124`, `ultralytics 8.4.224`, `numpy 2.5.4`, `protobuf 6.33.2`; `onnxruntime 1.32.0` giữ nguyên).
- `onnxslim` không có → export với `simplify=False`.
- Export trên bản copy tạm trong stage dir (đã xóa bản copy tạm sau khi hoàn tất), **không ghi vào `runs/`**;
  static batch 1, `dynamic=False`, `opset=17`, `device="cpu"`. `onnx.checker.check_model` PASS cho cả 2 file.

| Model ONNX | Kích thước | Input | Output | Opset/IR | SHA256 | Bản phát hành |
|---|---:|---|---|---|---|---|
| `best_det_v3.onnx` | 44.847.479 B (42,77 MiB) | `images [1,3,640,640]` | `output0 [1,86,8400]` | 17 / 8 | `d7b457779b0208370fd513c6f1505fcc4031d9089ec4ddd358e8bc2b362574ba` | `backend/models/onnx/best_det_v3.onnx` |
| `best_cls_v9.onnx` | 23.543.385 B (22,45 MiB) | `images [1,3,224,224]` | `output0 [1,346]` | 17 / 8 | `1b58ee3a56d19fa7519ed2c6526b744e757b1ac5733707b618ea11c1140308e7` | `backend/models/onnx/best_cls_v9.onnx` |

Hai bản stage `preprocessing_output/stage3_1_model_freeze_onnx/onnx/` và bản phát hành `backend/models/onnx/`
khớp SHA256 100%.

### 2.2. Parity PyTorch vs ONNX

Artifact: `preprocessing_output/stage3_1_model_freeze_onnx/onnx_parity_and_benchmark.json`.

**Detector** — 20 ảnh đầu `clean_det_v3/test` (`0005.png … 0135.png`), cùng `imgsz=640, conf=0.25, iou=0.7`,
PyTorch CPU vs YOLO ONNX Runtime CPU:

| Chỉ số | Kết quả |
|---|---:|
| Tổng box PyTorch / ONNX | 25 / 25 |
| Box khớp 1-1 với IoU ≥ 0.90 | **25 / 25 = 100,0%** |
| Class top-1 khớp trên box đã khớp | **25 / 25 = 100,0%** |
| Class top-1 theo ảnh (rank-1 box) | **20 / 20 = 100,0%** |
| IoU min / mean của cặp khớp | 0.984358 / 0.992112 |
| Confidence abs diff max / mean | **0.010849 / 0.001926** |

**Classifier** — 50 crop thật (`_r`) phân tầng đều trên 2.160 crop thật của `qcvn257_cls_v9/val` (77 lớp có crop thật),
`imgsz=224`, PyTorch CPU vs ONNX Runtime CPU:

| Chỉ số | Kết quả |
|---|---:|
| Top-1 khớp | **50 / 50 = 100,0%** (target ≥ 99% → **PASS**) |
| Tên 346 lớp PyTorch vs ONNX | Khớp 100% |
| Max abs diff xác suất | **2,0862 × 10⁻⁶** |
| Mean abs diff xác suất (trung bình theo crop / max) | 6×10⁻¹⁰ / 1,23×10⁻⁸ |
| Top-1 confidence abs diff max / mean | 2,086×10⁻⁶ / 1×10⁻⁷ |

### 2.3. Benchmark tốc độ (ms/ảnh & FPS)

Môi trường: Python 3.13.6, torch 2.6.0+cu124, CUDA khả dụng `NVIDIA GeForce RTX 2050` (1 GPU), onnxruntime 1.32.0,
`available_providers = ["AzureExecutionProvider", "CPUExecutionProvider"]` → **không có `CUDAExecutionProvider`**,
do đó không đo ONNX Runtime GPU (không cài thêm onnxruntime-gpu để tránh thay đổi môi trường).
Raw benchmark đo **forward model trực tiếp** sau 5 lần warmup, không gồm đọc/resize/normalize ảnh; CUDA được
synchronize trước/sau mỗi lần đo; H2D copy thực hiện trước `t0`. PyTorch CPU dùng 10 threads mặc định;
ONNX Runtime CPU cấu hình tường minh `intra_op=4, inter_op=1` để tránh oversubscription CPU hybrid 10 core/16 logical.
FPS ước lượng = `1000 / mean_ms` cho xử lý tuần tự. Đây là số đo một lượt trên laptop hiện tại; giá trị CPU có thể dao động
theo tải máy.

**Detector raw (`640×640`, 50 ảnh `clean_det_v3/test`):**

| Backend | Mean (ms) | P50 (ms) | P95 (ms) | FPS (từ mean) | Ghi chú |
|---|---:|---:|---:|---:|---|
| PyTorch CUDA (RTX 2050) | **21,72** | 21,68 | 24,17 | **46,04** | `device=cuda` |
| PyTorch CPU | 465,48 | 464,34 | 498,58 | 2,15 | 10 threads |
| ONNX Runtime CPU | 406,39 | 395,42 | 460,77 | 2,46 | `CPUExecutionProvider`, intra=4 |
| ONNX Runtime GPU | — | — | — | — | Không khả dụng (`CUDAExecutionProvider` absent) |

**Classifier raw (`224×224`, 100 crop thật `qcvn257_cls_v9/val`):**

| Backend | Mean (ms) | P50 (ms) | P95 (ms) | FPS (từ mean) | Ghi chú |
|---|---:|---:|---:|---:|---|
| PyTorch CUDA (RTX 2050) | **15,49** | 14,70 | 25,30 | **64,57** | `device=cuda` |
| PyTorch CPU | 75,01 | 73,95 | 82,10 | 13,33 | 10 threads |
| ONNX Runtime CPU | **35,61** | 33,49 | 51,27 | **28,08** | `CPUExecutionProvider`, intra=4; nhanh hơn PyTorch CPU ~2,1× |
| ONNX Runtime GPU | — | — | — | — | Không khả dụng |

**End-to-End Pipeline `TrafficSignVisionEngine` với `C2` đã deploy trong `backend/models/`** — 20 ảnh đầu
`clean_det_v3/test` trên GPU RTX 2050 (`detector_device="0"`, `classifier_device="0"`), 5 warmup mỗi mode,
wall-clock `process_frame` đầy đủ (tiền xử lý + YOLO + classifier/verifier/fallback + hậu xử lý):

| Mode | Mean (ms) | P50 (ms) | P95 (ms) | FPS ước lượng | Detections | Trạng thái |
|---|---:|---:|---:|---:|---:|---|
| `upload` (full pipeline) | **1207,88** | 497,09 | 4599,18 | **0,83** | 24 (19 ảnh có biển) | 19 `ok`, 1 `no_sign` (`0061.png`), 0 inference error |
| `fast_stream` | **131,03** | 135,13 | 184,22 | **7,63** | 24 (19 ảnh có biển) | 19 `ok`, 1 `no_sign` (`0061.png`), 0 inference error |

Ghi chú: `0061.png` là ảnh không có biển nên trả `inference.status="no_sign"` (không phải lỗi); p95 `upload` cao do
một số ảnh khó chạy fallback/tiling lâu (max 7453 ms ở `0061.png`, tương tự hành vi vốn có trên ảnh không biển).

---

## PHẦN 3 — Kiểm thử toàn diện, API smoke test & khóa `MODEL_FREEZE_V3_MANIFEST.json`

### 3.1. Cập nhật đúng 2 test metadata/provenance

- `backend/tests/test_fix_05_clean_retrain.py`: kiểm tra `backend/models/archive_c0_serving/` còn đúng
  `OLD_DET_SHA` (`a57ea692…94ec`), `OLD_CLS_SHA` (`09b5bd8d…90e6`), `OLD_METRICS_SHA` (`3ea4b03b…3728`) và
  `archive_manifest.json`; đồng thời `backend/models/best.pt` = `C2_DET_SHA` (`0c1905ac…2618`),
  `best_cls257.pt` = `C2_CLS_SHA` (`cf915d69…285a`), `best_cls257_prev.pt` giữ nguyên. **3/3 PASS**.
- `backend/tests/test_root_cause_metadata.py`: kiểm tra `metrics.json` schema v2 khớp SHA256 checkpoint `C2`,
  `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `epochs=80`, `best_epoch=75`, `independent_clean_holdout=true`,
  `metadata_verified_against_checkpoint=true`, metadata classifier v9, số liệu evaluation/end-to-end/
  independence_warning và archive C0. **5/5 PASS**.

Không sửa file test nào khác.

### 3.2. Toàn bộ 25 file backend CPU test (trừ `test_fix_08_recognition.py`)

Chạy tuần tự bằng `.venv/Scripts/python.exe`, `VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=""`;
log đầy đủ từng file tại `preprocessing_output/stage3_1_model_freeze_onnx/backend_test_logs/`.
Kết quả: **17 PASS / 8 FAIL / 25 file** (không có timeout).

| # | File test | Kết quả | Ghi chú / assertion fail |
|---:|---|---|---|
| 1 | `test_bbox_and_pipeline.py` | **FAIL** | `test_debug_mode_off_by_default`: `assert proposals, "debug must list YOLO proposals"` — `duong-sat.jpg` cho 0 detection nên debug không có YOLO proposal |
| 2 | `test_data_cleaning_v3.py` | PASS | 13/13 checks |
| 3 | `test_data_integrity.py` | PASS | 3 checks |
| 4 | `test_eval_target.py` | PASS | 3 checks (mock only) |
| 5 | `test_fix_01_auxiliary_verified.py` | **FAIL** | `test_1853_primary_preserved_auxiliary_not_verified` line 180: `assert aux` — `1853.jpg` chỉ có `P.106a` verified, không có `S.508*` auxiliary review-only |
| 6 | `test_fix_02_multiscale_and_verifier.py` | **FAIL** | 3/5 fail: (a) `test_red_2a_1120_multiscale_conflict` line 208: không có proposal `reject_reason="multiscale_weak_classifier_conflict"` trên `1120.jpg` (C2 chỉ có `CLS-11` review, reject reason `covered_by_existing`); (b) `test_red_2b_duong_sat_and_w211a_verified` line 327: `duong-sat.jpg` trả `[]` thay vì `R.122` verified; (c) `test_2b_negative_controls` line 367: ảnh Da Lat chỉ trả `R.303` verified, thiếu `I.452` review `guide_rule` |
| 7 | `test_fix_03_small_rescue_p2.py` | PASS | 4/4 checks |
| 8 | `test_fix_04_mapping_and_clean_split.py` | PASS | 3/3 checks |
| 9 | `test_fix_05_clean_retrain.py` | PASS | 3/3 checks (đã cập nhật metadata C2/C0 archive) |
| 10 | `test_fix_06_current_audit.py` | **FAIL** | `test_1424_runtime_mapping_and_concordant_flag` line 321: `"default must keep concordant_review_gate off"` — C2 detector tạo sẵn `P.130` bbox `[293,140,349,163]`, verified=true, code_source=`yolo` ngay cả khi gate tắt |
| 11 | `test_fix_07_post_train_ab.py` | **FAIL** | `test_red_1424_content_bbox_touches_edge` line 73: `source_bbox_raw` = `[293.0, 140.0, 349.0, 163.0]` thay vì `[295.0, 140.0, 349.0, 164.0]` (các assert `touches_content_edge`/`touches_edge` trước đó đều PASS) |
| 12 | `test_icon_regression.py` | **FAIL** | `test_street_regressions` line 474: `('duong-sat.jpg', [])` — kỳ vọng có `R.122`; các test icon/board khác PASS |
| 13 | `test_inference_device.py` | PASS | 4 checks (CPU fallback) |
| 14 | `test_metrics_provenance.py` | PASS | metrics chỉ trả khi khớp SHA checkpoint |
| 15 | `test_postprocessing.py` | PASS | 5 checks |
| 16 | `test_preprocessing_root_cause.py` | PASS | 5/5 checks |
| 17 | `test_real_eval_partition.py` | PASS | 4 checks |
| 18 | `test_recognition_cases.py` | **FAIL** | `test_value_classes` line 230: `P.115-10t.png` → classifier trả `P.127-10` (score 0.6069; `P.115-10t` 0.3908) thay vì `P.115-10t` |
| 19 | `test_root_cause_fixes.py` | PASS | 7/7 checks |
| 20 | `test_root_cause_metadata.py` | PASS | 5/5 checks (đã cập nhật metadata C2) |
| 21 | `test_sign_segmentation.py` | PASS | 4 checks |
| 22 | `test_train_safety.py` | PASS | Training scripts safety |
| 23 | `test_upload_pipeline_regressions.py` | PASS | 16 checks |
| 24 | `test_v7_regressions.py` | **FAIL** | `test_user_preview_and_rois` line 162: `preview_316x166` chỉ có 5 detection `[W.201a, W.208, R.122, P.106a, R.301d]` thay vì 8 ô bảng `2×4` |
| 25 | `test_vision_api.py` | PASS | API/debug/fast_stream static-image checks |

**Chi tiết 8 file FAIL (trung thực 100%, không tắt/hạ chuẩn test; để xử lý riêng ở Bước 3.2):**

1. `test_bbox_and_pipeline.py` — `test_debug_mode_off_by_default` (dòng 194): `duong-sat.jpg` không có detection
   dưới C2 nên `on["debug"]["yolo_proposals"]` rỗng; `assert proposals` fail.
2. `test_fix_01_auxiliary_verified.py` — `test_1853_primary_preserved_auxiliary_not_verified` (dòng 180):
   `1853.jpg` chỉ trả 1 box `P.106a` [346,313,445,413], verified=true; thiếu box `S.508*` auxiliary review-only.
3. `test_fix_02_multiscale_and_verifier.py` — 3/5 fail:
   - `test_red_2a_1120_multiscale_conflict` (dòng 208): `1120.jpg` chỉ có `CLS-11` [358,174,510,359] review;
     proposal multiscale duy nhất bị `covered_by_existing`, không sinh `multiscale_weak_classifier_conflict`.
   - `test_red_2b_duong_sat_and_w211a_verified` (dòng 327): `duong-sat.jpg` trả `[]`, thiếu `R.122` verified.
   - `test_2b_negative_controls` (dòng 367): ảnh Da Lat (`Road_sign,_Tran_Hung_Dao…Da_Lat.JPG`) chỉ trả `R.303`
     [90,101,116,127] verified, thiếu `I.452` review-only code_source=`guide_rule`.
4. `test_fix_06_current_audit.py` — `test_1424_runtime_mapping_and_concordant_flag` (dòng 321): gate mặc định
   đã có `P.130` [293,140,349,163] verified=true code_source=`yolo` (C2 detector nhận trực tiếp), nên điều kiện
   “default must keep concordant_review_gate off” fail; khi bật gate cũng không đổi box này.
5. `test_fix_07_post_train_ab.py` — `test_red_1424_content_bbox_touches_edge` (dòng 73): box C2 lệch 2 px trái/
   1 px dưới so với toạ độ kỳ vọng cũ; `touches_content_edge` và `touches_edge` vẫn PASS.
6. `test_icon_regression.py` — `test_street_regressions` (dòng 474): `duong-sat.jpg` trả `[]` thay vì có `R.122`.
7. `test_recognition_cases.py` — `test_value_classes` (dòng 230): `P.115-10t.png` bị classifier C2 đọc thành
   `P.127-10` (0.6069; top-2 `P.115-10t` 0.3908), không đạt expected `P.115-10t`.
8. `test_v7_regressions.py` — `test_user_preview_and_rois` (dòng 162): `preview_316x166` chỉ trả 5 box
   (`W.201a [15,98,78,154]`, `W.208 [13,17,73,70]`, `R.122 [242,17,295,70]`, `P.106a [166,14,225,72]`,
   `R.301d [90,13,151,73]`) thay vì đủ 8 ô bảng; test dừng ở assert độ dài nên chưa tới assert `board`.

### 3.3. Node frontend tests

`node --test frontend/tests/*.test.mjs` → exit 0, **13/13 PASS**, 0 fail, 0 skipped.
Log: `preprocessing_output/stage3_1_model_freeze_onnx/node_tests.log` (`node_test_results.json`).

### 3.4. API Smoke Test (Flask test client)

Artifact: `preprocessing_output/stage3_1_model_freeze_onnx/api_smoke_test.json` — **all_pass=true**, không cần daemon nền.

| Case | HTTP | Kết quả | Kiểm tra |
|---|---:|---|---|
| `GET /api/v1/health` | 200 | `status=ok`, `yolo_loaded=true`, `classifier_loaded=true`, 82 lớp YOLO, 346 lớp classifier, `inference_errors=[]` | PASS |
| `GET /api/v1/metrics` | 200 | `schema_version=2`, `dataset=clean_det_v3/test`, `map50=0.9587`, `map50_95=0.8157`, `e2e_tp=2434`; SHA detector/classifier khớp file đang deploy; main fields không null/NaN | PASS |
| `POST /api/v1/process` — street `clean_det_v3/test/images/0005.png` (multipart, `UPLOAD_PARAMS`) | 200 | JSON hợp lệ; 1 detection `P.131a`, device `0`/`0`, `inference.status="ok"`, không lỗi | PASS |
| `POST /api/v1/process` — `constructed_board` 316×166 (sinh bằng `make_board(316,166)`) | 200 | JSON hợp lệ; 8/8 detection `[P.106a, W.201a, W.210, R.303, R.308b, P.139, W.208, R.122]`; `board={rows:2, cols:4, count:8, missing_cells:0}`; `inference.status="ok"` | PASS |
| `POST /api/v1/process` — ảnh âm sạch `negatives_extra_50` (`bg_00162.jpg`) | 200 | JSON hợp lệ; **0 detection**, `codes=[]`, `detections_count=0`, `inference.status="no_sign"` | PASS |

Ảnh bảng dựng dùng cho smoke test được lưu tại
`preprocessing_output/stage3_1_model_freeze_onnx/api_smoke_inputs/constructed_board_316x166.png`
(SHA256 ghi trong JSON).

### 3.5. Khóa `MODEL_FREEZE_V3_MANIFEST.json` & xác nhận toàn vẹn

Artifact: `preprocessing_output/stage3_1_model_freeze_onnx/MODEL_FREEZE_V3_MANIFEST.json`
SHA256 **`35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a`**.
`integrity_verification.json`: **12/12 checks PASS**, `status="FROZEN"`.

- **DATA_FREEZE_V3 nguyên vẹn 100%**: `preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json`
  SHA256 không đổi `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d`; **8/8 file** trong
  `file_sha256` khớp size + SHA256; **0 file `.cache`/`.npy`** trong `clean_det_v3/` và `qcvn257_cls_v9/`.
- Mtime mới nhất trước freeze: `clean_det_v3/` = `2026-12-16T18:53:27`; `qcvn257_cls_v9/` = `2026-12-16T21:16:16`
  (freeze timestamp `2026-12-16T21:18:56`).
- Counts nguyên vẹn: `clean_det_v3` train 7.235 ảnh/7.235 nhãn, val 1.570/1.570, test 1.560/1.560;
  `qcvn257_cls_v9` train 53.475 ảnh, val 4.630 ảnh.
- `backend/models/` sau deploy: `best.pt` `0c1905ac…2618`, `best_cls257.pt` `cf915d69…285a`,
  `metrics.json` `15ca4391…6625`, `best_cls257_prev.pt` `89df06d9…cf1d6` không đổi.
- `archive_c0_serving/`: đủ 4 file (3 file C0 + `archive_manifest.json`), SHA256 C0 khớp 100%.
- `backend/models/onnx/` và `stage3_1_model_freeze_onnx/onnx/`: 2 file ONNX khớp SHA stage ↔ backend 100%.
- `runs/.../weights/best.pt` của `vn_traffic_yolov8s_clean_v3` và `vn_qcvn257_cls_v9` khớp SHA C2 đã deploy;
  không ghi vào `runs/`.
- Tất cả artifact bắt buộc hiện diện.

---

## Artifact & đường dẫn

- Báo cáo: `docs/STAGE3_1_MODEL_FREEZE_AND_ONNX.md`
- Manifest khóa: `preprocessing_output/stage3_1_model_freeze_onnx/MODEL_FREEZE_V3_MANIFEST.json`
  (SHA256 `35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a`)
- Bằng chứng backup/deploy: `preprocessing_output/stage3_1_model_freeze_onnx/part1_backup_deploy.json`;
  `backend/models/archive_c0_serving/archive_manifest.json`
- ONNX & parity/benchmark: `preprocessing_output/stage3_1_model_freeze_onnx/onnx_export.json`,
  `onnx_parity_and_benchmark.json`, `onnx/best_det_v3.onnx`, `onnx/best_cls_v9.onnx`;
  bản phát hành `backend/models/onnx/best_det_v3.onnx`, `best_cls_v9.onnx`
- Test backend: `preprocessing_output/stage3_1_model_freeze_onnx/backend_test_results.json`,
  `backend_test_failure_details.json`, `backend_test_logs/*.log` (25 log file)
- Test Node: `preprocessing_output/stage3_1_model_freeze_onnx/node_test_results.json`, `node_tests.log`
- API smoke: `preprocessing_output/stage3_1_model_freeze_onnx/api_smoke_test.json`,
  `api_smoke_test.log`, `api_smoke_inputs/constructed_board_316x166.png`
- Toàn vẹn: `preprocessing_output/stage3_1_model_freeze_onnx/integrity_verification.json`
- Model đang phục vụ: `backend/models/best.pt`, `backend/models/best_cls257.pt`, `backend/models/metrics.json`,
  `backend/models/onnx/`
