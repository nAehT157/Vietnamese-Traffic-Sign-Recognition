# Stage 2.1 — Train detector sạch `vn_traffic_yolov8s_clean_v3` & kiểm định `val` + Acceptance 7/7

Ngày: 17/12/2026. Artifact: `preprocessing_output/stage2_1_det_v3/`, run: `runs/vn_traffic_yolov8s_clean_v3/`.
Thực hiện tuần tự Phần 1 → 2 → 3 theo `PROMPT_OPENCODE_STAGE2_1_TRAIN_DET_V3.md`.

Ràng buộc đã giữ nguyên 100%:

- Không sửa/xóa file nào trong `preprocessing_output/clean_det_v3/`, `preprocessing_output/qcvn257_cls_v9/`,
  `preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json`, `dataset/`, `official82/`, `clean_det_v2/`.
- Không thay đổi `backend/models/` (`best.pt`, `best_cls257.pt`, `best_cls257_prev.pt`, `metrics.json`) và
  không sửa logic suy luận trong `backend/app/`.
- Không chạm `clean_det_v3/test` (chỉ đếm thư mục ở preflight/kiểm tra cuối: 1.560 ảnh / 1.560 nhãn, mtime cũ nhất
  và mới nhất đều trước mốc freeze).
- Không ghi đè `runs/vn_traffic_yolov8s_clean_v2/` hay `preprocessing_output/fix_05_clean_retrain_ab/`.
- Khóa cứng augmentation bảo toàn hướng: `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `mixup=0.0`,
  `copy_paste=0.0`, `amp=True`, `cos_lr=True`, `plots=True`.

---

## PHẦN 1 — Preflight & nâng cấp `scripts/_impl/train_official82.py`

Artifact preflight: `preprocessing_output/stage2_1_det_v3/preflight.json` — `all_checks_pass=true`.

- `clean_det_v3/data.yaml` SHA256 `5bf4dc9a01263c0c1662b4ade1e89b2e44ce670ce311dc4c2fe6a8121ee1ef5e`
  khớp `DATA_FREEZE_V3_MANIFEST.json`; `_cleaning_manifest.json` SHA256
  `eb89d6ffde866dd8ff47bf950a8e8a038cd2feecf8061694870a8f8287b3f1d6` khớp manifest.
- GPU: CUDA khả dụng, `NVIDIA GeForce RTX 2050`, 4.294.508.544 B (~4 GB), torch `2.6.0+cu124`.
- Trọng số khởi tạo `yolov8s.pt` COCO pretrained (local cache
  `preprocessing_output/fix_05_clean_retrain_ab/weights_base/yolov8s.pt`, SHA256
  `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a`),
  `inherits_official82_overlap=false`, khác `backend/models/best.pt`.
- Đã chụp SHA256 4 file `backend/models/` trước khi chạy (trùng khớp `checkpoint_sha256` của freeze manifest).
- Đã chụp số lượng `clean_det_v3/test` chỉ bằng cách đếm thư mục: 1.560 ảnh, 1.560 nhãn.

Thay đổi trong `scripts/_impl/train_official82.py` (giữ tương thích ngược):

- Thêm đủ cờ CLI và defaults: `--mosaic 0.3`, `--close-mosaic 12`, `--patience 15`, `--hsv-h 0.015`,
  `--hsv-s 0.6`, `--hsv-v 0.4`, `--degrees 5.0`, `--translate 0.1`, `--scale 0.5`, `--seed 0`,
  `--resume ""`, `--summary-out ""`.
- Khóa cứng trong `model.train(...)`: `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `mixup=0.0`,
  `copy_paste=0.0`, `amp=True`, `cos_lr=True`, `plots=True`.
- Khi truyền `--summary-out`: chỉ ghi `run_dir/train_summary.json` và đường dẫn `--summary-out`; không ghi
  `preprocessing_output/fix_05_clean_retrain_ab/detector_train_summary.json` (đã xác nhận file này không tồn tại).
- Thêm `_install_frozen_dataset_cache_guard()` (monkeypatch `ultralytics.data.dataset.save_dataset_cache_file`):
  bỏ qua ghi `labels.cache` dưới cây `clean_det_v3/` nhưng vẫn gán `x["version"] = version` để Ultralytics 8.4.224
  chạy bình thường. Guard cũng được dùng lại cho bước `model.val` ở Phần 3.
- Test liên quan: `backend/tests/test_fix_05_clean_retrain.py` 3/3 PASS; `backend/tests/test_root_cause_metadata.py`
  5/5 PASS.

---

## PHẦN 2 — Train `vn_traffic_yolov8s_clean_v3`

Lệnh train đúng prompt, GPU 0, không OOM (không phải hạ batch):

```text
--run-name vn_traffic_yolov8s_clean_v3 --data preprocessing_output/clean_det_v3/data.yaml
--init-weights yolov8s.pt --device 0 --imgsz 640 --batch 8 --workers 2 --epochs 80
--patience 20 --mosaic 0.85 --close-mosaic 12 --hsv-h 0.015 --hsv-s 0.6 --hsv-v 0.4
--degrees 5.0 --translate 0.1 --scale 0.5 --seed 0
--summary-out preprocessing_output/stage2_1_det_v3/detector_v3_train_summary.json
```

Kết quả thực tế (`runs/vn_traffic_yolov8s_clean_v3/args.yaml`, `results.csv`, log
`preprocessing_output/stage2_1_det_v3/train_det_v3.log`):

| Hạng mục | Giá trị |
|---|---|
| Số epoch chạy | **80/80** (không dừng sớm, không OOM/crash) |
| Best epoch (theo fitness/mAP50-95) | **75** (0-indexed 74) — `results.csv`: P 0.93124 / R 0.91897 / mAP50 0.94446 / mAP50-95 0.79572 |
| Epoch cuối 80 | P 0.93152 / R 0.91594 / mAP50 0.94362 / mAP50-95 0.79393 |
| Thời gian train | **17.482,54 s** (~4 h 51 m 22,5 s; log Ultralytics ghi 4.841 giờ) |
| `imgsz` / `batch` / `workers` | 640 / 8 / 2 (GPU `NVIDIA GeForce RTX 2050` 4 GB) |
| Augmentation | mosaic 0.85, close_mosaic 12, hsv 0.015/0.6/0.4, degrees 5.0, translate 0.1, scale 0.5, seed 0; fliplr/flipud/erasing/mixup/copy_paste = 0.0 |
| `best.pt` | `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt`, 22.584.804 B, SHA256 **`0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`** |
| `last.pt` | 22.584.804 B, SHA256 `670841d017a41757740bb708e97539815ec340539133d42b9e7768820d4d34d8` |
| Artifact bắt buộc | `results.csv`, `args.yaml`, `results.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png` — đủ; kèm `BoxP_curve.png`, `BoxR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, batch plots |
| Summary | `runs/vn_traffic_yolov8s_clean_v3/train_summary.json` và `preprocessing_output/stage2_1_det_v3/detector_v3_train_summary.json` (SHA best khớp; `deployed=false`) |
| Frozen cache | 0 file `labels.cache` trong `clean_det_v3/` sau train; không file nào trong `clean_det_v3/` có mtime sau freeze |

---

## PHẦN 3 — Kiểm định `clean_det_v3/val`, Confusion Matrix & Acceptance

### 3.1. Val detector-only (`clean_det_v3/val`, 1.570 ảnh, 2.753 box)

Artifact: `preprocessing_output/stage2_1_det_v3/val_metrics_and_confusion.json` (log
`val_metrics_and_confusion.log`, plots trong `val_runs/det_v3/` và `val_runs/det_v2/`).

- Chạy `model.val(data=preprocessing_output/clean_det_v3/data.yaml, split="val", imgsz=640, device=0)`
  cho `det_v3` (`best.pt` SHA `0c1905ac…2618`) và đối chứng `clean_v2`
  (`runs/vn_traffic_yolov8s_clean_v2/weights/best.pt` SHA `1ee5d923dfff6e08bf00791bbd19c8237d5ff1752e2cb6e11dafaaa4493b30ff`).
- Ghi chú kỹ thuật: Ultralytics 8.4.224 chỉ tính `confusion_matrix.process_batch` khi `plots=True`, nên bước
  val đã dùng `plots=True` (khác chữ `plots=False` trong prompt) để có Confusion Matrix thật; mọi plot ghi vào
  `preprocessing_output/stage2_1_det_v3/val_runs/`, không ghi vào dataset/run cũ. Không chạm `test`.
- Không tạo `labels.cache` trong `clean_det_v3` (guard đã cài trước khi `model.val`).

**Bảng chỉ số chính (trên cùng `clean_det_v3/val`, 2.753 box, 82 lớp có mặt):**

| Phạm vi | Detector | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| **82-class raw** | **det_v3 (clean_v3)** | **0.9312** | **0.9190** | **0.9445** | **0.7969** |
| 82-class raw | clean_v2 (đối chứng, tham khảo) | 0.9445 | 0.9455 | 0.9713 | 0.8497 |
| **80-class sign-only** (loại ID 54, 55) | **det_v3 (clean_v3)** | **0.9544** | **0.9420** | **0.9681** | **0.8168** |
| 80-class sign-only (loại ID 54, 55) | clean_v2 (đối chứng, tham khảo) | 0.9450 | 0.9484 | 0.9735 | 0.8569 |

- 2 lớp đèn `ID 54` (Đèn xanh, 64 box val) và `ID 55` (Đèn đỏ, 49 box val) đều có `AP=0` (bị xóa chủ đích khỏi
  train) → kéo mạnh trung bình 82-class; khi loại 2 lớp này, Precision của det_v3 tăng từ 0.9312 lên 0.9544.
- **Lưu ý minh bạch rò rỉ (đối chứng `clean_v2`):** `clean_v2` được train trên split cũ có giao một phần nguồn với
  `clean_det_v3/val` mới, nên điểm `clean_v2` trên `v3/val` chỉ là **tham khảo cận trên**, không phải ước lượng
  tổng quát hóa độc lập. `det_v3` train trên `clean_det_v3/train` đã tách nguồn sạch khỏi `val` (`parent_in_val_test=0`).
- Confusion Matrix `det_v3` shape `[83, 83]` (index 82 = background), tổng đường chéo TP = 2.539/2.753 box.
- Val plots: `runs/vn_traffic_yolov8s_clean_v3/confusion_matrix_normalized.png`, `BoxPR_curve.png`, `results.png`;
  bản val lại: `preprocessing_output/stage2_1_det_v3/val_runs/det_v3/`.

**Top 15 lớp biển yếu nhất theo AP@50 (`det_v3`, 80-class sign-only):**

| # | Class ID | Lớp | Box val | AP@50 | AP@50-95 | Precision | Recall |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 15 | Biển Cấm Hạn chế chiều cao | 61 | 0.4827 | 0.3773 | 1.000 | 0.418 |
| 2 | 61 | Giới hạn tốc độ 20km/h | 4 | 0.7525 | 0.5653 | 0.935 | 0.750 |
| 3 | 28 | Cua gấp phải | 34 | 0.8197 | 0.6499 | 1.000 | 0.670 |
| 4 | 31 | Cấm xe máy rẻ phải | 6 | 0.8317 | 0.5916 | 1.000 | 0.752 |
| 5 | 0 | Cấm đi ngược chiều | 81 | 0.8584 | 0.6323 | 0.871 | 0.668 |
| 6 | 39 | Giới hạn tốc độ 50km/h | 47 | 0.8630 | 0.7404 | 1.000 | 0.642 |
| 7 | 2 | Giới hạn tốc độ 40km/h | 49 | 0.9002 | 0.6766 | 1.000 | 0.820 |
| 8 | 56 | Đi theo vòng xuyến | 52 | 0.9006 | 0.8209 | 0.985 | 0.885 |
| 9 | 60 | Giới hạn tốc độ 120km/h | 12 | 0.9109 | 0.8429 | 1.000 | 0.893 |
| 10 | 65 | Nơi quay đầu xe | 31 | 0.9120 | 0.6903 | 1.000 | 0.735 |
| 11 | 32 | Giao nhau với đường ưu tiên | 19 | 0.9153 | 0.7139 | 0.782 | 1.000 |
| 12 | 4 | Cấm xe tải | 80 | 0.9237 | 0.8429 | 0.700 | 1.000 |
| 13 | 14 | Biển phân làn | 49 | 0.9291 | 0.7626 | 0.921 | 0.918 |
| 14 | 27 | Cua gấp trái | 47 | 0.9317 | 0.7168 | 1.000 | 0.881 |
| 15 | 1 | Đi về bên phải | 77 | 0.9318 | 0.6550 | 0.984 | 0.788 |

**Top 15 cặp nhầm lẫn giữa các lớp biển (GT → Pred, từ Confusion Matrix):**

| # | GT class | Pred class | Số lần |
|---:|---|---|---:|
| 1 | 15 Biển Cấm Hạn chế chiều cao | 4 Cấm xe tải | 30 |
| 2 | 27 Cua gấp trái | 35 Đường hẹp bên phải | 5 |
| 3 | 39 Giới hạn tốc độ 50km/h | 12 Giới hạn tốc độ 60km/h | 5 |
| 4 | 2 Giới hạn tốc độ 40km/h | 12 Giới hạn tốc độ 60km/h | 4 |
| 5 | 39 Giới hạn tốc độ 50km/h | 2 Giới hạn tốc độ 40km/h | 3 |
| 6 | 6 Cấm ô tô | 16 Cấm còi | 2 |
| 7 | 20 Cấm quay đầu và rẽ trái | 6 Cấm ô tô | 2 |
| 8 | 28 Cua gấp phải | 9 Nhiều chỗ ngoặc liên tiếp | 2 |
| 9 | 29 Giao nhau với đường không ưu tiên | 73 Đường đôi | 2 |
| 10 | 62 Giới hạn tốc độ 30km/h | 41 Giới hạn tốc độ 80km/h | 2 |
| 11 | 1 Đi về bên phải | 24 Cấm đỗ xe | 1 |
| 12 | 1 Đi về bên phải | 56 Đi theo vòng xuyến | 1 |
| 13 | 2 Giới hạn tốc độ 40km/h | 18 Cấm rẽ phải | 1 |
| 14 | 19 Cấm quay đầu | 74 Cấm ô tô rẻ trái | 1 |
| 15 | 20 Cấm quay đầu và rẽ trái | 19 Cấm quay đầu | 1 |

**Top 10 lớp biển bị sót vào `background` (GT → background):**

| # | Class ID | Lớp | Số lần |
|---:|---:|---|---:|
| 1 | 28 | Cua gấp phải | 6 |
| 2 | 56 | Đi theo vòng xuyến | 5 |
| 3 | 0 | Cấm đi ngược chiều | 4 |
| 4 | 14 | Biển phân làn | 3 |
| 5 | 1 | Đi về bên phải | 2 |
| 6 | 65 | Nơi quay đầu xe | 2 |
| 7 | 2 | Giới hạn tốc độ 40km/h | 1 |
| 8 | 19 | Cấm quay đầu | 1 |
| 9 | 23 | Cấm dừng, đỗ xe | 1 |
| 10 | 24 | Cấm đỗ xe | 1 |

**Top 10 lớp báo nhầm từ `background` (background → Pred):**

| # | Class ID | Lớp | Số lần |
|---:|---:|---|---:|
| 1 | 29 | Giao nhau với đường không ưu tiên | 345 |
| 2 | 0 | Cấm đi ngược chiều | 247 |
| 3 | 23 | Cấm dừng, đỗ xe | 241 |
| 4 | 51 | Đường một chiều | 241 |
| 5 | 69 | Bến xe buýt | 192 |
| 6 | 2 | Giới hạn tốc độ 40km/h | 176 |
| 7 | 8 | Giảm tốc độ | 173 |
| 8 | 4 | Cấm xe tải | 162 |
| 9 | 1 | Đi về bên phải | 160 |
| 10 | 47 | Cảnh báo Người đi bộ cắt ngang | 155 |

Ghi chú: cặp nhầm lớn nhất (15 Cấm hạn chế chiều cao → 4 Cấm xe tải, 30 lần) cũng là nguyên nhân chính kéo
AP@50 lớp 15 xuống 0.4827 (Recall 0.418, Precision 1.000). Nhóm hạn chế tốc độ (ID 2/39/61/62) nhầm lẫn nội bộ
giữa các biển số và bị sót vào background.

### 3.2. Acceptance 7/7 + `negatives_extra_50` — tổ hợp `det_v3 + cls_v7 (serving)`

Staging tạm (chỉ copy, `backend/models/` không đổi): `preprocessing_output/stage2_1_det_v3/acceptance_det_v3/staging/S_det_v3_cls_v7/`
chứa `best.pt` (SHA `0c1905ac…2618`) + `best_cls257.pt` (SHA `09b5bd8d…90e6`), manifest
`acceptance_det_v3/staging_manifest.json`. Chạy `eval_gpu_regression_acceptance.py --negatives-strict-zero`
với `YOLO_MODELS_DIR` trỏ staging, `VISION_DEVICE=auto`, `CUDA_VISIBLE_DEVICES=0`.

Artifact:

- `acceptance_det_v3/acceptance.json`, `acceptance_det_v3/acceptance.log`
- `negatives_extra_50_det_v3.json`, `negatives_extra_50_det_v3.log`
- `acceptance_det_v3/comparison_vs_baselines.json` (đối chiếu serving & clean_v2 từ Fix 07)
- `acceptance_det_v3/failure_traces.json`, `failure_traces.md`, `failure_traces_debug.json`,
  `negative_bg_00012_trace.json`

**Kết quả chung `clean_v3 + cls_v7`: OVERALL FAIL 4/7** (PASS: `constructed_board`, `official82_focus_6`,
`gate_recognition_ab_6`, `debug_parity`; FAIL: `user_screenshot_rois`, `real_eval_6`, `negatives100`).

**Bảng đối chiếu 3 cấu hình:**

| Hạng mục | serving (`best.pt + cls_v7`) | `clean_v2 + cls_v7` | **`clean_v3 + cls_v7`** |
|---|---|---|---|
| `constructed_board` 316×166 & 700×367 | **PASS** 8/8 cả 2, board 2×4 | PASS 8/8 cả 2, board 2×4 | **PASS** 8/8 cả 2, board 2×4 (board=true, needs_review=true, verified=false) |
| `user_screenshot_rois` | **PASS**: preview 8/8 board; 3 ROI PASS | **FAIL**: preview_316 5/5 box nhưng board=None; preview_700 4/4 box board=None; 3 ROI PASS | **FAIL**: preview_316 **5/5 box**, board=None; preview_700 **5/5 box** (hơn v2 1 box), board=None; 3 ROI đơn PASS |
| `real_eval_6` | **PASS**: gt 7, det 8, matched 6, **TP 6**, wrong 0, missed 1, spurious 2; verified TP 6 | **FAIL**: det 6, **TP 4, wrong 1**, missed 2, spurious 1 (`w211a→W.205a`; `duong-sat` TP; `Da_Lat` trượt R.303) | **FAIL**: gt 7, det 6, matched 5, **TP 5, wrong 0**, missed 2, spurious 1; verified TP 5/det 6/spurious 1. **Đã sửa `w211a→W.211a`**; trượt mới `duong-sat`; `Da_Lat` đúng mã R.303 nhưng lệch box (IoU 0.378) |
| `official82_focus_6` | PASS 8/8 | PASS 8/8 | **PASS** 8/8 (1 verified, 7 review; recall 0.125) |
| `gate_recognition_ab_6` | PASS 6/6 | PASS 6/6 | **PASS 6/6** (`P.115-3t`, `P.110a`, `P.104`, `P.112`, `P.107`, `P.117`) |
| `negatives100` strict-zero | **PASS**: 0 ảnh / 0 det / 0 verified | **FAIL**: 2 ảnh / 2 det / 1 verified (`bg_00012 R.415a` verified; `bg_00377 P.124a` review) | **FAIL**: **1 ảnh / 1 det / 1 verified** (`bg_00012 R.415a` verified=true, conf 0.99); đã hết `bg_00377` |
| `debug_parity` | PASS 5/5 equal | PASS 5/5 equal | **PASS** 5/5 equal |
| **OVERALL** | **PASS 7/7** | **FAIL 4/7** | **FAIL 4/7** |
| `fast_stream` (bổ sung, không phải cổng) | full 284.9 ms (1 det `P.125`, `P.125` 1 det) / fast 104.8 ms (1 det) | full 1387.1 ms (0 det, no_sign) / fast 94.3 ms (0 det) | full **1499.8 ms (0 det, no_sign)** / fast 97.9 ms (0 det) |
| `negatives_extra_50` | 50 ảnh, **0 det / 0 verified**, 50 zero-detection | 50 ảnh, 0 det / 0 verified, 50 zero-detection | **PASS zero**: 50 ảnh, missing 0, **0 ảnh có det / 0 det / 0 verified**, 50 zero-detection (15.62 s) |

**Đối chiếu trực tiếp 3 lỗi từng làm `clean_v2` trượt:**

1. **Rớt ô bảng 2×4 (preview):** chưa khắc phục. `clean_v3` cải thiện nhẹ (preview_700 từ 4 lên 5 box; preview_316
   vẫn 5 box nhưng đổi ô `1:3 P.139` của v2 thành `1:0 W.201a`), cả 2 vẫn thiếu 3 ô hàng dưới và `board=None`.
   - Ô thiếu ở cả 2 preview: `1:1 W.210`, `1:2 R.303`, `1:3 P.139`.
   - Nguyên nhân: YOLO `det_v3` không sinh proposal cho 3 ô này; QCVN fallback có proposal nhưng bị loại:
     `W.210` → `fallback_no_verifier`; `R.303` (fallback nhận đúng mã, conf 0.99) → `fallback_category_with_yolo`;
     `P.139` → `outside_yolo_context`. Vì chỉ có 5 box xếp 2 hàng `[4, 1]`, `_detect_sign_board()` yêu cầu
     `max(row_counts)-min(row_counts) <= 1` (`backend/app/services/vision_engine.py:5204-5206`) → `board=None`,
     kéo theo `board=False`, `verified` không bị ép `false`, `needs_review` không ép `true` cho các box còn lại.
2. **Báo nhầm `negatives100`:** giảm từ 2 ảnh/2 det/1 verified xuống còn **1 ảnh/1 det/1 verified** (`bg_00012.jpg`
   → `R.415a`, conf 0.99, verified=true; cùng lỗi cũ của v2), **chưa đạt strict-zero**. `bg_00377.jpg` (P.124a) đã
   được khắc phục (0 det). Trace: YOLO v3 false-positive class 14 "Biển phân làn" với `yolo_conf=0.6335` (base)
   / 0.8688 (multiscale), classifier đồng ý score 1.0 → verified.
3. **Nhầm `w211a`:** **đã khắc phục**. `w211a-thuc-te (2).jpg` đạt 2/2 TP: `P.106a` conf 0.945 (YOLO/yolo) và
   `W.211a` conf 0.779 (YOLO phát hiện label thô 77 → postprocess `cls257` chốt `W.211a`, verified=true);
   `wrong=0` trên toàn `real_eval_6`.
4. **Hai lỗi mới/khác trên `real_eval_6`** (khiến vẫn FAIL dù wrong=0): `duong-sat.jpg` GT `R.122`
   `[282,22,360,95]` → 0 detection (YOLO `det_v3` không có prediction nào kể cả @conf 0.05; fallback bị loại
   `fallback_stop_unconfirmed`; ở clean_v2 ảnh này TP nhờ YOLO + stop_verifier); `Road_sign,_Tran_Hung_Dao...Da_Lat.JPG`
   GT `R.303` `[92,100,132,140]` → det đúng mã `R.303` nhưng bbox `[90,101,116,127]` (26×26) → IoU 0.378 < 0.5,
   tính missed=1 + spurious=1.

Bảng truy vết chi tiết từng ca (gt, pred, conf, stage, reason): `preprocessing_output/stage2_1_det_v3/acceptance_det_v3/failure_traces.md`
(kèm JSON `failure_traces.json` và debug thô `failure_traces_debug.json`).

### 3.3. Kiểm chứng toàn vẹn

Artifact: `preprocessing_output/stage2_1_det_v3/integrity_verification.json` — `all_checks_pass=true` (10/10).

| Kiểm tra | Kết quả |
|---|---|
| SHA256 `DATA_FREEZE_V3_MANIFEST.json` | Không đổi: `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d` |
| 8 file trong `file_sha256` của manifest | 8/8 size + SHA khớp (gồm `data.yaml`, `_cleaning_manifest.json`, `background_selection.json`, `clean_split_manifest.json`, decisions, reports cls_v9...) |
| `backend/models/best.pt` | 22.606.308 B, SHA `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` — khớp preflight & freeze manifest |
| `backend/models/best_cls257.pt` | 11.925.204 B, SHA `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` — khớp |
| `backend/models/best_cls257_prev.pt` | 11.920.276 B, SHA `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6` — khớp |
| `backend/models/metrics.json` | 4.364 B, SHA `3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728` — khớp |
| `clean_det_v3` counts | train 7.235/7.235, val 1.570/1.570, test 1.560/1.560 ảnh/nhãn; không file lạ; 0 `labels.cache`; không file nào mtime sau freeze (`2026-12-16T21:18:56`) |
| `clean_det_v3/test` | Chưa bị chạm: chỉ đếm thư mục, 1.560 ảnh + 1.560 nhãn, mtime mới nhất `2026-12-16T18:51:05` (trước freeze) |
| `runs/vn_traffic_yolov8s_clean_v2/` & `fix_05_clean_retrain_ab/` | Không file nào thay đổi sau mốc bắt đầu Stage 2.1 (`2026-12-16T22:40:24`); mtime mới nhất lần lượt `2026-12-16T03:09:22` và `03:09:21`; `fix_05/detector_train_summary.json` không bị ghi |
| `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt` | SHA `0c1905ac…2618` khớp `detector_v3_train_summary.json` và staging copy |

## Kết luận & danh sách artifact

- `vn_traffic_yolov8s_clean_v3` đã train sạch đủ 80 epoch trên GPU, `best.pt` SHA
  `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`; val sạch: 82-class raw
  P 0.9312 / R 0.9190 / mAP50 0.9445 / mAP50-95 0.7969; 80-class sign-only P 0.9544 / R 0.9420 /
  mAP50 0.9681 / mAP50-95 0.8168. Đối chứng `clean_v2` trên cùng `v3/val` cao hơn về mAP50-95 (0.8497 raw /
  0.8569 sign-only) nhưng chỉ là cận trên tham khảo do rò rỉ nguồn với split mới.
- End-to-end `det_v3 + cls_v7`: `negatives_extra_50` đạt 0 det/0 verified (50/50); `w211a` đã sửa (0 wrong);
  `constructed_board`, `official82_focus_6`, `gate_recognition_ab_6`, `debug_parity` PASS. Tuy nhiên Acceptance
  vẫn **FAIL 4/7**: preview bảng 2×4 chỉ 5/8 box + `board=None` (ô `W.210`, `R.303`, `P.139` không có box cuối
  cùng do YOLO miss + fallback bị loại), `real_eval_6` TP 5/wrong 0 (miss `duong-sat` R.122; `Da_Lat` R.303 lệch
  box IoU 0.378), `negatives100` còn 1 FP verified `bg_00012 → R.415a`. Vì vậy **chưa đủ điều kiện thay
  `backend/models/best.pt`** (và theo ràng buộc, `backend/models/` vẫn nguyên trạng 100%).

Artifact chính:

- `docs/STAGE2_1_DET_V3_REPORT.md` (báo cáo này)
- `preprocessing_output/stage2_1_det_v3/preflight.json`, `detector_v3_train_summary.json`, `train_det_v3.log`
- `preprocessing_output/stage2_1_det_v3/val_metrics_and_confusion.json`, `val_metrics_and_confusion.log`, `val_runs/`
- `preprocessing_output/stage2_1_det_v3/acceptance_det_v3/` (`acceptance.json`, `acceptance.log`,
  `comparison_vs_baselines.json`, `failure_traces.json`, `failure_traces.md`, `failure_traces_debug.json`,
  `negative_bg_00012_trace.json`, `staging_manifest.json`, `staging/S_det_v3_cls_v7/`)
- `preprocessing_output/stage2_1_det_v3/negatives_extra_50_det_v3.json`, `negatives_extra_50_det_v3.log`
- `preprocessing_output/stage2_1_det_v3/integrity_verification.json`
- `runs/vn_traffic_yolov8s_clean_v3/` (`weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`,
  `results.png`, `confusion_matrix_normalized.png`, `confusion_matrix.png`, `BoxPR_curve.png`, curves, batch plots,
  `train_summary.json`)
