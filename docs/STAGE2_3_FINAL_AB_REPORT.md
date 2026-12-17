# Stage 2.3 — Mở niêm phong `clean_det_v3/test`, A/B cuối `C0 / C1 / C2` & khuyến nghị Model Freeze

Ngày: 17/12/2026. Artifact: `preprocessing_output/stage2_3_final_ab/`.
Thực hiện tuần tự Phần 1 → 2 → 3 theo `PROMPT_OPENCODE_STAGE2_3_FINAL_AB_AND_FREEZE.md`.
`clean_det_v3/test` được mở đúng 1 lượt cho đánh giá cuối; không chỉnh ngưỡng/code theo test; không sửa dữ liệu đóng băng;
không ghi đè `backend/models/` hay `backend/app/`.

---

## PHẦN 1 — Preflight, staging 3 tổ hợp & detector-only raw `test`

### 1.1. Preflight (`preprocessing_output/stage2_3_final_ab/preflight.json`) — 11/11 checks PASS

- SHA256 `DATA_FREEZE_V3_MANIFEST.json` không đổi:
  `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d`; **8/8** file trong `file_sha256` khớp size + SHA.
- 4 file `backend/models/` khớp freeze manifest: `best.pt` `a57ea692…94ec`, `best_cls257.pt` `09b5bd8d…90e6`,
  `best_cls257_prev.pt` `89df06d9…1cf1d6`, `metrics.json` `3ea4b03b…3728`.
- `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt` SHA `0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618`;
  `runs/vn_qcvn257_cls_v9/weights/best.pt` SHA `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`.
- `clean_det_v3/test`: 1.560 ảnh / 1.560 nhãn; 0 file `.cache`/`.npy` trong `clean_det_v3/` và `qcvn257_cls_v9/`.
- GPU: CUDA khả dụng, `NVIDIA GeForce RTX 2050`, device 0, torch `2.6.0+cu124`.

### 1.2. Staging độc lập (`preprocessing_output/stage2_3_final_ab/staging/`, `staging_manifest.json`)

| Tổ hợp | Detector (`best.pt`) | Classifier (`best_cls257.pt`) | SHA256 (det / cls) |
|---|---|---|---|
| `C0_serving` | `backend/models/best.pt` | `backend/models/best_cls257.pt` | `a57ea692…94ec` / `09b5bd8d…90e6` |
| `C1_det_v3_cls_v7` | `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt` | `backend/models/best_cls257.pt` | `0c1905ac…2618` / `09b5bd8d…90e6` |
| `C2_det_v3_cls_v9` | `runs/vn_traffic_yolov8s_clean_v3/weights/best.pt` | `runs/vn_qcvn257_cls_v9/weights/best.pt` | `0c1905ac…2618` / `cf915d69…285a` |

Tất cả file staging đã được kiểm SHA sau khi copy (khớp nguồn 100%). `backend/models/` không bị sửa.

### 1.3. Detector-only raw `det_v3` trên `clean_det_v3/test` (đã cài cache guard)

Artifact: `det_v3_raw_test_metrics.json`, `det_v3_raw_test.log`, plots `det_v3_raw_test/` (chạy `split="test"`, `imgsz=640`,
`device=0`, `plots=True`, `project=preprocessing_output/stage2_3_final_ab`, `name=det_v3_raw_test`, 56,7s; 0 `labels.cache`).

| Phạm vi | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| **82-class raw** | **0.932694** | **0.903477** | **0.935306** | **0.795775** |
| **80-class sign-only** (loại ID 54, 55) | **0.956012** | **0.926064** | **0.958689** | **0.815669** |

- 2.871 box test; ID 54 (65 box) / ID 55 (53 box) đều AP=0 (non-sign bị xóa/flag trong train) → kéo trung bình 82-class.
- Confusion matrix: shape `[83, 83]`, tổng đường chéo TP = **2.616**/2.871 box.

**Top 10 lớp biển yếu nhất theo AP@50 (`det_v3`, test):**

| # | ID | Lớp | Box test | AP@50 | AP@50-95 | Precision | Recall |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 50 | Công trường đang thi công | 10 | 0.4678 | 0.3643 | 0.490 | 0.500 |
| 2 | 15 | Biển Cấm Hạn chế chiều cao | 43 | 0.5347 | 0.4468 | 1.000 | 0.521 |
| 3 | 32 | Giao nhau với đường ưu tiên | 19 | 0.7327 | 0.6262 | 0.979 | 0.737 |
| 4 | 57 | Giới hạn tốc độ 10km/h | 17 | 0.7624 | 0.6832 | 0.894 | 0.765 |
| 5 | 48 | Hết tất cả các lệnh cấm | 23 | 0.7822 | 0.6410 | 0.982 | 0.783 |
| 6 | 28 | Cua gấp phải | 35 | 0.8084 | 0.5986 | 0.825 | 0.629 |
| 7 | 18 | Cấm rẽ phải | 38 | 0.8332 | 0.6362 | 0.999 | 0.763 |
| 8 | 39 | Giới hạn tốc độ 50km/h | 50 | 0.8388 | 0.6905 | 0.981 | 0.780 |
| 9 | 69 | Bến xe buýt | 48 | 0.8541 | 0.6534 | 0.855 | 0.738 |
| 10 | 4 | Cấm xe tải | 85 | 0.8611 | 0.7708 | 0.783 | 0.894 |

**Top 10 cặp nhầm lẫn giữa các lớp biển trên test (GT → Pred, Confusion Matrix):**

| # | GT → Pred | Số lần |
|---:|---|---:|
| 1 | 15 Biển Cấm Hạn chế chiều cao → 4 Cấm xe tải | 20 |
| 2 | 9 Nhiều chỗ ngoặc liên tiếp → 12 Giới hạn tốc độ 60km/h | 14 |
| 3 | 18 Cấm rẽ phải → 28 Cua gấp phải | 8 |
| 4 | 39 Giới hạn tốc độ 50km/h → 12 Giới hạn tốc độ 60km/h | 5 |
| 5 | 39 Giới hạn tốc độ 50km/h → 15 Biển Cấm Hạn chế chiều cao | 5 |
| 6 | 47 Cảnh báo Người đi bộ cắt ngang → 7 Cảnh báo nguy hiểm | 5 |
| 7 | 32 Giao nhau với đường ưu tiên → 42 Giao nhau với đường sắt có rào chắn | 4 |
| 8 | 1 Đi về bên phải → 24 Cấm đỗ xe | 3 |
| 9 | 12 Giới hạn tốc độ 60km/h → 13 Cấm mô tô xe máy | 3 |
| 10 | 13 Cấm mô tô xe máy → 37 Cấm xe hai và ba bánh | 3 |

---

## PHẦN 2 — Chấm End-to-End 1 lượt duy nhất trên `clean_det_v3/test` (1.560 ảnh)

Chạy tuần tự đúng `scripts/_impl/eval_clean_holdout_fix05.py` với cùng `UPLOAD_PARAMS`, `CUDA_VISIBLE_DEVICES=0`,
`VISION_DEVICE=0`, `--data preprocessing_output/clean_det_v3/data.yaml --split test --save-detections`:

| Tổ hợp | `--models-dir` | Output JSON | Log | Kết quả chạy |
|---|---|---|---|---|
| `C0_serving` | `staging/C0_serving` | `test_C0_serving.json` | `test_C0_serving.log` | exit 0; 603,7 s (386,1 ms/ảnh) |
| `C1_det_v3_cls_v7` | `staging/C1_det_v3_cls_v7` | `test_C1_det_v3_cls_v7.json` | `test_C1_det_v3_cls_v7.log` | exit 0; 721,3 s (461,2 ms/ảnh) |
| `C2_det_v3_cls_v9` | `staging/C2_det_v3_cls_v9` | `test_C2_det_v3_cls_v9.json` | `test_C2_det_v3_cls_v9.log` | exit 0; 539,0 s (344,7 ms/ảnh) |

Đã kiểm chứng lại từng ảnh: số liệu `sign_only` và `sign_only_verified` trích lại từ `detections` + GT khớp 100% với
trường lưu trong JSON gốc (`0` mismatch); tổng sign-only GT toàn test = **2.753 box** (2.871 box trừ 118 box ID 54/55).

---

## PHẦN 3 — Phân tích A/B, tập con unseen, lỗi chi tiết & khuyến nghị Model Freeze

Artifact chính: `preprocessing_output/stage2_3_final_ab/ab_analysis.json`, `ab_analysis.md`,
`strictly_unseen_subset.json`, `integrity_verification.json`.

### 3.1. Tập con `strictly_unseen_by_C0` (không chạy lại inference)

So khớp `sha256` nguồn hoặc `content_dHash ≤ 6` (Hamming, cả `content_dhash_original` và `content_dhash_reduced8`)
của từng ảnh test (theo `_cleaning_manifest.images.test`, đối chiếu SHA thực tế của 10.050 ảnh nguồn trong
`preprocessing_output/official82/train` (1.925 ảnh) + `dataset/external_train/dataset/train` (8.125 ảnh), 8.444 SHA256
duy nhất, 0 decode fail):

- **`seen_by_C0`: 1.495 / 1.560 ảnh (95,8%)**; **`strictly_unseen_by_C0`: 65 / 1.560 ảnh (4,2%)**.
- Trong 1.495 ảnh seen: khớp `sha256` = 1.315; `content_dhash_original ≤6` = 1.484; `content_dhash_reduced8 ≤6` = 1.490
  (các điều kiện chồng lấn, hợp nhất 1.495).
- Phân bố theo source: `external_train/train`: 1262 seen / 0 unseen; `external_train/val`: 114 seen / 33 unseen;
  `external_train/test`: 119 seen / 32 unseen. (Không có ảnh nguồn `official82/*` trong 1.560 canonical rows — toàn bộ
  đã trùng SHA với external_train rows và bị gộp khi build clean v3.)
- Hàm ý: `C0` đã thấy **95,8%** ảnh `clean_det_v3/test` (qua sha hoặc near-duplicate content), nên điểm `C0` trên toàn
  test bị rò rỉ lịch sử nặng; chỉ 65 ảnh strictly unseen là thước đo công bằng tuyệt đối cho `C0` vs `C1`/`C2`.

### 3.2. Bảng 2 — E2E toàn tập `clean_det_v3/test` (1.560 ảnh, sign-only) — C0 vs C1 vs C2

| Tổ hợp | TP / GT | Wrong | Missed | Spurious | Precision | E2E Recall | Verified TP/Det | Verified Precision | Verified Errors | Mean/P50/P95 (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `C0_serving` | 2276 / 2753 | 55 | 422 | 144 | 0.9196 | 0.8267 | 1576/1625 | 0.9698 | 49 (13 wrong + 36 spur) | 386,1 / 291,1 / 1011,0 |
| `C1_det_v3_cls_v7` | 2393 / 2753 | 73 | 287 | 92 | 0.9355 | 0.8692 | 1642/1696 | 0.9682 | 54 (23 wrong + 31 spur) | 461,2 / 326,4 / 1194,1 |
| **`C2_det_v3_cls_v9`** | **2434 / 2753** | **63** | **256** | 99 | **0.9376** | **0.8841** | **1723/1777** | **0.9696** | 54 (21 wrong + 33 spur) | **344,7 / 270,9 / 845,6** |

- Detection recall (matched/GT): C0 0.8467; C1 0.8958; C2 0.9070; classification acc: 0.9764 / 0.9704 / 0.9748.
- Spurious: C1 thấp nhất 92; C0 cao nhất 144. Wrong C0 thấp nhất 55; C2 63 (thấp hơn C1 73).
- Verified TP/Det & precision: C2 nhiều Verified TP nhất (1723) và precision 0.9696 (C0 0.9698 với ít detection được verified hơn;
  C1 0.9682); Verified Errors = wrong+spurious: C0 49, C1 54, C2 54.

**So sánh đối đầu từng GT (sign-only):**

| Chuyển | Gained (→TP) | Lost (TP→) | Wrong→wrong khác mã | Wrong A→B | Missed A→B | Transition counts chính |
|---|---:|---:|---:|---:|---:|---|
| `C0 → C1` | **190** (wrong→tp 12, missed→tp 178) | **73** (tp→wrong 10, tp→missed 63) | 2 | 55 → 73 | 422 → 287 | tp→tp 2203; missed→missed 218; missed→wrong 26; tp→tp |
| `C1 → C2` | **47** (wrong→tp 16, missed→tp 31) | **6** (tp→wrong 1, tp→missed 5) | 1 | 73 → 63 | 287 → 256 | tp→tp 2387; wrong→tp 16; missed→tp 31; missed→wrong 5; tp→missed 5; tp→wrong 1 |

- `C0→C1`: net TP +117, Missed −135, Spurious −52, nhưng Wrong +18 (đổi lấy recall).
- `C1→C2`: net TP +41, Missed −31, Wrong −10, Spurious +7, Precision +0.0021, E2E Recall +0.0149; chỉ mất 6 GT TP
  (5 tp→missed, 1 tp→wrong) trong khi được 47 GT TP. Cặp wrong_diff duy nhất: `3315.jpg` `P.127-120`: `P.115-12t`→`P.115`.
- `C0→C1` wrong_diff: `6420.jpg` `P.127-60`: `P.127-40`→`P.104`; `8187.jpg` `W.227`: `W.225`→`W.224`.

### 3.3. Bảng 3 — E2E trên tập con `strictly_unseen_by_C0` (65 ảnh / 84 GT) và `seen_by_C0` (1.495 ảnh / 2.669 GT)

| Subset | Tổ hợp | TP / GT | Wrong | Missed | Spurious | Precision | E2E Recall | Verified TP/Det | Verified Precision | Verified Errors | Mean/P50/P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **strictly_unseen (65 ảnh)** | `C0_serving` | 57 / 84 | 3 | 24 | 6 | 0.8636 | 0.6786 | 35/35 | 1.0000 | 0 | 452,9 / 344,2 / 1282,4 |
| **strictly_unseen (65 ảnh)** | `C1_det_v3_cls_v7` | 70 / 84 | 3 | 11 | 1 | 0.9459 | 0.8333 | 44/44 | 1.0000 | 0 | 432,2 / 342,1 / 824,6 |
| **strictly_unseen (65 ảnh)** | **`C2_det_v3_cls_v9`** | **73 / 84** | **2** | **9** | 2 | **0.9481** | **0.8690** | **50/50** | 1.0000 | 0 | 405,9 / 293,8 / 1069,9 |
| seen_by_C0 (1.495 ảnh) | `C0_serving` | 2219 / 2669 | 52 | 398 | 138 | 0.9211 | 0.8314 | 1541/1590 | 0.9692 | 49 | 383,1 / 289,2 / 1009,4 |
| seen_by_C0 (1.495 ảnh) | `C1_det_v3_cls_v7` | 2323 / 2669 | 70 | 276 | 91 | 0.9352 | 0.8704 | 1598/1652 | 0.9673 | 54 | 462,4 / 325,5 / 1205,6 |
| seen_by_C0 (1.495 ảnh) | `C2_det_v3_cls_v9` | 2361 / 2669 | 61 | 247 | 97 | 0.9373 | 0.8846 | 1673/1727 | 0.9687 | 54 | 342,0 / 269,2 / 814,4 |

- Trên 65 ảnh **strictly unseen**: C0 chỉ TP 57/84, P 0.8636, E2E Recall 0.6786 (thấp hơn hẳn 1.495 ảnh seen là 0.8314),
  trong khi C2 đạt TP 73/84, P 0.9481, E2E 0.8690 — hơn C1 +3 TP, −1 wrong, −2 missed, −1 spurious và +0.003 precision.
- Khoảng cách C0 vs C1/C2 trên unseen xác nhận lợi thế C0 trên toàn test gắn với rò rỉ lịch sử; C2 vẫn dẫn đầu ngay cả
  trên phần 1.495 ảnh seen (TP 2361 vs 2323 vs 2219).

### 3.4. Nhóm kích thước (4 nhóm), nhóm định hướng, độ trễ

**4 nhóm kích thước GT short-side (toàn test sign-only):**

| Tổ hợp | Nhóm | GT | Matched | TP | Wrong | Missed | Detection recall | Classification acc | E2E recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_serving` | <16 px | 593 | 384 | 384 | 0 | 209 | 0.6476 | 1.0000 | 0.6476 |
| | 16–<32 px | 802 | 724 | 718 | 6 | 78 | 0.9027 | 0.9917 | 0.8953 |
| | 32–<64 px | 699 | 635 | 619 | 16 | 64 | 0.9084 | 0.9748 | 0.8856 |
| | ≥64 px | 659 | 588 | 555 | 33 | 71 | 0.8923 | 0.9439 | 0.8422 |
| `C1_det_v3_cls_v7` | <16 px | 593 | 448 | 448 | 0 | 145 | 0.7555 | 1.0000 | 0.7555 |
| | 16–<32 px | 802 | 741 | 717 | 24 | 61 | 0.9239 | 0.9676 | 0.8940 |
| | 32–<64 px | 699 | 632 | 612 | 20 | 67 | 0.9041 | 0.9684 | 0.8755 |
| | ≥64 px | 659 | 645 | 616 | 29 | 14 | 0.9788 | 0.9550 | 0.9347 |
| **`C2_det_v3_cls_v9`** | <16 px | 593 | **467** | **467** | 0 | 126 | **0.7875** | 1.0000 | **0.7875** |
| | 16–<32 px | 802 | **743** | **720** | 23 | 59 | **0.9264** | **0.9690** | **0.8978** |
| | 32–<64 px | 699 | **640** | **617** | 23 | 59 | **0.9156** | 0.9641 | **0.8827** |
| | ≥64 px | 659 | **647** | **630** | 17 | 12 | **0.9818** | **0.9737** | **0.9560** |

- C2 hơn C1 về TP ở cả 4 nhóm; C2 hơn hẳn C0; nhóm `<16 px` vẫn là điểm yếu chung nhưng C2 tăng mạnh (384→448→467 TP).

**Nhóm biển có hướng (`directional`, 10 mã):**

| Tổ hợp | GT | Matched | TP | Wrong | Missed | Detection recall | Classification acc | E2E recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_serving` | 268 | 208 | 200 | 8 | 60 | 0.7761 | 0.9615 | 0.7463 |
| `C1_det_v3_cls_v7` | 268 | 229 | 209 | 20 | 39 | 0.8545 | **0.9127** | 0.7799 |
| `C2_det_v3_cls_v9` | 268 | 236 | **213** | 23 | 32 | **0.8806** | 0.9025 | **0.7948** |

C2 tăng recall/E2E nhóm directional nhưng classification acc giảm nhẹ (0.9025 vs 0.9127) do các ca `P.123b/W.201a` nhầm
`W.201b/W.203c`; chi tiết từng mã trong `ab_analysis.json` (`subsets.all_test_1560.directional_by_code`).

**Độ trễ (ms/ảnh, đo trong cùng lượt E2E):** C0 mean 386,05 / p50 291,1 / p95 1011,0; C1 mean 461,16 / p50 326,4 / p95 1194,1;
C2 mean **344,67** / p50 **270,85** / p95 **845,59**. (Đây là wall-clock đo thực tế trên RTX 2050 4 GB; khác biệt giữa
tổ hợp phụ thuộc nhánh xử lý/fallback/device, không tuyên bố tăng tốc thuật toán.)

### 3.5. Phân tích lỗi chi tiết C1 & C2

Toàn bộ danh sách Top 15 Wrong và toàn bộ Verified Error (từng ảnh, bbox, conf, stage, code_source, review, seen_by_C0)
nằm trong `preprocessing_output/stage2_3_final_ab/ab_analysis.json` và `ab_analysis.md` (mục 4–5).

**Top cặp nhầm chính (sign-only, test) — C1 / C2:**

| Cặp GT → Pred | C1 | C2 |
|---|---:|---:|
| P.117 → P.106a (nhãn gốc ID 15 → class 4/P.106a) | 14 | **15** |
| W.202b → P.127-60 | 13 | 13 |
| P.127-80 → P.127-60 | 8 | 2 |
| P.122 → R.122 | 7 | 7 |
| P.123b → W.201b | 3 | 7 |
| P.127-50 → P.127-60 | 2 | 1 |
| W.201a → W.203c | 2 | 2 |
| W.208 → W.210 | 2 | 2 |
| Các cặp còn lại (mỗi cặp 1) | ... | ... |

**Top 15 ca Wrong (theo confidence giảm dần)** (chi tiết đầy đủ trong `ab_analysis.md` mục 4):
- C1: các ca đầu là `2832.png P.123b→W.201b` (0.99, verified), `3315.jpg P.127-120→P.115-12t` (0.99, review),
  `3766.jpg P.127-80→P.127-60` (0.99, verified), `5205.png P.106a→P.106b` (0.99, verified), `5251.png P.130→P.131b` và
  `P.131b→P.130` (0.99, verified), `6288.jpg P.124a→P.137` (0.99, review), `8738.jpg W.201a→W.203c` (0.99, verified),
  nhiều ca `P.117→P.106a` 0.99 (postprocess/colour_gate_review).
- C2: các ca đầu là chuỗi `2825/2826/2828/2830/2831/2832/2833.png P.123b→W.201b` (0.99, verified), `5251.png` P.130↔P.131b,
  `6288.jpg P.124a→P.137`, `8738/8740.jpg W.201a→W.203c`, `P.117→P.106a` 0.99, và cụm verified wrong `W.202b→P.127-60`
  ở `1685/1689/1690/1691/1693/1694/1695.png` (conf 0.808–0.961).

**Toàn bộ Verified Error (sign-only: verified wrong + verified spurious):**

- C1: **54** ca = 23 verified wrong + 31 verified spurious. Verified wrong nổi bật: `P.117→P.117-2.0m/2.5m` (0582/0583),
  `P.117→P.106a` (8796/8798/8821×2), `P.123b→W.201b` (2831/2832), `P.127-80→P.127-60` (3727/3739/3766, + 3711→P.127-10,
  3945→P.127-90), `P.127-50→P.127-90` (3600), `P.106a→P.106b` (5205), `P.130↔P.131b` (5251), `P.122→R.122` (5733/5737/5739),
  `W.202b→W.202a` (8063), `W.201a→W.203c` (8738/8740).
- C2: **54** ca = 21 verified wrong + 33 verified spurious. Verified wrong nổi bật: cụm `W.202b→P.127-60` 7 ca
  (1685/1689/1690/1691/1693/1694/1695), `P.123b→W.201b` 7 ca (2825/2826/2828/2830/2831/2832/2833), `P.130→P.131b` +
  `P.131b→P.130` (5251), `W.201a→W.203c` 2 ca (8738/8740), `P.117→P.106a` 3 ca (8798, 8821×2).
- C0 tham chiếu: 49 verified errors (13 wrong + 36 spurious). C1/C2 cùng 54 errors; C2 verified TP nhiều hơn (+81 so C1)
  nhưng spurious nhiều hơn C1 (33 vs 31).

**Kiểm tra riêng cụm nhãn gốc `ID 15 → P.106a` trên test (giống val):**

test có **43 box / 33 ảnh** mang nhãn gốc **ID 15** (`Biển Cấm Hạn chế chiều cao`, runtime code `P.117`):

| Tổ hợp | TP | Wrong | Missed | Trong đó Wrong→P.106a | Other wrong |
|---|---:|---:|---:|---:|---:|
| `C0_serving` | 20 | 12 | 11 | 12 | 0 |
| `C1_det_v3_cls_v7` | 20 | 16 | 7 | **14** | 2 (P.117-2.0m/2.5m) |
| `C2_det_v3_cls_v9` | 22 | 15 | 6 | **15** | 0 |

→ **Có cụm rõ ràng giống val:** 15 ca (C2) / 14 ca (C1) / 12 ca (C0) box ID 15 bị đọc thành `P.106a` (class 4, Cấm xe tải),
tập trung ở 9 ảnh `8796, 8797, 8798, 8799, 8800, 8818, 8820, 8821, 8822 .jpg` (một số ảnh nhiều box ID 15). Trên val:
classifier cls_v9 real `P.117→P.106a = 29/60` và detector val confusion class 15→4 = 30 ca. C1/C2 đều bị nhưng C2 nhỉnh
hơn 1 TP ở nhóm này (22 vs 20) và không còn wrong kiểu `P.117-2.0m/2.5m` như C1.

### 3.6. Bảng gộp: `clean_det_v3/test` + `Acceptance 7/7` + `negatives_extra_50` + `149 ảnh âm thật`

(149 ảnh âm thật = `negatives100` (100) bỏ `bg_00012.jpg` vốn có biển `R.415a` thật + `negatives_extra_50` (50).)

| Tổ hợp | Test sign-only TP/GT (P, E2E R) | Test Verified TP/Det (P, Errors) | Acceptance 7/7 | preview 316 / 700 | real_eval_6 | negatives100 | negatives_extra_50 | 149 ảnh âm thật |
|---|---|---|---|---|---|---|---|---|
| `C0_serving` | 2276/2753 (P 0.9196, E2E R 0.8267) | 1576/1625 (P 0.9698, 49 err) | **PASS 7/7** | PASS 8 box/8 mã; PASS 8 box/8 mã | **PASS**: gt7/det8, TP6, wrong0, missed1, spurious2 | **PASS**: 0 ảnh/0 det/0 verified | **PASS**: 0/0/0 (50 zero) | **0 ảnh / 0 det / 0 verified** |
| `C1_det_v3_cls_v7` | 2393/2753 (P 0.9355, E2E R 0.8692) | 1642/1696 (P 0.9682, 54 err) | **FAIL 4/7** | FAIL 5 box/5 mã (board=None); FAIL 5 box/5 mã (board=None) | **FAIL**: TP5, wrong0, missed2, spurious1 | **FAIL**: 1 ảnh/1 det/1 verified (`bg_00012 R.415a`, đã loại khỏi 149) | **PASS**: 0/0/0 (50 zero) | **0 ảnh / 0 det / 0 verified** |
| `C2_det_v3_cls_v9` | **2434/2753 (P 0.9376, E2E R 0.8841)** | **1723/1777 (P 0.9696, 54 err)** | **FAIL 4/7** | FAIL 5 box/4 mã (board=None); FAIL 5 box/4 mã (board=None) | **FAIL**: TP4, wrong1 (`w211a W.211a→W.221a` 0.559), missed2, spurious1 | **FAIL**: 2 ảnh/2 det/1 verified (`bg_00012 R.415a` verified; `bg_00028 R.122` review) | **PASS**: 0/0/0 (50 zero) | **1 ảnh / 1 det / 0 verified** (`bg_00028 R.122`) |

- C0 PASS 7/7 nhưng toàn bộ 149 ảnh âm thật sạch và Acceptance đều dựa trên mô hình cũ; trên test, C0 kém rõ rệt về
  recall/precision và đặc biệt kém trên 65 ảnh strictly unseen (TP 57/84 vs 73/84 của C2).
- C1/C2 cùng FAIL 4/7 (`user_screenshot_rois`, `real_eval_6`, `negatives100`); C2 còn kém C1 ở preview (4 vs 5 mã đúng),
  real_eval_6 (wrong1 so 0), negatives100 (thêm `bg_00028` review) và 149 ảnh âm thật (1 det review so 0); bù lại C2
  vượt trội trên test đầy đủ và strictly unseen, đồng thời sạch nguồn 100%.

### 3.7. Khuyến nghị chốt Model Freeze

**Khuyến nghị: chọn `C2_det_v3_cls_v9` cho Model Freeze** (chưa tự ghi đè `backend/models/`; người dùng quyết định
deploy sau khi xem báo cáo).

Lý do chính:

1. **Dẫn đầu trên toàn tập test sign-only và trên tập con strictly unseen:** C2 TP 2434/2753 (E2E R 0.8841, P 0.9376)
   so với C1 2393 (0.8692, 0.9355) và C0 2276 (0.8267, 0.9196). Trên 65 ảnh strictly unseen: C2 TP 73/84 (E2E 0.8690,
   P 0.9481) > C1 70/84 (0.8333, 0.9459) > C0 57/84 (0.6786, 0.8636).
2. **So đối đầu C1→C2 thuận lợi:** gained 47 vs lost 6; Wrong 73→63; Missed 287→256; cải thiện ở cả 4 nhóm kích thước
   (`<16`: 448→467 TP; `16–<32`: 717→720; `32–<64`: 612→617; `≥64`: 616→630); directional E2E 0.7799→0.7948;
   Verified TP 1642→1723 (P 0.9682→0.9696, Errors 54=54); latency đo được nhanh nhất (mean 344,7 / p50 270,9 / p95 845,6 ms).
3. **Nguồn gốc sạch 100%:** `det_v3` và `cls_v9` đều huấn luyện từ dữ liệu `clean_det_v3` train / `qcvn257_cls_v9` đã đóng băng,
   không kế thừa trọng số cũ; trong khi C0 bị rò rỉ 1.495/1.560 ảnh test và C1 dùng `cls_v7` cũ có nguồn train cũ.

Nhược điểm / rủi ro cần ghi nhận của C2:

- Acceptance 7/7 vẫn **FAIL 4/7** (cùng C1): `preview 2×4` chỉ 5 box/4 mã đúng, `board=None` (det_v3 thiếu 3 ô hàng dưới;
  cls_v9 đọc ô `0:1` R.308b→R.301d); `roi_R308b` 0 box; `real_eval_6` TP4/wrong1 (w211a `W.211a→W.221a` conf 0.559;
  missed Da_Lat R.303 lệch box IoU và duong-sat R.122); `negatives100` 2 ảnh/2 det/1 verified (`bg_00012 R.415a` verified
  do det_v3; `bg_00028 R.122` review do cls_v9). `negatives_extra_50` PASS 0/0/0; 149 ảnh âm thật còn 1 ảnh 1 det review
  (`bg_00028`), kém C1/C0 (0 det).
- Cụm nhãn gốc ID 15 (P.117)→P.106a còn **15/43 box** (9 ảnh; val cls_v9 29/60); các cặp nhầm `W.202b→P.127-60` 13,
  `P.123b→W.201b` 7 (cao hơn C1 3), `P.122→R.122` 7; Verified Errors 54 (21 wrong + 33 spurious) bằng C1, cao hơn C0 49;
  tổng Wrong test 63 nhiều hơn C0 55 (nhưng C0 Missed 422, Spurious 144, TP thấp hơn nhiều); directional classification acc
  C2 0.9025 thấp hơn C1 0.9127 dù E2E recall cao hơn.
- Nếu tiêu chí bắt buộc phải PASS 7/7 Acceptance ngay lập tức thì chỉ C0 đạt, nhưng C0 bị rò rỉ lịch sử 1.495/1.560 ảnh
  và kém hơn hẳn trên 65 ảnh strictly unseen; không nên chọn C0 chỉ vì 7/7. Nên chốt C2 cho Model Freeze kèm ghi chú
  các giới hạn trên để xử lý/ghi nhận ở Giai đoạn 3 (tinh gọn hậu xử lý, ONNX, Web App); chưa deploy `backend/models/`.

### 3.8. Kiểm chứng toàn vẹn cuối

Artifact: `preprocessing_output/stage2_3_final_ab/integrity_verification.json` — **11/11 checks PASS**:

- SHA256 `DATA_FREEZE_V3_MANIFEST.json` không đổi `a9d066c1…26e7d`; **8/8** file trong `file_sha256` khớp size + SHA.
- 4 file `backend/models/` nguyên trạng 100% (khớp preflight & freeze manifest): `best.pt` `a57ea692…94ec`,
  `best_cls257.pt` `09b5bd8d…90e6`, `best_cls257_prev.pt` `89df06d9…1cf1d6`, `metrics.json` `3ea4b03b…3728`.
- `det_v3` best.pt `0c1905ac…2618`; `cls_v9` best.pt `cf915d69…285a`; staging all hashes verified.
- **0 file `.cache`/`.npy`** trong `clean_det_v3/` và `qcvn257_cls_v9/`; `clean_det_v3/test` vẫn 1.560 ảnh/1.560 nhãn,
  mtime không đổi (`latest=2026-12-16T18:51:05`, trước freeze); tất cả output bắt buộc hiện diện.

---

## Kết luận & artifact

- Đã mở niêm phong `clean_det_v3/test` đúng 1 lượt đánh giá cuối cho detector-only raw (`det_v3`: 82-class raw mAP@50
  0.9353 / mAP@50-95 0.7958; 80-class sign-only mAP@50 0.9587 / mAP@50-95 0.8157) và E2E 3 tổ hợp.
- Kết quả E2E sign-only toàn test: `C2_det_v3_cls_v9` dẫn đầu (TP 2434/2753, P 0.9376, E2E R 0.8841, Verified 1723/1777,
  P 0.9696, 54 verified errors, latency mean 344,7 ms) so với `C1` (TP 2393, P 0.9355, E2E 0.8692) và `C0` (TP 2276,
  P 0.9196, E2E 0.8267). Trên 65 ảnh strictly unseen: C2 73/84 (0.8690) > C1 70/84 (0.8333) > C0 57/84 (0.6786).
- **Khuyến nghị Model Freeze: `C2_det_v3_cls_v9`**, kem ghi nhận các nhược điểm còn lại (Acceptance FAIL 4/7, cụm
  ID15→P.106a 15 box, preview bảng nhỏ/R.308b/w211a, bg_00012/bg_00028 negatives). Chưa ghi đè `backend/models/`.

Artifact:

- `docs/STAGE2_3_FINAL_AB_REPORT.md` (báo cáo này)
- `preprocessing_output/stage2_3_final_ab/preflight.json`, `staging_manifest.json`, `strictly_unseen_subset.json`
- `preprocessing_output/stage2_3_final_ab/det_v3_raw_test_metrics.json` (+ `det_v3_raw_test/` plots, log)
- `preprocessing_output/stage2_3_final_ab/test_C0_serving.json` / `.log`, `test_C1_det_v3_cls_v7.json` / `.log`,
  `test_C2_det_v3_cls_v9.json` / `.log`
- `preprocessing_output/stage2_3_final_ab/ab_analysis.json`, `ab_analysis.md`, `integrity_verification.json`
- `preprocessing_output/stage2_3_final_ab/staging/{C0_serving,C1_det_v3_cls_v7,C2_det_v3_cls_v9}/`
