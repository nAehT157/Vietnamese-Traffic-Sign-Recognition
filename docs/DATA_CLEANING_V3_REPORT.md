# VN-TSR — Bước 1: Làm sạch dữ liệu tận gốc v3 (`clean_data_v3`)

Ngày thực hiện: 16/12/2026.
Phạm vi: chỉ làm sạch dữ liệu & kiểm định chất lượng (Bước 1). **Không train model**, không sửa/ghi đè checkpoint
trong `backend/models/`, không sửa/xóa dữ liệu gốc trong `dataset/`, `preprocessing_output/official82/`,
`preprocessing_output/clean_det_v2/`, `preprocessing_output/qcvn257_cls/`, `preprocessing_output/qcvn257_cls_v8/`,
không chạy `official82/test` để chọn ngưỡng, không đổi logic suy luận production.

Toàn bộ sản phẩm mới nằm trong:
- Báo cáo & kiểm định: `preprocessing_output/data_cleaning_v3/`
- Dataset detector sạch v3: `preprocessing_output/clean_det_v3/`
- Chuẩn bị classifier v9: `preprocessing_output/qcvn257_cls_v9_prep/`
- Gói duyệt tay: `preprocessing_output/data_cleaning_v3/review_workbench/`

---

## 0.1 Cập nhật v3.1 — Bước 1.1B: sửa 2 lỗi ngầm (phân tầng `val/test` & ảnh nền sạch 100% từ `train`)

Ngày thực hiện: 16/12/2026. Phạm vi: chỉ sửa splitter / trích ảnh nền / validator / test / báo cáo;
**không train model**, không sửa dữ liệu gốc, không sửa code suy luận `backend/app/`, không đụng checkpoint `backend/models/`.

### Bảng đối chiếu `v3.0 (trước fix)` → `v3.1 (sau fix 2 lỗi ngầm)`

| Hạng mục | `v3.0` (trước fix) | `v3.1` (sau fix) |
|---|---|---|
| **Lỗi 1 — Phân tầng lớp trong `_assign_clusters()`** | chấm điểm nhị phân `0 → 1`, chỉ ưu tiên phủ lớp | `iterative/greedy per-class deficit stratification` (trọng số hiếm `1/sqrt(class_freq)`, phạt tràn `1.30×` target lớp, phạt vượt trần tổng `1.15×`) + `repair pass`; **không tách cụm** |
| Số lớp có đúng `1` box ở `val` / `test` | `29 / 27` | **`0 / 0`** |
| Số lớp `< 5` box ở `val` / `test` | `34 / 34` | **`3 / 1`** (`val`: ID 11, 61, 77; `test`: ID 77 — mỗi lớp 4 box) |
| Lớp `>= 10` cụm nhưng `< 2` cụm ở `val` hoặc `test` | nhiều vi phạm (nhóm 29/27 lớp `==1` box) | **`0`** vi phạm |
| Lớp `>= 30` cụm nhưng `< 4` cụm ở `val` hoặc `test` | có vi phạm | **`0`** vi phạm |
| Lớp biển báo đảo ngược `val_boxes > train_boxes` / `test_boxes > train_boxes` | `1 (ID 42)` | **`0 / 0`** |
| Thống kê box/lớp `min / median / max` (train / val / test) | — | train `0 / 109,5 / 1034`; val `4 / 22,5 / 192`; test `4 / 25 / 220` |
| Tỷ lệ ảnh train / val / test (chưa tính 520 nền thêm) | — | **68,31% / 15,90% / 15,79%** (6.725 / 1.565 / 1.555 ảnh; đạt 67–73% và 13,5–16,5%) |
| Tổng ảnh train / val / test | 7.513 / 1.441 / 1.472 (10.426) | **7.245 / 1.565 / 1.555 (10.365)** |
| Tổng box train / val / test | 14.520 / 2.006 / 2.141 (18.667) | **13.069 / 2.742 / 2.840 (18.651)** |
| Độ phủ lớp train / val / test | 80 / 82 / 82 | **80 / 82 / 82** (train thiếu đúng ID 54, 55 do loại chủ đích) |
| Overlap SHA256 / `content_dHash≤6` (gốc & 8×) giữa 3 split | 0 | **0 / 0 / 0** trên cả 3 cặp |
| **Lỗi 2 — Ảnh nền trống train** | `qcvn257_cls/train/background` (126) + `qcvn257_cls_v8/train/background` (411) = 537 mảnh `256×256` | **`clean_det_v3/train_gt_free_crop`**: 520 crop GT-free trích 100% từ `clean_det_v3/train`, tối đa 1 crop / `parent_cluster_id` (520/520 cụm cha khác nhau) |
| Rò rỉ ảnh cha sang `val/test` | ước ~20% (crop cắt từ nguồn trùng val/test) | **0%** (`parent_in_val_test = 0`; 0 trùng tên/stem/SHA/`dHash≤6` với 8 bộ cấm; nội bộ 520 crop `dHash > 6`, Hamming min 9–10 bit) |
| Lọt biển báo chưa gán nhãn | lọt ca `bg_v3_00005.jpg` (biển chỉ dẫn xanh lớn + biển tròn xanh) | lọc HSV blue/red/yellow + morphology open `3×3` + `connectedComponentsWithStats`; loại `blue_sign` 1.100, `red_sign` 1.144, `yellow_sign` 485, tổng màu `>= 4%` 1.153 crop; 520/520 crop chọn re-check PASS sau nén JPEG |
| Ảnh nền trống train | 550 / 7.513 = **7,32%** (13 sẵn có + 537 thêm) | **558 / 7.245 = 7,70%** (38 trống sẵn có + 520 thêm; `shortfall = 0`) |
| Kích thước crop nền | `256×256` | tự nhiên, không upscale: `256×256` 184, `288×256` 137, `320×240` 84, `320×320` 65, `360×270` 50 |
| Lưới kiểm chứng bằng mắt | chưa có | **`preprocessing_output/data_cleaning_v3/background_v3_verify_sheet.jpg`** (32 ảnh, seed cố định 13, lưới `4×8`, 2280×940; ghi tên file + kích thước + `parent_image`) |
| **Data Quality Gate** (`validate_dataset_v3.py`) | PASS 13/13 | **PASS 15/15** (exit code 0; thêm check #14 `per_class_stratification_balanced`, #15 `background_parent_provenance_strictly_train_only`) |

### Phần 1 — Phân tầng theo lớp cụ thể (ID 42, 74, 40, 16, 28, 35, 63)

| ID | Lớp | `v3.0` (trước fix) | `v3.1` cụm train / val / test | `v3.1` box train / val / test |
|---:|---|---|---|---|
| 42 | Giao nhau với đường sắt có rào chắn | đảo ngược `val > train` (kiểm toán: 83 train / 92 val / 66 test) | 78 / 5 / 15 | **180 / 33 / 38** |
| 74 | Cấm ô tô rẻ trái | 1 val / 1 test (kiểm toán: 175 ảnh train / 1 val / 1 test) | 25 / 5 / 5 | **160 / 26 / 31** |
| 40 | Giới hạn tốc độ 70km/h | 1 val / 1 test (kiểm toán: 66 cụm train / 1 val / 1 test) | 49 / 9 / 10 | **69 / 13 / 11** |
| 16 | Cấm còi | thuộc nhóm lệch phân bố val/test v3.0 | 27 / 4 / 5 | **77 / 19 / 13** |
| 28 | Cua gấp phải | thuộc nhóm lệch phân bố val/test v3.0 | 52 / 10 / 9 | **161 / 34 / 35** |
| 35 | Đường hẹp bên phải | thuộc nhóm lệch phân bố val/test v3.0 | 53 / 9 / 9 | **115 / 27 / 31** |
| 63 | Giới hạn tốc độ 90km/h | thuộc nhóm lệch phân bố val/test v3.0 | 46 / 9 / 10 | **67 / 9 / 10** |

Ghi chú: mọi lớp `>= 10` cụm có `>= 2` cụm ở cả `val` và `test`; mọi lớp `>= 30` cụm có `>= 4` cụm ở cả `val` và `test`; 0 lớp biển báo đảo ngược; 0 cụm bị tách; 0 overlap SHA / `content_dHash≤6`.

### Phần 2 — Ảnh nền GT-free từ `clean_det_v3/train`

- **Nguồn & truy xuất**: 520 ảnh `bg_v3_*.jpg` mới đều có `source = "clean_det_v3/train_gt_free_crop"`, `parent_split = "train"`, `parent_image` trong `clean_det_v3/train`, `parent_sha256`, `parent_output_sha256`, `parent_cluster_id` duy nhất, `crop_bbox_xyxy`, `width`, `height`, `gray_std`, `laplacian_var`, `canny_edge_fraction`, `max_sign_color_blob_px`, `sha256` và 4 giá trị dHash/content_dHash; đầy đủ trong `preprocessing_output/clean_det_v3/background_selection.json`.
- **Vùng cấm GT**: đọc toàn bộ GT box gốc (kể cả ID 54/55 và box `<6 px` trước khi lọc train), nới biên `max(16 px, 25% cạnh box)` 4 phía; 0 pixel giao cắt. 1.589 cụm không có vùng trống đạt kích thước.
- **Bộ lọc loại ứng viên** (2.530 lượt ứng viên bị loại + 1.589 cụm không có vùng GT-free; 5.020 lượt thử ảnh cha thuộc 2.872 cụm cha train):
  `gt_overlap_no_free_crop_region` 1.589 · `blue_sign` 1.100 · `red_sign` 1.144 · `yellow_sign` 485 · `sign_color_total_area_ge4pct` 1.153 · `leak_name` 376 · `low_canny_edge_lt_1_5pct` 118 · `blur_laplacian_lt_25` 82 · `flat_gray_std_lt_14` 22 · `leak_dhash_le6` 19 · `letterbox_in_crop` 0 (lọc lại trên bytes JPEG cuối). Các lý do màu có thể trùng trên cùng một ứng viên; 901 ứng viên đạt toàn bộ bộ lọc trước khi chọn 520 crop khác biệt.
- **Bộ lọc chất lượng**: `gray_std` min 16,35 (`>=14`), `laplacian_var` min 31,16 (`>=25`), Canny edge fraction min 0,0154 (`>=0,015`), 0 letterbox.
- **Chống rò rỉ 8 bộ cấm** (`negatives100` 100, `negatives_extra_50` 50, `qcvn257_cls/val/background` 400, `clean_det_v3/val` 1.565, `clean_det_v3/test` 1.555, `official82/val` 685, `official82/test` 581, `real_eval` 45): **0 SHA, 0 tên/stem, 0 cặp dHash/content_dHash≤6**; 0 trùng nội bộ (520 SHA khác nhau; Hamming min 9/10/9/10 bit trên 4 loại hash; `dHash > 6`).
- **Nguồn cũ**: 0 ảnh từ `qcvn257_cls/train/background` hoặc `qcvn257_cls_v8/train/background`; hỗ trợ optional `dataset/background_pool/` nếu có (hiện không tồn tại, 0 ảnh).
- **Tỷ lệ nền train**: 558 / 7.245 = **7,70%** (38 ảnh trống sẵn có + 520 crop mới; `shortfall_vs_target = 0`).

### Phần 3 — Gate, test & đồng bộ artifact

- `validate_dataset_v3.py`: **PASS 15/15, exit code 0**; check #14 `per_class_stratification_balanced` PASS (`cls_eq1_box = {train:[], val:[], test:[]}`, `cls_lt5_box = {val:[11,61,77], test:[77]}`, 0 vi phạm cụm tối thiểu, 0 đảo ngược); check #15 `background_parent_provenance_strictly_train_only` PASS (520 nền mới, source 100% `clean_det_v3/train_gt_free_crop`, `parent_in_val_test = 0`, 0 nguồn qcvn cũ, verify sheet tồn tại).
- `preprocessing_output/qcvn257_cls_v9_prep/verify_cls_v9_prep.py`: **11/11 PASS** (77 lớp thật / 268 lớp synthetic-only; planned v9 từ `clean_det_v3/train` 0 rò rỉ; audit v8 vs val/test mới ghi nhận 2.044 giao SHA / 5.108 cặp content_dHash≤6 gốc / 5.253 giảm 8×).
- `backend/tests/test_data_cleaning_v3.py`: **11/11 PASS** (bổ sung test phân tầng `_assign_clusters`, trích nền chỉ từ train, chặn GT mở rộng kể cả ID 54/55, lọc màu biển báo trực tiếp + end-to-end, chống rò rỉ tên/SHA/dHash, validator check #14/#15 PASS/FAIL).
- `backend/tests/test_fix_04_mapping_and_clean_split.py`: **PASS**; toàn bộ 25 file backend CPU test (trừ `test_fix_08_recognition.py` ngoài phạm vi): **25/25 file PASS**; Node tests: **13/13 PASS** (`node --test frontend/tests/*.test.mjs`).
- Review workbench đã dựng lại theo `clean_det_v3` mới: 9 mục ưu tiên cao + 89 nhóm trùng SHA khác nhãn, **tất cả `decision = "pending"`**.
- Toàn vẹn nguồn gốc & checkpoint: **11/11 cây thư mục nguồn + `backend/models/` khớp baseline trước/sau** (chi tiết mục 6).

---

## 0. Kết luận nhanh (v3.0 — lịch sử; số liệu hiện hành v3.1 ở §0.1)

- **Đã sửa lỗi `dHash` dính viền đen letterbox**: chuyển sang `content_dHash` (tính trên `content_bbox` đã bỏ viền đen,
  cả độ phân giải gốc & giảm 8×). Cụm khổng lồ `c00004` **2.243 ảnh unique (2.659 dòng)** biến mất; cụm lớn nhất còn
  **183 ảnh unique** (`c00098`, chuỗi near-duplicate/video thật + chaining do ngưỡng ≤6 — đã phân tích & contact-sheet).
- **Đã cắt bỏ viền đen letterbox** cho 5.980 ảnh trong `clean_det_v3` (giữ nguyên byte 3.909 ảnh không có viền), quy đổi toàn bộ
  box và tự kiểm chứng chiếu ngược: **0 box mất, 0 box vượt biên, sai số ≤ 1.0 px trên mọi box** (so với box mục tiêu đã clip
  vào vùng nội dung; 10 box nguồn vốn thò vào viền đen tới 5,83 px được clip an toàn và ghi rõ trong manifest).
- **Đã loại sạch nhiễu nhãn mặc định**: `8380.txt` (6 trường) + toàn bộ 89 nhóm trùng SHA256 khác nhãn (178 ảnh) bị loại khỏi
  `clean_det_v3` cho tới khi người dùng duyệt `--review-decisions`; box đèn giao thông **ID 54/55** bị xóa khỏi **train**
  (618 box) nhưng giữ nguyên + đánh dấu trên val/test (130 + 129 box); box siêu nhỏ `<6 px` bị xóa khỏi **train** (224 box),
  giữ nguyên + đánh dấu trên val/test (24 + 24 box). **Thứ tự 82 lớp ID 0..81 không đổi.**
- **Đã nâng ảnh nền trống train từ 0,30% lên 7,32%**: 550 ảnh nền (13 ảnh trống sẵn có + 537 ảnh nền 256×256 chất lượng thật
  được chọn từ pool `qcvn257_cls` sau khi loại 100% trùng tên/SHA/dHash≤6 với negatives100, negatives_extra_50,
  `qcvn257_cls/val/background`, `clean_det_v3/val|test`, `official82/val|test`, `real_eval`).
- **Data Quality Gate PASS 13/13**: 0 ảnh lỗi/0 byte, 0 lỗi cú pháp nhãn, 0 tọa độ ngoài [0,1], 0 class ID ngoài 0..81,
  0 box trùng nội bộ IoU≥0.85, 0 overlap SHA & `content_dHash≤6` giữa 3 split, 0 rò rỉ ảnh nền, độ phủ val/test **82/82**,
  train 80/82 (thiếu đúng 2 ID đèn 54/55 bị loại chủ đích khỏi train).
- **Classifier audit**: v8 có **77 lớp có ảnh thật vs 268 lớp chỉ tổng hợp**; phát hiện nguồn crop thật v8
  (`clean_det_v2/train`) rò rỉ với `clean_det_v3/val+test` (1.439 giao SHA, 3.579 cặp content_dHash≤6 gốc / 3.681 giảm 8×)
  → manifest v9_prep đã lập kế hoạch lấy crop thật **chỉ từ `clean_det_v3/train`** với kiểm chứng **0 rò rỉ** và giữ đủ 77 lớp thật.

---

## 1. Kiểm toán dữ liệu gốc (`data_audit_v3.py`)

Artifact: `preprocessing_output/data_cleaning_v3/raw_data_audit.json` + `raw_data_audit.md`.

- Quét 6 thư mục nguồn (`dataset/external_train/dataset/{train,val,test}`, `preprocessing_output/official82/{train,val,test}`):
  **13.348 file ảnh**, tất cả decode được, **0 file 0 byte/hỏng**, **0 ảnh EXIF orientation ≠ 1**, 0 nhãn thiếu.
  Kiểm tra thêm `dataset/hard_cases_84` (107 ảnh) và `dataset/real_eval` (45 ảnh): 0 ảnh lỗi, 0 letterbox.
- **Nhãn lỗi**: đúng 1 file lỗi cú pháp — `8380.txt` dòng 4 có **6 trường** (`12 0 0.63125 0.53984375 0.025 0.0455078125`).
  Không có NaN/Inf, không class ngoài 0..81, 0 box trùng nội bộ IoU≥0.80; 68 box lệch biên [0,1] chỉ do làm tròn 6 chữ số
  (overshoot tối đa 0,00032 px).
- **SHA256 trùng nhãn khác**: **89 nhóm / 178 ảnh** (61 nhóm nội bộ + 28 nhóm chéo split/official); 3.191 nhóm trùng cùng nhãn
  (bản sao official82 của external_train).
- **Thống kê nguồn unique-SHA active (9.978 ảnh / 19.509 box, khớp baseline `clean_det_v2`)**:
  - Letterbox: **6.008 ảnh (60,21%)** có viền đen — trên–dưới 5.832 (58,45%), trái–phải 1.636, cả hai 1.460; diện tích viền
    trung bình 42,56% ảnh letterbox. Nhiều pattern ngoài 140 px: `140/140`, `80/80`, `140/140 + 80/80`, `16/16`, `140/140 + 184/185`…
  - Box trong vùng nội dung 19.392; chạm mép `content_bbox` 532; **rò ra ngoài `content_bbox` 10 box** (thò 1–5,8 px vào viền đen).
  - Nhiễu nhãn: **877 box ID 54/55** (497 xanh + 380 đỏ); **367 box <6 px**, **802 box 6–<8 px** (tổng `<8 px` = 1.169;
    đo trực tiếp trên `clean_det_v2` là 1.154 box 5,92%); 127 box aspect < 0,25 (tâm đèn giao thông); 585 box ID 11/31/37
    (35/46/504); ảnh nền trống 40/9.978 (0,40%).
- Letterbox được phát hiện bằng `detect_letterbox_content()` hình học chung (dải đen đồng nhất sát mép, không hardcode 140 px,
  không cắt ảnh đêm thật vì ảnh đêm có texture/nhiễu/đèn).

## 2. Sửa gom cụm `content_dHash` (`build_clean_holdout_split.py --content-dhash`)

Artifact: `preprocessing_output/data_cleaning_v3/content_split/clean_split_manifest.json`,
`content_cluster_analysis.json/.md`, `top_clusters_contact_sheet.jpg`.

- `analyze_image_hashes()` giữ `dhash_original`/`dhash_reduced8` (full image) để đối chiếu, thêm
  `content_dhash_original`/`content_dhash_reduced8` tính trên vùng nội dung đã bỏ viền. Hash được tính nhất quán từ
  giải mã màu → grayscale (`cvtColor`) để ảnh PNG crop lossless có hash trùng khít nguồn.
- **Trước → sau**: `c00004` 2.243 unique/2.659 dòng → cụm lớn nhất **183 unique** (`c00098`), tổng 4.256 cụm;
  chỉ còn 2 cụm >100 (`c00098` 183, `c00399` 135). Phân tích graph: `c00098` thưa (875/16.653 cạnh, đường kính 21 hop) →
  **chuỗi chaining do ngưỡng ≤6**; `c00399` dày (1.939/9.045, đường kính 8 hop) → chuỗi frame/video liên tục. Cả hai giữ trọn
  trong 1 split để bảo đảm 0 cặp `content_dHash≤6` chéo split. Contact-sheet top 5 cụm:
  `preprocessing_output/data_cleaning_v3/top_clusters_contact_sheet.jpg`.
- Chia 70/15/15 theo cụm (có pass sửa độ phủ): train 9.118 dòng/7.065 SHA unique; val 2.021/1.441; test 2.030/1.472;
  **cả 3 split đều phủ 82/82 lớp**. Overlap: SHA 0, `content_dHash` gốc 0, giảm 8× 0 trên cả 3 cặp; 0 cụm trải split.
  (Nếu dùng full-image dHash cũ, số cặp ≤6 chéo split là 1.786/1.344/439 — chứng minh lỗi viền đen.)

## 3. `clean_det_v3` — chuẩn hóa ảnh & nhãn (`build_clean_det_v3.py`)

Artifact: `preprocessing_output/clean_det_v3/` (train 7.513 ảnh / val 1.441 / test 1.472; tổng 10.426 ảnh, 18.667 box),
`data.yaml` (82 tên lớp giữ nguyên thứ tự), `_cleaning_manifest.json`, `background_selection.json`,
`preprocessing_output/data_cleaning_v3/letterbox_remap_audit.json`, `letterbox_strip_verify_sheet.jpg`.

> **Lưu ý v3.1:** mục 3 dưới đây mô tả bản v3.0; nguồn ảnh nền `qcvn257_cls*` đã được thay hoàn toàn bằng crop GT-free từ `clean_det_v3/train` ở Bước 1.1B — xem §0.1.

- **Cắt viền & quy đổi box**: 5.980 ảnh letterbox được crop (PNG lossless: 4.395 train + 804 val + 781 test);
  12.537 box remap; 3.909 ảnh không có viền (2.581 train / 637 val / 691 test, gồm cả ảnh nền trống sẵn có) được **copy nguyên byte**.
  Chiếu ngược box mới về pixel ảnh gốc: **max error 0,0 px** (≤1,0 px mọi box), **0 box mất**, 0 box vượt [0,1];
  112 box được clip vào content (10 box nguồn thò >1 px vào viền đen, tối đa 5,83 px, đã ghi rõ).
  20 ảnh mẫu trước/sau vẽ box: `preprocessing_output/data_cleaning_v3/letterbox_strip_verify_sheet.jpg`.
- **Nhiễu nhãn (ghi đầy đủ trong `_cleaning_manifest.json`)**:
  - `8380.txt` (1 file) + **89 nhóm SHA khác nhãn (178 ảnh)**: mặc định loại khỏi dataset; có `--review-decisions` để áp dụng
    quyết định đã duyệt (rebuild split có duyệt). Không tự bịa/chọn nhãn.
  - **Box siêu nhỏ**: `<6 px` bị loại khỏi **train** (224 box); **val/test không xóa nhãn**, giữ + gắn cờ
    (`flagged_tiny_val_test` 24 + 24 box). Báo cáo riêng `6–<8 px` vs `8–<12 px` (train 603 vs 1.443; val 66 vs 201; test 76 vs 130).
    89 ảnh train có toàn bộ box bị lọc (đèn/tiny) được loại khỏi train thay vì biến thành ảnh nền giả.
  - **Đèn giao thông ID 54/55**: xóa khỏi **train** (618 box) với cờ `--drop-non-sign-ids 54,55` (mặc định);
    val/test giữ + đánh dấu (130 + 129 box) để chấm công bằng; có chế độ đối chiếu `--drop-non-sign-ids ""` giữ nguyên.
    Schema 82 lớp ID 0..81 không đổi, tương thích runtime.
- **Ảnh nền trống cho train** (chống False Positive):
  - Kiểm kê nguồn: `qcvn257_cls/train/background` 1.600 ảnh + `qcvn257_cls_v8/train/background` 1.600 ảnh (256×256 crop
    thật GT-free, không phải crop 32 px phóng to), `clean_det_v2/train` ảnh nền full-frame (13 ảnh trống sẵn có trong train mới).
  - Quét 3.200 ứng viên → loại 2.220 chứa viền đen, 16 mờ, 1 phẳng; 880 đạt chất lượng sau khi loại trùng tên/SHA/dHash≤6 với
    7 bộ cấm; chọn **537 ảnh 256×256** (126 từ `qcvn257_cls/train/background` + 411 từ `qcvn257_cls_v8/train/background`)
    + 13 ảnh trống sẵn có = **550 ảnh nền train, tỷ lệ 7,32%**
    (mục tiêu 7–8%, khoảng 450–550). Danh sách từng ảnh (nguồn, kích thước, SHA, hash) ở `background_selection.json`
    và `background.forbidden_sets` ghi số hit bị loại theo từng bộ cấm.

### Bảng trước → sau (`clean_det_v2` vs `clean_det_v3`)

| Hạng mục | `clean_det_v2` | `clean_det_v3` |
|---|---:|---:|
| Ảnh train / val / test | 6.937 / 1.526 / 1.515 (9.978) | 7.513 / 1.441 / 1.472 (10.426) |
| Box train / val / test | 14.791 / 2.429 / 2.289 (19.509) | 14.520 / 2.006 / 2.141 (18.667) |
| Cụm gom nhóm lớn nhất (unique SHA) | **2.243** (`c00004`, full dHash dính letterbox) | **183** content split / **180** trong ảnh train sạch còn lại |
| Độ phủ lớp train / val / test | 82 / **80** / **79** (val thiếu 68,73; test thiếu 66,68,73) | **80** / **82** / **82** (train thiếu đúng 54,55 do loại chủ đích) |
| Tỷ lệ ảnh letterbox | 60,21% trong nguồn unique (6.008/9.978) | **0%** trong `clean_det_v3` (đã cắt 5.980 ảnh) |
| Ảnh nền trống train | 21/6.937 = **0,30%** | **550/7.513 = 7,32%** (13 sẵn có + 537 thêm) |
| Box ID 54/55 | 877 (train 575 / val 147 / test 155) | train **0** (loại 618); val 130 / test 129 giữ + gắn cờ |
| Box short-side `<6 px` | 362 (train 268 / val 59 / test 35) | train **0** (loại 224; 16 box đúng ranh giới 6,000 px làm tròn 5,99936 trong file text); val/test giữ + cờ 24/24 |
| Box short-side `6–<8 px` | 792 | train 603 / val 66 / test 76 (giữ, báo cáo riêng) |
| Box short-side `8–<12 px` | 1.987 | train 1.443 / val 201 / test 130 |
| Max inverse error quy đổi box | — | **0,0 px** (≤1,0 px mọi box) |

### Bảng `overlap == 0` (`clean_det_v3`, validator tự quét ảnh thật)

| Cặp split | SHA256 overlap | `content_dHash` gốc ≤6 | `content_dHash` giảm 8× ≤6 |
|---|---:|---:|---:|
| train–val | **0** | **0** | **0** |
| train–test | **0** | **0** | **0** |
| val–test | **0** | **0** | **0** |

| Ảnh nền train vs bộ cấm | Ảnh bộ cấm | SHA overlap | Tên/stem overlap | dHash gốc ≤6 | dHash giảm 8× ≤6 | content dHash ≤6 |
|---|---:|---:|---:|---:|---:|---:|
| negatives100 | 100 | 0 | 0 | 0 | 0 | 0 |
| negatives_extra_50 | 50 | 0 | 0 | 0 | 0 | 0 |
| qcvn257_cls/val/background | 400 | 0 | 0 | 0 | 0 | 0 |

## 4. Data Quality Gate (`validate_dataset_v3.py`)

Artifact: `preprocessing_output/data_cleaning_v3/validation_report_v3.json` + `.md` — **v3.1: PASS 15/15 check, exit code 0** (v3.0 cũ: 13/13). v3.1 bổ sung check #14 `per_class_stratification_balanced` và #15 `background_parent_provenance_strictly_train_only`; chi tiết hiện hành ở §0.1 và trong `validation_report_v3.md`.

1. Toàn vẹn: 10.426 ảnh, 0 ảnh 0 byte/hỏng, 0 nhãn thiếu/sai cú pháp, 0 tọa độ ngoài [0,1], 0 class ID ngoài 0..81,
   0 box trùng nội bộ IoU≥0.85, 0 ảnh còn viền letterbox.
2. Chống rò rỉ: bảng overlap 0 ở trên; 0 rò rỉ ảnh nền với 3 bộ âm.
3. Phân bố: max cluster content split 183 (so với 2.243 cũ); ảnh nền train 7,32% (trong dải 7–8%, `shortfall=0`);
   độ phủ 82 lớp đầy đủ trong `validation_report_v3.md`; danh sách chính xác lớp `<30` box ở train chỉ là 2 đèn 54/55 bị loại
   chủ đích — **0 lớp biển nào <30 box ở train**. Đề xuất bổ sung theo từng split cho các lớp yếu được yêu cầu
   (train/val/test box → số ảnh thật đề xuất thêm):
   `W.201b` 200/5/25 → 30 ảnh (chủ yếu val/test); `W.224` 324/99/121 → 0; `W.202b` 253/54/15 → 15;
   `W.205a` 169/49/55 → 0; `W.203c` 124/13/36 → 17; `P.127-80` 264/86/75 → 0; `P.128` 107/1/1 → 58;
   `DP.135` 180/5/5 → 50; `ID 77 (W.221a)` 30/1/1 → 58; `ID 11 (CLS-11)` 33/1/1 → 58;
   `ID 31 (CLS-31)` 44/1/1 → 58. Bảng nhiều biển: train 3.751 ảnh ≥2 box (11.308 box; 1.889 ảnh 2 biển,
   916 ảnh 3 biển, 413 ảnh 4 biển, 279 ảnh 5 biển, 254 ảnh ≥6 biển), val 475 ảnh, test 546 ảnh — nên bổ sung thêm
   ảnh đường phố nhiều biển (2–4 biển/khung) phủ các lớp yếu trên.
4. Classifier cross-check: `qcvn257_cls_v9_prep/classifier_data_audit.json` + `classifier_v9_plan.json`:
   - v8: 346 lớp = 345 lớp biển + `background`; **77 lớp có ảnh thật (`_r`)** vs **268 lớp chỉ tổng hợp**;
     train 54.992 file (8.607 real, 37.090 synthetic, 7.695 degraded), val 4.234; background train 1.600/val 400.
   - **Rò rỉ v8**: nguồn crop thật `clean_det_v2/train` (6.937 ảnh) giao `clean_det_v3/val+test` **1.439 ảnh SHA**,
     **3.579 cặp content_dHash≤6 gốc / 3.681 giảm 8×** → v8 **không an toàn** cho val/test v3.
   - **Kế hoạch v9_prep** (chỉ manifest/audit, chưa copy 50k crop): lấy crop thật chỉ từ `clean_det_v3/train` (6.976 ảnh,
     2.913 ảnh val+test đối chứng) → **0 giao SHA, 0 cặp content_dHash≤6**, giữ đủ **77 lớp có ảnh thật** (không mất lớp nào).
   - **ID 31/37**: taxonomy classifier v8 **không có `CLS-31`/`CLS-37`**; runtime hiện ánh xạ ID31/37 → CLS-31/CLS-37
     (unconfirmed, template rỗng); v9 sampler bỏ qua box unconfirmed → giữ review/unverified, không tự gộp P.123b/P.104.
   - **Alias** `P.122↔R.122` (P.122 108 train/60 real; R.122 130/0 real) và `P.123c↔P.137` (P.123c 130/0 real; P.137 267/150 real)
     dùng chung template trùng pixel; runtime đã ghi chú `R.122→P.122`, `P.123c→P.137`; v9_prep giữ nguyên thứ tự 346 lớp
     và ghi canonical alias, không tự đổi vocabulary/checkpoint.

## 5. Gói duyệt tay trực quan (`review_workbench/`)

Thư mục: `preprocessing_output/data_cleaning_v3/review_workbench/` (xem `README.md`, `index.html`):

- **Ưu tiên cao — 9 mục** (`high_priority_decisions.json`, tất cả `pending`):
  - 3 ảnh so sánh GT vs box đối chứng: `high_priority/01_single_0241_compare.jpg`,
    `02_single_0602_compare.jpg`, `03_single_da_lat_compare.jpg`.
  - `8380.txt` lỗi vs đề xuất sửa: `high_priority/04_label_8380_broken_vs_fixed.jpg`.
  - 5 quyết định ánh xạ ID 11/13/18/31/37: `high_priority/05_mapping_5_decisions_contact_sheet.jpg` (5 mẫu thật mỗi ID)
    + 5 sheet riêng `mapping_ID{11,13,18,31,37}_5samples.jpg`.
- **89 nhóm trùng SHA khác nhãn** (`conflict_groups_summary.md`, `duplicate_conflicts_decisions.json` — chỉ gợi ý, không tự áp dụng):
  - `true_class_conflict_same_position`: **1 nhóm** (ưu tiên 1; box cùng vị trí khác class 63 vs 54).
  - `class_multiset_difference`: 2 nhóm; `subset_missing_or_extra_one_small_box`: 7 nhóm (ưu tiên 3);
    `same_class_geometry_variant`: 79 nhóm.
  - 20 nhóm ưu tiên đầu có ảnh minh họa trong `review_workbench/conflict_groups/` + `conflict_groups_top20_contact_sheet.jpg`.

## 6. Kiểm thử & toàn vẹn dữ liệu

- `backend/tests/test_data_cleaning_v3.py` (CPU): **11/11 PASS** (v3.1; v3.0 cũ 7/7) — bổ sung test phân tầng `_assign_clusters` trên fixture nhiều lớp/nhiều cụm,
  trích nền chỉ từ train + chặn GT mở rộng kể cả ID 54/55 đã drop, lọc màu biển báo trực tiếp + end-to-end (ca blob gọn <4%),
  chống rò rỉ tên/SHA/dHash≤6, validator 15 check PASS fixture sạch & FAIL khi cố tình kẹt 1 cụm / gắn `parent_sha256` val / nguồn qcvn cũ / chèn trùng split.
- Toàn bộ backend CPU test (đúng bộ 25 file yêu cầu = 24 file baseline lúc bắt đầu + file mới `test_data_cleaning_v3.py`):
  **25/25 file PASS**. Node tests: **13/13 test PASS** (`node --test frontend/tests/*.test.mjs`).
  *(Ghi chú minh bạch: trong lúc thực hiện, working tree xuất hiện thêm file ngoài phạm vi
  `backend/tests/test_fix_08_recognition.py` do luồng Fix 08 song song; file này fail 2/7 check không liên quan dữ liệu v3 và
  không được sửa trong phạm vi này.)*
- Toàn vẹn nguồn gốc & checkpoint (v3.1, đối chiếu lại sau Bước 1.1B): `preprocessing_output/data_cleaning_v3/source_integrity_verify_v3.json`
  + `source_integrity_check.json` xác nhận **11/11 cây thư mục nguồn gốc và `backend/models/` khớp baseline trước/sau**
  (không đổi byte/SHA256); SHA checkpoint: `best.pt a57ea692…94ec` (22.606.308 B), `best_cls257.pt 09b5bd8d…0e6`
  (11.925.204 B), `best_cls257_prev.pt 89df06d9…1d6` (11.920.276 B); `metrics.json` `3ea4b03b…3728`.

## 7. Đường dẫn contact-sheet / báo cáo trực quan

- `preprocessing_output/data_cleaning_v3/raw_data_audit.md` / `.json`
- `preprocessing_output/data_cleaning_v3/content_cluster_analysis.md` / `.json`
- `preprocessing_output/data_cleaning_v3/top_clusters_contact_sheet.jpg`
- `preprocessing_output/data_cleaning_v3/letterbox_strip_verify_sheet.jpg`
- `preprocessing_output/data_cleaning_v3/background_v3_verify_sheet.jpg` (32 ảnh nền v3.1, lưới 4×8, seed 13)
- `preprocessing_output/data_cleaning_v3/letterbox_remap_audit.json`
- `preprocessing_output/data_cleaning_v3/validation_report_v3.md` / `.json`
- `preprocessing_output/data_cleaning_v3/background_selection_v3.json`
- `preprocessing_output/data_cleaning_v3/review_workbench/index.html` (README + ảnh + conflict_groups)
- `preprocessing_output/qcvn257_cls_v9_prep/classifier_data_audit.json` / `classifier_v9_plan.json` / `verify_cls_v9_prep.py` (11/11 PASS) / `README.md`
- `preprocessing_output/clean_det_v3/_cleaning_manifest.json` / `background_selection.json` / `data.yaml`

## 8. Việc người dùng cần duyệt / bổ sung trước Bước 2 (Augmentation & Train sạch v3)

1. **Duyệt nhanh 9 mục ưu tiên cao** trong `review_workbench/high_priority_decisions.json` (3 ảnh đơn, `8380.txt`,
   5 ánh xạ ID 11/13/18/31/37), rồi duyệt các nhóm trùng SHA khác nhãn còn lại (`duplicate_conflicts_decisions.json`);
   sau khi điền quyết định, chạy lại builder với `--review-decisions <file.json>` để đưa các mục đã duyệt vào dataset.
2. **Chốt vocabulary classifier**: quyết định có thêm `CLS-31`/`CLS-37` (và cách xử lý alias `P.122/R.122`, `P.123c/P.137`)
   trong một thay đổi checkpoint/vocabulary riêng; nếu chưa đổi, giữ ID31/37 ở trạng thái review/unverified.
3. **Rebuild classifier v9 từ `clean_det_v3/train`** trước khi train classifier (v8 hiện rò rỉ với val/test v3 như báo cáo trên);
   manifest/audit đã sẵn sàng trong `qcvn257_cls_v9_prep/`.
4. **Bổ sung ảnh thật** cho các lớp yếu ở val/test theo bảng định lượng (mục 4): ưu tiên `W.201b`, `P.128`, `DP.135`,
   `ID 77`, `ID 11`, `ID 31`, `P.202b`, `W.203c` và ảnh nhiều biển (2–4 biển/khung). Nếu muốn tăng ảnh nền full-frame thật
   thay vì crop 256×256, bổ sung thêm ảnh đường phố VN không biển báo vào pool nền rồi chạy lại builder.
5. **Không train/chưa đổi runtime**: chờ duyệt xong dữ liệu và thực hiện Bước 2 (Augmentation & Train sạch v3) riêng.
