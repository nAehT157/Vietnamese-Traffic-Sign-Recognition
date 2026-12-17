# VN-TSR — Bước 1.2: Data Freeze V3 (khóa cứng Giai đoạn 1)

Ngày thực hiện: 16/12/2026.
Phạm vi: áp quyết định duyệt tay Phương án A → chốt `clean_det_v3` bản freeze → dựng `qcvn257_cls_v9` sạch → khóa `DATA_FREEZE_V3_MANIFEST.json` để chuyển sang Giai đoạn 2 (Train & A/B).

Ràng buộc đã tuân thủ: **không train model**, không ghi đè/không đụng `backend/models/`, không sửa dữ liệu gốc (`dataset/`, `official82/`, `clean_det_v2/`, `qcvn257_cls/`, `qcvn257_cls_v8/`), không sửa logic suy luận `backend/app/`. Toàn bộ `real_eval` giữ nguyên (`single_da_lat` = `defer`).

---

## 1. Áp quyết định duyệt tay (Phương án A) & `clean_det_v3` bản freeze

File quyết định chính thức: `preprocessing_output/data_cleaning_v3/review_workbench/approved_review_decisions_v3.json`
(**98 mục**, đúng schema `load_decisions()` đọc được, tất cả `status = approved`).

| Quyết định | Nội dung đã áp dụng | Kiểm chứng trên đĩa / manifest |
|---|---|---|
| `label_8380` (`invalid_label_review`) | `include_with_corrected_label`, 4 dòng nhãn đã bỏ token `0` thừa | `clean_det_v3/train/images/8380.jpg` **có mặt**; nhãn 4 box hợp lệ (ID 9, 12, 24; 4 box giữ nguyên, 0 drop) |
| `single_0241` (`single_image_review`) | `relabel`: ID 20 `P.124c` → **ID 65 `I.409` (Nơi quay đầu xe)** | `clean_det_v3/train/images/0241.png` **có mặt**; nhãn trên đĩa chỉ còn **ID 65** (không còn ID 20); box ID 54 bị loại khỏi train theo đúng chính sách `drop_non_sign_ids=(54,55)` (source 2 box → output 1 box) |
| `single_0602` (`single_image_review`) | `exclude` | **Không xuất hiện** trong `clean_det_v3` (không có file ảnh/nhãn `0602.*`) |
| `single_da_lat` (`single_image_review_real_eval`) | `defer` | Không đụng `dataset/real_eval` |
| 5 mapping (`mapping_ID11/13/18/31/37`) | `keep_separate` | Cả 5 `applied = true`, `effect = kept separate / no label change`, `affected_boxes = 0` |
| 89 nhóm trùng SHA256 khác nhãn | `exclude` tất cả | `content_split_reviewed`: **178 ảnh** thuộc 89 nhóm bị loại (`duplicate_label_conflict_excluded_by_review = 178`), **không xuất hiện** trong `clean_det_v3` |

Split reviewed: `preprocessing_output/data_cleaning_v3/content_split_reviewed/clean_split_manifest.json`
- Source 13.348 file; active **13.168**; excluded **180** (178 ảnh thuộc 89 nhóm trùng + 2 bản copy của `0602.jpg` bị loại theo `single_review_excluded`).
- 4.255 cụm; max cluster **183** dòng / 183 unique SHA; 0 cụm trải split; overlap SHA256 = 0, `content_dHash≤6` gốc & giảm 8× = 0 trên cả 3 cặp.
- `8380` và `0241` đều nằm trong split `train`; `0602` không có trong bất kỳ split nào.

### Bảng chốt `clean_det_v3` (bản freeze)

| Hạng mục | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| Ảnh | **7.235** | **1.570** | **1.560** | **10.365** |
| Box | **13.025** | **2.753** | **2.871** | **18.649** |
| Độ phủ lớp | **80/82** (thiếu đúng ID 54, 55 do loại chủ đích) | **82/82** | **82/82** | 82 lớp schema |
| Ảnh nền trống | **557** = 37 trống sẵn có + 520 crop GT-free mới | 0 (3 ảnh trống sẵn có nằm ở test) | 3 | — |

- Tỷ lệ ảnh nền train: **557 / 7.235 = 7,6987%** (`shortfall_vs_target = 0`), nằm trong mục tiêu 7–8%.
- 520 ảnh nền mới: 100% `source = clean_det_v3/train_gt_free_crop`, trích từ `clean_det_v3/train`, tối đa 1 crop/`parent_cluster_id`; `parent_in_val_test = 0`; lọc HSV blue/red/yellow + chất lượng + chống rò rỉ với 8 bộ cấm; 0 ảnh từ `qcvn257_cls*` cũ; verify sheet đã cập nhật: **`preprocessing_output/data_cleaning_v3/background_v3_verify_sheet.jpg`**.
- Chất lượng phân tầng lớp: `cls_eq1_box = {"train": [], "val": [], "test": []}` (0/0/0 lớp có đúng 1 box); `cls_lt5_box = {"train": [54,55], "val": [11,61,77], "test": [77]}`; 0 vi phạm cụm tối thiểu; 0 lớp biển đảo ngược `val/test > train`.
- Box stats/lớp `min / median / max`: train `0 / 109,5 / 1.032`; val `4 / 22,0 / 196`; test `4 / 24,5 / 218`.
- Quy đổi letterbox: 0 box mất, 0 box vượt biên, sai số chiếu ngược tối đa **0,0 px** (≤1 px mọi box).
- **Data Quality Gate (`validate_dataset_v3.py --content-manifest content_split_reviewed/...`): PASS 15/15, exit code 0**, gồm check #14 `per_class_stratification_balanced` và #15 `background_parent_provenance_strictly_train_only`. Báo cáo: `preprocessing_output/data_cleaning_v3/validation_report_v3.md` / `.json`.
- Classifier audit v9_prep đã trỏ manifest reviewed: `verify_cls_v9_prep.py` **11/11 PASS** (`real=77`, `synthetic_only=268`, planned leak 0; audit v8 vs val/test mới ghi nhận 2.064 giao SHA / 5.173 cặp content_dHash≤6 gốc / 5.320 giảm 8×).

---

## 2. Bộ classifier sạch `preprocessing_output/qcvn257_cls_v9/`

Dựng thật bằng `scripts/_impl/build_qcvn257_cls.py` với `--clean-split-manifest content_split_reviewed/clean_split_manifest.json --clean-det-dir clean_det_v3 --keep-alias-classes --min-crop-side 8 --background-prefix bg_v9_`.
- Đọc `_cleaning_manifest.json` của `clean_det_v3` (do không có `_build_manifest.json`); `_build_manifest.json` của v9 ghi đúng `clean_det_manifest = .../clean_det_v3/_cleaning_manifest.json` + `clean_det_manifest_sha256 = eb89d6ff…f1d6`, mode `clean_det_v3_freeze_v3`.
- Crop thật chỉ lấy từ `clean_det_v3/train` (cho v9 train) và `clean_det_v3/val` (cho v9 val), bỏ qua `bg_v3_*.jpg` khi cắt crop biển; `qcvn257_cls_v9/val` chỉ lấy từ `clean_det_v3/val`, **không dùng** `clean_det_v3/test`, `negatives100`, `negatives_extra_50`, hay `qcvn257_cls/val/background` làm nguồn.
- Ảnh nền v9: train **tái dùng trực tiếp 520 ảnh `bg_v3_*.jpg` sạch** đã qua lọc GT/HSV/chống rò rỉ của `clean_det_v3/train`; val **400 ảnh** cắt GT-free (biên mở rộng `max(16 px, 25% cạnh box)`) chỉ từ `clean_det_v3/val`, lọc HSV màu biển báo + chất lượng + chống rò rỉ với negatives100/negatives_extra_50/qcvn257_cls val background/train background.
- Giữ đủ **346 lớp** (345 lớp biển + `background`, `--keep-alias-classes`, tương thích runtime `best_cls257.pt`); 0 lớp bị loại alias; không lật ngang ảnh (flip_h_true_rows = 0).

### Bảng chốt `qcvn257_cls_v9`

| Hạng mục | Train | Val |
|---|---:|---:|
| Thư mục lớp | **346** (khớp 100% tên lớp với `qcvn257_cls/train`) | **346** (khớp 100%) |
| Tổng file ảnh | **53.475** | **4.630** |
| Crop thật `_r` | **8.336** | **2.160** |
| Ảnh synthetic `_s` | **37.090** | **2.070** |
| Ảnh degrade/augment `_d` | **7.529** | 0 |
| Ảnh `background` (`bg_v9_*`) | **520** | **400** |
| Lớp có ảnh thật ở train | **77** (khớp v8, không mất lớp nào, 0 lớp mới thêm) | — |
| Lớp chỉ synthetic | **268** | — |
| Lớp có 0 ảnh | **0** | **0** |

### Kết quả `validate_cls_v9.py` — **PASS 8/8 (100%)**

| Cổng kiểm định | Kết quả | Số liệu |
|---|---|---|
| Schema 346 lớp khớp `qcvn257_cls/train` | PASS | train 346, val 346, khớp chính xác 100% |
| Toàn vẹn file (0 byte / decode toàn bộ 58.105 file) | PASS | 0 ảnh 0 byte, 0 ảnh lỗi decode (train 53.475 + val 4.630) |
| Phủ 77 lớp thật + 0 lớp rỗng | PASS | 77 = 77 v8, `missing = []`, `train_classes_zero = []`, `val_classes_zero = []` |
| 0 SHA256 trùng train ↔ val | PASS | `sha256_overlap_count = 0` |
| 0 nguồn/parent của train trong `clean_det_v3/val` hoặc `test` | PASS | 16.385 provenance row train được kiểm tra; 0 leak, 0 origin violation; provenance phủ đủ 100% file |
| 0 nguồn/parent của val trong `clean_det_v3/train` hoặc `test` | PASS | 2.560 provenance row val; 0 leak, 0 origin violation |
| Nền train vs 4 bộ cấm (SHA + dHash≤6) | PASS | 520 nền train vs `negatives100` (100), `negatives_extra_50` (50), `qcvn257_cls/val/background` (400), `qcvn257_cls_v9/val/background` (400): **0 SHA, 0 cặp dHash gốc/giảm 8×/content_dHash≤6** |
| Lưới kiểm chứng 16 crop thật + 16 background, lưới 4×8 | PASS | **`preprocessing_output/data_cleaning_v3/cls_v9_verify_sheet.jpg`** (960×2240, seed 13) |

Báo cáo đầy đủ: `preprocessing_output/data_cleaning_v3/cls_v9_validation.json` / `.md`.
Ghi chú: 2.064 giao SHA của v8 với val/test mới (cùng 5.173 cặp content_dHash≤6 gốc / 5.320 giảm 8×) đã được khắc phục triệt để — `clean_val_test_source_sha256_overlap_in_train = 0`, 0 cặp dHash≤6 trong kiểm định độc lập.

---

## 3. Khóa dữ liệu, kiểm thử & toàn vẹn

Manifest khóa cứng: **`preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json`**
- `freeze_tag = "DATA_FREEZE_V3"`, `status = "FROZEN"`, timestamp `2026-12-16T21:18:56`.
- Đã ghi SHA256 8 file manifest/cấu hình bắt buộc: `approved_review_decisions_v3.json`, `content_split_reviewed/clean_split_manifest.json`, `clean_det_v3/data.yaml`, `clean_det_v3/_cleaning_manifest.json`, `clean_det_v3/background_selection.json`, `qcvn257_cls_v9/_build_manifest.json`, `validation_report_v3.json`, `cls_v9_validation.json`.
- Tóm tắt chốt cuối `clean_det_v3` (10.365 ảnh / 18.649 box; 7235-1570-1560; nền 557/7235 = 7,70%; `cls_eq1_box` rỗng; `cls_lt5_box` val [11,61,77]/test [77]; gate 15/15 PASS) và `qcvn257_cls_v9` (346 lớp; 53.475/4.630 file; 8.336/2.160 crop thật `_r`; 77 lớp thật; 520/400 background; validate 8/8 PASS).

Kiểm thử tự động CPU (không train GPU):
- `backend/tests/test_data_cleaning_v3.py`: **13/13 PASS** (bổ sung test hợp đồng `approved_review_decisions_v3.json` và helper `validate_cls_v9`).
- `backend/tests/test_fix_04_mapping_and_clean_split.py`: **PASS 3/3**.
- Toàn bộ **25/25 file backend CPU test** chuẩn (trừ `test_fix_08_recognition.py` ngoài phạm vi): **PASS**.
- `node --test frontend/tests/*.test.mjs`: **13/13 PASS**.

Toàn vẹn nguồn gốc & checkpoint (đã xác nhận lại sau cùng bằng `verify_protected_hash_v3.py`: **ALL_MATCH True**, 11/11 cây thư mục khớp baseline):
- Toàn bộ cây thư mục nguồn gốc (`dataset/*`, `official82/`, `clean_det_v2/`, `qcvn257_cls/`, `qcvn257_cls_v8/`) khớp baseline trước/sau; 0 file thay đổi.
- SHA256 checkpoint không đổi:
  - `backend/models/best.pt`: `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` (22.606.308 B)
  - `backend/models/best_cls257.pt`: `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` (11.925.204 B)
  - `backend/models/best_cls257_prev.pt`: `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6` (11.920.276 B)

---

## 4. Đường dẫn artifact chính

- Manifest khóa dữ liệu: `preprocessing_output/data_cleaning_v3/DATA_FREEZE_V3_MANIFEST.json`
- Báo cáo chốt Giai đoạn 1: `docs/DATA_FREEZE_V3_REPORT.md`
- Quyết định duyệt tay: `preprocessing_output/data_cleaning_v3/review_workbench/approved_review_decisions_v3.json`
- Split reviewed: `preprocessing_output/data_cleaning_v3/content_split_reviewed/clean_split_manifest.json`
- Dataset detector sạch: `preprocessing_output/clean_det_v3/` (manifest `_cleaning_manifest.json`, `background_selection.json`, `data.yaml`)
- Dataset classifier sạch: `preprocessing_output/qcvn257_cls_v9/` (manifest `_build_manifest.json`, provenance `_crop_provenance.jsonl`)
- Gate detector: `preprocessing_output/data_cleaning_v3/validation_report_v3.md` / `.json`
- Gate classifier: `preprocessing_output/data_cleaning_v3/cls_v9_validation.md` / `.json`
- Lưới ảnh kiểm chứng nền: `preprocessing_output/data_cleaning_v3/background_v3_verify_sheet.jpg`
- Lưới ảnh kiểm chứng classifier v9: `preprocessing_output/data_cleaning_v3/cls_v9_verify_sheet.jpg`

**Trạng thái: Giai đoạn 1 (Dữ liệu) đã khóa cứng — sẵn sàng chuyển sang Giai đoạn 2 (Train & A/B), không quay lại sửa dữ liệu.**
