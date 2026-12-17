# Sửa nhận diện 6 lỗi, nâng classifier QCVN lên 346 lớp và cổng A/B (2026-12-15)

## 1. Phạm vi & checkpoint

- Offline hoàn toàn (OpenCV + YOLO + Classifier + RapidOCR), không gọi API ngoài.
- Detector `backend/models/best.pt` giữ nguyên: `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` (82 lớp). Không sửa ảnh/nhãn trong `preprocessing_output/official82`.
- Classifier trước: `backend/models/best_cls257_prev.pt` = `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` (344 lớp, bản sao lưu không commit).
- Classifier sau: `backend/models/best_cls257.pt` = `09B5BD8DD87353A602EB0F272F61440257E3F418A687E8B8E2993544343C90E6` (**346 lớp**), lấy từ `runs/vn_qcvn257_cls_v7/weights/best.pt` sau khi đạt đủ 3 cổng A/B.
- Giữ nguyên `S0–S4`, `fast_stream`, `/api/v1/health` (`scope="static-image"`), `/api/v1/dashcam` trả `404`, bất biến debug on/off.

## 2. Thay đổi Phase 1

- `backend/app/services/vision_engine.py`
  - Cache `_detector_codes()` (mã QCVN thật của detector 82 lớp) và ghi đè an toàn trong `yolo_only`:
    - **Nhánh A (lớp ngoài 82 lớp)**: cả mã YOLO và `cls257` cùng nhóm `prohibitory`; `cls_score >= 0.85`, `cls_margin >= 0.30`, `crop_side >= 28`; không đụng `CLS-*`/mapping chưa xác nhận và symbol guard (`P.136/P.138/P.139/P.123*/P.124*`); kiểm tra màu + face; họ `P.115/P.116/P.117/P.118/P.119` bắt buộc `refine_number_sign` xác nhận đúng cấu trúc; không lật mã tốc độ `P.127-*` đang chắc chắn.
    - **Nhánh B (cứu nhầm nội bộ prohibitory)**: cả hai `prohibitory`, `crop_side >= 32`, không phải `P.127-*` chắc chắn, không phá symbol guard; `score >= 0.98 & margin >= 0.80`, hoặc `score >= 0.92 & margin >= 0.50` khi `prohibitory_matcher` xếp #1 cùng `cls_code`; thêm xác nhận họ chiều cao/tải và icon target (`P.104/P.110a/P.111a/P.112` phải được `icon_verifier` xác nhận).
  - Ghi đè sang `P.115/P.116/P.117/P.118/P.119` từ mã không phải biển số: cho phép `refine_number_sign` + `read_sign_value(use_ocr=True)` đọc `3t` / `2,2m` (ví dụ OCR `"3t"` → `P.115`, `value_text="3t"`).
  - Khi `cls257` trả `P.127-*` (`value_from_classifier=True`) nhưng `cls_score < 0.85` hoặc `raw_cls`/`seg_cls` bất đồng họ: bắt buộc `refine_number_sign` + `read_sign_value(use_ocr=True)`, tôn trọng `ocr_max_calls` (mặc định 3, `fast_stream` vẫn 1).
  - `icon_verifier`: bổ sung `P.124c/d/e/f`, `P.107`, `P.107a`, `P.108`, `P.108a` vào `FAMILY_CODES`; chạy khi `crop_side >= 32`, `code in FAMILY_CODES` hoặc `prohibitory`, `cls_score < 0.85` hoặc `cls_code != code`; chỉ ghi đè khi `score >= 0.35`, `margin >= 0.06`; bỏ qua biển số và biển mũi tên/symbol đã được `sign_symbol_refiner` xác nhận.
  - `_detect_sign_board`: kiểm tra kích thước/khoảng cách ô, `std_v`, `edge_density` trên nền (Canny), độ đồng nhất viền bao; siết `light_board`/`solid_board` để loại giá long môn/trời loang/thanh sắt, vẫn nhận bảng 2×4 nền phẳng.
  - `small_sign_rescue`: thêm đường `yolo_confirmed` (chỉ box YOLO rất nhỏ `0 < source_min_side < 20`, `yolo_conf >= 0.75`, nhóm cấm/cảnh báo, có màu trên bbox gốc, `cls_agree` hoặc `cls_score >= 0.30`), luôn `verified=false/needs_review=true`, không áp dụng fallback/box lớn; dùng để giữ recall trên biển siêu nhỏ sau khi đổi classifier (tinh chỉnh trên val, không dùng test).
  - Khôi phục tương thích cũ: fallback STOP chạy `stop_verifier` cả khi classifier trả `R.122/P.122`; quy tắc nền xanh ghi `blue_guide_rule` cho `I.440/I.452/I.463a` và ngưỡng top-5 `0.15`.
- `backend/app/services/icon_verifier.py`: ngưỡng `SCORE_MIN=0.35`, `MARGIN_MIN=0.06`; mở rộng `FAMILY_CODES`.
- `backend/app/services/sign_number_refiner.py`: nhận chữ `'t'` P.115 kiểu mới (`bh <= 0.82*max_h`, `0.25*hh <= cy <= 0.72*hh`, `0.55*ww <= cx <= 0.90*ww`) kèm kiểm tra nét ngang `_has_t_crossbar` phân biệt với `0/5`; nhận 2 tam giác P.117 theo vị trí sát mép trên/dưới + tâm ngang (sửa crop 52×52 `2,2m`); không nhầm `P.127-20/30/40/50/60/80/100`.
- `backend/app/services/sign_value_reader.py`: lọc glyph `'t'` khỏi chữ số trong digit-template; OCR hậu tố `t`/`m` trên crop tốc độ trả `P.115`/`P.117` và `value_text` đúng (`3t`, `2,2m`).
- `backend/app/domain/value_classes.py` + catalog tự động qua `VALUE_CLASSES`: thêm `"3"`, `"4"` vào `P115_VALUES` → `P.115-3t`, `P.115-4t`; sinh PNG trong `backend/app/assets/qcvn_values/` (catalog tra cứu tự động qua vòng lặp `VALUE_CLASSES`).

## 3. Phase 2: dữ liệu, train v7 và cổng A/B

- `scripts/_impl/build_qcvn257_cls.py`:
  - Các mã vắng detector 82 lớp tăng synthetic lên **130 ảnh/lớp** (trước ~25–45), gồm `P.110a`, `P.111a`, `P.112`, `P.115`, `P.115-*`, `P.117-*`.
  - Augment thực tế: nền trời xám gradient/mây loang, khung sắt ngang/dọc kiểu giá long môn, bóng đổ nhẹ, nén JPEG, mờ nhẹ, nghiêng ±12°, giữ `fliplr=0`, `flipud=0`, `erasing=0`; xóa lõi giữ nguyên pixel viền đỏ.
  - P.115 render 2 biến thể `'t'`: nhỏ trên-phải và cao ngang tâm cạnh chữ số.
  - Dataset dựng lại bằng CLI `scripts/build_datasets.py cls --seed 13`: thư mục thật có **48.851 train / 3.642 val** khi tính cả **1.600 / 400 ảnh nền**; phần biển (không tính nền) là **47.251 train / 3.242 val**, **346 lớp** (345 biển + background); 100 ảnh âm tái sử dụng khớp đúng SHA256 manifest cũ.
- Train bằng CLI `scripts/train_models.py classifier --run-name vn_qcvn257_cls_v7 --device 0 --epochs 6`: `imgsz=224`, `batch=32`, `fraction=0.5`, `optimizer=AdamW`, `lr0=0.0005`, `cos_lr=True`, `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`. Kết quả epoch cuối: top-1 **0.94426**, top-5 **0.99259**.
- **Cổng A/B so `best_cls257_prev.pt` vs v7 trên cùng code Phase 1:**
  - `qcvn257_cls/val` (346 lớp, cùng val dựng lại): prev **0.9036** → v7 **0.9440** (+4,04 điểm); top-5 0.9730 → 0.9926. **Lưu ý mẫu số:** `cls_val_ab.log` cho thấy Ultralytics bỏ qua 12 mẫu của hai lớp mới `P.115-3t` và `P.115-4t` khi chạy model prev (344 lớp), nên prev chỉ chấm trên **3.630** ảnh (344 lớp chung), còn v7 (346 lớp) chấm trên **3.642** ảnh. Hai con số chưa cùng danh sách ảnh; muốn so công bằng phải chấm lại trên đúng danh sách ảnh thuộc 344 lớp chung, ánh xạ theo tên, và tách riêng 12 mẫu của hai lớp mới. Chưa có dự đoán từng ảnh đã lưu cho cả hai model nên báo cáo này **không tuyên bố đã đo lại** số liệu đã hiệu chỉnh. (Bộ val cũ trước rebuild 344 lớp tham chiếu 0.9471; val mới có thêm 2 lớp + augment khó hơn + sửa mapping.)
  - Crop thật `official82/val` (`eval_cls257_real`, 1172 crop): prev **0.8259** → v7 **0.9053** (+7,94 điểm); top-5 0.9309 → 0.9821.
  - Nhận dạng đúng 6 ca bắt buộc với v7: `P.115-3t` → `P.115-3t` (`3t`, cls 0.9998); `P.110a` → `P.110a` (0.9998); `P.104` → `P.104` (0.9999); `P.112` → `P.112` (0.9997); `P.107` → `P.107` (0.9995); `P.117-2.2m` → `P.117-2.2m` (`2,2m`, 0.9998).
  - `official82/val` 685 ảnh: v7 E2E recall **0.7153** ≥ baseline 0.6914, precision **0.9676** ≥ baseline 0.9614, verified precision **0.9853** ≥ baseline 0.9791 (và TP 1495 ≥ 1445). Trên cùng code cuối, prev đạt TP 1494 / P 0.9620 / R 0.7148, verified TP 632 / P 0.9798; v7 tốt hơn ở mọi chỉ số.
  - **Kết luận cổng**: đủ 3 tiêu chí → ghi đè `backend/models/best_cls257.pt` bằng v7; cập nhật hash/346 lớp trong `backend/models/metrics.json`, `README.md`, `docs/EVALUATION_PROTOCOL.md`. Không đụng `best.pt`; giữ `best_cls257_prev.pt` làm backup (gitignore).

## 4. Kết quả đánh giá trước/sau (pipeline upload)

### `official82/val` đủ 685 ảnh (2090 GT)

| Mốc | Det | TP | Sai mã | Sót | Dư | Precision | E2E recall | Verified TP | Verified precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trước task (code cũ + prev) | 1503 | 1445 | 8 | 637 | 50 | 0.9614 | 0.6914 | 609 | 0.9791 |
| Prev + code Phase 1 cuối | 1553 | 1494 | 8 | 588 | 51 | 0.9620 | 0.7148 | 632 | 0.9798 |
| **Sau (v7 + code cuối)** | **1545** | **1495** | **8** | **587** | **42** | **0.9676** | **0.7153** | **672** | **0.9853** |

### `val150` (seed 42, 150 ảnh, 441 GT)

| Mốc | Det | TP | Sai mã | Sót | Dư | Precision | E2E recall | Verified TP | Verified precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trước task | 324 | 313 | 2 | 126 | 9 | 0.9660 | 0.7098 | 121 | 0.9758 |
| **Sau** | **334** | **323** | **2** | **116** | **9** | **0.9671** | **0.7324** | **135** | **0.9783** |

### Bảng 2×4 (316×166, 700×367) và 100 ảnh âm

- Bảng 2×4 dựng 316×166 và 700×367: trước/sau đều **8/8** đúng mã, 8 detection, `board_count=8`, toàn bộ `board=true`, `needs_review=true`, `verified=false`; `test_icon_regression.py` giữ 8/8 cả biến thể reordered/dark/blue; `test_postprocessing.py` giữ board nền trắng và từ chối nền cây/1 hàng/dọc; thêm case giá long môn/trời thanh sắt không bị nhận board.
- 100 ảnh âm (`qcvn257_cls/val/background`, đúng SHA256 manifest): trước **11 det / 3 verified / 11 ảnh có det** → sau **3 det / 2 verified / 3 ảnh có det** (không tăng FP; giảm cả verified).
- Acceptance API (`POST /api/v1/process`): `debug_off/on equal=true`; `real_eval_6` giữ 7 GT / 8 det / 6 TP / 0 sai; `official82_focus_6` 8/8 TP; `fast_stream` vẫn nhanh hơn full (~99 ms so ~298 ms, cùng 1 detection P.125).

## 5. Kiểm thử & server

- Backend: **13/13 file pass (0 fail)**, tổng 99.0s trên CPU (`VISION_DEVICE=cpu`, log `preprocessing_output/recognition_fixes_2026-12-15/tests_backend_cpu.log`). Đã bổ sung test hồi quy trong `backend/tests/test_recognition_cases.py` cho: override ngoài 82 (`P.110a`, `P.112`, `P.115-3t`), cứu nội bộ `P.106a→P.104`, `P.107a→P.107`, `P.106a→P.117` (`2,2m`), refiner `3t` vs `P.127-20/30/40/50/60/80/100`, P.117 52×52 `2,2m`, OCR `3t`/forced OCR khi raw-seg bất đồng, `ocr_max_calls`, `icon_verifier` cứu `P.112` khi YOLO `P.124c` và không ghi đè `P.124c` đã xác nhận, board 2×4 vs giá long môn; cập nhật `test_upload_pipeline_regressions.py` cho nhánh B và `small_sign_rescue` path `yolo_confirmed`; `test_bbox_and_pipeline.py` nới assert `seg_cls` P.125 vì classifier v7 đã nhận đúng P.125 thay vì DP.133.
- Node: `node --test frontend\tests\*.test.mjs` → **11/11 pass** (`tests_node.log`).
- Server đã khởi động lại PID 29700 trên GPU (`VISION_DEVICE=auto`, `CUDA_VISIBLE_DEVICES=0`), `GET /api/v1/health` trả `status="ok"`, `scope="static-image"`, `yolo_num_classes=82`, `classifier_num_classes=346`, `detector_device="0"`, `classifier_device="0"`, `classifier_model_path="backend\\models\\best_cls257.pt"`.

## 6. File thay đổi & artifact

- Code/asset: `backend/app/services/vision_engine.py`, `icon_verifier.py`, `sign_number_refiner.py`, `sign_value_reader.py`, `backend/app/domain/value_classes.py`, `backend/app/assets/qcvn_values/P.115-3t.png`, `P.115-4t.png`, `scripts/_impl/build_qcvn257_cls.py`, `backend/models/best_cls257.pt`, `backend/models/metrics.json`, `README.md`, `docs/EVALUATION_PROTOCOL.md`.
- Test: `backend/tests/test_recognition_cases.py`, `test_upload_pipeline_regressions.py`, `test_bbox_and_pipeline.py`.
- Artifact đánh giá (gitignore): `preprocessing_output/recognition_fixes_2026-12-15/` gồm `val685_*.json`, `val150_after.json`, `negatives100_after.json`, `acceptance_after.json`, `cls_val_ab.json`, `cls_*_real.json`, `gate_recognition_ab.json`, `final_summary.json`, log test/train/eval. Không có đường dẫn cá nhân/ảnh riêng tư nào được thêm vào repo.
