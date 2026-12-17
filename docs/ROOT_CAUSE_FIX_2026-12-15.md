# Sửa nguyên nhân gốc nhận diện sai/sót biển — 2026-12-15

Thực hiện `PROMPT_OPENCODE_ROOT_CAUSE_FIX.md` theo thứ tự P0 → P1 → P2 → P3 → P4 trên working tree hiện có.
Không train model, không sửa/ghi đè/xóa checkpoint, không sửa ảnh/nhãn nguồn, không chạy 581 ảnh
`official82/test`, không restart server. Các thay đổi đang có từ trước (classifier v7, value classes, docs/test
nhận dạng, kể cả `PROMPT_OPENCODE_AUDIT_V7_FIX.md` và `docs/AUDIT_V7_2026-12-15.md`) được giữ nguyên.
Toàn bộ artifact mới nằm trong `preprocessing_output/root_cause_fix_2026-12-15/`.

## 0. Kết luận nhanh

| Phần | Quyết định | Lý do chính |
|---|---|---|
| **P1** hậu xử lý & quyết định | **BẬT (đã sửa)** | Sửa đủ 4 lỗi ghi đè mã + 1 lỗi verified yếu; acceptance PASS; val685 xóa sạch 4/4 lỗi code, TP 1495→1499, sai mã 8→4, verified errors 10→7 |
| **P2.1** bỏ viền letterbox khi tính stats | **TẮT mặc định** | 72 ảnh: TP +8 nhưng sai mã 0→1 (`1120.jpg`), không đạt cổng “không tăng sai mã” |
| **P2.2** padding crop raw classifier cho biển nhỏ | **TẮT mặc định** | 72 ảnh: TP +8 nhưng precision giảm 1.0234 pp (>0.5 pp) và negatives100 có 1 detection verified (`bg_00214.jpg` → S.509) |
| **P2.1 + P2.2** | **TẮT mặc định** | Tăng sai mã + precision giảm 1.997 pp + negatives100 1 verified FP |
| **P3** metadata/script/mapping/review queue | **ĐÃ HOÀN THÀNH** | Metadata khớp checkpoint, cảnh báo rò rỉ, mặc định train sạch, khóa ghi đè, dedupe mẫu trùng, test 82 lớp, xuất queue duyệt |

## 1. Checkpoint, cấu hình, thiết bị

| Thành phần | Tệp | SHA256 | Lớp |
|---|---|---|---:|
| Detector | `backend/models/best.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` | 82 |
| Classifier v7 | `backend/models/best_cls257.pt` | `09B5BD8DD87353A602EB0F272F61440257E3F418A687E8B8E2993544343C90E6` | 346 |
| Backup | `backend/models/best_cls257_prev.pt` | `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` | 344 |

- Hash 3 checkpoint được kiểm tra lại sau khi hoàn tất: **không đổi**.
- Params API lấy từ `preprocessing_output/recognition_fixes_2026-12-15/acceptance_after.json`: `detector_mode=yolo`,
  `yolo_conf=0.45`, `yolo_iou=0.45`, `yolo_imgsz=640`, `agnostic_nms=true`, bilateral + CLAHE, `fast_stream=false`.
- Acceptance/val685/P2 A/B chạy GPU `VISION_DEVICE=auto`, `CUDA_VISIBLE_DEVICES=0`, device báo `"0"`.
- Backend tests chạy CPU (`VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=-1`); Node tests chạy `node --test`.
- `GET http://127.0.0.1:5050/api/v1/health` tại thời điểm kiểm tra **không kết nối được** (`Unable to connect to
  the remote server`). **Không báo server đang chạy**, không tự bật/restart. Kiểm tra bằng Flask test client
  (`GET /api/v1/health`) trả HTTP 200, `status="ok"`, `scope="static-image"`, `yolo_num_classes=82`,
  `classifier_num_classes=346`, device `"0"` — lưu ở `health_check.json`.

## 2. P0 — Khóa test đỏ trước khi sửa

Đã tạo `backend/tests/test_root_cause_fixes.py` và chạy trước mọi sửa đổi code sản phẩm; log
`preprocessing_output/root_cause_fix_2026-12-15/repro_before.log`.

Kết quả đỏ trước sửa (5/7 fail, 2 control pass):

| Test đỏ | Hành vi code cũ | Sau P1 |
|---|---|---|
| `0599.jpg` | YOLO+cls `P.124d` (0.962) bị matcher đổi `P.137` | giữ `P.124d`, log `matcher_blocked` |
| `1062.jpg` | YOLO+cls `P.124a` (1.0) bị `sign_symbol_refiner` đổi `P.137`, `confidence=0.0` | giữ `P.124a`, `confidence=0.99`, log `sign_symbol_refiner_blocked` |
| `1424.jpg` | YOLO+cls `P.104` (1.0) bị matcher đổi `P.107` | giữ `P.104`, log `matcher_blocked` |
| `2481.jpg` box 22×14 | YOLO+cls `P.127-60` bị `number_refiner` đổi `P.127-80` | giữ `P.127-60`, log `value_read_blocked` |
| `0602.jpg` | YOLO `P.104 0.737`, cls `P.123b 0.433` vẫn `verified=true` | `verified=false`, `needs_review=true`, lý do `classifier_weak_support` |
| Control dương/âm | P.137/P.107 thật, P.115-3t, P.117-2.2m, P.127-80, P.112/P.104/P.110a, matcher khi bất đồng | pass trước và sau |

Đã bổ sung 3 lỗ hổng P0:
- `test_v7_regressions.py::test_partial_board_missing_cell`: gọi trực tiếp `_detect_sign_board` trên
  `preview_700x367.png` gốc (không tô xóa icon), bỏ lần lượt từng 1 trong 8 detection → vẫn nhận bảng
  2×4, `count=7`, `missing_cells=1`; không sinh ô thiếu.
- `eval_gpu_regression_acceptance.py` mở rộng `debug_parity` cho **5 ảnh** (2 preview + 3 ROI), so mã, tọa độ,
  điểm, `verified`, `needs_review`, `board`, `review_reason`.
- `stop_control_results.json` chạy lại trên code cuối, đã có `circle_area_ratio` cho stop background checks.

## 3. P1 — Hậu xử lý & logic quyết định (đã bật)

- `vision_engine.py`:
  - **Matcher consensus guard**: khi `yolo_code == cls_code` và `yolo_conf>=0.65`, `cls_score>=0.75`,
    `cls_margin>=0.20`, matcher không được ghi đè; ghi `matcher_blocked` vào `decision_chain`, `matcher_blocked`
    vào debug. Vẫn cho matcher cứu khi YOLO không có mã/fallback, khi YOLO và classifier bất đồng, hoặc khi mã
    đích là lớp ngoài 82 lớp (ví dụ P.112/P.110a).
  - **Symbol refiner**: thêm `distinguish_*_evidence()` trong `sign_symbol_refiner.py` trả cặp `(mã, điểm cấu trúc)`;
    giữ nguyên hàm cũ trả chuỗi cho tương thích test cũ. Khi consensus mạnh, `sign_symbol_refiner` bị chặn và ghi
    `sign_symbol_refiner_blocked`; nhánh postprocess thiếu điểm bị buộc review-only.
  - **Confidence 0.0**: thêm nhánh `sign_symbol_refiner` có `code_source`/`evidence_score` riêng; nhánh postprocess
    thiếu điểm không còn rơi về 0.0, bị `needs_review=true`, `verified=false`.
  - **Khóa kích thước cho `read_sign_value`**: kiểm tra `source_min_side` gốc (không phải crop pad/upscale) trước khi
    cho digit-template/OCR lật `P.127-*`; box siêu nhỏ bị chặn, ghi `value_read_blocked`, giữ text hiển thị khớp mã.
  - **Siết `verified`**: YOLO-only với `yolo_conf < 0.85` khi classifier không ủng hộ hoặc `cls_score < 0.55` và
    không có verifier độc lập → `needs_review=true`, `verified=false` (`classifier_weak_support`).
  - **Bất biến verified**: `_make_detection`, hậu kiểm bảng và overlay/API luôn ép `verified=false` nếu
    `board=True`, `needs_review=True` hoặc `background_objection_active=True`; giữ `classifier_objection` xuyên suốt.
  - **Lưu vết**: `decision_chain`, `code_scores` theo từng nguồn/mã (yolo/classifier/matcher/icon/face/sign_symbol_refiner/
    read_sign_value/final) được lưu trong debug proposal; `evidence_score` và `code_source` trả trong analysis.
- Kết quả test mới/liên quan sau P1: `test_root_cause_fixes.py` 7/7, `test_v7_regressions.py`, `test_recognition_cases.py`,
  `test_upload_pipeline_regressions.py`, `test_postprocessing.py`, `test_bbox_and_pipeline.py`, `test_icon_regression.py`,
  `test_vision_api.py` đều pass; acceptance tạm `acceptance_p1.json` PASS.
- Cập nhật 1 assertion cũ trong `test_upload_pipeline_regressions.py` vì P1.1 cố ý đổi hành vi consensus
  P.130/P.130 (matcher yếu không còn ghi đè) và thêm case matcher cứu khi classifier bất đồng.

## 4. P2 — Tiền xử lý & crop ROI: A/B 72 ảnh và quyết định TẮT

Đã cài P2 sau cờ cấu hình (mặc định **False** trong `vision_engine.py`):
- `detect_letterbox_content()` dò dải viền đồng nhất tối/đen sát biên theo tỷ lệ, kiểm tra liên tục, độ đồng nhất,
  tỷ lệ trim tối đa, vùng nội dung còn lại đủ sáng/đủ biến thiên; không hardcode 140 px; không cắt ảnh đêm thật/
  nền đen thật. Chỉ dùng `stats_content` cho quyết định S0/S2 khi cờ bật; giữ nguyên tọa độ ảnh và S0–S3 giáo dục;
  debug có `content_bbox`, `stats_full`, `stats_content`, lý do chọn `S0/S1/S2`.
- `_relative_padded_raw_crop()` tạo **thêm** crop raw classifier với pad 12% cạnh dài làm tròn, tối thiểu 1 px,
  clip khung ảnh, chỉ khi `source_min_side < 32 px` và cờ bật; crop ngữ cảnh (`pad>=4`) vẫn dùng cho màu/hình
  dạng/segmentation/cổng 16 px.
- Unit tests `test_preprocessing_root_cause.py` 5/5 pass: letterbox 640×640, ảnh đêm thật, nền đen, ngược sáng,
  ảnh dọc, không viền, viền một phía, ảnh >1280 px resize, crop raw nhỏ chỉ cho raw classifier.

### 4.1. Bảng A/B trên đúng 72 ảnh `upload_probe.json` (GPU 0)

| Cấu hình | TP | Sai mã | Dư | Det | Verified TP | Verified errors | Reviews | Precision | Giảm precision | Cổng cứng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1 control (tắt P2) | 139 | 0 | 6 | 145 | 59 | 1 | 85 | 0.9586 | — | — |
| P1 + P2.1 | 147 | **1** | 6 | 154 | 60 | 1 | 93 | 0.9545 | 0.4075 pp | **FAIL** (sai mã tăng 0→1) |
| P1 + P2.2 | 147 | 0 | **8** | 155 | 59 | 1 | 95 | 0.9484 | **1.0234 pp** | **FAIL** (precision >0.5 pp; negatives100 có 1 verified FP) |
| P1 + P2.1 + P2.2 | 153 | **1** | **9** | 163 | 60 | 1 | 102 | 0.9387 | **1.997 pp** | **FAIL** (sai mã + precision + negatives100) |

- `negatives100` cùng manifest:
  - P1 control: 0 detection / 0 verified.
  - P1 + P2.1: 0 detection / 0 verified.
  - P1 + P2.2 và tổ hợp: **1 detection / 1 verified** trên `bg_00214.jpg` → `S.509` (bbox `[30,44,60,77]`,
    conf 0.83, code_source `cls257`).
- Trace nguyên nhân box mới/sai mới (`p2_ab_72.json`, `p2_ab_72_trace.json`, `p2_negatives100.json`):
  - P2.1 làm `1120.jpg` chuyển YOLO từ S2 sang S0; multiscale sinh `R.420` conf 0.488 (GT `CLS-11`) trong khi
    classifier `I.419b` 0.973 bất đồng; box giữ review-only nhưng vẫn tính sai mã.
  - P2.1 sinh thêm box dư review-only `0935.jpg P.102` và `2689.jpg P.106a`; P2.2 sinh box dư review-only
    `0941.jpg R.302a` (blue tiny crop) và `1868.jpg P.127-80` (white/red tiny crop); tổ hợp thêm `1215.jpg P.104`.
  - Không hạ ngưỡng toàn cục, không hack theo ảnh; các box dư đều `needs_review=true, verified=false` (trừ ca
    negatives100 của P2.2 là verified FP thật). Vì **cả hai cổng đều FAIL**, giữ `DEFAULT_ENABLE_LETTERBOX_TRIM=False`
    và `DEFAULT_ENABLE_SMALL_RAW_PAD=False`.
- Val685 cuối chạy với `--set letterbox_trim=false --set small_raw_pad=false`.

## 5. P3 — Metadata, script train/build, mapping & queue duyệt dữ liệu

- `backend/models/metrics.json`:
  - `training` cập nhật đúng checkpoint/`outputs/archived_report_plots/vn_traffic_yolov8s_82/args.yaml`:
    `yolov8s.pt`, 60 epoch, `imgsz=640`, `batch=8`, `workers=2`, `fliplr=0.5`, `erasing=0.4`, `data_82.yaml`,
    `auto_augment=randaugment`, `scale=0.5`, `metadata_verified_against_checkpoint=true`.
  - Thêm `evaluation.independence_warning` + cảnh báo top-level/legacy: official82/val **539/685** ảnh và
    official82/test **440/581** ảnh trùng SHA256 với `external_train`; không phải tập độc lập, không diễn giải
    điểm lịch sử như holdout. Giữ nguyên toàn bộ số đánh giá lịch sử (`precision=0.9048`, `recall=0.886`,
    `map50=0.9126`, `map50_95=0.6906`, 581 ảnh/1712 box), không tạo benchmark mới.
- `scripts/_impl/train_qcvn257_cls.py`:
  - Mặc định `auto_augment=None`, `scale=0.1`, `fraction=1.0`, `epochs=16` (override CLI); giữ `fliplr=0`,
    `flipud=0`, `erasing=0`.
  - Output metrics theo `preprocessing_output/cls_runs/{run_name}_metrics.json`; lưu SHA256 trọng số khởi tạo,
    phiên bản Ultralytics/PyTorch, thống kê số mẫu thật/giảm chất lượng/tổng hợp/nền cho train/val.
- `scripts/_impl/train_official82.py`:
  - `--init-weights` mặc định `yolov8s.pt`; nếu chọn `best.pt`/`backend/models/best.pt` in cảnh báo và ghi
    `inherits_official82_overlap=true` + `init_weights_warning` vào summary; giữ fliplr/flipud/erasing=0;
    không có copy/ghi `backend/models/best.pt`.
- `scripts/_impl/build_qcvn257_cls.py`:
  - `--allow-overwrite` bắt buộc để `rmtree` thư mục đã có; mặc định xuất thư mục mới `qcvn257_cls_next` (hoặc
    timestamp nếu đã tồn tại) hoặc `--out-dir`; từ chối ghi đè thư mục dữ liệu thật `qcvn257_cls` nếu thiếu cờ.
  - `--min-crop-side` mặc định **8** (thay vì bỏ <12 px); `_crop_from_box`/`real_crops`/`add_hard_case_crops` dùng
    ngưỡng này.
  - Quy ước build kế tiếp: `R.122→P.122`, `P.123c→P.137` ghi vào `alias_classes`; biến thể trùng hash
    `I.452*`/`I.463a*` (8 cặp) được chia rời nhau (mỗi lớp 4 biến thể, không trùng hash); manifest
    `_build_manifest.json`; **không đổi catalog/thứ tự lớp/checkpoint 346 lớp khi suy luận**.
- Mapping đã kiểm tra toàn bộ 82 lớp (`test_root_cause_metadata.py`):
  - ID 54/55 (đèn xanh/đỏ) tách biệt theo ID khỏi biển ID 22 (`W.209`): cả 54/55 có `non_sign=true, verified=false,
    mapped=false`, giữ `model_class_id` 54/55; ID22 là biển cảnh báo thật.
  - Làm rõ xung đột cùng mã: ID 18 (`Cấm rẽ phải`) và ID 31 (`Cấm xe máy rẻ phải`) cùng `P.123b` nhưng khác
    ID/tên; ID 13 và ID 37 cùng `P.104` nhưng khác ID/tên; ID 11 là `CLS-11` có `unconfirmed_mapping=true`,
    `verified=false`, `template_code=""`.
- Queue duyệt dữ liệu: `preprocessing_output/root_cause_fix_2026-12-15/data_review_queue.json` và `.md` gồm
  `0241.jpg`, `0602.jpg`, Đà Lạt, `8380.txt` (nhãn 6 trường), **58 nhóm trùng nguyên ảnh external_train khác nhãn**,
  trùng official82/val 539/685 và test 440/581, **271 cặp dHash ≤6 verified–val chạm 111 ảnh val**, và tham chiếu
  bộ near-duplicate official82 cũ. Không sửa/xóa/gộp ảnh hay nhãn.

## 6. P4 — Kiểm thử cuối & val685

### 6.1. Test

- Backend **17/17 file PASS** trên CPU (`tests_backend_cpu.log`, `tests_backend_cpu.json`), gồm 3 file mới
  `test_root_cause_fixes.py`, `test_preprocessing_root_cause.py`, `test_root_cause_metadata.py`.
- Node tests **11/11 PASS** (`tests_node.log`).
- Acceptance cuối `acceptance.json` / `acceptance.log`: **OVERALL PASS**
  - `constructed_board` 8/8 cả 2 cỡ (board/review/verified=false);
  - `preview_316x166`, `preview_700x367` 8/8 đúng từng ô, board=true/review=true/verified=false, SHA khớp manifest;
  - `roi_R308b`, `roi_W201a`, `roi_P138` mỗi ca 1 box đúng mã, SHA khớp;
  - `real_eval_6`: 8 det / 6 TP / 0 sai mã; `official82_focus_6`: 8/8; `gate_recognition_ab_6`: 6/6;
  - `negatives100`: **0 detection / 0 verified** trên đúng 100 ảnh cùng manifest;
  - `debug_parity`: PASS cả 2 preview + 3 ROI; `fast_stream`: full 540.4 ms vs fast 249.4 ms, cùng 1 detection P.125.
- `stop_control_results.json` (Flask test client): raincoat/taillight vẫn bị loại, có
  `circle_area_ratio` 0.578 / 0.666; dark STOP không verified; STOP thật/nghiêng/dính viền/nhỏ giữ R.122;
  `bg_00044` 0 detection.

### 6.2. So sánh val685 trước → sau (một lượt GPU duy nhất)

Mốc trước: `preprocessing_output/v7_regressions_2026-12-15/val685_final.json`.
Mốc sau: `preprocessing_output/root_cause_fix_2026-12-15/val685_final.json` (chi tiết `val685_analysis.json`).

| Chỉ số | Trước (v7_regressions) | Sau (root_cause_fix) | Ngưỡng P4 |
|---|---:|---:|---|
| Ảnh / GT all-GT | 685 / 2090 | 685 / 2090 | — |
| Detection / matched | 1545 / 1503 | 1545 / 1503 | — |
| **TP / sai mã / sót** all-GT | 1495 / 8 / 587 | **1499 / 4 / 587** | TP ≥1495; wrong ≤4 |
| Box dư | 42 | 42 | ≤42 |
| Precision all-GT | 0.9676 | **0.9702** | ≥0.9676 |
| E2E recall all-GT | 0.7153 | **0.7172** | ≥0.7153 |
| GT sign-only (bỏ ID54/55 sau ghép) | 1985 / TP1495 / sai7 / sót483 / dư42 | **1985 / TP1499 / sai3 / sót483 / dư42** | wrong ≤3; recall ≥0.7531 |
| Precision / E2E sign-only | 0.9683 / 0.7531 | **0.9709 / 0.7552** | báo riêng |
| Verified TP / det all-GT | 672 / 682 | **675 / 682** | báo rõ |
| Verified sai / dư / tổng lỗi | 2 / 8 / 10 | **1 / 6 / 7** | lỗi ≤10 |
| Verified precision | 0.9853 | **0.9897** | ≥0.9853 |
| Detection cần duyệt all-GT | 863/1545 = 55.86% | **863/1545 = 55.86%** (verified 682) | báo rõ |
| Detection cần duyệt sign-only | — | 862/1544 = 55.83% (verified 682) | báo rõ |
| Detection confidence 0.0 | 1 | **0** | 0 |
| Độ trễ P50 / P95 | — | **528.4 / 3372.1 ms/ảnh** (mean 922.5; reported 937.5; min 211.9, max 10593.2) | báo P50/P95 |

- 4/4 lỗi code mục tiêu đã xóa sạch: `0599 P.124d`, `1062 P.124a`, `1424 P.104`, `2481 P.127-60` (2481 giữ đúng
  mã, vẫn review-only vì box nhỏ). `0602` vẫn trả `P.104` (GT `P.124d`) nhưng **không còn verified**:
  `verified=false, needs_review=true, review_reason=classifier_weak_support`.
- 4 sai mã còn lại (all-GT): `0241 P.124c→I.409` (verified), `0602 P.124d→P.104`,
  `1121 CLS-11→R.420`, `2687 W.209→P.122` (3 sai mã sign-only; 2687 là GT đèn bị loại sau ghép ID54/55).
- **GT được / GT mất so với v7_regressions**:
  - All-GT: **được 4 / mất 0** — theo lớp `P.104 1, P.124a 1, P.124d 1, P.127-60 1`; theo nhóm kích thước
    `<12: 0, 12-<20: 1, 20-<30: 1, >=30: 2`; mất 0 ở mọi lớp/nhóm.
  - Sign-only: **được 4 / mất 0** (cùng phân bố lớp/nhóm).
  - (Chi tiết đầy đủ trong `val685_analysis.json` mục `diffs_vs_v7_regressions_final`.)

## 7. Artifact, diff & lệnh tái hiện

### Artifact mới (`preprocessing_output/root_cause_fix_2026-12-15/`)

- `repro_before.log` — P0 test đỏ trước sửa.
- `acceptance.json`, `acceptance.log` — acceptance cuối `OVERALL PASS`; `acceptance_p1.*` là lượt kiểm P1.
- `stop_control_results.json`, `stop_control_results.log`.
- `p2_ab_72.json`, `p2_ab_72.log`, `p2_ab_72_trace.json`, `p2_negatives100.json`, `p2_negatives100.log`,
  `run_p2_ab.py`.
- `val685_final.json`, `val685_final.log`, `val685_analysis.json`, `val685_analysis.log`, `analyze_val685_final.py`.
- `data_review_queue.json`, `data_review_queue.md`, `data_review_queue.log`, `build_data_review_queue.py`.
- `tests_backend_cpu.log`, `tests_backend_cpu.json`, `tests_node.log`, `health_check.json`.
- Script phụ: `run_stop_controls.py`; thư mục cũ `v7_regressions_2026-12-15/`, `codex_v7_audit_20261215/`,
  `recognition_fixes_2026-12-15/` không bị ghi đè.

### Mã nguồn/test đã sửa/thêm (working tree chưa commit)

- Sửa: `backend/app/services/vision_engine.py`, `backend/app/services/sign_symbol_refiner.py`,
  `backend/app/services/sign_number_refiner.py`, `backend/app/services/sign_value_reader.py`,
  `backend/app/services/face_evidence.py`, `backend/app/services/icon_verifier.py`,
  `backend/models/metrics.json`, `scripts/_impl/train_qcvn257_cls.py`, `scripts/_impl/train_official82.py`,
  `scripts/_impl/build_qcvn257_cls.py`, `scripts/_impl/eval_gpu_regression_acceptance.py`,
  `backend/tests/test_v7_regressions.py`, `backend/tests/test_upload_pipeline_regressions.py`.
- Thêm: `backend/tests/test_root_cause_fixes.py`, `backend/tests/test_preprocessing_root_cause.py`,
  `backend/tests/test_root_cause_metadata.py`, `docs/ROOT_CAUSE_FIX_2026-12-15.md` (báo cáo này).
- Xem diff: `git diff -- backend/app/services/vision_engine.py backend/app/services/sign_symbol_refiner.py ...`
  và `git diff --stat` (không commit ảnh riêng tư/đường dẫn cá nhân).

### Lệnh tái hiện chính

```powershell
# P0 (red) — trước khi sửa; log đã lưu repro_before.log
$env:VISION_DEVICE='cpu'; $env:CUDA_VISIBLE_DEVICES='-1'
.venv\Scripts\python.exe backend\tests\test_root_cause_fixes.py

# P1/P4 acceptance (GPU)
$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'
.venv\Scripts\python.exe scripts\_impl\eval_gpu_regression_acceptance.py `
  --out-json preprocessing_output\root_cause_fix_2026-12-15\acceptance.json --negatives-limit 100

# P2 A/B 72 ảnh (GPU)
.venv\Scripts\python.exe preprocessing_output\root_cause_fix_2026-12-15\run_p2_ab.py `
  --out-json preprocessing_output\root_cause_fix_2026-12-15\p2_ab_72.json

# P4 val685 cuối (một lượt duy nhất, GPU)
.venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val `
  --set letterbox_trim=false --set small_raw_pad=false `
  --out-json preprocessing_output\root_cause_fix_2026-12-15\val685_final.json

# Phân tích all-GT / sign-only / P50-P95 / GT được-mất
.venv\Scripts\python.exe preprocessing_output\root_cause_fix_2026-12-15\analyze_val685_final.py

# Backend CPU + Node
Get-ChildItem backend\tests -Filter 'test_*.py' | Sort-Object Name | ForEach-Object {
  & .venv\Scripts\python.exe $_.FullName
}
node --test frontend\tests\*.test.mjs

# STOP controls & health tách riêng
.venv\Scripts\python.exe preprocessing_output\root_cause_fix_2026-12-15\run_stop_controls.py
Invoke-WebRequest -Uri 'http://127.0.0.1:5050/api/v1/health' -TimeoutSec 5 -UseBasicParsing
```

## 8. Checklist chuẩn bị trước khi người dùng quyết định train lại model sạch

1. **Chốt dữ liệu/holdout độc lập trước khi train**: không dùng official82/val hoặc official82/test làm holdout
   độc lập khi 539/685 và 440/581 ảnh còn trùng SHA256 với `external_train`; cần tách holdout thật hoặc làm sạch
   overlap và ghi manifest SHA256 bất biến trước khi chốt điểm.
2. **Duyệt tay các ca GT/dữ liệu** trong `data_review_queue.json/.md`: `0241.jpg`, `0602.jpg`, Đà Lạt, `8380.txt`,
   58 nhóm trùng external_train khác nhãn, 271 cặp verified–val dHash≤6 và 58 nhóm/ảnh near-duplicate khác.
   Không tự sửa nhãn trong lượt này.
3. **Train sạch đúng cấu hình**: classifier dùng mặc định mới `auto_augment=None, scale=0.1, fraction=1.0, epochs=16`,
   không lật/erasing, metrics riêng theo run_name; detector dùng `--init-weights yolov8s.pt` (không fine-tune mù từ
   `best.pt`), giữ fliplr/flipud/erasing=0; không ghi đè `backend/models/best.pt`.
4. **Build dataset kế tiếp**: dùng thư mục mới/`--out-dir` (tuyệt đối không `--allow-overwrite` lên dữ liệu thật nếu
   chưa backup); giữ `--min-crop-side 8`; đọc `_build_manifest.json` để xử lý alias P.122/R.122, P.137/P.123c và
   8 cặp biến thể I.452/I.463a; giữ tương thích mapping 346 lớp hiện tại khi suy luận.
5. **Không bật P2 vội**: P2.1/P2.2 đang tắt mặc định vì A/B 72 ảnh và negatives100 không đạt cổng; nếu muốn thử lại,
   cần sửa triệt để sai mã `1120.jpg`, precision giảm và verified FP `bg_00214.jpg` trên tập độc lập trước khi bật.
6. **Đánh giá sau train**: khóa hash checkpoint trước/sau, đánh giá đúng một lượt trên holdout đã chốt, không dùng
   581 ảnh test để chỉnh ngưỡng; giữ các kiểm tra hậu xử lý P1 (consensus matcher/symbol refiner, source_min_side
   cho P.127, siết verified, bất biến board/review/background) và bộ regression hiện có.
7. **Còn tồn tại cần theo dõi**: 4 sai mã review-only/verified còn lại; các ca nhỏ P.130/P.127-60 trượt cổng màu
   theo phân tích audit trước (không đổi ngưỡng trong lượt này); xung đột ID 18/31, 13/37, CLS-11 và đèn 54/55
   cần giữ đúng quy ước ID khi chấm/hiển thị.
