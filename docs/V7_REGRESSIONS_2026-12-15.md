# Kiểm tra và sửa hồi quy classifier v7 (2026-12-15)

Tài liệu này ghi kết quả thực hiện `PROMPT_OPENCODE_V7_REGRESSIONS.md` trên working tree hiện tại.
Không train lại, không ghi đè checkpoint, không xóa bản A/B, không sửa ảnh/nhãn nguồn, không dừng tiến trình,
không khởi động lại server. Toàn bộ kết quả mới nằm trong `preprocessing_output/v7_regressions_2026-12-15/`.

## 1. Checkpoint, cấu hình và thiết bị

| Thành phần | Tệp | SHA256 | Lớp |
|---|---|---|---:|
| Detector | `backend/models/best.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` | 82 |
| Classifier v7 | `backend/models/best_cls257.pt` | `09B5BD8DD87353A602EB0F272F61440257E3F418A687E8B8E2993544343C90E6` | 346 |
| Backup (không commit) | `backend/models/best_cls257_prev.pt` | `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` | 344 |

- Params Flask multipart lấy đúng từ `acceptance_after.json`: `detector_mode=yolo`, `yolo_conf=0.45`,
  `yolo_iou=0.45`, `yolo_imgsz=640`, `agnostic_nms=true`, bilateral + CLAHE, `fast_stream=false`.
- Acceptance và lượt val685 cuối chạy GPU (`VISION_DEVICE=auto`, `CUDA_VISIBLE_DEVICES=0`, device báo `"0"`).
- Test backend chạy CPU (`VISION_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=-1`); Node test chạy riêng.
- `GET http://127.0.0.1:5050/api/v1/health` tại thời điểm kiểm tra **không kết nối được**. Không báo server đang chạy;
  không tự bật/khởi động lại server. Kiểm tra API dùng Flask test client (`create_app()`), health nội bộ trả
  `status="ok"`, `scope="static-image"`, `yolo_num_classes=82`, `classifier_num_classes=346`.

## 2. Thay đổi mã nguồn

- `backend/app/services/face_evidence.py`: thêm `_blue_symbol()` xác minh cấu trúc mũi tên + nhánh + nét ngang
  trên mặt đĩa xanh; phân biệt `R.308a`, `R.308b`, `R.301f`; không gắn nhãn cho `I.408`, `I.409`, đĩa xanh trống
  hay các mẫu đĩa xanh khác.
- `backend/app/services/vision_engine.py`:
  - Giữ `classifier_objection` (background, score, margin, raw/seg) đến cuối mỗi nhánh; trả trong analysis,
    `reject_context`, debug `classifier_diag`/`classifier_objection`, và gắn vào detection nếu còn giữ.
  - STOP (`P.122`/`R.122`) khi classifier báo nền mạnh: chạy `stop_verifier` độc lập; xác nhận bằng hình bát giác
    thật (`circle_area_ratio` 0,72–0,94 tránh logo tròn) + chữ STOP (white blobs/white_fill) trước khi cho verified.
    Nếu rõ nền (không đủ bát giác/chữ) thì loại `classifier_background_stop_unconfirmed`; nếu có hình biển nhưng
    chưa đọc chắc chữ (tối/dính viền) giữ `needs_review=true`, `verified=false`, không voice/alert. Không xóa mọi
    detection chỉ vì classifier báo nền; biển khác bị phản đối giữ review-only.
  - `face_check`: dùng bằng chứng ký hiệu/hình dạng trước khi bị ghi đè; nhánh hẹp cho `R.308a/b/R.301f` yêu cầu
    đồng thời ký hiệu độc lập + classifier đúng mã + `score ≥ 0.45`, `margin ≥ 0.20` (không hạ ngưỡng toàn cục 0.60).
  - `icon_verifier`: chặn ghi đè khác nhóm khi ký hiệu hướng (`P.138/P.139`) và classifier đồng thuận; lưu
    `icon_verifier_blocked`, `decision_chain` và `code_scores` (theo mã cho classifier/matcher/icon/stop/final).
  - `stripe_rule` (`IE.465`): chỉ áp dụng khi có hỗ trợ từ classifier top-5 hoặc detector `IE.465/DP.135`; loại FP
    fallback đơn thuần như `bg_00044.jpg`.
  - `_detect_sign_board`: che toàn bộ ô lưới danh nghĩa (gồm ô bị mất) khi ước lượng nền, nhưng chỉ dựa trên lưới
    đều đã kiểm tra; bảng thiếu ô vẫn được bảo vệ `board=true, needs_review=true, verified=false`, không sinh ô thiếu.
- `backend/app/services/icon_verifier.py`: trả thêm `scores` từng mã ứng viên để lưu chuỗi quyết định.
- `scripts/_impl/eval_gpu_regression_acceptance.py`: tách rõ `constructed_board` / `user_screenshot_rois` /
  `gate_recognition_ab_6` / `negatives100` / `debug_parity`; đối chiếu SHA256 với manifest JSON; ghép 1-1 theo ô;
  in `PASS/FAIL/MISSING` từng ca; FAIL nếu ca bắt buộc sai, MISSING nếu thiếu ảnh (không thay bằng bảng dựng);
  bộ 6 ca `gate_recognition_ab.json` upload nguyên ảnh asset qua detector thật, tách khỏi `yolo_sim`.
- `backend/tests/test_v7_regressions.py`: test đỏ tái hiện trước khi sửa (preview/ROI, bảng thiếu ô, STOP âm/control,
  R.308b/control, P.139 decision chain, họ P.112/P.136/P.138/P.139/P.124/P.104/P.110a).
- `docs/RECOGNITION_FIXES_2026-12-15.md`: sửa chú thích dataset/classifier val (48.851/3.642 tính cả nền
  1.600/400; 47.251/3.242 không nền; mẫu số A/B 3.630 so 3.642; chưa đo lại cùng danh sách nên không tuyên bố số hiệu chỉnh).

## 3. Kiểm thử trực tiếp ảnh người dùng và các bộ nghiệm thu

Chạy qua Flask test client, `POST /api/v1/process`, multipart, params đúng `acceptance_after.json`:

```powershell
$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'
.venv\Scripts\python.exe scripts\_impl\eval_gpu_regression_acceptance.py `
  --out-json preprocessing_output\v7_regressions_2026-12-15\acceptance.json --negatives-limit 100
```

| Bộ | Trạng thái | Số box | Số mã đúng | Board / cờ | Ghi chú |
|---|---|---:|---:|---|---|
| `constructed_board` 316×166 | PASS | 8 | 8/8 | 8, 2×4; board/review/verified=false | tách riêng khỏi ảnh người dùng |
| `constructed_board` 700×367 | PASS | 8 | 8/8 | 8, 2×4; board/review/verified=false | tách riêng |
| `preview_316x166` | PASS | 8 | 8/8 theo ô | 8, 2×4; all board/review/verified=false | SHA256 khớp JSON |
| `preview_700x367` | PASS | 8 | 8/8 theo ô | 8, 2×4; all board/review/verified=false | SHA256 khớp; hết thiếu R.308b, P.139 đúng |
| `roi_R308b` | PASS | 1 | 1 (`R.308b`) | board=false; verified=false, needs_review=true | SHA256 khớp |
| `roi_W201a` | PASS | 1 | 1 (`W.201a`) | board=false; verified=true | SHA256 khớp |
| `roi_P138` | PASS | 1 | 1 (`P.138`) | board=false; verified=true | SHA256 khớp |
| `real_eval_6` | PASS | 8 | 6 TP / 7 GT, 0 sai mã | 2 dư; verified 5 box, 4 TP, 0 sai, 1 dư | giữ 6 ca giá trị + STOP thật |
| `official82_focus_6` | PASS | 8 | 8/8 | 0 dư | 0388/0389/0390/0391/0395/0617 |
| `gate_recognition_ab_6` | PASS | 6 | 6/6 | mỗi ca 1 box, verified=true | P.115-3t(3t), P.110a, P.104, P.112, P.107, P.117-2.2m(2,2m); upload ảnh gốc qua detector thật, tách riêng `yolo_sim` |
| `negatives100` | PASS | 0 | — | 0 verified, 0 ảnh có det | trước đây 3 det / 2 verified / 3 ảnh (gồm bg_00136, bg_00311, bg_00044) |
| `debug_parity` | PASS | 8 | — | bằng nhau off/on | so mã, tọa độ, điểm, review, board, verified |
| `fast_stream` | PASS | 1 | P.125 | — | median full 291.3 ms vs fast_stream 106.6 ms (cùng 1 det, 960×540) |

### 3.1. Kiểm tra ca lỗi STOP (control)

- `bg_00136.jpg` (áo mưa): loại `classifier_background_stop_unconfirmed`; classifier objection background
  `0.9951 / margin 0.9943`, `stop_probe=0.775` (2 blobs, white_fill 0.509), hình học `circularity=0.541`,
  `vertices=4`, `octagon_shape_ok=false`; 0 detection.
- `bg_00311.jpg` (đèn hậu): loại `classifier_background_stop_unconfirmed`; objection `0.9999 / 0.9998`,
  `stop_probe=None`, `circularity=0.469`, `vertices=5`; 0 detection.
- `bg_00044.jpg`: loại do `stripe_rule` không còn đủ hỗ trợ, không ra `IE.465`; 0 detection.
- STOP đối chứng trong test: thật (duong-sat) → `R.122` (review thật vì raw/seg bất đồng, không voice/alert);
  STOP nghiêng / dính viền / nhỏ → `R.122`, verified=true khi classifier bị stub báo nền; STOP tối → giữ
  `needs_review=true, verified=false`; ảnh đèn hậu/áo mưa/logo tròn trắng không được xác minh. Biển khác
  (`P.130`) khi classifier báo nền mạnh vẫn được giữ nhưng `verified=false, needs_review=true` và giữ
  `classifier_objection 0.995` (không xóa mọi biển).
- Chi tiết: `preprocessing_output/v7_regressions_2026-12-15/stop_control_results.json`.

### 3.2. R.308b, P.139 và bảng thiếu ô

- `inspect_face`: `R.308b → symbol R.308b`, `R.308a → R.308a`, `R.301f → R.301f`; `I.408/I.409` vẫn
  `blue_panel, symbol=""`; đĩa xanh trống `symbol != R.308b`.
- 700×367: proposal fallback R.308b `cls_score≈0.545, margin≈0.329` được cứu qua `face_check` nhờ ký hiệu
  độc lập; ROI đơn R.308b `≈0.530/0.287` cũng qua; không hạ ngưỡng chung.
- P.139 700×367: decision chain ghi `matcher: P.124e → P.139 (score 0.72, margin 0.02, baseline P.112 thấp)`,
  `matcher_scores: P.139 0.72 > P.112 0.643`, `icon candidate P.112 0.464/0.13 bị chặn` với lý do
  `face_symbol_classifier_consensus` (`face_symbol=P.139`, classifier `P.139 0.5804/0.2865`),
  `code_scores.icon.scores` có đủ điểm từng mã; kết quả cuối `P.139`, không có `icon_verifier` trong bits.
  Test họ biển giữ đúng P.112 thật, P.136/P.138/P.139, P.124c/d/e, P.104, P.110a.
- Xóa ô R.308b trong preview 700×367: bảng vẫn nhận diện, mọi detection còn lại `board=true, needs_review=true,
  verified=false`; không sinh `R.308b`/box thiếu. Đối chứng giá long môn/trời thanh sắt vẫn không nhận board
  (`test_icon_regression`, `test_postprocessing`, `test_v7_regressions`).

## 4. Đánh giá val685 theo từng biển

### 4.1. So `val685_prev_final.json` với `val685_after.json` (cùng code, cùng 2.090 GT)

Đã kiểm tra thứ tự: tên ảnh trùng 100%, `gt_order_mismatch=0`. Kết quả:

| Mốc | Det | TP | Sai mã | Sót | Dư | Precision | E2E recall | Verified TP / det | Verified precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val685_baseline.json` (toàn pipeline cũ + classifier cũ) | 1503 | 1445 | 8 | 637 | 50 | 0.9614 | 0.6914 | 609 / 622 | 0.9791 |
| `val685_prev_final.json` (code hiện tại + prev) | 1553 | 1494 | 8 | 588 | 51 | 0.9620 | 0.7148 | 632 / 645 | 0.9798 |
| `val685_after.json` (code hiện tại + v7) | 1545 | 1495 | 8 | 587 | 42 | 0.9676 | 0.7153 | 672 / 682 | 0.9853 |

- 41 GT mới đúng, 40 GT từng đúng nay mất (net +1 TP); verified TP 632 → 672; box dư 51 → 42.
- **GT được/mất theo lớp (prev_final → after):** được: `P.127-40 5, P.104 5, R.302a 4, P.107 4, P.130 4,
  P.127-60 4, P.102 3, W.245a 2, W.203c 2, W.224 2, P.131a 2, P.117 1, P.124a 1, W.201a 1, P.124b 1` (tổng 41).
  Mất: `P.130 14, P.127-60 9, P.117 3, P.124a 3, W.221b 2, P.127-50 2, P.124b 2, W.205a 1, P.127-40 1,
  P.107 1, W.224 1, P.127-80 1` (tổng 40).
- So với baseline, thay đổi là của cả pipeline + classifier (không quy hết cho v7); `val685_after` so với
  `val685_prev_final` mới cô lập classifier v7 trên cùng code.

### 4.2. P.130 và P.127-60: trace 23 GT bị mất

- `P.130`: 279 GT, prev_final 236 TP → after 226 TP (mất 14, lấy lại 4); baseline 221 TP.
- `P.127-60`: 139 GT, prev_final 85 TP → after 80 TP (mất 9, lấy lại 4); baseline 67 TP.
- Trace lại đúng 23 proposal bị mất (kèm 8 ảnh lấy lại và 10 ảnh đúng tham chiếu) bằng
  `preprocessing_output/v7_regressions_2026-12-15/p130_p127_60_trace.json` (script `analyze_val_diff.py`):
  - **23/23 vẫn đúng mã tại S7**; **0 ca mất do đổi mã ở S7**, **0 ca do merge/NMS**.
  - **23/23 bị loại ở S8 `color_gate_hopeless`**, lý do `no_independent_evidence`, `evidence=0`.
  - **23/23 trượt cả hai đường `small_sign_rescue`** (path A classifier+màu và path C yolo_confirmed); tất cả là
    biển rất nhỏ (cạnh nguồn 8–18 px, crop 16–27 px):
    - P.130 (14): 12 ca classifier v7 top-1 lệch mã hoặc score <.55 (nhiều ca cls_score 0.20–0.33; 2 ca đúng mã
      nhưng score 0.456/0.482), 9 ca yolo_conf <0.75; các ca yolo_conf cao (0.77–0.96) vẫn trượt vì cls_score
      0.21–0.29 (<0.30) hoặc `colour_signal` lõi <0.05.
    - P.127-60 (9): 4 ca classifier đúng mã, white_core 0.69–1.0, margin 0.61–0.76 nhưng score 0.765–0.844 vừa
      dưới ngưỡng trắng 0.85; 4 ca yolo_conf 0.47–0.58 và score 0.436–0.571; 1 ca lớp R.305 score 0.274 color
      signal đủ nhưng dưới 0.30.
  - Đối chứng: 8 ảnh lấy lại đều qua S7 và qua cổng; ảnh sai mã `2481.jpg` (GT P.127-60 → P.127-80) và các FP
    `P.130` ở `1216/1425/2484` cho thấy hạ ngưỡng cứu biển nhỏ dùng chung dễ đổi lấy FP/sai mã. Vì vậy **không
    thay đổi ngưỡng rescue trong lượt này**; ghi nhận nguyên nhân rõ ràng là dịch chuyển score/top-1 của v7 trên
    crop <20 px kết hợp các cổng cứu biển nhỏ bảo thủ, cần bộ kiểm chứng độc lập trước khi đổi luật.
- Chi tiết từng ca: `preprocessing_output/v7_regressions_2026-12-15/val685_and_p130_p127_60_analysis.json`.

### 4.3. Sửa chú thích đánh giá classifier

- Thư mục thật `preprocessing_output/qcvn257_cls`: **48.851 train / 3.642 val** khi tính cả **1.600 / 400 ảnh nền**;
  phần ảnh biển (không nền) là **47.251 train / 3.242 val** (346 lớp, trong đó 6 mẫu val mỗi lớp mới
  `P.115-3t`, `P.115-4t`).
- `cls_val_ab.log`: model prev 344 lớp bị Ultralytics bỏ qua 12 mẫu mới nên prev **0.9036** có mẫu số **3.630**
  ảnh, còn v7 **0.9440** có mẫu số **3.642** ảnh — chưa cùng danh sách nên không so trực tiếp như cùng bộ.
  Muốn so công bằng phải dùng cùng danh sách ảnh thuộc 344 lớp chung, ánh xạ theo tên, tách riêng 12 mẫu mới.
  Không có dự đoán từng ảnh đã lưu cho cả hai model tại thời điểm đó nên báo cáo **không tuyên bố đã đo lại**
  số hiệu chỉnh; script `preprocessing_output/recognition_fixes_2026-12-15/eval_cls_val_ab.py` đã được cập nhật
  giao thức lưu dự đoán từng ảnh cho lần đo sau (không chạy lại trong lượt này).

## 5. Lượt val685 cuối (bản cuối, GPU, một lượt duy nhất)

Lệnh:

```powershell
$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'
.venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val `
  --out-json preprocessing_output\v7_regressions_2026-12-15\val685_final.json
```

| Chỉ số | Giá trị cuối |
|---|---:|
| Ảnh / GT | 685 / 2090 |
| Detection / matched | 1545 / 1503 |
| TP / sai mã / sót | **1495 / 8 / 587** |
| Box dư | **42** |
| Precision / E2E recall | **0.9676 / 0.7153** |
| Verified TP / verified det | **672 / 682** |
| Verified sai mã / dư | 2 / 8 (10 lỗi verified; verified precision 0.9853) |
| Detection cần duyệt | 863 / 1545 = **55.86%** (needs_review 863, verified 682) |
| Độ trễ | **483.9 ms/ảnh** (RTX 2050, device `0`) |
| Checkpoint hash | best `a57ea692…94ec`, cls v7 `09b5bd8d…90e6` |

- So với `val685_after.json`: **0 GT khác** (giữ đúng mốc 1.495 TP / 8 sai / 42 dư / E2E 0.7153 / verified 672);
  so với `val685_baseline.json`: được 89 GT / mất 39 GT; so với `val685_prev_final.json`: được 41 / mất 40.
- 8 sai mã cuối: `0241 P.124c→I.409`, `0599 P.124d→P.137`, `0602 P.124d→P.104`, `1062 P.124a→P.137`,
  `1121 CLS-11→R.420`, `1424 P.104→P.107`, `2481 P.127-60→P.127-80`, `2687 W.209→P.122`.
- Lỗi GT ảnh Đà Lạt (`Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG`,
  `docs/DA_LAT_REVIEW_V2.md`) được tách riêng khỏi sửa nhận diện; không tự sửa ảnh/nhãn nguồn.

## 6. Test, giới hạn và việc còn cần duyệt

- Backend: **14/14 file pass** trên CPU (`tests_backend_cpu.log`, `tests_backend_cpu.json`), gồm test mới
  `test_v7_regressions.py` và toàn bộ test cũ. Node: **11/11 pass** (`tests_node.log`).
- Không chạy 581 ảnh test; không quét tham số; không train lại; không ghi đè/xóa checkpoint; không restart server.
- Thay đổi đang có từ trước trong working tree (classifier v7, value classes, docs, các test nhận dạng khác)
  được giữ nguyên; không reset hoặc xóa file của tiến trình khác (kể cả `PROMPT_OPENCODE_AUDIT_V7_FIX.md`,
  `docs/AUDIT_V7_2026-12-15.md` đang có trong working tree).
- Còn cần người duyệt: ngưỡng cứu biển nhỏ cho P.130/P.127-60 (23 GT mất) nếu muốn thử trên tập độc lập;
  các ca GT/nhãn Đà Lạt, 0241, 0602 và ảnh âm/khó còn lại theo `docs/AUDIT_V7_2026-12-15.md`.
- Artifact mới: `preprocessing_output/v7_regressions_2026-12-15/{acceptance.json,acceptance.log,
  stop_control_results.json,val685_final.json,val685_final.log,val685_and_p130_p127_60_analysis.json,
  p130_p127_60_trace.json,p130_p127_60_eval.json,tests_backend_cpu.log,tests_backend_cpu.json,tests_node.log}`.
