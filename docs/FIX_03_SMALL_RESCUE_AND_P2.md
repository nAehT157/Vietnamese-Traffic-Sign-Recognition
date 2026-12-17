# Fix 03 — Chặn đốm nền siêu nhỏ ở `small_sign_rescue` & cổng quyết định P2.1/P2.2

Thực hiện đúng phạm vi Fix 03 trên working tree hiện có, sau khi Fix 01 và Fix 02 đã PASS. Không train, không
sửa/xóa checkpoint, không sửa ảnh/nhãn nguồn, không chạy 581 ảnh `official82/test`, không restart server, không
hạ ngưỡng toàn cục. Toàn bộ artifact mới nằm trong `preprocessing_output/fix_03_small_rescue_p2/`.

## 0. Kết luận nhanh

- **Đã sửa an toàn `_small_sign_rescue` + phạm vi `small_raw_pad`**:
  - Chặn đốm nền 8×8 px đơn sắc/đồng nhất và đề xuất yếu `yolo_conf < 0.50` + `cls_score < 0.70` trên crop
    `<= 13 px` khỏi `small_sign_rescue`.
  - `small_raw_pad` không còn phóng to đốm 8×8/8×9 px: chỉ áp dụng cho `9 <= source_min_side < 32`.
  - Ba box dư mới `0935.jpg` (P.102), `0941.jpg` (R.302a), `1868.jpg` (P.127-80) đã bị chặn; control còn
    giảm thêm 1 box dư (`1863.jpg`) mà vẫn giữ đủ TP.
- **Cổng 72 ảnh + negatives100 + acceptance**: cả 3 cấu hình `P2.1`, `P2.2`, `P2.1+P2.2` đều qua đủ cổng cứng
  ở bước A/B/acceptance.
- **Quyết định cuối cùng: GIỮ TẮT cả hai cờ mặc định**
  (`DEFAULT_ENABLE_LETTERBOX_TRIM=False`, `DEFAULT_ENABLE_SMALL_RAW_PAD=False`), vì lượt `val685` cuối duy nhất
  (chạy khi bật cả hai) cho thấy trade-off xấu: `TP` tăng mạnh `+76` và E2E recall tăng, nhưng `spurious`
  `42 → 58`, precision `0.9702 → 0.9621` (giảm `0.81 pp`, dưới ngưỡng `0.9650`), verified errors `7 → 9`
  (vượt ngưỡng `<= 7`). Theo quy tắc dứt khoát của prompt, đã tắt lại cả hai cờ về `False` và giữ nguyên phần
  sửa sạch của Fix 01–02 + tinh chỉnh rescue an toàn của Fix 03.

## 1. P0 — Phân tích 5 box dư vs 14 TP mới

Script `inspect_p2_extras.py` (log/json/montage cùng thư mục artifact) chạy control và P2.1+P2.2 trên đúng 72
ảnh `upload_probe.json` (GPU):

- Control: `TP=139, wrong=0, extra=6, det=145, precision=0.9586`.
- P2.1+P2.2 (trước sửa): `TP=153, wrong=0, extra=9, det=162, precision=0.9444` → đúng **5 box dư mới** và
  **14 TP mới** so với control.

Đặc trưng chính của 5 box dư mới (trước sửa):

| Ảnh | Box | Kích thước | Nguồn / path | YOLO conf | Cls score | Contrast viền-lõi (gray / BGR) | Nhận xét |
|---|---|---|---:|---:|---:|---:|---|
| `0935.jpg` | P.102 `[15,271,23,279]` | 8×8 | base / `small_sign_rescue:classifier_colour` (P2.1) | 0.582 | 0.999 (P2.1: 0.707) | 2.6 / 12.9 | đốm đỏ-trắng 8 px, cls bị phóng đại bởi pad |
| `0941.jpg` | R.302a `[33,264,41,273]` | 8×9 | base / `small_crop_colour_evidence` hoặc `small_sign_rescue` (P2.2) | 0.743 (P2.2: 0.594) | 0.998 | 0.05 / 12.0 | đốm xanh trên cột, cls context = background 0.096; pad tạo 0.998 ảo |
| `1215.jpg` | P.104 `[57,273,68,283]` | 11×10 | base / `yolo` (chỉ P2.1+P2.2) | 0.681 | 0.992 | 31.5 / 54.1 | có tương phản/cấu trúc mạnh, không phải đường rescue |
| `1868.jpg` | P.127-80 `[215,243,227,256]` | 12×13 | multiscale / `small_sign_rescue:classifier_colour` (P2.2) | 0.423–0.476 | 0.596 | 31.3 / 54.0 | cả YOLO lẫn classifier đều yếu nhưng lọt path A |
| `2689.jpg` | P.106a `[423,143,439,158]` | 16×15 | multiscale / `yolo` strict gate (chỉ P2.1/combined) | 0.490 | 0.386 (cls khác mã IE.454) | 41.0 / 70.9 | strict gate qua vì có cấu trúc đỏ/trắng dạng biển; không phải đường rescue |

14 TP mới có kích thước 9–17 px; các ca thật nhỏ 9–10 px đáng chú ý (`0510 P.102`, `1018 P.130`, `1026
P.124a/W.224`, `1063 W.225`, `1161 W.221b`, `2689 P.127-60`) cho thấy không thể cắt thô theo kích thước/YOLO
conf; phải dùng cấu trúc/tương phản + chất lượng đề xuất và giữ cửa sổ pad cho box 9 px thật.

## 2. Thay đổi trong `backend/app/services/vision_engine.py`

- Thêm `_tiny_sign_structure_ok(inner_bgr, yolo_conf, source_min_side)`:
  - Với `source_min_side <= 10 px`: chấp nhận nếu `yolo_conf >= 0.75` **hoặc** crop có tương phản viền-lõi thật
    (`|mean_gray(ring)-mean_gray(core)| >= 5.0` hoặc khoảng cách BGR mean viền-lõi `>= 15.0`).
  - Đốm 8×8/8×9 px đồng nhất (`0935`, `0941`, synthetic blue/red 8×8) bị loại; biển nhỏ có cấu trúc
    (`1421`, `0564`, `1018`, `1026`, `1063`, `1161`, `2689`…) được giữ.
- Siết `_small_sign_rescue_evidence`:
  - Từ chối nếu `_tiny_sign_structure_ok` thất bại.
  - Từ chối đề xuất yếu toàn cục trong phạm vi rescue: `source_min_side <= 13`, `yolo_conf < 0.50`,
    `cls_score < 0.70`.
  - Path A `classifier_colour` bổ sung điều kiện không được `yolo_conf < 0.50 và cls_score < 0.75`.
- Siết cổng màu siêu nhỏ `_color_gate_decision`: với `source_min_side < 10`, nếu `_tiny_sign_structure_ok`
  thất bại thì không cho nhánh `small_crop_colour_evidence`/category tự động accepted (sau đó rescue cũng từ
  chối), tránh việc đốm xanh 8 px đi đường `small_crop_colour_evidence` thay vì `small_sign_rescue`.
- Phạm vi `small_raw_pad` (P2.2): đổi điều kiện `small_raw_pad and source_side < 32` thành
  `small_raw_pad and 9 <= source_side < 32` ở cả `_run_yolo_detections` và `_run_fallback_detections`.
  - Lý do từ dữ liệu 72 ảnh: các đốm lỗi là 8×8/8×9 px (`0935`, `0941`); các biển thật 9 px (`1018 P.130`,
    `1063 W.225`, `2689 P.127-60`) phụ thuộc pad hẹp để classifier đọc đúng, nên chỉ loại pad cho box `<= 8 px`
    thay vì cắt cả 9 px.
- Không đổi ngưỡng toàn cục cho biển `>= 20 px`; mọi box từ `small_sign_rescue` vẫn luôn
  `verified=False, needs_review=True`.
- `1215.jpg`/`2689.jpg` là box YOLO có cấu trúc/tương phản mạnh, không thuộc đường `small_sign_rescue`; không
  thêm luật hardcode/ngưỡng toàn cục để diệt riêng. Sau tinh chỉnh, tổng box dư trên 72 ảnh không còn tăng so
  với control.

## 3. P0 — Test đỏ trước khi sửa

File `backend/tests/test_fix_03_small_rescue_p2.py`; log trước sửa `repro_before.log` (**3/4 FAIL**):

- `test_red_tiny_uniform_blob_not_rescued` FAIL: blue 8×8 được `small_crop_colour_evidence` accept; red/white
  8×8 được `small_sign_rescue:classifier_colour` accept.
- `test_red_weak_proposal_not_rescued` FAIL: `yolo_conf=0.45, cls_score=0.60` crop 12×12 vẫn lọt
  `small_sign_rescue:classifier_colour` (cả ca `cls=0.72`).
- `test_red_real_p2_extras_blocked` FAIL: `0935.jpg` sinh P.102 8×8; `0941.jpg` sinh R.302a 8×9;
  `1868.jpg` sinh P.127-80 12×13.
- `test_positive_tiny_true_signs_preserved` PASS trước sửa.

Sau sửa: `test_fix_03_after.log` **4/4 PASS**:
- Synthetic 8×8 blue/red và weak proposal bị loại.
- `0935` (P.102), `0941` (R.302a), `1868` (P.127-80) không còn detection.
- Đối chứng dương giữ đủ: `0564` P.127-40/P.130, `1018` P.130/P.104, `1026`
  P.130/P.124a/P.104/W.224, `1063` P.102/R.302a/W.225, `2689` P.127-60, `2913` P.127-50; synthetic 10×10 có
  viền-lõi tương phản vẫn được rescue; mọi rescue vẫn `verified=False, needs_review=True`.

## 4. Cổng đối chứng A/B trên đúng 72 ảnh + negatives100 (GPU)

Artifact: `p2_ab_72_after.json` / `p2_ab_72_after.log`, `p2_negatives100_after.json` (manifest 100 ảnh giống
các task trước). `negatives100`: **0 detection / 0 verified cho cả 4 cấu hình**.

| Cấu hình | TP | wrong | extra | det | verified_tp | verified_errors | reviews | precision | Giảm precision | TP gain | Cổng 72+neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Control (P2 tắt) | 139 | 0 | 5 | 144 | 59 | 1 | 84 | 0.965278 | — | 0 | baseline |
| + P2.1 (`letterbox_trim`) | **146** | **0** | 4 | 150 | 60 | **1** | 89 | **0.973333** | **-0.8056 pp** | **+7** | **PASS** |
| + P2.2 (`small_raw_pad`) | **147** | **0** | 6 | 153 | 59 | **1** | 93 | **0.960784** | **+0.4493 pp** | **+8** | **PASS** |
| + P2.1+P2.2 | **152** | **0** | 6 | 158 | 60 | **1** | 97 | **0.962025** | **+0.3252 pp** | **+13** | **PASS** |

Ghi chú: mọi cấu hình đều đạt `TP gain >= +5`, `wrong == 0`, `verified_errors <= 1`, precision giảm
`<= 0.50 pp`, negatives100 `0/0`. So với trước Fix 03, control giảm 1 box dư (`1863.jpg` bị weak guard loại),
P2.1 giảm thêm các box dư nền, P2.2/combined giữ thêm TP 9 px nhờ phạm vi pad `>= 9 px`.

## 5. Cổng acceptance (`eval_gpu_regression_acceptance.py --negatives-limit 100`)

- **P2.1 bật** (`acceptance_p21.json/.log`): **OVERALL PASS**.
- **P2.2 bật** (`acceptance_p22.json/.log`): **OVERALL PASS**.
- **P2.1+P2.2 bật** (`acceptance_both_on.json/.log`): **OVERALL PASS**.
- **Mặc định cuối cùng (P2 tắt)** (`acceptance.json/.log`): **OVERALL PASS** (7/7 check sets).
- Đủ các mốc: board dựng 8/8 cả 2 cỡ, preview 316×166/700×367 đúng 8 ô + board/review/verified=false, 3 ROI
  đúng mã, `real_eval_6` 6 TP/0 sai mã (verified TP 6, verified spurious 1), `official82_focus_6` 8/8,
  `gate_recognition_ab_6` 6/6, `negatives100` 0 det/0 verified, `debug_parity` 5/5, `fast_stream` nhanh hơn
  full cùng detection `P.125`.

## 6. Test đầy đủ

- Backend CPU: **20/20 file PASS** (`tests_backend_cpu.log/.json`), gồm file mới `test_fix_03_small_rescue_p2.py`.
- Node: **11/11 PASS** (`tests_node.log`).

## 7. Một lượt `val685` cuối (bật P2.1+P2.2) và quyết định tắt cờ

Chạy đúng **1 lượt duy nhất** khi cả hai cờ đang bật (engine config không truyền `--set`, dùng mặc định
`True/True` lúc đó; đã xác nhận các detection đặc trưng P2 như `1018 P.130`, `1063 W.225`, `2689` 3×
`P.127-60` xuất hiện trong JSON), artifact `val685_final.json` / `val685_final.log` / `val685_analysis.json`.
Mốc so sánh: `preprocessing_output/root_cause_fix_2026-12-15/val685_final.json`.

| Chỉ số | Root cause baseline (cả 2 cờ tắt) | Fix 03 P2.1+P2.2 bật | Điều kiện chốt | Kết quả |
|---|---:|---:|---|---|
| All-GT TP / wrong / missed / spurious | 1499 / 4 / 587 / 42 | **1575 / 4 / 511 / 58** | TP >=1499; wrong <=4; sign-only wrong <=3 | TP/wrong đạt, spurious tăng +16 |
| All-GT precision | 0.9702 | **0.9621** | >=0.9650 và giảm <=0.5 pp | **FAIL** (giảm 0.81 pp) |
| All-GT E2E recall | 0.7172 | **0.7536** | tăng rõ, nhất là `<12`/`12-<20` | tăng (+3.64 pp) |
| Sign-only TP / wrong / missed / spurious | 1499 / 3 / 483 / 42 | 1575 / 3 / 407 / 58 | wrong <=3 | TP/wrong đạt, spurious +16 |
| Sign-only precision / E2E | 0.9709 / 0.7552 | 0.9627 / 0.7935 | báo riêng | precision giảm |
| Verified det / TP / errors | 682 / 675 / 7 | 685 / 676 / **9** (wrong1 + spurious8) | errors <=7; precision >=0.9853 | **FAIL errors** (precision 0.9869 đạt) |
| Box confidence = 0.0 | 0 | 0 | 0 | PASS |
| Latency mean / P50 / P95 (ms) | 922.5 / 528.4 / 3372.1 | **1743.1 / 955.4 / 6037.3** (min 392.3, max 13522.4) | báo P50/P95/mean | chậm hơn |

- Phân nhóm kích thước (all-GT, TP): `<12` **272 → 321** (+49), `12-<20` **452 → 476** (+24),
  `20-<30` 346 → 349 (+3), `>=30` 429 → 429 (0). GT được/mất so với baseline: **+103 / -27** (all-GT và
  sign-only cùng số): được theo lớp nhiều nhất `P.130 +24`, `P.127-60 +12`, `P.104 +8`, `P.117/P.124a/P.127-80
  +7`; mất `P.102 -4`, `R.302a -4`, `P.130 -3`, `W.203c -3`. GT được/mất theo nhóm: được `<12:68, 12-<20:30,
  20-<30:5, >=30:0`; mất `<12:19, 12-<20:6, 20-<30:2, >=30:0`.
- Sai mã all-GT vẫn 4 ca: `0241 P.124c→I.409` (verified), `0602 P.124d→P.104`, `1121 CLS-11→R.420`,
  `2687 W.209→P.122`; sign-only 3 ca (bỏ `2687` đèn).
- GPU: `nvidia-smi` trước/sau trên RTX 2050: nhiệt độ **45°C → 48°C**, idle clock 210 → 232 MHz (max 2100),
  power 2.87 → 4.88 W, power limit không báo (`[N/A]`); chỉ đo trước/sau khi tiến trình đã kết thúc, nhiệt độ
  thấp, không thấy dấu hiệu throttle nhiệt; thời gian chạy chậm hơn chủ yếu do cấu hình P2 sinh thêm nhiều
  detection/proposal.
- **Quyết định**: val685 cho thấy trade-off xấu khi bật P2 (precision và verified errors vượt ngưỡng), nên
  theo prompt đã **tắt lại cả hai cờ** `DEFAULT_ENABLE_LETTERBOX_TRIM=False` và
  `DEFAULT_ENABLE_SMALL_RAW_PAD=False`; không chạy thêm lượt val685 thứ hai (đã dùng hết 1 lượt cho phép).
  Giữ nguyên toàn bộ sửa sạch Fix 01–02 + tinh chỉnh rescue an toàn Fix 03.

## 8. Kiểm tra cuối & artifact

- `DEFAULT_ENABLE_LETTERBOX_TRIM = False`, `DEFAULT_ENABLE_SMALL_RAW_PAD = False`.
- Checkpoint giữ nguyên SHA256: `best.pt A57EA692…94EC`, `best_cls257.pt 09B5BD8D…90E6`, backup
  `89DF06D9…F1D6`.
- Không train, không sửa ảnh/nhãn, không chạy 581 ảnh test, không restart server.
- Artifact trong `preprocessing_output/fix_03_small_rescue_p2/`:
  - `inspect_p2_extras.py/.json/.log`, `inspect_montage.png`.
  - `repro_before.log`, `test_fix_03_after.log`.
  - `p2_ab_72_after.json/.log`, `p2_negatives100_after.json`.
  - `acceptance.json/.log` (mặc định cuối P2 tắt), `acceptance_p21.*`, `acceptance_p22.*`,
    `acceptance_both_on.*`.
  - `val685_final.json/.log`, `val685_analysis.json/.log`, `analyze_val685_final.py`,
    `gpu_before_val685.csv`, `gpu_after_val685.csv`.
  - `tests_backend_cpu.log/.json`, `tests_node.log`, `run_fix03_ab.py`, `run_acceptance_cfg.py`.
- Báo cáo: `docs/FIX_03_SMALL_RESCUE_AND_P2.md`.
