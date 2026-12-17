# Fix 02 — Xung đột YOLO multiscale yếu & giải tỏa `unresolved_branch` bằng verifier

Thực hiện đúng phạm vi Fix 02 trên working tree hiện có, sau khi Fix 01 đã PASS. Không đụng Fix 03–05,
không train, không sửa/ghi đè/xóa checkpoint, không sửa ảnh/nhãn nguồn, không chạy 581 ảnh
`official82/test`, không bật mặc định P2.1/P2.2. `DEFAULT_ENABLE_LETTERBOX_TRIM` và
`DEFAULT_ENABLE_SMALL_RAW_PAD` vẫn `False`.

## 1. Nguyên nhân

### 2A — Multiscale yếu bị classifier phản đối cực mạnh
- `letterbox_trim=True` làm `1120.jpg` chuyển YOLO input từ S2 sang S0; nhánh multiscale sinh box
  `R.420`, `yolo_conf=0.4883`, trong khi classifier v7 đọc `I.419b` với `score=0.9730`,
  `margin=0.9679` (GT là `CLS-11`, camera giám sát).
- Nhánh `yolo_only` vẫn giữ box dù đây là proposal **chỉ từ multiscale** (không có box base trùng khớp),
  confidence dưới `0.55`, classifier phản đối mã/nhóm ở mức áp đảo và không có verifier độc lập nào xác
  nhận `R.420` → lọt thành sai mã.

### 2B — `unresolved_branch` chặn `verified` dù verifier đã xác nhận
- `unresolved_branch = branch_reason == "seg_not_decisive"` luôn ép `needs_review=True, verified=False`
  kể cả khi verifier hình học/template xác nhận mã cuối rất mạnh:
  - `duong-sat.jpg`: `R.122`, `stop_verifier=0.925` (`redfill=0.723, white_blobs=4, white_fill=0.273`)
    vẫn bị `review_reason="raw_and_segmentation_disagree"`.
  - `w211a-thuc-te (2).jpg`: `W.211a`, classifier raw `0.9438 / margin 0.9117`, warning verifier xác nhận
    đúng mã `W.211a`, vẫn bị ép review-only.

## 2. Thay đổi trong `backend/app/services/vision_engine.py` (chỉ file sản phẩm)

- **Truyền nguồn proposal sạch**:
  - `_predict_yolo_boxes`, `_dedup_proposals`, `_add_uncovered_proposals` ghi `proposal_source` vào debug.
  - `_run_yolo_detections` xác định `proposal_source` (`base`/`multiscale`/`tile`), kiểm tra box multiscale
    có trùng box `base` hay không (`proposal_has_base_match`), truyền cả hai vào `_analyze_crop` và debug.
  - Fallback ghi `proposal_source="fallback"`.
- **Lọc 2A** (trong `_analyze_crop`, sau khi đã chạy verifier/override):
  - Chỉ loại `reject("multiscale_weak_classifier_conflict")` khi **đồng thời**: không phải fallback;
    `proposal_source=="multiscale"`; không có base khớp; mã cuối vẫn là `yolo_code`; `yolo_conf < 0.55`;
    classifier có mã khác `yolo_code` với `cls_score >= 0.90`, `cls_margin >= 0.50`; không có verifier độc
    lập nào xác nhận `yolo_code`; và các nhánh cứu hợp lệ (`cls257_safe_a/b`, `face_check`,
    `icon_verifier`, value-class rescue) không đổi được sang mã classifier.
  - Ghi event `multiscale_weak_proposal_rejected` vào `decision_chain`, chi tiết vào debug
    `multiscale_conflict` và `reject_context` (`proposal_source`, `proposal_has_base_match`, `cls_best`,
    `safe_override_reason`, `verifier_probes`, ...).
  - Không chạm box từ `base`, box có `yolo_conf >= 0.60`, box có base khớp, hay biển ngoài 82 lớp được
    cứu đúng bởi classifier/verifier.
- **Theo dõi verifier độc lập**:
  - Ghi `verifier_probes` (tên verifier, mã, score, margin) cho warning/stop/icon/prohibitory verifier.
- **Giải tỏa 2B**:
  - Thêm `branch_resolved_by_verifier=True` chỉ khi đồng thời: `unresolved_branch`; `code_source` là
    `stop_verifier` hoặc `verifier`; `evidence_score >= 0.85`; không có `background_objection` chưa giải
    quyết; không `conflict`; không `empty_core_review`; không `color_gate_review`; không
    `small_sign_rescue`; và không nằm trên board.
  - Khi verifier (warning/icon/prohibitory) xác nhận đúng mã cuối **và** raw classifier độc lập cũng xác
    nhận đúng mã đó với `score >= 0.90`, `margin >= 0.50`, `evidence_score` của nhánh verifier lấy mức
    xác nhận kết hợp (`max(verifier_score, cls_score)`). Với `W.211a`: warning verifier probe trả đúng mã
    `W.211a`, raw classifier `W.211a 0.9438 / margin 0.9117` → `evidence_score=0.9438`, `confidence=0.944`.
  - Ghi `"branch_resolved_by_verifier": True` vào debug, `decision_chain` (event
    `branch_resolved_by_verifier`) và kết quả phân tích.
  - `needs_review`/`review_reason` chỉ dùng `unresolved_branch_remaining` (unresolved trừ khi đã giải tỏa).
  - Hậu kiểm board trong `process_frame`: detection trên bảng vẫn bị ép `board=True, verified=False,
    needs_review=True`, đồng thời clear cờ `branch_resolved_by_verifier` và event tương ứng trong debug.

## 3. P0 — Test đỏ trước khi sửa

File `backend/tests/test_fix_02_multiscale_and_verifier.py`; log trước sửa:
`preprocessing_output/fix_02_multiscale_and_verifier/repro_before.log` (**3/5 FAIL**):

- `test_red_2a_1120_multiscale_conflict` FAIL: `1120.jpg` với `letterbox_trim=True` trả `R.420`,
  `bbox=[356,182,509,358]`, `confidence=0.488`, `verified=False` (sai mã).
- `test_2a_positive_out_of82_and_source_guards` FAIL: `_analyze_crop` chưa có tham số
  `proposal_source` (hợp đồng truyền nguồn proposal chưa tồn tại).
- `test_red_2b_duong_sat_and_w211a_verified` FAIL: `duong-sat.jpg` `R.122 0.925` và `w211a` `W.211a`
  đều `verified=False`, `review_reason="raw_and_segmentation_disagree"`.
- Hai test đối chứng đã PASS trước sửa: focus6 `8/8 TP`, bộ âm 2B (bg STOP, guide `I.452`, background,
  conflict, weak verifier, board).

Sau sửa: `test_fix_02_after.log` **5/5 PASS**:
- 1120 trim: `R.420` bị loại `multiscale_weak_classifier_conflict`, có `decision_chain`/`reject_context`.
- Biển thật ngoài 82 lớp (`P.110a`, `P.112`, `P.115-3t`, `P.117-2.2m`) với classifier đúng `>=0.90` vẫn
  được nhận đúng; guard base / `yolo_conf>=0.60` / base-match / verifier-confirm yolo đều giữ.
- focus6 `0388/0389/0390/0391/0395/0617`: `8/8 TP`, 0 sai mã, 0 spurious.
- `duong-sat.jpg` → `R.122 verified=True needs_review=False code_source=stop_verifier`;
  `w211a` → `W.211a verified=True needs_review=False code_source=verifier` (P.106a vẫn verified).
- Negative controls giữ an toàn: `bg_00136/bg_00311` không sinh STOP verified; `I.452` Đà Lạt vẫn
  `guide_rule` review-only; dark STOP/background objection/conflict/verifier yếu `<0.85`/board đều
  `verified=False` hoặc bị loại.

## 4. Cổng kiểm chứng

| Cổng | Kết quả | Artifact |
|---|---|---|
| `test_fix_02_multiscale_and_verifier.py` | **5/5 PASS** (trước sửa 3/5 FAIL) | `repro_before.log`, `test_fix_02_after.log` |
| 72 ảnh `upload_probe.json` — `p1_control` | **TP=139, wrong=0, extra=6, det=145, verified_tp=59, verified_errors=1**, precision 0.9586 | `check_72_ab.json/.log` |
| 72 ảnh — `p1_plus_p21` (`letterbox_trim=True`) | **TP=147 (>139), wrong=0, extra=6, det=153, verified_tp=60, verified_errors=1**, precision 0.9608; `1120.jpg` không còn detection sai | `check_72_ab.json/.log` |
| Acceptance API | **OVERALL PASS (7/7 PASS)** | `acceptance.json/.log` |
| `negatives100` | **0 detection / 0 verified** | `acceptance.json/.log` |
| `real_eval_6` | **6 TP / 0 sai mã**; verified `det=7, matched=6, tp=6, wrong=0, spurious=1` (verified TP **4 → 6**, verified spurious giữ **1**, không tăng) | `acceptance.json/.log` |
| `official82_focus_6` | **8/8 TP**, 0 wrong, 0 spurious | `acceptance.json/.log` |
| `gate_recognition_ab_6` | **6/6 PASS** | `acceptance.json/.log` |
| `debug_parity` 5 ảnh | PASS (`equal=true`, debug chỉ bật khi opt-in) | `acceptance.json/.log` |
| `fast_stream` | 225.1 ms so với full 611.1 ms, cùng 1 detection `P.125` | `acceptance.json/.log` |
| Backend tests CPU | **19/19 file PASS** | `tests_backend_cpu.log/.json` |
| Node tests | **11/11 PASS** | `tests_node.log` |

Ghi chú: acceptance giữ `negatives100` 0/0, board 8/8 cả hai cỡ, preview 316×166/700×367 đúng 8 ô,
3 ROI đúng mã, gate 6/6; `real_eval_6` verified TP tăng 4→6 nhờ `duong-sat.jpg` và
`w211a-thuc-te (2).jpg`, verified spurious không tăng (1). Không chạy `val685` và không chạy 581 ảnh test.

- Checkpoint vẫn nguyên: `best.pt A57EA692…94EC`, `best_cls257.pt 09B5BD8D…90E6`, backup
  `89DF06D9…F1D6`. Hai cờ P2.1/P2.2 vẫn `False`.
- Artifact: `preprocessing_output/fix_02_multiscale_and_verifier/`.
