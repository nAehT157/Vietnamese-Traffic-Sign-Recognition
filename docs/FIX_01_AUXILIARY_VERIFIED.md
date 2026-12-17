# Fix 01 — Khóa lỗ hổng biển phụ fallback `S.*` tự lên `verified=true`

Thực hiện chỉ đúng phạm vi Fix 01 trên working tree hiện tại. Không đụng Fix 02–05, không train, không sửa/
ghi đè/xóa checkpoint, không sửa ảnh/nhãn nguồn, không chạy 581 ảnh `official82/test`. Giữ nguyên
`DEFAULT_ENABLE_LETTERBOX_TRIM=False` và `DEFAULT_ENABLE_SMALL_RAW_PAD=False`.

## 1. Nguyên nhân

- Trong `vision_engine.py`, nhánh fallback có ngoại lệ `auxiliary_plate` cho `S.*` chỉ cần
  `cls_score >= 0.80`, `cls_margin >= 0.20` là vượt `fallback_no_verifier`.
- Nhánh `only_cls_source` / `auxiliary_plate` sau đó không có điều kiện `needs_review`, nên confidence
  classifier `0.83–0.985` đi thẳng tới `verified=True`, không cần biển chính, verifier hay OCR hợp lệ.
- `_fallback_context_decision` cũng cho phép `S.508*` khi không có biển chính nếu text khớp regex giờ hẹp
  (`\d{1,2}:\d{2}`), trong khi các dạng giờ hợp lệ như `6h-8h`, `22h-5h` lại bị từ chối; và chưa có nhánh
  chung cho `S.*` fallback đơn độc.

## 2. Thay đổi trong `backend/app/services/vision_engine.py`

- Thêm `_valid_auxiliary_time_text()`: chấp nhận các dạng giờ hợp lệ `6:00-22:00`, `7:30-10:30`,
  `6h-8h`, `22h-5h`, `6h00-8h00`; vẫn từ chối text không phải giờ.
- Trong `_analyze_crop` nhánh `fallback`:
  - Xác định `auxiliary_family` (`code.startswith("S.")`), bằng chứng OCR/text (`aux_text`) và
    `template_support = matcher_ok or verifier_ok`.
  - `S.*` fallback khi `not yolo_present` và không có `template_support`/OCR hợp lệ bị loại rõ ràng:
    `fallback_auxiliary_without_primary_sign`, ghi event `fallback_auxiliary_rejected` vào debug.
  - Ngoại lệ `auxiliary_plate` chỉ còn hiệu lực khi vừa đủ điểm classifier vừa có bằng chứng OCR/text
    hợp lệ; nếu không, đi vào `fallback_no_verifier`.
  - Mọi detection fallback sống sót mà `not template_support` bị đặt
    `fallback_classifier_only_review=True`, ghi event `fallback_classifier_only` vào `decision_chain`.
  - Cuối hàm: `fallback_classifier_only_review` buộc `needs_review=True`, `verified=False`,
    `review_reason="fallback_classifier_only"`.
  - Hàm `reject()` lưu thêm `debug["decision_chain"] = trace` để lý do loại luôn có chuỗi quyết định.
- Trong `_fallback_context_decision`:
  - Tách nhánh chung cho mọi `S.*`; `S.508*` bắt buộc text giờ hợp lệ theo helper mới.
  - Khi không có biển chính (`not yolo_boxes`) và không có bằng chứng OCR/verifier → trả
    `fallback_auxiliary_without_primary_sign`.
  - Khi có biển chính, yêu cầu vị trí gần/dưới biển chính theo hình học chung `_near_yolo_sign`
    (không hardcode tọa độ); nếu xa → `fallback_plate_position`.

Diff tóm tắt:

```diff
+ def _valid_auxiliary_time_text(text): ...  # hỗ trợ 6:00-22:00, 6h-8h, 22h-5h, ...

+ debug["decision_chain"] = list(debug.get("trace") or [])  # trong reject()

+ fallback_classifier_only_review = False
  if fallback:
+     auxiliary_family = bool(code and str(code).startswith("S."))
+     aux_text = str((number_value or {}).get("text") or "").strip()
+     aux_evidence = bool(template_support or aux_text or "ocr_place" in bits)
+     if auxiliary_family and not yolo_present and not aux_evidence:
+         trace_event("fallback_auxiliary_rejected", ...)
+         return reject("fallback_auxiliary_without_primary_sign")
+     auxiliary_plate = bool(auxiliary_family and cls_score >= 0.80
+                            and cls_margin >= 0.20 and aux_evidence)
+     if not template_support:
+         fallback_classifier_only_review = True
+         trace_event("fallback_classifier_only", ...)

+ needs_review = ... or fallback_classifier_only_review
+ elif fallback_classifier_only_review:
+     review_reason = "fallback_classifier_only"

  # _fallback_context_decision:
+ if code.startswith("S."):
+     if code.startswith("S.508") and not _valid_auxiliary_time_text(plate_text):
+         return False, "fallback_plate_without_valid_time"
+     if not yolo_boxes and not aux_evidence:
+         return False, "fallback_auxiliary_without_primary_sign"
+     if yolo_boxes and not self._near_yolo_sign(box, yolo_boxes, frame_shape):
+         return False, "fallback_plate_position"
```

## 3. P0 — Test đỏ trước khi sửa

File `backend/tests/test_fix_01_auxiliary_verified.py`; log trước sửa:
`preprocessing_output/fix_01_auxiliary_verified/repro_before.log`.

Trước sửa **4/4 test FAIL**:
- `bg_00214.jpg`, `small_raw_pad=True`: fallback trả `S.509`, `bbox=[30,44,60,77]`, conf `0.83`,
  `code_source=cls257`, `verified=True`.
- Unit blank patch `S.509 0.85/0.60` fallback không biển chính: trả `verified=True`, `needs_review=False`.
- Positive `S.508b` với `6h-8h`/`22h-5h`: bị từ chối `fallback_plate_without_valid_time`; detection
  classifier-only còn `verified=True`.
- `1853.jpg`: `S.508a` (value_text `6:00-22:00`) bị `verified=True`, `needs_review=False`.

Sau sửa: **4/4 PASS**:
- `bg_00214.jpg`: 0 detection / 0 verified ở cả `small_raw_pad=False` và `True`.
- Blank `S.509` fallback: bị loại `fallback_auxiliary_without_primary_sign`, debug có
  `decision_chain` event `fallback_auxiliary_rejected`.
- `S.508b` dưới biển chính với `6h-8h`, `22h-5h`: vẫn giữ detection, đúng `value_text`, nhưng
  `needs_review=True`, `verified=False`, `review_reason="fallback_classifier_only"`.
- `1853.jpg`: giữ `P.106a`; `S.508a` vẫn được phát hiện với `value_text="6:00-22:00"` nhưng
  `verified=False`, `needs_review=True`.

## 4. Kết quả cổng kiểm chứng

| Cổng | Kết quả | Artifact |
|---|---|---|
| `test_fix_01_auxiliary_verified.py` | **4/4 PASS** | `repro_before.log`, test log trong `tests_backend_cpu.log` |
| `negatives100` `small_raw_pad=False` | **0 detection / 0 verified** trên 100 ảnh | `negatives100_fix01.json/.log` |
| `negatives100` `small_raw_pad=True` | **0 detection / 0 verified** trên 100 ảnh (`bg_00214.jpg` sạch) | `negatives100_fix01.json/.log` |
| Acceptance API | **OVERALL PASS** | `acceptance.json/.log` |
| Backend tests CPU | **18/18 file PASS** | `tests_backend_cpu.json/.log` |
| Node tests | **11/11 PASS** | `tests_node.log` |
| 72 ảnh `upload_probe.json` (`p1_control`) | **TP=139, wrong=0, extra=6, det=145** (không mất TP) | `check_72_p1_control.json/.log` |

- Acceptance `OVERALL PASS`: bảng dựng 8/8 (2 cỡ), preview 316×166/700×367 8/8 đúng ô + board/review/
  verified=false, 3 ROI đúng, `real_eval_6` 6 TP/0 sai mã, focus 8/8, gate 6/6, `negatives100` 0/0,
  `debug_parity` pass 2 preview + 3 ROI, `fast_stream` nhanh hơn full (216.3 vs 576.7 ms) cùng detection P.125.
- Không chạy `val685` theo đúng yêu cầu Fix 01.
- Checkpoint vẫn nguyên: `best.pt A57EA692…94EC`, `best_cls257.pt 09B5BD8D…90E6`,
  backup `89DF06D9…F1D6`; hai cờ P2 vẫn `False`.

Artifact: `preprocessing_output/fix_01_auxiliary_verified/`.
