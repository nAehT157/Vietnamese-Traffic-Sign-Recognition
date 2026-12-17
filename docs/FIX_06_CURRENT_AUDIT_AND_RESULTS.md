# Fix 06 — Kiểm tra hiện trạng, sửa lỗi hệ thống và kết quả trước/sau

Ngày thực hiện: 16/12/2026. Run artifact riêng: `preprocessing_output/fix_06/20261216_current_audit/`.
Không train thêm, không đổi/ghi đè checkpoint, không restart dịch vụ, không kill tiến trình Fix 05,
không sửa/xóa dữ liệu hay nhãn gốc, không chạy inference trên server GPU và không chạy lại các benchmark
lớn khi GPU còn đang train. Mọi lượt CPU mới dùng tối đa 2 luồng (`OMP/MKL_NUM_THREADS=2`, `VISION_DEVICE=cpu`,
`CUDA_VISIBLE_DEVICES=-1`).

## 0. Kết luận ngắn

- **Model nên tiếp tục sử dụng:** giữ nguyên bộ phục vụ hiện tại
  `backend/models/best.pt` (YOLOv8s 82 lớp,
  `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec`)
  và `backend/models/best_cls257.pt` (YOLO11s-cls v7 346 lớp,
  `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6`).
  Không thay bằng classifier v8 (`runs/vn_qcvn257_cls_v8`) hoặc detector sạch đang train dở.
- **Đã sửa các lỗi hệ thống có bằng chứng:** hạch toán đầy đủ mọi box trong đánh giá classifier;
  chặn so sánh/re-score khi thiếu hoặc lệch ngữ cảnh (cờ runtime, model, manifest, phiên bản code);
  tách ID 31/37 khỏi P.123b/P.104 (giữ `CLS-31`/`CLS-37` chưa xác nhận, không template, không verified);
  chặn matcher ghi đè mã chưa xác nhận và bảo vệ consensus YOLO+classifier mạnh; bảo toàn `model_class_id`; bổ sung trace JSONL
  ID ổn định; sửa UI hiển thị ID/model, lý do review và không ghép mẫu QCVN khi chưa có template.
- **Các thay đổi hành vi nhận dạng mới đều để sau cờ mặc định TẮT** do chưa có xác nhận val trên GPU:
  `relative_classifier_crop=False`, `concordant_review_gate=False`, `green_guide_require_cls=False`.
  Đã có bằng chứng CPU nhỏ trước/sau cho từng cờ (mục 4) và test hồi quy.
- **Lỗi còn tồn tại:** v8 vẫn trượt acceptance (7/7 nhóm của v7 so với 5/7 của v8: `real_eval_6` có 1 sai mã,
  TP 5 so với 6 của v7; `negatives100` có 7 detection IE.451 dù 0 verified), v8 vẫn đổi
  `W.245a → W.246a + I.408` ở `bienbao-1-1493093381.jpg` trong khi v7 đúng `W.245a` verified; nhiều lớp
  chỉ có mẫu tổng hợp; chưa có tập xác nhận độc lập đủ mọi lớp cho cả hai bộ model.
- **Trạng thái train khi kết thúc:** lượt train trước đó bị timeout shell nền ở epoch 52/70; sau khi người dùng yêu cầu
  resume, lần chạy `train_det_v2_resume3.log` đã hoàn tất **19 epoch còn lại (52–70/70) trong 1,107 giờ**. Lúc kết thúc
  không còn tiến trình train. Detector mới nằm tại `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt`
  (SHA `1ee5d923dfff6e08bf00791bbd19c8237d5ff1752e2cb6e11dafaaa4493b30ff`) và `last.pt`
  (SHA `78fea60523b5a50fbe311c05946ac100242705bf88d6e48860fca2374630a9e5`); validation cuối trên clean val
  1.526 ảnh/2.429 box: P 0,872, R 0,808, mAP50 0,871, mAP50-95 0,732. **Chưa deploy/thay `backend/models` và chưa chạy
  acceptance upload/E2E cho detector mới trong phiên này**; chi tiết trong `train_status_final.json`.

## 1. Khóa mốc trước khi sửa

Lưu tại `baseline_lock.json` (snapshot input audit trong `inputs_snapshot/`):

| Hạng mục | Giá trị |
|---|---|
| `backend/models/best.pt` | `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` |
| `backend/models/best_cls257.pt` | `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` |
| `backend/models/best_cls257_prev.pt` | `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6` |
| `runs/vn_qcvn257_cls_v8/weights/best.pt` (chỉ tham chiếu) | `1148b70325b433aeb6dae715e7bafeaf2995cb8a19d7219bb8b0eb77d1cc4c02` |
| Thư viện | Python 3.13.6, torch 2.6.0+cu124, ultralytics 8.4.224, cv2 5.1.0, numpy 2.5.4, Pillow 12.3.0 |
| Service `/api/v1/health` lúc khóa mốc | `status=ok`, YOLO 82 lớp + classifier 346 lớp, cả hai nạp `backend/models/...` trên GPU 0 (hash lấy từ đĩa, không từ RAM tiến trình) |
| Thiết bị cho kiểm tra Fix 06 | CPU, giới hạn 2 luồng |
| Train lúc khóa mốc | resume2 sau CUDA OOM; không can thiệp tiến trình |

- Mốc khóa ghi hash code (vision_engine, services/domain, frontend, scripts eval), manifest Fix 04,
  clean_det_v2, qcvn257_cls_v8, data_82.yaml, danh sách 82 tên lớp (SHA `c2ba8d80…ea1`), toàn bộ tham số
  upload sau khi áp mặc định (`letterbox_trim=False`, `small_raw_pad=False`, `fast_stream=False`, …).
- Kiểm tra lại cuối phiên (`checkpoint_hash_verification.json`): cả 4 checkpoint trên đều còn đúng hash,
  `all_unchanged=true`.
- Không chạy `official82/test` để chọn ngưỡng/luật; chỉ đọc các JSON test đã có từ trước.

## 2. Sửa cách đo, chống rò rỉ và khóa so sánh

### 2.1 Hạch toán classifier đầy đủ

`scripts/_impl/eval_cls_clean_holdout.py` được bổ sung hạch toán từng box (version `fix06-box-accounting-v1`):
mỗi box có đúng một kết cục (đã chấm, ngoài phạm vi non-sign/unconfirmed, nhãn ngoài classifier,
`crop_none_below8`, `crop_none_other`, thiếu prediction, lỗi batch, lỗi đọc). Có kiểm tra độ dài trước `zip`,
lưu danh sách `skipped_boxes`, cân bằng `outcomes == total_boxes`, nhóm kích thước dùng cạnh thực của box
nguồn trước đệm. Cờ `--legacy-fix05-code-map` tái lập đúng phạm vi artifact Fix 05 cũ (ID 37/31 từng bị gộp
vào P.104/P.123b); không sửa JSON cũ.

Tái lập đúng số liệu yêu cầu (`cls_box_accounting.json`, chạy `--accounting-only --legacy-fix05-code-map`):

| Split | Tổng box | Đèn/chưa ánh xạ | Box đủ phạm vi | Crop None <8 px | Đã chấm | Cân bằng |
|---|---:|---:|---:|---:|---:|---|
| val | 2.429 | 148 | 2.281 | 107 | 2.174 | 2429 = 148 + 107 + 2174 |
| test | 2.289 | 157 | 2.132 | 71 | 2.061 | 2289 = 157 + 71 + 2061 |

Báo cáo coverage/accuracy trên artifact Fix 05 đã lưu (`cls_holdout_coverage_recomputed.json/.csv`, chỉ đọc lại
dự đoán `per_crop`, không chạy inference mới):

| Split | Coverage / eligible | v7 top1 chấm được → toàn bộ eligible | v7 top5 chấm được → toàn bộ eligible | v8 top1 chấm được → toàn bộ eligible | v8 top5 chấm được → toàn bộ eligible |
|---|---:|---:|---:|---:|---:|
| val (2174/2281) | 95,31% | 86,89% → 82,81% | 94,11% → 89,70% | 86,52% → 82,46% | 96,09% → 91,58% |
| test (2061/2132) | 96,67% | 87,29% → 84,38% | 93,45% → 90,34% | 88,69% → 85,74% | 96,89% → 93,67% |
| tổng (4235/4413) | 95,97% | 87,08% → 83,57% | 93,79% → 90,01% | 87,58% → 84,05% | 96,48% → 92,59% |

178 box đủ phạm vi bị bỏ vì crop sau đệm <8 px được báo rõ, không còn mất khỏi mẫu số. Test biên
7,99/8/8,01 px, crop sát góc, fixture trộn box hợp lệ/ngoài phạm vi/quá nhỏ đều nằm trong
`backend/tests/test_fix_06_current_audit.py`.

### 2.2 Chặn so sánh thiếu/lệch ngữ cảnh

- `scripts/_impl/fix06_eval_context.py`: ghi `evaluation_context` gồm SHA256 code runtime/eval, fingerprint code,
  tham số sau khi áp mặc định, hash detector/classifier, hash YAML dữ liệu + manifest + danh sách lớp + danh sách
  ảnh, device, phiên bản thư viện. `compare_contexts()` chặn mọi khác biệt model/manifest/code/tham số trừ khi
  khác biệt A/B được đăng ký rõ bằng `--allow-param-diff`/`--allow-context-diff`.
- Đã gắn context vào `eval_upload_pipeline_ablation.py`, `eval_clean_holdout_fix05.py`,
  `eval_gpu_regression_acceptance.py`; `eval_sign_only.py` và `rescore_eval_json_fix05.py` từ chối payload cũ
  hoặc lệch context (exit 2, ghi JSON `blocked=true`, không sửa file cũ). Có CLI `scripts/_impl/fix06_compare_eval.py`.
- **Chặn mốc `val685_baseline_rescored.json`:** nguồn `fix_03_small_rescue_p2/val685_final.json` thiếu
  `evaluation_context`; đây là lượt chạy Fix 03 khi hai cờ từng bật trong khi runtime hiện tại
  `letterbox_trim=False`, `small_raw_pad=False`. Kết quả chặn: `val685_baseline_compat_blocked.json`
  (`blockers=[\"missing_evaluation_context_in_source\"]`, exit 2). Toàn bộ artifact Fix 03/05 cũ được kiểm kê trong
  `fix05_artifact_compat_report.json` (đều `context_present=false`, `ok_for_fix06_rescore_or_compare=false`) và
  chỉ dùng để đọc lại lịch sử, không dùng làm baseline A/B hợp lệ.
- Preset upload từ UI khớp 16/16 khóa với `UPLOAD_PARAMS` của `eval_upload_pipeline_ablation.py`
  (`preset_check.json`: diff rỗng; conf 0,45, NMS IoU 0,45, 640, agnostic NMS, fast_stream tắt).
  `fast_stream` vẫn được đo tách riêng trong acceptance, không dùng làm số liệu upload chính.

### 2.3 Rò rỉ dữ liệu / mức độc lập (băm file thực)

`scripts/_impl/fix06_leakage_audit.py` băm SHA256 byte thực của ảnh, nối `cluster_id`/`source` theo manifest Fix 04
(`leakage_audit.json/.csv`). Nguồn cũ là ảnh thực `external_train/train` (detector cũ, 8.125 ảnh / 8.067 SHA) và
`external_train/train + official82/train` (crop thật classifier v7, 8.444 SHA; không gồm template tổng hợp);
nguồn mới là `clean_det_v2`. Không có danh sách hash bất biến tại thời điểm train cũ nên nguồn cũ được đánh dấu
**chưa xác minh đầy đủ**; không tuyên bố độc lập tuyệt đối.

| Phần | Ảnh | Cụm | Box | Lớp có GT | Thiếu ID | Trùng ảnh nguồn detector cũ | Trùng ảnh nguồn classifier v7 | Trùng ảnh clean train v8 | Cụm trùng detector cũ | Cụm trùng classifier v7 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| clean train | 6.937 | 1.450 | 14.791 | 82 | — | 5.558 | 5.825 | 6.937 (chính nó) | 1.285 | 1.312 |
| clean val | 1.526 | 670 | 2.429 | 80 | 68, 73 | 1.223 | 1.268 | **0** | 571 | 588 |
| clean test | 1.515 | 661 | 2.289 | 79 | 66, 68, 73 | 1.200 | 1.265 | **0** | 568 | 583 |

- Loại toàn bộ cụm có nguồn detector cũ (`exclude_old_detector_train_clusters`): **val còn 103 ảnh / 99 cụm /
  138 box / 32 lớp**; **test còn 100 ảnh / 93 cụm / 137 box / 30 lớp**.
- Loại cụm có nguồn **cả hai bộ model cũ** (`external_train/train` + `official82/train`):
  **val còn 85 ảnh / 82 cụm / 109 box / 26 lớp**; **test còn 84 ảnh / 78 cụm / 110 box / 26 lớp**;
  mỗi phần thiếu 56 lớp (chi tiết ID trong JSON/CSV). Tập nhỏ này không đại diện đủ lớp, chỉ để tham khảo.
- Legacy official82: **val 685 ảnh trùng 539 ảnh** nguồn detector cũ (và 539 ảnh nguồn v7); **test 581 ảnh
  trùng 440 ảnh** (cả hai nguồn). Vì vậy `official82/test` không phải thước đo độc lập; Fix 06 không dùng nó
  để chọn ngưỡng.

### 2.4 Đóng băng tập phát triển nhỏ

`scripts/_impl/fix06_build_dev_set.py` → `dev_set_manifest.json`, `negatives_extra_50.json`:

- **12 ảnh cảnh** chọn tham lam theo phân tầng chỉ từ `preprocessing_output/clean_det_v2/val` (không dùng clean test,
  không dùng ảnh người dùng): kích thước box (<12, 12–<20, 20–<30, ≥30, rỗng), nhóm biển
  (cấm/cảnh báo/hiệu lệnh/chỉ dẫn/hỗn hợp/rỗng), mật độ (0/1/2/3+), độ sáng (tối/thường/sáng), hướng ảnh
  (tất cả ảnh dataset vuông; độ nghiêng không có nhãn nên ghi nhận giới hạn) và cảnh nền. Trường `source` trong
  manifest là tag nguồn gốc ban đầu (có thể `official82/test`, `external_train/...`) nhưng split sạch được chọn là `val`.
- **14 ca CPU cố định** đã chụp trước Fix 06 từ `codex_fix05_audit/cpu_cases.json` (2 bảng constructed board,
  3 ROI đơn, 3 ảnh nền, 6 ca thật: 0241/0599/0602/1062/1424/2481).
- **8 ảnh smoke âm** lấy từ **50 ảnh âm bổ sung độc lập** (`negatives_extra_50.json`, 50 ảnh, loại trừ 100 ảnh
  `negatives100` — trong đó có 4 hard negative `bg_00044/00136/00311/00214` — theo cả tên lẫn SHA256). Tập 50 ảnh
  này chưa dùng để chỉnh luật; 8 ảnh đầu chỉ dùng smoke test sau sửa, 42 ảnh còn lại chưa chạy.
- Không đưa ảnh clean test, ảnh tổng hợp/montage hay ảnh người dùng đã dùng chỉnh luật vào tập phát triển.

## 3. Trace, ghép GT–dự đoán và phân tích lỗi

### 3.1 Trace JSONL với ID ổn định

`scripts/_impl/fix06_trace_jsonl.py` xuất `trace_*.jsonl` gồm bản ghi `image`, `proposal`, `final_detection`:

- Ghép `proposal_id` ổn định từ base/multiscale/tile/fallback qua dedup/merge tới detection cuối.
- Có `source_shape_hw`, `content_bbox`, `letterbox`, S0/S2/yolo_input, tọa độ `det_bbox` → `source_bbox_raw` →
  `source_roi_box` (ROI thật) → `crop_box_padded`/`crop_shape_hw` (ROI đệm), `source_min_side`, `touches_edge`.
- Có raw/seg classifier top-5 + background objection, `green_guide_suppressed`, matcher, face, verifier probes,
  value_read/OCR, symbol/number refiner, cổng màu trước/sau, `pre_gate_code`/`final_code`, `bits`, code_source,
  `verified`/`needs_review`/`review_reason`, decision_chain.
- Ảnh inline `data:image/...` bị băm/thay bằng cờ hiện diện khi xuất mặc định; chỉ giữ ảnh khi bật
  `debug_images` có chủ đích, không đưa ảnh riêng tư vào repo.
- File mẫu: `trace_before_fix06.jsonl`, `trace_after_fix06.jsonl`, `trace_v8_negatives_default.jsonl`,
  `trace_v8_negatives_greenfix.jsonl`. Debug on/off cho cùng detection qua các test hiện có
  (`test_icon_regression.py::test_debug_toggle`, `test_upload_pipeline_regressions.py` đều pass).

### 3.2 Chính sách ghép 1–1

Greedy theo IoU ≥ 0,5 giảm dần; hòa IoU giữ thứ tự chèn (GT index nhỏ rồi det index nhỏ). All-GT và sign-only bỏ
GT ID 54/55 **sau khi ghép**, giữ ID 22; GT sai mã khác GT mất box. Chính sách được ghi trong
`config.matching_policy` của JSON eval mới.

### 3.3 Chẩn đoán theo bước và từng GT (đọc lại lịch sử, không đo mới)

- `val685_step_summary.json` + `val685_gt_step_diagnosis.csv` (từ `codex_v7_audit_20261215/gt_diagnosis.json`,
  val685 cũ, **không độc lập**, chỉ đọc lại): 1.985 GT biển, TP cuối 1.495, **sai mã 7**, **sót 483**
  (trong đó 169 GT không từng có box khớp, 195 GT mất box cuối ở S7, 93 ở S1, 22 ở S6, 3 ở S5, 1 ở S0).
  Diễn biến khớp đúng theo bước: S0 1696 → S1 1796 (+110/−10) → S2 1704 (0/−92) → S3 1704 → S4 1704 →
  S5 1706 (+9/−7) → S6 1703 (0/−3) → S7 1677 (0/−26) → S8 1495 (0/−182). Mất ròng lớn nhất ở S7→S8;
  GT mất ở S7→S8 theo kích thước: <8 px 13, 8–12 px 88, 12–20 px 35, 20–32 px 42, ≥32 px 4.
  7 GT sai mã được ghi rõ trong JSON (0241, 0599, 0602, 1062, 1121, 1424, 2481) — phân biệt với GT mất box.
- **Probe tiền xử lý detector** đọc lại (`probe_summary.json`, 1.985 GT): raw TP 1.770 / box dư 139;
  bilateral 1.755 / 129; CLAHE 1.701 / 97; both 1.692 / 92; adaptive 1.696 / 94. Không bật mặc định trim/CLAHE
  chỉ vì tăng TP; `letterbox_trim`/`small_raw_pad` vẫn `False`.

### 3.4 Ma trận nhầm classifier trên val

`confusion_val.json/.csv` đọc lại `per_crop` Fix 05 trên val (legacy code map ID37/31 khi tái lập artifact cũ,
không inference mới, không test):

- v7 top lỗi: P.131a→P.130 19; P.127-80→P.127-60 14; W.202b→W.202a 13; DP.135→background 12;
  I.434a→I.436 11. v8 top lỗi: P.127-80→P.127-90 28; P.131a→P.130 26; P.127-50→P.127-30 16;
  W.207a→W.205a 11.
- Nhóm hướng/giá trị/nhánh: P.130→P.131a 8 (v7) / 9 (v8) và P.131a→P.130 19 (v7) / 26 (v8);
  W.246a→W.245a 3 (v7); W.245a→W.245b 4 (v8); P.123a→P.137 1 (v7); P.123b→P.127-80 1 (v7);
  W.201b→W.202b 3 (v7). Chi tiết đầy đủ trong `focus_pairs`.

### 3.5 Dev set trước/sau (đo CPU mới, giữ nguyên model/params)

`dev_ab_before_after.json` (sau khi làm mới `probe_after_fix06.json` bằng code cuối): so 34 ảnh trên cùng code CPU,
**32 ảnh giữ nguyên detection**. 12 ảnh cảnh: all-GT **16 GT / 11 det / 9 matched / 9 TP / 0 sai / 7 sót /
2 dư**; sign-only **13 / 11 / 9 / 9 / 0 / 4 / 2**; 8 ảnh âm smoke: **0 det / 0 verified**. Chỉ đổi ở 2 ca do sửa
ánh xạ ID37/matcher:

- `0602.jpg`: box `[276,222,300,246]` `P.104` (review, yolo) → `CLS-37` (review, `model_class_id=37`,
  `code_source=yolo`, lý do `unconfirmed_mapping`); `P.117` giữ nguyên.
- `1424.jpg`: box `[296,167,347,217]` `P.104` verified/template cũ → `CLS-37` review
  (`unconfirmed_mapping`, không template, `model_class_id=37`); matcher bị chặn với candidate `P.107`
  score 0.604 / margin 0.022 (`matcher_blocked`, `reason=unconfirmed_yolo_mapping`); `P.127-40` verified giữ nguyên;
  2 box nhỏ (`P.130` 8×8, `R.302a` 10×9 small-sign rescue) giữ review, không verified.

## 4. Các sửa đổi và kết quả trước/sau

### 4.1 Công cụ đánh giá (đang bật, không đổi model runtime)

- `scripts/_impl/eval_cls_clean_holdout.py`: hạch toán đầy đủ box, coverage, boundary test; `--legacy-fix05-code-map`
  chỉ dùng tái lập artifact cũ.
- `scripts/_impl/fix06_eval_context.py`, `fix06_compare_eval.py`, `rescore_eval_json_fix05.py`,
  `eval_sign_only.py`, `eval_upload_pipeline_ablation.py`, `eval_clean_holdout_fix05.py`,
  `eval_gpu_regression_acceptance.py`: lưu context và chặn so sánh thiếu/lệch context.
- `scripts/_impl/fix06_leakage_audit.py`, `fix06_reaccount_cls_holdout.py`, `fix06_build_dev_set.py`,
  `fix06_trace_jsonl.py`, `fix06_cpu_probe.py`, `fix06_error_analysis.py`, `fix06_step_diagnosis.py`,
  `fix06_build_review_queue.py`.

### 4.2 Ánh xạ lớp, `model_class_id`, template, matcher và cứu biển nhỏ (đang bật)

- `backend/app/domain/catalog.py` dòng 607–642: giữ ID13→`P.104` verified và ID18→`P.123b` verified;
  ID37→`CLS-37`, ID31→`CLS-31`, `template_code=\"\"`, `unconfirmed_mapping=True`, `verified=False`, `mapped=False`,
  `name_vi` gốc của model. ID11 vẫn `CLS-11` chưa xác nhận; ID22 `W.209`; ID54/55 `CLS-54`/`CLS-55` non-sign.
  Kiểm tra 82 tên lớp model ánh xạ đủ 82 mã, **0 mã trùng nhau** (`catalog_audit.json`), không đổi thứ tự lớp checkpoint.
- `backend/app/services/vision_engine.py` dòng ~1327–1340: `_make_detection` không gán template QCVN cho nhãn
  unconfirmed/non-sign; thêm `model_class_id` vào mọi detection (giữ `class_id` gốc YOLO; fallback -1).
  Các script eval/compact và trace cũng xuất `model_class_id`.
- `vision_engine.py` dòng 2200–2230: matcher **không được ghi đè** khi YOLO+classifier consensus mạnh hoặc khi mã
  YOLO là ánh xạ chưa xác nhận (`unconfirmed_yolo_mapping`, ví dụ CLS-37/CLS-31); matcher rescue khi YOLO và classifier
  bất đồng trên mã đã xác nhận vẫn giữ (test `test_upload_pipeline_regressions::test_value_family_and_size_guard`
  và `test_root_cause_fixes` đều pass).
- Vì classifier v7/v8 vẫn dùng taxonomy cũ (không có lớp CLS-37/CLS-31), catalog gắn metadata
  `classifier_legacy_codes` cho ID37 `(\"P.104\",)` và ID31 `(\"P.123b\",)`. Metadata này **chỉ** cho phép
  `_small_sign_rescue_evidence` (dòng 5206–5335) dùng dự đoán classifier cũ làm bằng chứng cứu biển nhỏ **review-only**;
  output vẫn là `CLS-37`, `verified=False`, `needs_review=True`, không template. Nhờ vậy các biển ID37 nhỏ thật ở
  `1018.jpg`/`1026.jpg` (test Fix 03) không bị mất khi tách mã; test Fix 03 đã cập nhật kỳ vọng `P.104` → `CLS-37`
  cho đúng ánh xạ mới, không nới điều kiện rescue.
- Trước/sau: `0602.jpg` và `1424.jpg` chuyển P.104 → `CLS-37` review không template; `P.107` không còn xuất hiện
  ở 1424; 32/34 ảnh dev không đổi; các ca nhỏ `1018/1026` vẫn được giữ ở dạng review `CLS-37`.

### 4.3 Thử nghiệm `relative_classifier_crop` (mặc định TẮT)

- `vision_engine.py` dòng 1094–1130, 3860–3900, 4290–4345: tách crop ngữ cảnh (màu/hình học) khỏi crop classifier
  lấy từ box nguồn chính xác với đệm tương đối 12% mỗi chiều, tối thiểu 1 px, giữ tỉ lệ, kẹp sát biên; không rớt box
  qua cổng 16 px của crop ngữ cảnh, không dùng kích thước sau phóng to làm cạnh nguồn.
- Bằng chứng đọc lại từ audit trước Fix 06 (`probe_summary.json`, `crop_probe.json`): trên 1.985 GT biển,
  đệm runtime cũ đúng 1.466/1.985 so với đệm tương đối 1.729/1.985 (net +263; theo từng GT **+286 gained /
  −23 lost**). Theo kích thước: <8 px 62→144/228; 8–<12 px **189→323/397**; 12–<20 px **423→465/520**;
  20–<30 px 430→435/454; ≥32 px 362→362/386. Đây là bằng chứng lịch sử trên box GT, chưa phải xác nhận val
  đầy đủ của Fix 06.
- Test: 7,99/8/8,01 px, crop sát góc, box <8 không bị cổng 16 px của helper loại, tỉ lệ khung chữ nhật giữ nguyên.
  Cờ mặc định TẮT; muốn thử trên val: `eval_upload_pipeline_ablation.py --split val --set relative_classifier_crop=true ...`.

### 4.4 Thử nghiệm `concordant_review_gate` (mặc định TẮT)

- `vision_engine.py` dòng 66, 1406, 3241–3618, 5351–5535: chỉ khi bật `allow_concordant_review=True` (flag
  `concordant_review_gate`), không fallback, `yolo_code == cls_code == code`, `yolo_conf ≥ 0.50`,
  `cls_score ≥ 0.95`, `cls_margin ≥ 0.50`, `source_min_side ≥ 18`, có màu lõi đúng nhóm + cấu trúc + không phải
  hình vuông đỏ, mới giữ **review-only** (`verified=False`, `needs_review=True`, lý do/code_source
  `concordant_review_gate`). Không hạ ngưỡng toàn cục, không biến classifier thành điều kiện duy nhất.
- Ca `1424.jpg` proposal `[295,140,349,164]` (cạnh nội dung y=140, viền đen trên): default vẫn bị loại
  `color_gate_hopeless / no_independent_evidence` (`yolo P.130 0.5316`, `cls P.130 0.9991`); bật cờ cho thêm
  1 detection `P.130` review đúng box (`verified=False`, `needs_review=True`, lý do `concordant_review_gate`).
  Kiểm đối chứng 8×8 bất đồng (YOLO P.104 0.4756 vs classifier P.127-80 0.8604) bị `_color_gate_decision` từ chối
  cả khi bật cờ; detection 8×8 hiện có trong 1424 chỉ ở dạng review, không verified. Bằng chứng:
  `probe_1424_gate_on.json`, test Fix06.

### 4.5 Thử nghiệm `green_guide_require_cls` (mặc định TẮT)

- `vision_engine.py` dòng 4878–4890, 3116–3150: khi bật, nhánh `green_guide_like` chỉ được gán IE.* nếu có bằng
  chứng YOLO/classifier top đã là IE.* hoặc classifier top họ IE đủ ngưỡng (top IE ≥ 0,20); **không cấm toàn bộ
  IE.451**. Helper test xác nhận IE.* thật (classifier IE.451 0.8 hoặc IE top 0.25) được giữ, còn màu xanh đơn thuần
  với classifier P.106a 0.9 không được tự bịa IE.451.
- Trace 7 IE.451 trên `negatives100` của v8 (`v8_ie451_trace_summary.json`, `trace_v8_negatives_*.jsonl`):
  cả 7 đều là proposal **fallback** (`origin=fallback`, `yolo_code=null`, `yolo_conf=0`),
  `pre_gate_bits=[\"cls257\",\"green_guide_rule\"]`; classifier v8 top lần lượt P.131a (5 ảnh:
  .835/.988/.994/.953/.686), W.224 (.580), P.123b (.522) — không có IE nào, nhưng `green_guide_like` vẫn gán
  mặc định IE.451 và bỏ qua cổng màu.
- Trước/sau trên đúng 7 ảnh âm + `bienbao-1-1493093381.jpg` với staging v8 (`probe_v8_negatives_*.json`,
  `health` xác nhận nạp `model_staging\\cls_v8\\...`, CPU): mặc định **7 IE.451 trên 7 ảnh âm** (tổng 9 det gồm
  bienbao-1, 0 verified); bật cờ còn **0 detection trên 7 ảnh âm** và `bienbao-1` vẫn `W.246a + I.408` (không cải thiện
  ca này). v7 serving trên `bienbao-1` vẫn `W.245a` verified (`acceptance_baseline.json`, `test_icon_regression`).
- Đối chứng nền cây/bảng chữ/biển xanh thật: bộ test hiện có `test_upload_pipeline_regressions` kiểm text board,
  green tree, yellow leaf, red car/logo bị cổng graded từ chối (pass); 7 ảnh âm trên là fallback nền/bảng bị
  `green_guide_rule` kích hoạt nhầm; `bienbao-1` là biển xanh thật được giữ khi bật cờ. Chưa chạy sweep val đầy đủ
  cho cờ này nên giữ mặc định TẮT.

### 4.6 UI / ledger / audio

- `frontend/src/components/detectionLedger.js` dòng 32/59/77/94/140/211: hiển thị `Model class ID`; ẩn mẫu QCVN khi
  `has_template === false` hoặc thiếu URL (không ghép sai ảnh tham chiếu); thêm nhãn/lý do cho
  `concordant_review_gate`, phân biệt nguồn điểm, trạng thái cần duyệt và đã xác minh.
  `frontend/src/features/dashcamPage.js` dòng 531: không dùng `template_data_url` khi `has_template === false`;
  `speakAlert` vẫn chỉ chạy `isConfirmedDetection`.
- Không ẩn/lọc bớt box dư trên UI; không thêm cảnh báo/voice cho review. Node tests **12/12 PASS**, gồm test mới
  cho `concordant_review_gate` / template guard / review-only.

### 4.7 Tiền xử lý / viền / tọa độ

- Không đổi mặc định Fix 03 (`letterbox_trim=False`, `small_raw_pad=False`) và không tự bật chỉ vì tăng TP.
- `vision_engine.py` dòng 227/356: `detect_letterbox_content` + `compute_image_stats` giữ hệ tọa độ canvas gốc, chỉ
  dùng `content_bbox` cho thống kê khi cờ bật; debug ghi `content_bbox`/`letterbox`/`stats_full`/`stats_content`.
  Test mới kiểm tra ảnh có viền nhân tạo (bbox `[10,20,150,100]` giữ nguyên), cảnh tối không đồng nhất không bị cắt;
  ghi nhận giới hạn: khung tối phẳng đồng nhất có thể bị heuristic coi là viền nhân tạo. Các test ảnh không vuông/
  kích thước lẻ/sát biên/hai biển cạnh nhau/overlay sau resize tiếp tục pass trong bộ test hiện có.
- Không chạy lại sweep tiền xử lý detector mới trong Fix 06; số liệu raw/bilateral/CLAHE/adaptive ở mục 3.3 là đọc lại.

### 4.8 Hàng duyệt tay, dữ liệu đề xuất và giữ gate hiện có

- `review_queue/review_queue_fix06.json/.csv` + 184 crop JPG (14 crop cho 12 ca yêu cầu + 170 crop cho 86/89 nhóm
  xung đột nhãn; 3 nhóm còn lại có nhãn nhưng crop quá nhỏ/không tạo được nên vẫn giữ đường dẫn gốc + nhãn gốc).
  Không lấy prediction làm GT, không sửa ảnh/nhãn gốc. Mỗi ca ghi ảnh gốc, đường dẫn nhãn, box, crop, split sạch
  Fix 04, split nguồn và `cluster_id`:
  - `0241.jpg`: Fix04 val / clean val (nguồn external_train/train + official82/val), nhãn ID54 + ID20/P.124c;
    2 crop. Cần duyệt GT (bất đồng P.124c vs I.409).
  - `0602.jpg`: train / train (external_train/train + official82/val), nhãn ID21/P.124d + ID15/P.117; 2 crop.
  - `1121.jpg`: train / train (external_train/train + official82/val), nhãn ID11/CLS-11 chưa xác nhận; 1 crop.
  - `Road_sign,...Da_Lat.JPG`: `dataset/real_eval`, **không nằm trong split sạch Fix 04**; nhãn
    `dataset/real_eval/labels/labels_bundle.json` là R.303 (1 crop). `usage_manifest_review_v2.json` ghi ảnh đã
    dùng cho logic/test nên không phải ca độc lập; cần duyệt riêng.
  - Cụm `0388–0395` (đủ 8 ảnh): 0388 test, 0389 test, 0390 train, 0391 train, 0392 train, 0393 test, 0394 test,
    0395 val; mỗi ảnh 1 crop; nguồn gồm external_train và official82/test (riêng 0394 external_train/test +
    official82/test).
  - 89 nhóm xung đột SHA256 khác nhãn bị loại khỏi clean split; split nguồn theo đường dẫn:
    train 58, train+val 17, test+train 10, val 2, test 1, test+val 1; trạng thái `pending_manual_review`.
- `data_proposals.json`: 346 lớp classifier gồm background; **77 mã có crop thật trong manifest train**, **268 mã
  khác background chỉ có mẫu tổng hợp**; lớp hiếm detector train (ví dụ ID77 21 box, ID11 32 box, ID58 36 box,
  ID59 39 box, ID31/ID61 40 box); val thiếu ID68/73, test thiếu 66/68/73; đề xuất bổ sung dữ liệu thật theo lỗi nhầm
  (P.127-80/90/60, P.130/P.131a, W.202a/b, W.245a/246a + I.408, hard negatives cây/bảng xanh), thu crop thật cho
  nhóm chỉ tổng hợp và duyệt tay ID31/37/11 trước khi train. Không tự train, không sửa nhãn.
- Các gate hiện có (preview 8/8 không box thứ 9, board/needs_review bật/verified tắt; ROI R.308b/P.138/W.201a)
  được giữ bằng test hiện có (`test_icon_regression`, `test_fix_02_multiscale_and_verifier`, `test_recognition_cases`
  pass trong lượt full suite; `test_upload_pipeline_regressions` pass sau khi thu hẹp guard ở mục 5). Không sửa test
  để ép pass, chỉ cập nhật kỳ vọng mã ID37 mới (`CLS-37`) ở test Fix 03.

## 5. Kiểm thử, thời gian chạy và lệnh xác nhận tiếp

Lưu tại `test_run_summary.json`, `fix06_tests.log`, `frontend_tests.log`, `backend_tests_full_initial.json`,
`backend_tests_final_rerun.json`, `backend_tests_related.json`:

- `backend/tests/test_fix_06_current_audit.py`: **6/6 PASS**, 13,53s (log `fix06_tests.log`), gồm hạch toán
  7,99/8/8,01 + góc + số val/test thật, guard context, crop tương đối/mapping/trace, green guide helper + 1424 gate +
  alias rescue review-only, letterbox + cờ mặc định, runtime 1424 ID37→CLS-37 và cờ concordant.
- `node --test frontend\tests\*.test.mjs`: **12/12 PASS**, 0,26s (log `frontend_tests.log`), có test mới cho
  `concordant_review_gate` và template guard/review-only.
- **Backend liên quan:** lượt full 23 file ban đầu đạt 20/23 (606,01s) và phát hiện 3 lỗi:
  (1) `test_fix_06_current_audit.py` fail do file test trung gian chưa sửa cảnh đêm — đã hoàn thiện test;
  (2) `test_upload_pipeline_regressions.py` fail vì guard matcher ban đầu quá rộng chặn cả matcher rescue khi
  classifier bất đồng — đã thu hẹp guard còn consensus mạnh + mapping chưa xác nhận;
  (3) `test_fix_03_small_rescue_p2.py` fail vì kỳ vọng cũ P.104 cho ID37 và biển nhỏ ID37 bị mất khi tách mã —
  đã thêm alias rescue review-only, cập nhật kỳ vọng `CLS-37` và pass.
  Rerun **8/8 file bị ảnh hưởng/liên quan** sau sửa cuối: PASS 8/8, 98,34s (`test_fix_03_small_rescue_p2.py`,
  `test_fix_06_current_audit.py`, `test_upload_pipeline_regressions.py`, `test_root_cause_fixes.py`,
  `test_root_cause_metadata.py`, `test_fix_04_mapping_and_clean_split.py`, `test_fix_05_clean_retrain.py`,
  `test_v7_regressions.py`). 15 file còn lại đã pass trong full suite ban đầu trên các nhánh code không bị sửa cuối
  (`backend_tests_related.json` ghi rõ phase từng file; không tuyên bố rerun toàn bộ 23 file sau sửa cuối).
- **Chưa chạy (không gọi GPU/server inference trong lúc thực hiện Fix 06; detector sau đó đã train xong nhưng phiên
  này không tự chạy acceptance cho detector mới):** acceptance/val685/holdout/negatives sweep mới, test trên
  detector mới; không chạy lại acceptance v8/val full. Khi người vận hành cho phép, chạy tuần tự (với detector mới
  đặt `YOLO_MODELS_DIR`/staging phù hợp, không ghi đè `backend/models`):
  1. Baseline serving mới có context (không dùng `fix_03_small_rescue_p2` cũ):
     `$env:VISION_DEVICE='0'; .venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline_ablation.py --split val --out-json preprocessing_output\fix_06\<run_moi>\val685_current.json`
  2. Từng cờ mặc định TẮT, một lần một cờ, so với baseline bằng `fix06_compare_eval.py` có đăng ký đúng khóa khác:
     thêm `--set green_guide_require_cls=true`, `--set relative_classifier_crop=true`,
     `--set concordant_review_gate=true`; hoặc `--set letterbox_trim=true` (không bật cặp Fix 03).
  3. Kiểm tra lại negatives100 cho v8 staging (đặt `YOLO_MODELS_DIR` trước khi chạy Python nếu muốn dùng staging):
     `eval_upload_pipeline_ablation.py --split val --limit 1 --names 0241.jpg --negatives preprocessing_output\qcvn257_cls\val\background --negatives-limit 100 --set green_guide_require_cls=true --out-json ...`
     hoặc `eval_gpu_regression_acceptance.py --out-json ... --negatives-dir preprocessing_output\qcvn257_cls\val\background --negatives-limit 100 --negatives-strict-zero`.
  4. Chạy lại `eval_cls_clean_holdout.py --out-json <mới>` khi muốn đo crop classifier với ánh xạ Fix06 (không sửa JSON cũ);
     thêm `--legacy-fix05-code-map` nếu muốn tái lập artifact Fix 05.
  5. CPU nhanh sau mọi sửa: `VISION_DEVICE=cpu CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 .venv\Scripts\python.exe backend\tests\test_fix_06_current_audit.py`
     và `node --test frontend\tests\*.test.mjs`.

## 6. Trạng thái train, giới hạn, lỗi còn lại và model nên dùng

- **Train đã hoàn tất sau khi resume theo yêu cầu:** trước đó lượt resume2 (PID 36164) bị timeout shell nền
  7200 giây (`SIGTERM`) ở epoch 52/70 khoảng 3% (33/868 batch), `results.csv` khi đó ghi tới epoch 51; Fix 06 không
  can thiệp. Lượt resume3 từ `weights/last.pt` (PID 8328, `train_det_v2_resume3.log`) chạy tiếp từ epoch 52 và hoàn
  tất 19 epoch trong 1,107 giờ; `results.csv` có đủ tới epoch 70/70, không còn tiến trình train. Weights mới:
  `runs/vn_traffic_yolov8s_clean_v2/weights/best.pt` (`1ee5d923…b30ff`, 22.607.332 byte, đã strip optimizer) và
  `last.pt` (`78fea605…a9e5`). Log kết thúc có `19 epochs completed` + `Results saved`, không có Traceback/CUDA OOM
  (wrapper shell báo exit 1 do cảnh báo stderr `expandable_segments` của PowerShell). Validation cuối của `best.pt`
  trên clean val 1.526 ảnh/2.429 box đạt P 0,872, R 0,808, mAP50 0,871, mAP50-95 0,732 — đây là mAP detector, chưa
  phải acceptance upload E2E. Chưa deploy/thay checkpoint phục vụ; cần so sánh acceptance/upload theo Fix 06 trước
  khi xem xét thay. Không dùng staging cũ/`_incomplete_epoch2`.
- **Khuyến nghị model:** **GIỮ NGUYÊN** `backend/models/best.pt` (`a57ea692…94ec`) và
  `backend/models/best_cls257.pt` (`09b5bd8d…90e6`). Không deploy v8/clean detector trong phiên này.
  Lý do: v8 trượt acceptance 5/7 so với v7 7/7 (`real_eval_6`: v7 TP6/sai0/sót1/dư2, verified TP6; v8 TP5/sai1/sót1/dư3,
  verified TP4); `negatives100` v8 có 7 ảnh/7 detection IE.451 (0 verified) nên fail strict zero; v8 đổi
  `W.245a → W.246a + I.408` ở `bienbao-1` trong khi v7 giữ `W.245a` verified; detector sạch chưa hoàn tất;
  chưa có val xác nhận cho các cờ mới. Mặc dù v8 top-1 trên tổng crop chấm được nhích nhẹ (87,58% so với 87,08%)
  và top-5 cao hơn, v8 vẫn kém ở các ca acceptance/cận biên và chưa đủ điều kiện thay.
- **Lỗi/giới hạn còn lại:** `0241.jpg` (bất đồng nhãn P.124c vs I.409, cần duyệt GT); `0602.jpg` (che khuất, ID37
  nay review); `1121.jpg` (ID11 chưa xác nhận); ảnh Đà Lạt (nhãn R.303 nhưng đã dùng cho logic/test, cần duyệt);
  1424 P.130 chỉ được giữ khi bật cờ concordant; v8 `bienbao-1` W.246a+I.408; 268 mã classifier chỉ có mẫu tổng hợp;
  nguồn train cũ chưa xác minh đầy đủ; chưa có tập xác nhận độc lập đủ lớp; ảnh dataset vuông nên chưa phân tầng
  độ nghiêng; chưa chạy xác nhận GPU cho các cờ mặc định TẮT; 3 nhóm xung đột nhãn không tạo được crop nhưng vẫn có
  đường dẫn gốc + nhãn để duyệt.
- **File sửa chính:** `backend/app/domain/catalog.py` (dòng 607–642), `backend/app/services/vision_engine.py`
  (dòng ~66–72 mặc định cờ, 227/356 letterbox, 1094–1130 crop tương đối, 1327–1340 `model_class_id`/template,
  2200–2230 matcher guard, 3116–3150 & 4878–4890 green guide, 3241–3618 & 5351–5535 concordant,
  3860–3905/4290–4345 ROI/crop, 5206–5335 alias rescue), `frontend/src/components/detectionLedger.js`,
  `frontend/src/features/dashcamPage.js` (dòng 531), `scripts/_impl/` (các script fix06 + cập nhật eval/rescore/
  eval_sign_only/eval_upload/eval_clean/eval_gpu), `backend/tests/test_fix_06_current_audit.py`,
  `backend/tests/test_fix_03_small_rescue_p2.py` (kỳ vọng CLS-37), `backend/tests/test_root_cause_metadata.py`,
  `backend/tests/test_fix_04_mapping_and_clean_split.py`, `frontend/tests/detectionLedger.test.mjs`.
- **Artifact chính trong `preprocessing_output/fix_06/20261216_current_audit/`:** `baseline_lock.json`,
  `cls_box_accounting.json`, `cls_holdout_coverage_recomputed.json/.csv`, `leakage_audit.json/.csv`,
  `val685_baseline_compat_blocked.json`, `fix05_artifact_compat_report.json`, `dev_set_manifest.json`,
  `negatives_extra_50.json`, `probe_before_fix06.json`, `probe_after_fix06.json`, `probe_1424_gate_on.json`,
  `probe_v8_negatives_default.json`, `probe_v8_negatives_greenfix.json`, `trace_*.jsonl`,
  `v8_ie451_trace_summary.json`, `confusion_val.json/.csv`, `dev_ab_before_after.json`,
  `historical_step_summary.json`, `val685_step_summary.json`, `val685_gt_step_diagnosis.csv`,
  `catalog_audit.json`, `checkpoint_hash_verification.json`, `train_status_final.json`, `data_proposals.json`,
  `preset_check.json`, `test_run_summary.json`, `backend_tests_*.json`, `fix06_tests.log`, `frontend_tests.log`,
  `review_queue/`.
