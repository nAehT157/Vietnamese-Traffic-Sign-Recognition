# Báo cáo cuối — chốt YOLOv8s cũ, sửa pipeline, đánh giá và dọn checkpoint

## 1. Quyết định model

- Detector chính thức: **`backend/models/best.pt` (YOLOv8s cũ)**.
- Bản sao cùng trọng số: `backend/models/best_backup_old.pt`.
- Classifier giữ nguyên: `backend/models/best_cls257.pt` (344 lớp).
- Hash kiểm tra:

| File | SHA256 |
|---|---|
| `backend/models/best.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` |
| `backend/models/best_backup_old.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` |
| `backend/models/best_cls257.pt` | `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` |

Không train lại, không deploy model mới, không sửa dataset/nhãn gốc.

## 2. Sửa inference/device

- `vision_engine.py` chọn thiết bị rõ ràng (`VISION_DEVICE=cpu` ép CPU; auto dùng CUDA nếu torch báo có).
- Detector truyền `device=` vào `predict`; classifier cũng vậy.
- Khi lỗi thiết bị/suy luận: ghi log, thử CPU **một lần**, ghi `fallback_events`; nếu CPU cũng lỗi thì trả lỗi suy luận, không nhầm với “không có biển”.
- Payload có `inference.status` (`ok`/`no_sign`/`fallback_cpu`/`error`), `detector_device`, `classifier_device`, `errors`, `fallback_events`.
- Health/bootstrap trả thiết bị thực tế.
- Frontend `detectPage.js` hiển thị device, CPU fallback, lỗi suy luận.
- Test: `backend/tests/test_inference_device.py` — giả lập `Invalid device id`, ép CPU, CPU failure, và YOLO thật chạy CPU.

## 3. Đánh giá 581 ảnh official82/test (CPU)

Cùng YAML/split/imgsz 640/batch 8/NMS IoU 0.7/agnostic NMS. AP ở conf 0.001; số sót ở ngưỡng upload 0.45. Đây là benchmark detector-only, không phải pipeline upload.

| Model | SHA256 | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| Cũ `best_backup_old.pt` | `A57EA692…` | 0.9048 | 0.8860 | 0.9126 | **0.6906** |
| Mới `vn_nezahat_finetune/best.pt` | `60442CE5…` | 0.6978 | 0.6242 | 0.6331 | **0.4663** |

Tại conf upload 0.45:

| Model | GT box | Box dự đoán | Sót tổng | Không box | Sai mã |
|---|---:|---:|---:|---:|---:|
| Cũ | 1712 | 1670 | **174** | 150 | 24 |
| Mới | 1712 | 1235 | **698** | 549 | 149 |

- Δ mAP50-95 = **-0.2243**; Δ số sót = **+524**.
- Báo cáo đầy đủ: `preprocessing_output/compare_models_final_review_v2.json`
- Báo cáo đọc: `docs/COMPARE_MODELS_FINAL_REVIEW_V2.md`
- AP50 từng lớp: có trong JSON/MD; lớp không có GT ghi `N/A`.
- Confusion matrix: các file trong `preprocessing_output/model_compare_review_v2/` đã bị một lượt smoke 3 ảnh ghi đè, **không còn khớp full 581 ảnh**. Báo cáo giữ số liệu full run nhưng bỏ đường dẫn matrix sai; `compare_models.py` đã được sửa để dùng `run_id` riêng, không ghi đè matrix cũ.
- Xác minh: 581 ảnh, 1712 GT box, 2 hash khác nhau, class order khớp.

## 4. Kiểm tra 6 ảnh hồi quy

Cùng preset upload, cùng checkpoint cũ/mới:

| Model | TP | Sai mã | Sót | Dư | E2E | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cũ | 6 | 0 | 1 | 2 | 0.857 | 0.750 |
| Mới | 4 | 1 | 2 | 2 | 0.571 | 0.571 |

Chi tiết:

- **P.125**: cũ đúng `P.125` từ YOLO; mới không có proposal YOLO, fallback QCVN trả `DP.133`.
- **P.106a**: cũ đúng; mới bỏ sót (`box_too_small` ở multiscale).
- **I.422a trên bảng chữ**: cũ không còn; mới fallback sinh thêm `I.422a` trong `duong-sat.jpg`.
- **R.303**: cả hai trả đúng mã `R.303`, nhưng GT cũ `[92,100,132,140]` rộng/lệch nên IoU < 0.5; không tự sửa GT.
- **W.245a / W.202b / W.211a**: cũ giữ đúng; mới vẫn đúng W.245a/W.202b/W.211a nhưng mất P.106a.
- Debug nguồn/crop/segmentation/classifier/verifier/fallback:
  - `dataset/real_eval/debug_final_old/`
  - `dataset/real_eval/debug_final_new/`
- Report:
  - `dataset/real_eval/report_real6_old_final_review_v2.json`
  - `dataset/real_eval/report_real6_new_final_review_v2.json`

Đây là tập hồi quy/đã xem, không phải test độc lập; không dùng để chọn ngưỡng rồi báo accuracy tổng quát.

## 5. Audit dữ liệu

- Report: `docs/SPLIT_AUDIT_FINAL_REVIEW_V2.md`, `preprocessing_output/split_audit_final_review_v2.json`.
- Official82:
  - train 1925 ảnh / 4611 box / 44 lớp
  - val 685 / 2090 / 44 lớp
  - test 581 / 1712 / 41 lớp
- Clean-ext verified train: 8005 ảnh / 14607 box / **82 lớp**.
- Không có MD5 trùng trong official82; gần trùng dHash ≤6 bit: train-val 270, train-test 78, val-test 10.
- Không phát hiện nhóm box mâu thuẫn cùng class ID trong official82.
- Đã xuất bảng support đầy đủ 82 lớp (0 = không có box) trong `docs/SPLIT_AUDIT_FINAL_REVIEW_V2.md`.
- Đã xuất 361 ảnh đối chiếu cặp gần trùng: `preprocessing_output/near_duplicates_final_review_v2/index.html`; riêng 78 cặp train-test: `train_test_pairs.json`. Gồm 3 cặp train-val dHash trùng hoàn toàn nhưng MD5 khác; audit cũ loại distance 0 nên ghi 270.
- Cặp có tập lớp khác nhau: train-test **5/78**, train-val **76/273**, val-test **2/10**; 5 cặp train-test được liệt kê trong `docs/NEAR_DUPLICATE_REVIEW_V2.md`. Đây là nghi vấn cần duyệt tay, không kết luận nhãn sai.
- Đã tạo công cụ duyệt 15 ảnh chưa confirmed: `dataset/real_eval/review_unconfirmed.html` (15 ảnh, có cờ ưu tiên). R.303/bảng Đà Lạt: `docs/DA_LAT_REVIEW_V2.md` + overlay zoom.
- Không tự xóa/gộp/sửa ảnh hay nhãn.
- Đề xuất: giữ holdout gốc; bổ sung ảnh thật cho lớp vắng/ít; chia theo ảnh nguồn/cảnh; không augmentation tập test; kiểm tra box cùng class trước khi gộp.

## 6. Quản lý checkpoint và deploy

- `scripts/train_yolo.py` chỉ copy `best.pt` vào `backend/models/` khi có **`--deploy`**.
- `scripts/_impl/train_clean_ext.py` đã bỏ `--no-deploy`; chỉ deploy khi có **`--deploy`**, mặc định chỉ ghi `runs/<run-name>/`.
- `train_official82.py` và `train_qcvn257_cls.py` không ghi `backend/models`; mỗi lượt có `--run-name`/timestamp và `exist_ok=False`.
- Mỗi lượt train mới có thư mục riêng; resume giữ tên run cũ.
- `metrics.json` được ghi trong thư mục run, gồm hash checkpoint, hash YAML train/eval, split, manifest, cấu hình.
- `backend/models/metrics.json` dùng schema 2: `model.sha256` + `evaluation`; backend chỉ trả metrics khi hash khớp checkpoint đang nạp. Bản ghi cũ `metrics_backup_old.json` được giữ để đối chiếu, không hiển thị.

## 7. Xóa checkpoint model mới

Điều kiện trước xóa đã kiểm tra bằng `Get-FileHash -Algorithm SHA256`:

- Report 581 ảnh tồn tại; hai hash khác nhau; đủ 581 ảnh.
- `best.pt` và `best_backup_old.pt` đúng hash `A57EA692…`.
- `best.pt` mới đúng `60442CE5…`; `last.pt` đúng `1133EDD3…`.
- Cả hai nằm đúng trong `runs/detect/runs/vn_nezahat_finetune/weights`.
- Train đã kết thúc; không có process train.
- Code backend/scripts/frontend không tham chiếu đường dẫn sắp xóa.

Đã xóa đúng hai file:

- `runs/detect/runs/vn_nezahat_finetune/weights/best.pt`
- `runs/detect/runs/vn_nezahat_finetune/weights/last.pt`

Log kiểm tra: `preprocessing_output/checkpoint_deletion_final_review_v2.json`.

Đã giữ: toàn bộ `backend/models`, classifier, pretrained, dataset, `results.csv`, log, ảnh/báo cáo và các lượt train khác. Thư mục `weights/` vẫn tồn tại nhưng rỗng.

Sau xóa:

- `best.pt` vẫn `A57EA692…`, `best_backup_old.pt` vẫn `A57EA692…`.
- Chạy một ảnh P.125 qua YOLO: 82 lớp, classifier 344 lớp, device CPU, `inference.status=ok`, kết quả `P.125` từ `YOLO`.

## 8. Test đã chạy (CPU)

Tất cả PASS với `VISION_DEVICE=cpu`:

- `backend/tests/test_inference_device.py`
- `backend/tests/test_metrics_provenance.py`
- `backend/tests/test_train_safety.py`
- `backend/tests/test_eval_target.py`
- `backend/tests/test_real_eval_partition.py`
- `backend/tests/test_bbox_and_pipeline.py`
- `backend/tests/test_recognition_cases.py`
- `backend/tests/test_sign_segmentation.py`
- `backend/tests/test_postprocessing.py`
- `backend/tests/test_vision_api.py`
- `backend/tests/test_data_integrity.py`

Lưu ý: trong môi trường này `CUDA_VISIBLE_DEVICES=""` không đủ để torch ẩn GPU; các lần test cuối đã đặt thêm `VISION_DEVICE=cpu` và compare tool dùng `device="cpu"`.

## 9. Lỗi còn tồn tại / cần duyệt

1. GT R.303 trong real_eval vẫn rộng/lệch; cần người duyệt lại box, không tự sửa.
2. Bảng hướng phải Đà Lạt chưa có nhãn xác nhận (`I.452?`).
3. 15/21 ảnh real_eval chưa confirmed; không có tập independent để báo accuracy tổng quát.
4. Model mới đã bị xóa theo bằng chứng; nếu muốn thử lại cần train lượt mới có `--run-name` riêng và chỉ deploy khi có `--deploy`.
5. 38 lớp vắng val và 41 lớp vắng test (trong 82 lớp); cần bổ sung ảnh thật trước khi đánh giá lại.
6. Các cặp gần trùng dHash đã xuất ảnh nhưng chưa có quyết định giữ/loại; không tự xóa.
7. Confusion matrix full 581 ảnh của lượt so sánh cũ đã bị smoke ghi đè; không dùng các file hiện có làm bằng chứng full run.
8. Pipeline upload có recall thấp trên official82/test vì 886/1712 GT box <20 px bị lọc theo thiết kế; cần cải thiện riêng cho ảnh crop nhỏ nếu dùng tập này làm thước đo giao diện.

## 10. Đường dẫn chính

- Giao thức đánh giá: `docs/EVALUATION_PROTOCOL.md`
- So sánh model: `preprocessing_output/compare_models_final_review_v2.json`, `docs/COMPARE_MODELS_FINAL_REVIEW_V2.md`
- Audit split: `docs/SPLIT_AUDIT_FINAL_REVIEW_V2.md`
- Near-duplicate: `preprocessing_output/near_duplicates_final_review_v2/index.html`, `docs/NEAR_DUPLICATE_REVIEW_V2.md`
- Duyệt 15 ảnh chưa confirmed: `dataset/real_eval/review_unconfirmed.html`
- Đà Lạt / R.303: `docs/DA_LAT_REVIEW_V2.md`
- Pipeline upload: `preprocessing_output/upload_pipeline_eval_final_review_v2.json`, `preprocessing_output/upload_pipeline_subsets_final_review_v2.json`, báo cáo tổng hợp `docs/UPLOAD_PIPELINE_ABLATION.md`
- Real 6 ảnh: `dataset/real_eval/report_real6_old_final_review_v2.json`, `report_real6_new_final_review_v2.json`
- Debug: `dataset/real_eval/debug_final_old/`, `debug_final_new/`
- Báo cáo này: `docs/FINAL_REVIEW_V2_REPORT.md`

## 11. Rà soát cuối (metrics, train safety, tài liệu)

- Đã đối chiếu `backend/models/best.pt` với hash `A57EA692…` trước khi dùng metrics.
- `backend/models/metrics.json` đã chuyển sang schema 2, chỉ chứa kết quả official82/test có nguồn; không còn hiển thị 99.12%.
- Backend `/api/v1/bootstrap` kiểm tra SHA256 checkpoint trước khi trả `trained_metrics`; nếu lệch, trả `trained_metrics=null` + `trained_metrics_status`.
- Frontend hiển thị tập đánh giá, cấu hình benchmark, ngưỡng upload detector-only và cấu hình huấn luyện tách biệt; không hardcode số.
- Đã rà soát toàn bộ script train: không script nào tự ghi `backend/models/best.pt` nếu thiếu `--deploy`.
- Đã cập nhật `README.md` và thêm `docs/EVALUATION_PROTOCOL.md`; các báo cáo cũ giữ làm lịch sử, không dùng làm điểm hiện tại.
- Test/regression được chạy lại trên CPU sau thay đổi (xem mục 8 và log test cuối).
- Các process `backend/main.py` đang chạy từ trước cần **restart** để nạp logic kiểm tra metrics mới; nếu không, giao diện vẫn dùng code cũ trong bộ nhớ.

## 12. Đánh giá riêng pipeline upload (581 ảnh)

Preset đúng giao diện: `yolo_conf=0.45`, `yolo_iou=0.45`, `imgsz=640`, agnostic NMS, Bilateral + CLAHE, tiling/multiscale, classifier 344 lớp + fallback.

| Nhóm | Detection recall | E2E recall | Precision |
|---|---:|---:|---:|
| Tất cả box trả ra | 0.2039 | 0.1711 | 0.5712 |
| Verified (không needs_review) | 0.1484 | 0.1303 | 0.6617 |

- 513 detection / 1712 GT; TP 293, sai mã 56, sót 1363, dư 164.
- **886/1712 GT box** có cạnh ngắn <20 px; pipeline chủ động loại box <20 px. Trên subset GT ≥20 px: detection recall 0.4019, E2E 0.3402; subset ≥30 px: 0.4975 / 0.4250.
- Đây là domain mismatch với ảnh crop nhỏ của official82/test, không phải mAP detector. Không thay ngưỡng để tăng điểm.
