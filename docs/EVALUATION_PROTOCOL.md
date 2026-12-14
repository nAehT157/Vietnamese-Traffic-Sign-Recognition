# Giao thức đánh giá & nguồn số liệu

Tài liệu này chốt **cấu hình nào sinh ra con số nào**. Mọi báo cáo/README phải trích dẫn đúng mục này; không trộn benchmark detector với pipeline upload.

## 1. Checkpoint được đánh giá

| Vai trò | Tệp | SHA256 |
|---|---|---|
| Detector chính thức | `backend/models/best.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` |
| Bản sao đối chiếu | `backend/models/best_backup_old.pt` | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` |
| Classifier tầng 2 | `backend/models/best_cls257.pt` | `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` |

`backend/models/metrics.json` chỉ được backend trả về khi `model.sha256` khớp hash thực tế của checkpoint đang nạp. Nếu không khớp, `/api/v1/bootstrap` trả `trained_metrics=null` và `trained_metrics_status.state` là `mismatch`/`legacy`/`unverified`.

## 2. Benchmark detector (official82/test)

- Công cụ: `scripts/_impl/compare_models.py`
- Lệnh gốc: Ultralytics `model.val(...)`
- Split: `test` của `preprocessing_output/data_official82.yaml`
- Ảnh: **581**; GT box: **1712**; lớp có GT: **41/82**
- `imgsz=640`, `batch=8`, `device=cpu`, `agnostic_nms=True`
- AP conf: **0.001**
- NMS IoU: **0.7**
- mAP@0.5:0.95 dùng matching IoU tiêu chuẩn của Ultralytics (0.5 → 0.95), **không** phải “IoU 0.7”.
- Chỉ detector; không classifier, không fallback, không tiling.

Kết quả (model cũ):

| Chỉ số | Giá trị |
|---|---:|
| Precision | 0.9048 |
| Recall | 0.8860 |
| mAP@0.5 | 0.9126 |
| mAP@0.5:0.95 | 0.6906 |

Nguồn: `preprocessing_output/compare_models_final_review_v2.json`; báo cáo: `docs/COMPARE_MODELS_FINAL_REVIEW_V2.md`.

### 2.1. Ngưỡng upload trong benchmark

Bảng `upload` của compare report dùng `conf=0.45` nhưng vẫn **NMS IoU 0.7** và **chỉ detector**. Đây là “detector tại conf upload”, không phải pipeline upload:

| Chỉ số | Giá trị |
|---|---:|
| Precision | 0.9229 |
| Recall | 0.8860 |
| mAP@0.5 | 0.8763 |
| mAP@0.5:0.95 | 0.6676 |
| Box dự đoán | 1670 |
| Sót / không box / sai mã | 174 / 150 / 24 |

## 3. Pipeline upload thực tế

- Công cụ: `scripts/_impl/eval_upload_pipeline.py`
- Preset giống `frontend/src/core/appState.js`:
  - `detector_mode="yolo"`
  - `yolo_conf=0.45`
  - `yolo_iou=0.45`
  - `yolo_imgsz=640`
  - `agnostic_nms=True`
  - Bilateral + CLAHE như giao diện
  - Tiling/multiscale mặc định của `process_frame`
  - Classifier 344 lớp + fallback QCVN
- Đầu ra: `preprocessing_output/upload_pipeline_eval_final_review_v2.json` + báo cáo tổng hợp `docs/UPLOAD_PIPELINE_ABLATION.md`.
- Đo end-to-end theo mã QCVN: một GT chỉ được tính TP khi box khớp IoU ≥ 0.5 **và** mã trả về trùng mã GT.

Kết quả full 581 ảnh (CPU):

| Nhóm | Detection recall | E2E recall | Precision |
|---|---:|---:|---:|
| Tất cả box trả ra | 0.2039 | 0.1711 | 0.5712 |
| Verified (không needs_review) | 0.1484 | 0.1303 | 0.6617 |

`official82/test` có **886/1712** GT box cạnh ngắn <20 px; pipeline chủ động loại box <20 px. Trên subset GT ≥20 px: detection recall **0.4019**, E2E **0.3402**. Đây là lý do không được so trực tiếp con số này với mAP detector. Chi tiết: `preprocessing_output/upload_pipeline_subsets_final_review_v2.json`.

## 4. Vì sao không so trực tiếp 0.7 với 0.45?

- `0.7` và `0.45` là **NMS IoU** (ngưỡng gộp box trùng), không phải ngưỡng matching của mAP.
- Benchmark dùng AP conf 0.001 để vẽ đường cong; upload dùng conf 0.45 để hiển thị.
- Upload có thêm classifier/fallback/tiling; các bước này có thể sửa mã, thêm hoặc bỏ box.
- Vì vậy:
  - **Không** dùng mAP 0.6906 để nói “pipeline upload đạt 69%”.
  - **Không** dùng kết quả upload để so với mAP của Ultralytics.
  - Chỉ so sánh hai lần chạy khi cùng checkpoint, cùng split, cùng preset.

## 5. Bản ghi cũ 99.12%

`backend/models/metrics_backup_old.json` có:

```json
{"precision": 0.9606, "recall": 0.9785, "map50": 0.9912, "map50_95": 0.7784}
```

Đây là bản ghi **validation trong lúc train** (epoch 100, imgsz 800, batch 4), không phải official82/test và không có manifest/hash trong file cũ. Bản ghi này được giữ để đối chiếu lịch sử, **không hiển thị** trong giao diện và không dùng trong báo cáo kết quả hiện tại.

## 6. Kiểm tra hash trước khi dùng số

```powershell
Get-FileHash -Algorithm SHA256 backend\models\best.pt,backend\models\best_cls257.pt
```

Nếu hash không khớp bảng trên, dừng lại: số liệu trong `metrics.json`/báo cáo không còn đại diện cho checkpoint đang dùng.
