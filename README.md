# VN-TSR — Hệ thống Nhận dạng Biển báo Giao thông Việt Nam trên Ảnh tĩnh

> **Đồ án cuối kỳ môn Xử lý ảnh số (Đề tài 19): Hệ thống nhận dạng biển báo giao thông Việt Nam (QCVN 41:2019/BGTVT) cho ảnh tĩnh, kết hợp chuỗi tiền xử lý OpenCV 5 bước (`S0 → S4`) và suy luận Ultralytics YOLO.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV 4.x](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF.svg?style=flat-square)](https://docs.ultralytics.com/)
[![Flask REST API](https://img.shields.io/badge/Flask-RESTful%20API-000000.svg?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)

---

## 1. Phạm vi & kiến trúc hiện tại

**VN-TSR** xử lý **ảnh tĩnh** qua REST API lõi (JPG/PNG/WebP/BMP, kéo thả, dán clipboard `Ctrl+V`, hoặc chọn cảnh mẫu QCVN). Giao diện hiện có **3 tab**:

1. **Phòng nhận diện ảnh tĩnh** — upload/kéo thả, xem box, nhật ký và mẫu QCVN.
2. **Bàn phân tích xử lý ảnh S0–S4** — xem từng bước tiền xử lý, histogram và so sánh.
3. **Mô phỏng Camera & Thực nghiệm** — Auto Drive trên 6 cảnh QCVN, video hành trình hoặc webcam; mỗi frame gửi `POST /api/v1/process` với `params.fast_stream = true` để bỏ ảnh S0–S4/histogram và giữ latency thấp. Không có endpoint `/api/v1/dashcam`; `health.scope` vẫn là `static-image`.

```text
Frontend Web SPA (frontend/, ES Modules)
       │  HTTP JSON / Multipart RESTful API (/api/v1/*)
       ▼
Flask RESTful API Service (backend/app/api/v1_routes.py :5050)
       │
       ├──► Tiền xử lý ảnh OpenCV (giữ cạnh dài tối đa 1280 px)
       │      ├─ S0: ảnh tĩnh đầu vào & giả lập suy giảm môi trường
       │      ├─ S1: lọc song phương bảo toàn biên (Bilateral)
       │      ├─ S2: CLAHE kênh L (CIE LAB) + histogram
       │      └─ S3: phân đoạn màu HSV + hình thái học + Canny
       │
       └──► Phát hiện & phân loại (S4)
              ├─ Detector chính thức: backend/models/best.pt — YOLOv8s, 82 lớp
              ├─ Classifier tầng 2: backend/models/best_cls257.pt — 344 lớp
              ├─ OpenCV baseline: tương quan NCC không âm, lọc chặt
              └─ Hybrid: YOLO chính + OpenCV cho cảnh đồ họa QCVN
```

**Luồng nhanh cho Tab 3** (`fast_stream=true`): giới hạn cạnh dài 960 px, tắt tiling/multiscale/fallback, `yolo_imgsz ≤ 640`, tối đa 1 lượt OCR; classifier QCVN chỉ chạy nhánh crop gốc (bỏ nhánh segment/warp tốn thêm một lượt suy luận), matcher mẫu cấm bỏ qua với biển không thuộc nhóm cấm. Kết quả vẫn có `detections` + `resolution` + `timing` và thumbnail ROI/mẫu 96×96, nhưng `stages: []`, `histograms: {}` và không encode 5 ảnh base64. Luồng ảnh tĩnh đầy đủ của Tab 1–2 giữ nguyên fallback, tiling, multiscale và S0–S4.

### Model chính thức

| Thành phần | Tệp | Lớp | SHA256 |
|---|---|---:|---|
| Detector | `backend/models/best.pt` | 82 | `A57EA692A4530A3047D85413E9339B30DC826E19E5BECBDEFCB9D7D9FCAE94EC` |
| Classifier | `backend/models/best_cls257.pt` | 344 | `89DF06D9F950F9DC1A38815201D1742341215C0B7E4D662B57514C5F511CF1D6` |

Không có script nào tự động ghi đè `backend/models/best.pt`. Chỉ `scripts/train_yolo.py --deploy` và `scripts/train_models.py clean-ext --deploy` mới copy checkpoint mới vào vị trí triển khai.

---

## 2. Kết quả đã xác minh & nguồn số liệu

### 2.1. Detector trên `official82/test` (581 ảnh)

Nguồn: `preprocessing_output/compare_models_final_review_v2.json` · báo cáo đọc: `docs/COMPARE_MODELS_FINAL_REVIEW_V2.md`.

| Chỉ số | Giá trị |
|---|---:|
| Precision | **0.9048** |
| Recall | **0.8860** |
| mAP@0.5 | **0.9126** |
| mAP@0.5:0.95 | **0.6906** |
| Ảnh test | **581** |
| Ground-truth box | **1712** |
| Lớp có GT | **41 / 82** |

Cấu hình đo: CPU, `imgsz=640`, `batch=8`, AP conf `0.001`, **NMS IoU `0.7`**, agnostic NMS, chỉ detector. Đây **không phải** điểm của pipeline upload đầy đủ.

Tại ngưỡng upload `conf=0.45` (vẫn NMS IoU `0.7`, chỉ detector): precision `0.9229`, recall `0.8860`, mAP@0.5 `0.8763`, mAP@0.5:0.95 `0.6676`, 174/1712 box bị sót.

### 2.2. Pipeline upload thực tế

Pipeline upload dùng `conf=0.45`, **NMS IoU `0.45`**, tiling/multiscale, classifier 344 lớp và fallback QCVN. Vì khác cấu hình và có thêm hậu xử lý, số liệu pipeline upload được báo cáo **riêng**, không trộn với benchmark detector:

- Toàn bộ 581 ảnh: detection recall `0.2039`, E2E recall `0.1711`, precision `0.5712`; nhóm verified E2E `0.1303`.
- Nguyên nhân chính: **886/1712 GT box** có cạnh ngắn <20 px, trong khi pipeline chủ động loại box <20 px; trên subset GT ≥20 px, detection recall là `0.4019`, E2E `0.3402`.
- Nguồn: `preprocessing_output/upload_pipeline_eval_final_review_v2.json`, `preprocessing_output/upload_pipeline_subsets_final_review_v2.json`
- Báo cáo tổng hợp hiện tại: `docs/UPLOAD_PIPELINE_ABLATION.md`

Hai báo cáo chỉ thay thế nhau khi ghi rõ cùng cấu hình; không dùng con số benchmark để tuyên bố độ chính xác của giao diện upload.

### 2.3. Bản ghi metrics cũ

`backend/models/metrics.json` lưu cấu hình huấn luyện cũ trong khối `training` (mAP50=0.9912 / mAP50-95=0.7784 là **validation trong lúc train**, không cùng nguồn với checkpoint/đánh giá official82/test, nên không được hiển thị như metrics chính thức). `backend/models/metrics.json` hiện dùng schema có `model.sha256` + khối `evaluation`; backend chỉ trả metrics khi SHA256 khớp checkpoint đang nạp.

---

## 3. Dữ liệu & kiểm tra chất lượng

Nguồn audit: `preprocessing_output/split_audit_final_review_v2.json` · `docs/SPLIT_AUDIT_FINAL_REVIEW_V2.md`.

| Tập | Ảnh | Box | Lớp có support |
|---|---:|---:|---:|
| official82 train | 1925 | 4611 | 44 |
| official82 val | 685 | 2090 | 44 |
| official82 test | 581 | 1712 | 41 |
| clean-ext verified train | 8005 | 14607 | 82 |

Các lệnh train detector mặc định lấy dữ liệu từ `preprocessing_output/data_official82_clean_ext_verified.yaml` khi có tệp này. Bộ 52 lớp `preprocessing_output/yolo_final/` được giữ riêng với `preprocessing_output/data.yaml`. Bộ này có cách đánh số lớp khác với detector 82 lớp.

- Không có MD5 trùng trong official82; không phát hiện nhóm box mâu thuẫn cùng class ID.
- 78 cặp train–test nghi gần trùng dHash ≤ 6 bit đã được xuất ảnh đối chiếu:
  - `preprocessing_output/near_duplicates_final_review_v2/index.html`
  - `preprocessing_output/near_duplicates_final_review_v2/manifest.json`
  - `preprocessing_output/near_duplicates_final_review_v2/train_test_pairs.json`
  - Tóm tắt: `docs/NEAR_DUPLICATE_REVIEW_V2.md`
- Cặp gần trùng có tập lớp khác nhau: train–test **5/78**, train–val **76/273**, val–test **2/10**; cần duyệt tay, không tự xóa/gộp.
- Công cụ duyệt 15 ảnh real_eval chưa confirmed: `dataset/real_eval/review_unconfirmed.html` (sinh bằng `scripts/real_eval.py review --only-unconfirmed`).
- Box R.303 và bảng chỉ hướng Đà Lạt: xem `docs/DA_LAT_REVIEW_V2.md` và `dataset/real_eval/overlays_review_v2/Da_Lat_zoom_old_gt_predictions.jpg`. Không tự sửa `labels_bundle.json` khi chưa duyệt tay.

---

## 4. Cấu trúc thư mục

```text
.
├── backend/
│   ├── app/
│   │   ├── api/v1_routes.py         # /health, /bootstrap, /process, /models, /qcvn
│   │   ├── assets/                  # PNG QCVN 41:2019 & mẫu lớp giá trị số
│   │   ├── core/config.py           # cấu hình môi trường & đường dẫn
│   │   ├── domain/                  # catalog.py, sign_registry.py, value_classes.py
│   │   └── services/                # vision_engine.py (S0..S4 + 2-stage + OCR) & verifier
│   ├── models/                      # best.pt, best_cls257.pt, metrics.json
│   ├── tests/                       # test_vision_api, test_recognition_cases, test_inference_device, …
│   └── main.py
├── frontend/
│   ├── index.html                   # SPA: Nhận diện, Phân tích S0–S4, Thực nghiệm/QCVN
│   └── src/                         # components/, features/, core/, lib/, styles/
├── scripts/
│   ├── train_yolo.py                # train YOLO; chỉ deploy khi có --deploy
│   ├── train_models.py              # CLI: detector, clean-ext, classifier
│   ├── evaluate.py                  # CLI đánh giá detector/classifier/benchmark
│   ├── real_eval.py                 # CLI ảnh thật: propose, review, run, crossroute
│   └── _impl/                       # module thân CLI, gồm compare_models, audit, export near-dup
├── docs/                            # báo cáo kỹ thuật & kết quả có nguồn
└── run_demo.bat
```

---

## 5. Chạy demo & huấn luyện

### Chạy giao diện web

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

Mở `http://127.0.0.1:5050`. Nếu server đang chạy từ trước, restart để nạp logic kiểm tra metrics/checkpoint mới.

**Tab 3 · Mô phỏng Camera & Thực nghiệm:** Auto Drive mặc định dùng 6 cảnh đồ họa QCVN với `detector_mode=opencv`; ảnh hành trình do người dùng chọn, video `.mp4` và webcam dùng `detector_mode=yolo` (YOLO + classifier QCVN). Khung gửi đi là 960×540 JPEG q=0.82; box được quy đổi theo `resolution` API trả về. Video/webcam lấy mẫu nối tiếp sau khi request trước xong (nghỉ 130 ms), không dồn hàng đợi. Nhật ký biển báo giữ thumbnail ROI và bấm vào dòng log để xem đối chiếu ROI ↔ mẫu QCVN cùng ý nghĩa biển.

### Train lại (không tự deploy)

```powershell
# Mỗi lượt có thư mục riêng trong runs/<run-name>/
.\.venv\Scripts\python.exe scripts\train_yolo.py `
  --data preprocessing_output\data_official82_clean_ext_verified.yaml `
  --base-model backend\models\best.pt `
  --epochs 60 --imgsz 640 --batch 8 --run-name my_run

# Chỉ khi muốn train + triển khai trong cùng lượt (script tự đánh giá sau train):
.\.venv\Scripts\python.exe scripts\train_yolo.py `
  --data preprocessing_output\data_official82_clean_ext_verified.yaml `
  --run-name my_run --deploy
```

- Mặc định các lệnh fine-tune dùng `backend/models/best.pt` cho detector và `backend/models/best_cls257.pt` cho classifier. Mỗi lần chạy tạo một thư mục kết quả riêng trong `runs/`.
- `train_yolo.py` ghi `metrics.json` trong thư mục run, kèm hash checkpoint, hash YAML, split, manifest và cấu hình.
- `backend/models/metrics.json` chỉ được cập nhật khi deploy thành công; backend kiểm tra hash trước khi hiển thị.

### Đánh giá & audit

Các lệnh đánh giá ảnh thật và official82 hoạt động với dữ liệu hiện có. Riêng `scripts/real_eval.py crossroute` cần bổ sung bộ Kaggle 52 lớp và `data_kaggle_external.yaml` trong `preprocessing_output/`.

```powershell
# So sánh hai checkpoint trên đúng official82/test (CPU)
.\.venv\Scripts\python.exe scripts\_impl\compare_models.py `
  --old-model backend\models\best.pt `
  --new-model path\to\candidate.pt

# Audit support 82 lớp, MD5, dHash
.\.venv\Scripts\python.exe scripts\_impl\audit_splits_final.py

# Xuất ảnh đối chiếu cặp gần trùng
.\.venv\Scripts\python.exe scripts\_impl\export_near_duplicates.py

# Đo pipeline upload thực tế trên official82/test
.\.venv\Scripts\python.exe scripts\_impl\eval_upload_pipeline.py
```

---

## 6. RESTful API v1

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/api/v1/health` | Trạng thái server, detector/classifier, thiết bị suy luận, lỗi inference. |
| `GET` | `/api/v1/bootstrap` | Catalog, cảnh mẫu, dataset metadata, metrics (chỉ khi hash khớp), kết quả khởi tạo. |
| `POST` | `/api/v1/process` | Pipeline S0–S4 cho ảnh tải lên (`multipart`), `image_base64` hoặc `scene_id`; đặt `params.fast_stream=true` để trả `detections` + `resolution` + `timing` mà không dựng 5 ảnh stages/histogram. |
| `POST` | `/api/v1/models` | Nạp `.pt` mới hoặc nạp lại trọng số theo tên. |

Payload `/process` có `inference.status`, `detector_device`, `classifier_device`, `fallback_events`, `errors` để phân biệt “không có biển” với “lỗi suy luận”.

---

## 7. Kiểm thử tự động

Chạy trên CPU:

```powershell
$env:VISION_DEVICE="cpu"
.\.venv\Scripts\python.exe backend\tests\test_inference_device.py
.\.venv\Scripts\python.exe backend\tests\test_metrics_provenance.py
.\.venv\Scripts\python.exe backend\tests\test_train_safety.py
.\.venv\Scripts\python.exe backend\tests\test_eval_target.py
.\.venv\Scripts\python.exe backend\tests\test_real_eval_partition.py
.\.venv\Scripts\python.exe backend\tests\test_bbox_and_pipeline.py
.\.venv\Scripts\python.exe backend\tests\test_recognition_cases.py
.\.venv\Scripts\python.exe backend\tests\test_sign_segmentation.py
.\.venv\Scripts\python.exe backend\tests\test_postprocessing.py
.\.venv\Scripts\python.exe backend\tests\test_vision_api.py
.\.venv\Scripts\python.exe backend\tests\test_data_integrity.py
node --test frontend\tests\detectionLedger.test.mjs frontend\tests\overlayGeometry.test.mjs
```

Lưu ý: trong môi trường này `CUDA_VISIBLE_DEVICES=""` không đủ để torch ẩn GPU; luôn đặt thêm `VISION_DEVICE=cpu` khi cần kiểm thử CPU.

---

## 8. Tài liệu chính

- Tổng hợp cuối: `docs/FINAL_REVIEW_V2_REPORT.md`
- So sánh model: `docs/COMPARE_MODELS_FINAL_REVIEW_V2.md`
- Audit split: `docs/SPLIT_AUDIT_FINAL_REVIEW_V2.md`
- Pipeline upload: `docs/UPLOAD_PIPELINE_ABLATION.md`
- Hồi quy GPU/upload: `docs/GPU_REGRESSION_REVIEW.md`
- Biển nhỏ & kiểm tra verified: `docs/SMALL_SIGNS_REVIEW_2026-12-15.md`
- Đà Lạt / R.303: `docs/DA_LAT_REVIEW_V2.md`
- Lịch sử thay đổi backend: `docs/BACKEND_ACCURACY.md` (mang tính lịch sử; số liệu cũ không dùng làm điểm hiện tại)

---

## 9. Việc còn cần người dùng xác nhận

1. Box GT `R.303` trong real_eval còn rộng/lệch; cần duyệt tay, không tự sửa.
2. Bảng chỉ hướng xanh bên phải ảnh Đà Lạt chưa có mã xác nhận (`I.452?`).
3. 15/21 ảnh real_eval chưa confirmed; chưa có tập independent để báo accuracy tổng quát.
4. 38 lớp vắng val và 41 lớp vắng test (trong 82 lớp); cần bổ sung ảnh thật trước khi đánh giá lại.
5. Các cặp gần trùng dHash đã được xuất ảnh nhưng chưa có quyết định giữ/loại; không tự xóa dữ liệu.
6. Pipeline upload chỉ đạt recall thấp trên official82/test vì 886/1712 GT box <20 px bị lọc theo thiết kế; cần cải thiện riêng cho ảnh crop nhỏ nếu muốn dùng tập này làm thước đo giao diện.
