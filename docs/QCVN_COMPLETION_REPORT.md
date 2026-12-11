# Báo cáo hoàn thiện QCVN 41:2019 & dọn scripts

## 1. Bổ sung 27 mã QCVN còn thiếu

Đã thêm PNG + `index.json` + `catalog.py` cho:

- **Hiệu lệnh làn:** `R.404a`, `R.404b`, `R.412`
- **Chỉ dẫn biểu tượng/tiện ích:** `I.425`, `I.427`, `I.428`, `I.429`, `I.430`, `I.431`, `I.432`, `I.433`, `I.435`, `I.438`, `I.439`, `I.440`, `I.441`, `I.443`, `I.444`
- **Biển phụ:** `S.504`, `S.507`, `S.509`
- **Cao tốc `IE.*`:** `IE.450`, `IE.451`, `IE.454`, `IE.465`
- Bổ sung thêm `I.452`, `I.463a` (địa danh) để phục vụ OCR

`index.json` hiện có **285 mã**; classifier **344 lớp** (343 biển + background).

## 2. Classifier v6

- Model: `backend/models/best_cls257.pt`
- Số lớp: **344**
- Val: **top-1 94,93% · top-5 99,38%**
- Crop thật official82/val: **top-1 92,70% · top-5 98,48%**
- Backup: `best_cls257_v5.pt` (v5), `best_cls257_v4.pt`
- Biểu đồ: `runs/vn_qcvn257_cls_v6/results.png`, `runs/vn_qcvn257_cls_v6/confusion_matrix.png`
- Tái lập: `python scripts/train_models.py classifier` fine-tune từ
  `runs/vn_qcvn257_cls_v6_init.pt` (10 epoch, fraction 0.5, `workers=0`,
  khóa lật/erasing), kết quả ghi vào `runs/vn_qcvn257_cls_v6_repro/`.

27 mã mới: **24/27 có classifier top-5**; 3 mã còn lại được xử lý bằng quy tắc màu/OCR:
- `IE.451`: nền xanh lá + chữ trắng → rule `green_guide_rule`
- `IE.465`: sọc vàng/đen → rule `stripe_rule`
- `I.452`/`I.463a`: nền xanh dương + chữ trắng, OCR địa danh; `CẦU` → `I.440`

## 3. OCR địa danh

Đã thêm `read_place_text()` (RapidOCR CPU) cho:
`IE.450`, `IE.451`, `IE.452`, `IE.463a`, `I.414a-d`, `I.419a/b`, `I.440`, `I.452`, `I.463a`, `S.509`.

Kết quả live:
- `IE.451` → `value_text = "HA NOI · 60km"`
- `I.452` → `"HA NOI · HAI PHONG"`
- `I.463a` → `"DANANG · HUE"`
- `I.440` → `"CAU · SONG HONG"`
- `IE.450` → OCR `"AOTOC"` (RapidOCR đọc chưa chuẩn "CAO TỐC"; mã vẫn đúng)

Cổng màu/hình học vẫn siết: xanh lá cần tỉ lệ xanh + viền/chữ trắng; xanh dương cần nền xanh + chữ trắng + aspect ngang; sọc vàng/đen cần cả hai tỉ lệ.

## 4. Dọn `scripts/`

Top-level còn đúng 9 file:
`__init__.py`, `download_dataset.py`, `preprocessing_yolo.py`, `train_yolo.py`, `detect_yolo.py`,
`build_datasets.py`, `train_models.py`, `evaluate.py`, `real_eval.py`.

- 4 CLI mới có subcommand; `--help` đã chạy pass.
- Phần thân chuyển vào `scripts/_impl/` (không phải entry point).
- Đã xóa các script vá tạm và log rác theo yêu cầu.

## 5. Kiểm thử

Pass toàn bộ:
- `test_postprocessing.py`
- `test_sign_segmentation.py`
- `test_recognition_cases.py` (thêm 27 mã mới, OCR địa danh, rule IE.451/IE.465/I.452)
- `test_vision_api.py` (12/12 scene, 0 clutter FP, upload OK)

## 6. Server

`http://127.0.0.1:5050` healthy:
`classifier_num_classes=344`, `yolo_num_classes=82`.
