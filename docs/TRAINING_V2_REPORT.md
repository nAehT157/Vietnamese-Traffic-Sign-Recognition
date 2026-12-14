# Báo cáo train lại classifier + detector

> **Tài liệu lịch sử.** Số liệu trong file này thuộc các lượt thử nghiệm cũ, không phải điểm chính thức của `backend/models/best.pt` hiện tại. Nguồn số hiện tại: `docs/EVALUATION_PROTOCOL.md` và `backend/models/metrics.json`.

## 1. Classifier tầng 2 (crop thật official82/val)

- Model trước: `backend\models\best_cls257.pt`
- Model sau: `runs\vn_qcvn257_cls_v4\weights\best.pt`
- Top-1: **0.711** → **0.937**
- Top-5: **0.845** → **0.986**
- Số crop thật: 1247 → 1247
- Số lớp có crop thật: 42 → 42

### Các lớp trọng yếu

| Mã | Hỗ trợ | Top-1 trước | Top-1 sau | Δ |
|---|---:|---:|---:|---:|
| `W.201a` | 13 | 0.538 | 0.846 | +0.308 |
| `W.201b` | 19 | 0.000 | 0.526 | +0.526 |
| `I.409` | 20 | 0.500 | 1.000 | +0.500 |
| `P.117` | 34 | 0.059 | 1.000 | +0.941 |
| `P.124a` | 15 | 0.600 | 0.867 | +0.267 |
| `P.124b` | 7 | 0.000 | 0.857 | +0.857 |
| `P.124c` | 29 | 0.966 | 0.966 | +0.000 |
| `P.124d` | 10 | 0.300 | 0.900 | +0.600 |

## 2. Detector 82 lớp (official82/test, 768px)

Ứng viên YOLO11s train sạch trên official82 (1.925 ảnh) có mAP thấp hơn
baseline YOLOv8s (train trên 8.125 ảnh, có rò rỉ một phần test), nên
**không thay `backend/models/best.pt`**. Bảng dưới là baseline giữ lại
so với ứng viên bị loại.

| Chỉ số | Baseline giữ lại | Ứng viên bị loại |
|---|---:|---:|
| Precision | 0.8826 | 0.6996 |
| Recall | 0.8829 | 0.6251 |
| mAP@0.5 | 0.9286 | 0.6605 |
| mAP@0.5:0.95 | 0.7055 | 0.4905 |

## 3. Pipeline trên ảnh thật (dataset/real_eval)

Pipeline cuối dùng detector cũ + classifier v4. 3 box bị bộ chấm điểm
coi là "rác" thực chất là biển thật chưa có trong GT (I.422b, I.448)
hoặc R.303 bị box nhỏ hơn GT (IoU < 0.5).

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Detection recall | 0.7143 | 0.7143 |
| Classification acc | 1.0000 | 1.0000 |
| End-to-end recall | 0.7143 | 0.7143 |
| Precision | 1.0000 | 0.6250 |
| Box rác | 0.0000 | 3.0000 |

## 4. Biểu đồ

| Model | results.png | confusion_matrix.png |
|---|---|---|
| Classifier | `D:\Downloads\Project\Xử lý ảnh số\runs\vn_qcvn257_cls_v4\results.png` | `D:\Downloads\Project\Xử lý ảnh số\runs\vn_qcvn257_cls_v4\confusion_matrix.png` |
| Detector | `D:\Downloads\Project\Xử lý ảnh số\runs\vn_traffic_yolo11s_official82_v2\results.png` | `D:\Downloads\Project\Xử lý ảnh số\runs\vn_traffic_yolo11s_official82_v2\confusion_matrix.png` |
