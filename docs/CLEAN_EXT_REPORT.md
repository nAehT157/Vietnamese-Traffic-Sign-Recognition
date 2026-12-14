# So sánh detector cũ vs clean_ext

> **Tài liệu lịch sử.** Số liệu thuộc lượt so sánh cũ; không dùng làm điểm chính thức hiện tại. Nguồn số hiện tại: `docs/EVALUATION_PROTOCOL.md`.

## 1. Official82 test @640 (baseline cũ bị leak một phần test)

| Chỉ số | best.pt (cũ) | best_clean_ext.pt |
|---|---:|---:|
| Precision | 0.8972 | 0.7453 |
| Recall | 0.8757 | 0.6417 |
| mAP@0.5 | 0.9374 | 0.6757 |
| mAP@0.5:0.95 | 0.7095 | 0.4955 |

## 2. Ảnh thật độc lập (real_eval, classifier v4)

| Chỉ số | best.pt (cũ) | best_clean_ext.pt |
|---|---:|---:|
| Detection recall | 0.7143 | 0.5714 |
| Classification acc | 1.0000 | 1.0000 |
| End-to-end recall | 0.7143 | 0.5714 |
| Precision | 0.6250 | 0.6667 |
| Box rác | 3.0000 | 2.0000 |

## 3. Hard-case auto_labels (28 ảnh / 199 box, nhãn tự động)

| Chỉ số | best.pt (cũ) | best_clean_ext.pt |
|---|---:|---:|
| Detection recall | 0.5377 | 0.3467 |
| Classification acc | 0.2991 | 0.3623 |
| End-to-end recall | 0.1608 | 0.1256 |
| Precision | 0.2540 | 0.2841 |
| Box rác | 19.0000 | 19.0000 |

## 4. Hard-case thủ công pole_4signs (4 box)

| Chỉ số | best.pt (cũ) | best_clean_ext.pt |
|---|---:|---:|
| Detection recall | 1.0000 | 0.2500 |
| Classification acc | 1.0000 | 1.0000 |
| End-to-end recall | 1.0000 | 0.2500 |
| Precision | 0.6667 | 1.0000 |
| Box rác | 2.0000 | 0.0000 |

## Kết luận

- Detector mới: `D:\Downloads\Project\Xử lý ảnh số\backend\models\best_clean_ext.pt` (luôn lưu).
- Ghi đè `best.pt`: **KHÔNG** — end-to-end trên ảnh độc lập thấp hơn baseline.

- Biểu đồ clean_ext: `D:\Downloads\Project\Xử lý ảnh số\runs\vn_traffic_yolo11s_clean_ext\results.png`
- Confusion matrix: `D:\Downloads\Project\Xử lý ảnh số\runs\vn_traffic_yolo11s_clean_ext\confusion_matrix.png`
