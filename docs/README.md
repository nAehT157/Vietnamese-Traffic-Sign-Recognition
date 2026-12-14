# Mục lục tài liệu

## Nguồn hiện tại (dùng để báo cáo)

| Tài liệu | Nội dung |
|---|---|
| `EVALUATION_PROTOCOL.md` | Chốt cấu hình benchmark vs pipeline upload, nguồn số, hash checkpoint. |
| `FINAL_REVIEW_V2_REPORT.md` | Báo cáo tổng hợp cuối, việc đã làm và việc cần duyệt. |
| `COMPARE_MODELS_FINAL_REVIEW_V2.md` | So sánh model cũ/mới trên 581 ảnh official82/test. |
| `SPLIT_AUDIT_FINAL_REVIEW_V2.md` | Support 82 lớp, lớp vắng val/test, MD5/dHash. |
| `NEAR_DUPLICATE_REVIEW_V2.md` | Hướng dẫn duyệt 361 cặp gần trùng, gồm 78 cặp train–test. |
| `UPLOAD_PIPELINE_ABLATION.md` | Đo và cải thiện pipeline upload thực tế (conf 0.45, NMS IoU 0.45). |
| `ICON_REGRESSION_REPORT.md` | Hồi quy biểu tượng/bảng minh họa và các ca biển khó. |
| `GPU_REGRESSION_REVIEW.md` | Hồi quy GPU, luồng upload và các sửa lỗi hậu xử lý. |
| `SMALL_SIGNS_REVIEW_2026-12-15.md` | Cứu biển nhỏ, sửa chẩn đoán trace, kiểm tra verified và hàng đợi duyệt. |
| `DA_LAT_REVIEW_V2.md` | Đề xuất R.303 và bảng chỉ hướng Đà Lạt (chưa confirmed). |

## Tài liệu lịch sử (không dùng làm điểm hiện tại)

Các file dưới đây ghi lại các lượt thử nghiệm cũ. Số liệu có thể khác checkpoint/cấu hình hiện tại; chỉ dùng để tra cứu lịch sử:

- `BACKEND_ACCURACY.md`
- `HARD_CASE_TEST_REPORT.md`
- `TRAINING_V2_REPORT.md`
- `CLEAN_EXT_REPORT.md`
- `REAL_EVAL_REPORT.md`
- `OPENCV_ROBUSTNESS.md`, `SEGMENTATION_AND_ENHANCEMENT.md`, `POSTPROCESSING_RULES.md` (kỹ thuật, không phải điểm model)
- `DASHBOARD_CLONE_PLAN.md`, `QCVN_COMPLETION_REPORT.md`, `VALUE_CLASSES_REPORT.md`

Nếu tài liệu lịch sử mâu thuẫn với `EVALUATION_PROTOCOL.md`, dùng `EVALUATION_PROTOCOL.md` và `backend/models/metrics.json`.
