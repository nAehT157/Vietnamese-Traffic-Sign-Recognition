# Đà Lạt review_v2 — nhãn cũ, dự đoán, đề xuất

- Ảnh: `Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG`
- Overlay zoom: `D:\Downloads\Project\Xử lý ảnh số\dataset\real_eval\overlays_review_v2\Da_Lat_zoom_old_gt_predictions.jpg`
- Ảnh gốc zoom: `D:\Downloads\Project\Xử lý ảnh số\dataset\real_eval\overlays_review_v2\Da_Lat_zoom_original.jpg`
- Nhãn đề xuất (chưa confirmed): `D:\Downloads\Project\Xử lý ảnh số\dataset\real_eval\labels_proposals_review_v2\labels_bundle.json`

## Nhãn cũ (giữ nguyên)

- `R.303` bbox `[92.0, 100.0, 132.0, 140.0]`

## Đề xuất chờ duyệt

- R.303 face bbox `[90, 102, 116, 127]` — từ contour xanh, không phải prediction.
- Bảng phải bbox `[147, 86, 215, 131]` — mã chưa xác nhận (`I.452?`).

Không sửa `labels_bundle.json` gốc. Không đặt `confirmed=true` cho 15 ảnh còn lại. Kết quả với nhãn đề xuất chỉ là chẩn đoán, không dùng làm độ chính xác tổng quát.
