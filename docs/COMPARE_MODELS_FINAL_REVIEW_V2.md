# So sánh model cũ/mới — final review_v2

- Thời điểm: `2026-12-13T21:31:11`
- Requested YAML: `D:\Downloads\Project\Xử lý ảnh số\preprocessing_output\data_official82.yaml`
- YAML eval staging: `D:\Downloads\Project\Xử lý ảnh số\preprocessing_output\model_compare_review_v2\staging.yaml` · split `test` · reason `custom_test`
- Ảnh: **581** · label: **581** · GT box: **1712** · manifest `6a53a5c870b8ae1e`
- CPU, imgsz 640, batch 8, IoU 0.7, agnostic NMS
- AP dùng conf 0.001; bỏ sót dùng ngưỡng upload 0.45
- Đây là benchmark **detector-only**: NMS IoU 0.7, không classifier/fallback/tiling. Bảng upload bên dưới vẫn là detector tại conf 0.45, **không phải pipeline upload**; xem `docs/EVALUATION_PROTOCOL.md`.
- Hash khác nhau: **True** · đủ ảnh: **True**

| Model | SHA256 | Precision | Recall | mAP50 | mAP50-95 | Sót @upload | Sai mã | Không box |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Old | `a57ea692a4530a30` | 0.9048 | 0.8860 | 0.9126 | 0.6906 | 174 | 24 | 150 |
| New | `60442ce5588be043` | 0.6978 | 0.6242 | 0.6331 | 0.4663 | 698 | 149 | 549 |

- Box dự đoán @upload: Old **1670**, New **1235**; GT **1712**.
- Δ precision: **-0.2070**
- Δ recall: **-0.2618**
- Δ mAP50: **-0.2795**
- Δ mAP50-95: **-0.2243**
- Δ số sót @upload: **+524**

Ghi chú confusion matrix: hàng = lớp dự đoán, cột = lớp GT; hàng cuối là background dự đoán (FN), cột cuối là background GT (FP). Số sót/không box/sai mã lấy từ ma trận tại conf upload 0.45.

## AP50 từng lớp

| Lớp | Old AP50 | New AP50 |
|---|---:|---:|
| Cấm đi ngược chiều | 0.8507 | 0.7807 |
| Đi về bên phải | 0.8182 | 0.8323 |
| Giới hạn tốc độ 40km/h | 0.9377 | 0.5739 |
| Cấm xe tải và buýt | 0.9232 | 0.0099 |
| Cấm xe tải | 0.7673 | 0.3663 |
| Cảnh báo giới hạn chiều cao | 1.0 | 0.1287 |
| Cấm ô tô | 0.8179 | 0.1414 |
| Cảnh báo nguy hiểm | N/A | N/A |
| Giảm tốc độ | 0.9703 | 0.786 |
| Nhiều chỗ ngoặc liên tiếp | 0.476 | 0.9092 |
| Cảnh báo chướng ngại vật phía trước | 0.8812 | 0.2673 |
| Đường có camera giám sát | 0.951 | 0.1188 |
| Giới hạn tốc độ 60km/h | 0.9156 | 0.6457 |
| Cấm mô tô xe máy | 1.0 | 0.9505 |
| Biển phân làn | 0.9303 | 0.4256 |
| Biển Cấm Hạn chế chiều cao | 0.7859 | 0.0 |
| Cấm còi | N/A | N/A |
| Cấm rẽ trái | 1.0 | 0.9313 |
| Cấm rẽ phải | 0.9387 | 0.7773 |
| Cấm quay đầu | 0.9703 | 0.7382 |
| Cấm quay đầu và rẽ trái | 0.9933 | 1.0 |
| Cấm quay đầu và rẽ phải | 0.7525 | 0.0 |
| Giao nhau với đèn giao thông | N/A | N/A |
| Cấm dừng, đỗ xe | 0.9665 | 0.8866 |
| Cấm đỗ xe | 0.9601 | 0.7623 |
| Cấm đi thẳng và rẽ phải | 1.0 | 1.0 |
| Cấm rẽ trái và phải | 1.0 | 0.6436 |
| Cua gấp trái | 1.0 | 0.9604 |
| Cua gấp phải | 0.9989 | 0.5822 |
| Giao nhau với đường không ưu tiên | 1.0 | 0.8243 |
| Giao nhau cùng cấp | 1.0 | 0.5595 |
| Cấm xe máy rẻ phải | 0.9604 | 0.8812 |
| Giao nhau với đường ưu tiên | N/A | N/A |
| Đường dành cho người đi bộ | N/A | N/A |
| Đường hẹp bên trái | 0.7129 | 0.0 |
| Đường hẹp bên phải | N/A | N/A |
| Đường hẹp hai bên | N/A | N/A |
| Cấm xe hai và ba bánh | 0.998 | 0.9715 |
| Đoạn đường có gờ giảm tốc | 0.8504 | 0.6917 |
| Giới hạn tốc độ 50km/h | 0.9928 | 0.6676 |
| Giới hạn tốc độ 70km/h | N/A | N/A |
| Giới hạn tốc độ 80km/h | 0.889 | 0.5902 |
| Giao nhau với đường sắt có rào chắn | N/A | N/A |
| Cấm ô tô quay đầu | N/A | N/A |
| Cấm xe buýt | N/A | N/A |
| Cấm vượt | N/A | N/A |
| Cảnh báo Khu vực có trẻ em | N/A | N/A |
| Cảnh báo Người đi bộ cắt ngang | 0.9996 | 0.9134 |
| Hết tất cả các lệnh cấm | N/A | N/A |
| Đi về bên trái | N/A | N/A |
| Công trường đang thi công | N/A | N/A |
| Đường một chiều | 0.9798 | 0.9949 |
| Rẽ trái | 1.0 | 0.363 |
| Rẽ phải | N/A | N/A |
| Đèn xanh | 1.0 | 1.0 |
| Đèn đỏ | 0.505 | 0.505 |
| Đi theo vòng xuyến | 0.9235 | 0.9 |
| Giới hạn tốc độ 10km/h | N/A | N/A |
| Giới hạn tốc độ 100km/h | N/A | N/A |
| Giới hạn tốc độ 110km/h | N/A | N/A |
| Giới hạn tốc độ 120km/h | N/A | N/A |
| Giới hạn tốc độ 20km/h | N/A | N/A |
| Giới hạn tốc độ 30km/h | N/A | N/A |
| Giới hạn tốc độ 90km/h | N/A | N/A |
| Dừng lại | N/A | N/A |
| Nơi quay đầu xe | N/A | N/A |
| Cấm đỗ xe vào ngày lẽ | N/A | N/A |
| Cấm đỗ xe vào ngày chẵn | N/A | N/A |
| Chỗ đỗ xe | N/A | N/A |
| Bến xe buýt | 1.0 | 0.8768 |
| Bệnh Viện | N/A | N/A |
| Cấm ô tô quay đầu và rẽ trái | N/A | N/A |
| Đoạn đường hay xảy ra tai nạn | N/A | N/A |
| Đường đôi | N/A | N/A |
| Cấm ô tô rẻ trái | N/A | N/A |
| lên dốc nguy hiểm | N/A | N/A |
| Cầu hẹp | N/A | N/A |
| đường không bằng phẳng | N/A | N/A |
| hết giới hạn tốc độ 50km/h | N/A | N/A |
| Khu dân cư | N/A | N/A |
| Khu ít dân cư | N/A | N/A |
| Đường trơn | N/A | N/A |

## Confusion matrix

- Các file matrix trong `preprocessing_output/model_compare_review_v2/` đã bị một lượt smoke 3 ảnh ghi đè, nên **không còn khớp full 581 ảnh**; báo cáo này không trỏ tới chúng như bằng chứng full run.
- Số liệu AP/mAP và count sót trong báo cáo vẫn lấy từ full run trước đó. `compare_models.py` đã được sửa để mỗi lượt dùng `run_id` riêng, không ghi đè matrix cũ.
- Muốn có matrix full run mới: chạy lại `scripts/_impl/compare_models.py` với hai checkpoint còn tồn tại; không dùng matrix smoke hiện có.

Không tự copy/sao lưu đè `backend/models/best.pt`; quyết định deploy do người dùng.
