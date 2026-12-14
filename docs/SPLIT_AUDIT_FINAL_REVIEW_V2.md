# Audit split/support — final review_v2

- JSON: `D:\Downloads\Project\Xử lý ảnh số\preprocessing_output\split_audit_final_review_v2.json`

## Official82

| Split | Ảnh | Box | Lớp có support | MD5 trùng |
|---|---:|---:|---:|---:|
| train | 1925 | 4611 | 44 | 0 |
| val | 685 | 2090 | 44 | 0 |
| test | 581 | 1712 | 41 | 0 |

## Clean-ext verified

- Train: **8005** ảnh / **14607** box / **82** lớp.
- Val: **685** ảnh / **2090** box / **44** lớp.
- Test: **581** ảnh / **1712** box / **41** lớp.
- Lớp vắng val (38): `['Bệnh Viện', 'Chỗ đỗ xe', 'Công trường đang thi công', 'Cảnh báo giới hạn chiều cao', 'Cảnh báo nguy hiểm', 'Cấm còi', 'Cấm vượt', 'Cấm xe buýt', 'Cấm xe máy rẻ phải', 'Cấm ô tô quay đầu và rẽ trái', 'Cấm ô tô rẻ trái', 'Cấm đỗ xe vào ngày chẵn', 'Cấm đỗ xe vào ngày lẽ', 'Cầu hẹp', 'Dừng lại', 'Giao nhau với đèn giao thông', 'Giao nhau với đường ưu tiên', 'Giới hạn tốc độ 100km/h', 'Giới hạn tốc độ 10km/h', 'Giới hạn tốc độ 110km/h', 'Giới hạn tốc độ 120km/h', 'Giới hạn tốc độ 20km/h', 'Giới hạn tốc độ 30km/h', 'Giới hạn tốc độ 70km/h', 'Giới hạn tốc độ 90km/h', 'Hết tất cả các lệnh cấm', 'Khu dân cư', 'Khu ít dân cư', 'Rẽ phải', 'hết giới hạn tốc độ 50km/h', 'lên dốc nguy hiểm', 'Đi về bên trái', 'Đoạn đường hay xảy ra tai nạn', 'Đường dành cho người đi bộ', 'Đường hẹp hai bên', 'Đường trơn', 'Đường đôi', 'đường không bằng phẳng']`
- Lớp vắng test (41): `['Bệnh Viện', 'Chỗ đỗ xe', 'Công trường đang thi công', 'Cảnh báo Khu vực có trẻ em', 'Cảnh báo nguy hiểm', 'Cấm còi', 'Cấm vượt', 'Cấm xe buýt', 'Cấm ô tô quay đầu', 'Cấm ô tô quay đầu và rẽ trái', 'Cấm ô tô rẻ trái', 'Cấm đỗ xe vào ngày chẵn', 'Cấm đỗ xe vào ngày lẽ', 'Cầu hẹp', 'Dừng lại', 'Giao nhau với đèn giao thông', 'Giao nhau với đường sắt có rào chắn', 'Giao nhau với đường ưu tiên', 'Giới hạn tốc độ 100km/h', 'Giới hạn tốc độ 10km/h', 'Giới hạn tốc độ 110km/h', 'Giới hạn tốc độ 120km/h', 'Giới hạn tốc độ 20km/h', 'Giới hạn tốc độ 30km/h', 'Giới hạn tốc độ 70km/h', 'Giới hạn tốc độ 90km/h', 'Hết tất cả các lệnh cấm', 'Khu dân cư', 'Khu ít dân cư', 'Nơi quay đầu xe', 'Rẽ phải', 'hết giới hạn tốc độ 50km/h', 'lên dốc nguy hiểm', 'Đi về bên trái', 'Đoạn đường hay xảy ra tai nạn', 'Đường dành cho người đi bộ', 'Đường hẹp bên phải', 'Đường hẹp hai bên', 'Đường trơn', 'Đường đôi', 'đường không bằng phẳng']`

## Bảng support đầy đủ 82 lớp

`0` = không có box trong split đó. Cột train dùng clean-ext verified; val/test dùng official82.

| # | Lớp | train | val | test |
|---:|---|---:|---:|---:|
| 0 | Cấm đi ngược chiều | 344 | 126 | 87 |
| 1 | Đi về bên phải | 304 | 124 | 87 |
| 2 | Giới hạn tốc độ 40km/h | 226 | 49 | 78 |
| 3 | Cấm xe tải và buýt | 44 | 30 | 53 |
| 4 | Cấm xe tải | 442 | 47 | 11 |
| 5 | Cảnh báo giới hạn chiều cao | 126 | 0 | 16 |
| 6 | Cấm ô tô | 226 | 6 | 26 |
| 7 | Cảnh báo nguy hiểm | 69 | 0 | 0 |
| 8 | Giảm tốc độ | 340 | 95 | 40 |
| 9 | Nhiều chỗ ngoặc liên tiếp | 272 | 17 | 7 |
| 10 | Cảnh báo chướng ngại vật phía trước | 65 | 12 | 26 |
| 11 | Đường có camera giám sát | 3 | 15 | 17 |
| 12 | Giới hạn tốc độ 60km/h | 444 | 139 | 142 |
| 13 | Cấm mô tô xe máy | 139 | 6 | 4 |
| 14 | Biển phân làn | 195 | 99 | 49 |
| 15 | Biển Cấm Hạn chế chiều cao | 198 | 47 | 26 |
| 16 | Cấm còi | 101 | 0 | 0 |
| 17 | Cấm rẽ trái | 128 | 49 | 25 |
| 18 | Cấm rẽ phải | 174 | 28 | 43 |
| 19 | Cấm quay đầu | 134 | 24 | 35 |
| 20 | Cấm quay đầu và rẽ trái | 184 | 29 | 27 |
| 21 | Cấm quay đầu và rẽ phải | 119 | 10 | 16 |
| 22 | Giao nhau với đèn giao thông | 112 | 0 | 0 |
| 23 | Cấm dừng, đỗ xe | 924 | 279 | 193 |
| 24 | Cấm đỗ xe | 642 | 123 | 102 |
| 25 | Cấm đi thẳng và rẽ phải | 50 | 19 | 6 |
| 26 | Cấm rẽ trái và phải | 185 | 12 | 25 |
| 27 | Cua gấp trái | 239 | 26 | 26 |
| 28 | Cua gấp phải | 148 | 19 | 51 |
| 29 | Giao nhau với đường không ưu tiên | 621 | 48 | 30 |
| 30 | Giao nhau cùng cấp | 191 | 41 | 20 |
| 31 | Cấm xe máy rẻ phải | 21 | 0 | 25 |
| 32 | Giao nhau với đường ưu tiên | 142 | 0 | 0 |
| 33 | Đường dành cho người đi bộ | 195 | 0 | 0 |
| 34 | Đường hẹp bên trái | 82 | 2 | 7 |
| 35 | Đường hẹp bên phải | 133 | 25 | 0 |
| 36 | Đường hẹp hai bên | 130 | 0 | 0 |
| 37 | Cấm xe hai và ba bánh | 298 | 121 | 85 |
| 38 | Đoạn đường có gờ giảm tốc | 66 | 32 | 30 |
| 39 | Giới hạn tốc độ 50km/h | 296 | 26 | 54 |
| 40 | Giới hạn tốc độ 70km/h | 87 | 0 | 0 |
| 41 | Giới hạn tốc độ 80km/h | 334 | 32 | 47 |
| 42 | Giao nhau với đường sắt có rào chắn | 206 | 25 | 0 |
| 43 | Cấm ô tô quay đầu | 74 | 7 | 0 |
| 44 | Cấm xe buýt | 132 | 0 | 0 |
| 45 | Cấm vượt | 112 | 0 | 0 |
| 46 | Cảnh báo Khu vực có trẻ em | 219 | 25 | 0 |
| 47 | Cảnh báo Người đi bộ cắt ngang | 364 | 96 | 51 |
| 48 | Hết tất cả các lệnh cấm | 178 | 0 | 0 |
| 49 | Đi về bên trái | 86 | 0 | 0 |
| 50 | Công trường đang thi công | 59 | 0 | 0 |
| 51 | Đường một chiều | 287 | 21 | 40 |
| 52 | Rẽ trái | 43 | 3 | 15 |
| 53 | Rẽ phải | 55 | 0 | 0 |
| 54 | Đèn xanh | 420 | 43 | 13 |
| 55 | Đèn đỏ | 308 | 62 | 2 |
| 56 | Đi theo vòng xuyến | 209 | 14 | 26 |
| 57 | Giới hạn tốc độ 10km/h | 114 | 0 | 0 |
| 58 | Giới hạn tốc độ 100km/h | 96 | 0 | 0 |
| 59 | Giới hạn tốc độ 110km/h | 84 | 0 | 0 |
| 60 | Giới hạn tốc độ 120km/h | 90 | 0 | 0 |
| 61 | Giới hạn tốc độ 20km/h | 87 | 0 | 0 |
| 62 | Giới hạn tốc độ 30km/h | 102 | 0 | 0 |
| 63 | Giới hạn tốc độ 90km/h | 83 | 0 | 0 |
| 64 | Dừng lại | 115 | 0 | 0 |
| 65 | Nơi quay đầu xe | 168 | 20 | 0 |
| 66 | Cấm đỗ xe vào ngày lẽ | 56 | 0 | 0 |
| 67 | Cấm đỗ xe vào ngày chẵn | 68 | 0 | 0 |
| 68 | Chỗ đỗ xe | 71 | 0 | 0 |
| 69 | Bến xe buýt | 224 | 17 | 49 |
| 70 | Bệnh Viện | 96 | 0 | 0 |
| 71 | Cấm ô tô quay đầu và rẽ trái | 57 | 0 | 0 |
| 72 | Đoạn đường hay xảy ra tai nạn | 134 | 0 | 0 |
| 73 | Đường đôi | 101 | 0 | 0 |
| 74 | Cấm ô tô rẻ trái | 199 | 0 | 0 |
| 75 | lên dốc nguy hiểm | 133 | 0 | 0 |
| 76 | Cầu hẹp | 108 | 0 | 0 |
| 77 | đường không bằng phẳng | 29 | 0 | 0 |
| 78 | hết giới hạn tốc độ 50km/h | 124 | 0 | 0 |
| 79 | Khu dân cư | 149 | 0 | 0 |
| 80 | Khu ít dân cư | 102 | 0 | 0 |
| 81 | Đường trơn | 92 | 0 | 0 |

## Duplicate / conflict

- MD5 groups/redundant official: **0 / 0**.
- Class-conflict groups: **0**; same-class box-conflict groups: **0**.
- Near-duplicate pairs ≤6 bits: `{"train-val": 270, "train-test": 78, "val-test": 10}`.
- Ảnh đối chiếu đã xuất: `preprocessing_output/near_duplicates_final_review_v2/index.html` (361 cặp, gồm 3 cặp train-val có dHash trùng hoàn toàn nhưng MD5 khác; audit trên loại distance 0 nên ghi 270).
- Danh sách 78 cặp train-test: `preprocessing_output/near_duplicates_final_review_v2/train_test_pairs.json`.
- Cặp có tập lớp khác nhau: train-test **5/78**, train-val **76/273**, val-test **2/10**. 5 cặp train-test được liệt kê trong `docs/NEAR_DUPLICATE_REVIEW_V2.md`.
- Không tự xóa/gộp cặp nào; chỉ duyệt tay.

## Ưu tiên bổ sung

- Lowest support train: `[('Đường có camera giám sát', 3), ('Cấm xe máy rẻ phải', 21), ('đường không bằng phẳng', 29), ('Rẽ trái', 43), ('Cấm xe tải và buýt', 44), ('Cấm đi thẳng và rẽ phải', 50), ('Rẽ phải', 55), ('Cấm đỗ xe vào ngày lẽ', 56), ('Cấm ô tô quay đầu và rẽ trái', 57), ('Công trường đang thi công', 59), ('Cảnh báo chướng ngại vật phía trước', 65), ('Đoạn đường có gờ giảm tốc', 66), ('Cấm đỗ xe vào ngày chẵn', 68), ('Cảnh báo nguy hiểm', 69), ('Chỗ đỗ xe', 71), ('Cấm ô tô quay đầu', 74), ('Đường hẹp bên trái', 82), ('Giới hạn tốc độ 90km/h', 83), ('Giới hạn tốc độ 110km/h', 84), ('Đi về bên trái', 86)]`.

## Khuyến nghị

- Giữ holdout official82 val/test gốc; không tạo ảnh test bằng augmentation.
- Bổ sung ảnh thật cho lớp có support thấp và các lớp vắng ở val/test trước khi chia lại.
- Chia train/val theo ảnh nguồn/cảnh, không chia theo từng crop augmentation.
- Cân bằng lớp bằng lấy mẫu có kiểm soát hoặc trọng số, không lặp ảnh test.
- Kiểm tra box cùng class ID trên ảnh trùng trước khi gộp; cách ly nhóm mâu thuẫn.
