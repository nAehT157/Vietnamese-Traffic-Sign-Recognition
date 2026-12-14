# Near-duplicate dHash — báo cáo duyệt tay

- Công cụ: `scripts/_impl/export_near_duplicates.py`
- Output: `preprocessing_output/near_duplicates_final_review_v2/`
- Index: `preprocessing_output/near_duplicates_final_review_v2/index.html`
- Manifest: `preprocessing_output/near_duplicates_final_review_v2/manifest.json`
- Danh sách train–test: `preprocessing_output/near_duplicates_final_review_v2/train_test_pairs.json`

## Kết quả quét

- Ngưỡng Hamming: **≤ 6 bit**
- Tổng cặp: **361**
  - train–test: **78**
  - train–val: **273**
  - val–test: **10**
- 3 cặp train–val có dHash trùng hoàn toàn nhưng MD5 khác; audit `split_audit_final_review_v2.json` loại distance 0 nên ghi 270. Export giữ lại để người duyệt xem.
- Không có MD5 trùng trong official82 (theo audit).
- Cặp có **tập lớp khác nhau**: train–test **5/78**, train–val **76/273**, val–test **2/10**.

### 5 cặp train–test cần duyệt trước

| Ảnh train | Ảnh test | dHash | Lớp khác |
|---|---|---:|---|
| `0477.jpg` | `0466.jpg` | 4 | Cảnh báo Người đi bộ cắt ngang ↔ Giới hạn tốc độ 40km/h |
| `0518.jpg` | `0529.jpg` | 5 | Cấm xe tải và buýt ↔ Giao nhau cùng cấp |
| `1234.jpg` | `1782.jpg` | 6 | Biển phân làn ↔ Cấm dừng, đỗ xe / Cấm rẽ trái / Cấm xe hai và ba bánh |
| `2558.jpg` | `2556.jpg` | 6 | Một phía có lớp Đường một chiều, phía kia không có trong tập lớp |
| `3160.jpg` | `0171.jpg` | 6 | Cảnh báo Người đi bộ cắt ngang / Cấm xe tải / Cấm đi ngược chiều / Cấm đỗ xe / Giao nhau với đường không ưu tiên / Đi theo vòng xuyến / Đi về bên phải |

Ảnh đối chiếu: `preprocessing_output/near_duplicates_final_review_v2/train-test/022_d04.jpg`, `034_d05.jpg`, `067_d06.jpg`, `074_d06.jpg`, `077_d06.jpg`. Đây là **nghi vấn cần duyệt tay**, không kết luận là nhãn sai.

## Cách duyệt

1. Mở `index.html` bằng trình duyệt.
2. Bấm **Train–Test (78)** để xem đúng nhóm cần kiểm tra.
3. Mỗi dòng có ảnh side-by-side, tên file, khoảng cách dHash, lớp có box.
4. Tick “Đã xem” để đánh dấu (lưu localStorage); không có thao tác xóa/sửa dữ liệu.

## Quy tắc

- Chỉ đánh dấu để người dùng quyết định giữ/loại; **không tự xóa, gộp hoặc sửa nhãn**.
- Nếu một cặp thực sự trùng nội dung, ghi chú vào báo cáo duyệt trước khi thay đổi dataset.
- Ảnh test không được dùng để train lại nếu chưa có quyết định rõ ràng.
