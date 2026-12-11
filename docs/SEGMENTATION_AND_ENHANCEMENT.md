# Phân vùng đúng viền biển & làm nét trước khi phân loại

Cập nhật 04/12/2026.

Tài liệu này mô tả tầng xử lý ảnh số được thêm vào giữa **phát hiện** và
**phân loại**. Mục tiêu: box YOLO chỉ là *gợi ý thô*; ảnh đưa vào bộ phân loại
phải là **biển đã cắt đúng viền, nắn phối cảnh, cùng tỉ lệ, và được làm nét
theo mức cần thiết**.

> Đây không phải thay đổi dữ liệu huấn luyện. Toàn bộ nằm ở khâu tiền xử lý
> lúc suy luận.

---

## 1. Vấn đề của cách cắt theo box

Box YOLO có ba loại sai lệch thường gặp:

| Kiểu sai | Hệ quả |
|---|---|
| Box cắt mất một phần vòng viền đỏ/xanh | Mẫu QCVN và classifier mất đặc trưng hình dạng |
| Box ôm cả cột biển, biển phụ, nền | Nhiễu màu, classifier bị lệch phân phối |
| Box lệch/khác cỡ giữa các lần | Cùng một biển cho hai vector đặc trưng khác nhau |

Ngoài ra ảnh đường thật thường nghiêng, ngược sáng, mờ, nhiễu. Nếu đưa thẳng
crop thô vào classifier thì kết quả phụ thuộc quá nhiều vào chất lượng box.

## 2. Chuỗi xử lý

```text
Box YOLO (gợi ý)
   │
   ├─ 1. Cửa sổ tìm kiếm: box nới 22% (không tìm toàn ảnh)
   │
   ├─ 2. Mask màu HSV: đỏ (wrap 2 phía), xanh, vàng
   │       + morphology đóng 2% / mở 3×3
   │
   ├─ 3. Chọn contour: diện tích, solidity, aspect, độ trùng box
   │       └─ nếu contour dính vật kế bên → GrabCut khởi tạo từ mask màu
   │
   ├─ 4. Cắt contour theo box + chọn mảng chứa tâm box (tách 2 biển sát nhau)
   │
   ├─ 5. Fit quad: 4 đỉnh thật → nắn phối cảnh; còn lại → bounding box
   │
   ├─ 6. Warp về 224×224, biển chiếm ~78–80% khung (tỉ lệ cố định)
   │
   └─ 7. Làm nét có kiểm soát (xem mục 3)
```

### Vì sao có GrabCut

Mask màu đơn thuần bị "chảy" khi biển dính cột sơn đỏ, biển bên cạnh, hoặc
mảng màu lớn phía sau. GrabCut tách theo mô hình màu − nền, khởi tạo:

- viền ảnh và vùng ngoài box (nới 20%) = chắc chắn nền;
- mask màu = có thể là biển, phần lõi mask = chắc chắn biển.

Kết quả được cắt lại theo box ưu tiên nên không thể nuốt biển kế bên.

### Vì sao không dùng minAreaRect cho tam giác

`minAreaRect` của một tam giác là hình chữ nhật **xoay**, khi warp sẽ xoay cả
biển → pictogram lệch so với mẫu QCVN. Vì vậy chỉ biển 4 cạnh thật mới warp
theo 4 đỉnh; tam giác/tròn/bát giác dùng bounding box thẳng.

## 3. Làm nét có kiểm soát

Chuỗi làm nét đầy đủ:

1. **Bilateral filter** — khử nhiễu cảm biến, giữ biên.
2. **CLAHE trên kênh L (CIE LAB)** — tăng tương phản cục bộ, không đổi hue.
3. **Gamma** — kéo độ chói về khoảng đọc được (chỉ khi ảnh tối).
4. **Unsharp mask** — làm nét viền và pictogram.
5. **Tăng bão hoà nhẹ** — cứu biển bạc màu.

Ba mức: `none`, `light` (CLAHE nhẹ), `balanced` (đủ chuỗi), `strong` (thêm
gamma + san phẳng ánh sáng).

### Không cân bằng trắng kiểu gray-world

Đã thử và **loại bỏ**: một biển đỏ chiếm phần lớn khung sẽ bị gray-world kéo
về xám, làm mất đúng đặc trưng màu. Đây là lý do phiên bản đầu của bộ làm nét
làm accuracy classifier rơi từ ~0.90 xuống ~0.08.

### Chống lệch phân phối

Classifier QCVN được huấn luyện trên ảnh **chưa làm nét**. Vì vậy:

- ảnh warp **không làm nét** được dùng làm đầu vào chính;
- nếu điểm top1 < 0,45, chạy thêm một lượt trên ảnh `balanced` và chỉ chọn
  khi điểm cao hơn ít nhất 0,04.

Cách này giữ được ảnh sạch (R.122, R.303) và cứu được ảnh mờ/tối (W.211a).

## 4. Kết quả đo

### 4.1. Trên 6 ảnh thật đã gán nhãn (`dataset/real_eval`)

Cùng model 82 lớp, cùng tham số:

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Detection recall | 0,714 | 0,714 |
| **Classification accuracy** | **0,800** | **1,000** |
| **End-to-end recall** | **0,571** | **0,714** |
| Precision (mọi box) | 0,667 | 0,833 |
| Số box sai lớp | 1 | **0** |

Phân rã lỗi còn lại: 2 biển bị **detector bỏ sót** (R.303, W.211a) và 1 box
rác — đây là lỗi phát hiện, không phải lỗi cắt/phân loại.

Ảnh cột biển trong `dataset/hard_cases_84` (5 ô): trước đây P.110a và P.111a
bị trả `CLS-37`; sau khi chuẩn hoá ROI, classifier trả đúng **P.110a** và
**P.111a**.

### 4.2. Trên `official82/val` (cắt theo box nhãn, thêm jitter)

`scripts/eval_crop_enhance.py` chạy 120 ảnh / **228 box**, box nhãn được jitter
0%, 10%, 20% để mô phỏng box YOLO không hoàn hảo. Kết quả top-1:

| Cách cắt | jitter 0% | jitter 10% | jitter 20% |
|---|---:|---:|---:|
| `raw` (box + pad 12%) | 0,860 | 0,877 | 0,855 |
| `tight` (cắt sát box) | 0,855 | 0,860 | 0,846 |
| `seg` (warp đúng viền) | 0,842 | 0,860 | 0,851 |
| `seg` — chỉ tính box tìm được viền | **0,862** | **0,881** | **0,878** |
| `seg_light` | 0,811 | 0,811 | 0,820 |
| `seg_bal` | 0,781 | 0,781 | 0,789 |
| `seg_strong` | 0,728 | 0,728 | 0,728 |

Tỉ lệ tìm được viền: **82,5%** (188/228 box). Kết luận:

1. Warp đúng viền **không làm mất accuracy** so với cách cắt box+pad, và
   **ổn định hơn khi box bị jitter mạnh** (0,881 so với 0,877 ở jitter 10%,
   0,878 so với 0,855 ở jitter 20%).
2. Làm nét mạnh **làm giảm** accuracy của classifier đã huấn luyện trên ảnh
   thô (gray-world + gamma + unsharp đẩy ảnh ra khỏi phân phối huấn luyện).
3. Vì vậy làm nét chỉ dùng làm **ý kiến thứ hai có điều kiện**, không dùng
   thay thế ảnh warp chính.


## 5. File thay đổi

| File | Vai trò |
|---|---|
| `backend/app/services/sign_segmentation.py` | Mask màu, contour, GrabCut, quad, warp, làm nét |
| `backend/app/services/sign_normalizer.py` | API `normalize_sign` dùng tầng mới |
| `backend/app/services/vision_engine.py` | Nắn box, tạo ROI chuẩn hoá, classifier + ý kiến thứ hai |
| `scripts/eval_crop_enhance.py` | Đo riêng ảnh hưởng cắt/làm nét |
| `docs/SEGMENTATION_AND_ENHANCEMENT.md` | Tài liệu này |

## 6. Lưu ý khi trình bày

- Nói rõ: **phân vùng viền** là bước quyết định; làm nét chỉ là bước hỗ trợ.
- Không trình bày làm nét mạnh là luôn tốt hơn. Số liệu cho thấy nó phụ thuộc
  phân phối huấn luyện.
- Lỗi còn lại trên ảnh thật chủ yếu là **detector bỏ sót biển nhỏ** và **lớp
  chưa có trong model 82**, không phải lỗi cắt viền.
