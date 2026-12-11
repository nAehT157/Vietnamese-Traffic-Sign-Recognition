# Siết nhánh OpenCV: bầu trời, bảng chữ, biển bị cắt đôi, logo và STOP

Cập nhật 04/12/2026.

Tài liệu mô tả các lỗi thực tế trên ảnh đường và cách xử lý trong
`vision_engine.py`. Mục tiêu: giảm dương tính giả của nhánh OpenCV, không làm
mất biển thật.

---

## 1. Bầu trời xanh / bảng chữ bị nhận thành I.407a, I.408

### Nguyên nhân

- Mask HSV xanh quá lỏng: bầu trời nhạt màu vẫn lọt vào mask.
- Bộ so khớp mẫu OpenCV không có lớp "Background", nên luôn ép vùng cắt vào
  một mã gần nhất.

### Đã sửa

- **Ngưỡng HSV:** xanh dương `S_min = 105` (trước 75); đỏ `V_min = 38`
  (trước 50) để bắt STOP trong bóng cây.
- **Hình học cho contour xanh:** aspect `0.55–1.45`, `solidity ≥ 0.80`,
  `extent ≥ 0.60`. Contour đỏ/vàng giữ ngưỡng cũ vì tam giác có extent thấp.
- **Độ trơn:** loại crop có `std(gray) < 15` (bầu trời phẳng).
- **Mật độ chữ:** `_is_text_board` đếm cụm nét nhỏ + mật độ biên Canny; bảng
  chữ nhiều dòng bị loại.
- **Dính mép ảnh:** box xanh lớn (>12% diện tích ảnh) chạm mép trái/phải bị
  loại — đây là bảng thông tin, không phải biển.

### Kết quả

Ảnh `duong-ngang-la-duong-gi.jpg`:

| Trước | Sau |
|---|---|
| 5× I.407a trên bầu trời (80–87%), 1× P.124f logo (95%) | Chỉ còn **R.122 STOP 84%** |

## 2. Cắt hụt nửa biển cận cảnh (P.102, W.225)

### Nguyên nhân

Vạch trắng ngang của P.102 chia vòng đỏ thành hai nửa; YOLO trả hai box
(top/bottom) nên box chỉ ôm nửa biển.

### Đã sửa

- **Gộp contour màu bị đứt** bằng convex hull, nhưng chỉ khi các mảng xếp
  **chồng dọc** (một trên, một dưới). Hai biển cạnh nhau không bị gộp.
- **`_merge_split_boxes`:** hai box cùng lớp, trùng x ≥70% chiều rộng và
  chồng dọc ≥15% chiều cao → gộp thành một box bao hợp.
- **Padding trước YOLO** là tùy chọn `yolo_pad_pct` (mặc định 0). Đã thử
  10%: giúp biển sát mép nhưng làm giảm recall trên tập pilot, nên không bật
  mặc định.

### Kết quả

Ảnh P.102 cận cảnh tổng hợp: trước 2 box nửa biển; sau **1 box đầy đủ**
`[86,37,512,461]`, P.102 100%.

## 3. Box trùng lặp và sai nhóm màu (W.225 → I.423c)

### Đã sửa

- **NMS không phân biệt lớp** trên kết quả cuối, IoU 0.45, nhưng chỉ gộp khi
  diện tích hai box chênh ≤1.8 lần — không để box lớn nuốt nhiều biển nhỏ.
- **`_drop_cluster_opencv`:** bỏ box OpenCV bao trùm ≥2 box YOLO (box gộp cụm).
- **Kiểm tra nhất quán màu:**
  - `W.*` phải có vàng + đỏ;
  - `I.*`, `R.*` (trừ R.122) phải có xanh;
  - nếu sai, chạy lại bộ đối chiếu cảnh báo; không khớp thì gắn
    `needs_review`, `verified=false`.
- **Ngưỡng hiển thị mặc định** nâng lên **0.45**.

## 4. Bỏ sót STOP và bắt nhầm logo góc ảnh

### Đã sửa

- **Quét STOP toàn ảnh** (`_scan_stop_signs`): tìm contour đỏ, thử crop sát
  viền / phần trên (bỏ cột) / nới 8–18%, chạy `StopVerifier`.
- **StopVerifier thêm kiểm tra bát giác:** `approxPolyDP` phải có 6–10 đỉnh;
  logo tròn / biển tròn bị loại.
- **Hạ `V_min` đỏ xuống 38** để không mất vùng đỏ tối dưới bóng cây.
- **Lọc logo/watermark:** box ở góc 15% ảnh, diện tích <3% ảnh, std cao
  nhưng ít cụm chữ → loại; box YOLO thô sát mép trên/dưới, std <12 → loại.

### Kết quả

- `duong-ngang-la-duong-gi.jpg`: STOP thật được nhận **R.122 84%**; logo
  P.124f và các box bầu trời biến mất.
- `4Bien.jpg`: trước có I.408 60% + R.122 logo; sau **chỉ còn P.107** (biển
  thật).

## 5. Classifier QCVN quá tự tin trên biển phân làn (I.408a 98%)

### Đã sửa

- Class "Biển phân làn" đã map sang **R.415a** trong `sign_registry.py`.
- **Không cho classifier ghi đè một mã QCVN cụ thể** khi YOLO đã đủ tin cậy:
  classifier chỉ chạy khi mã thuộc nhóm dễ nhầm / `CLS-*` / conf < 0.50.
  Nhờ vậy biển phân làn giữ R.415a thay vì bị ép sang I.408a.
- **Tie-breaker cấu trúc:** với nhóm I./R., nếu mẫu kế tiếp có tương quan
  template cao hơn mẫu top-1 ≥0,04 thì đổi. Biển phân làn (mũi tên) khớp
  R.415a tốt hơn I.408a (chữ P).
- Thêm `template_sim` (tương quan grayscale với mẫu QCVN) vào kết quả
  classifier để chẩn đoán OOD.

## 6. Biển làn giữa bị bỏ sót

- Nới aspect cho contour xanh xuống `0.55` (biển hơi vuông vẫn nhận).
- Vẫn giữ morphology đóng nhỏ trước khi tìm contour để không dính xà ngang.
- Nếu YOLO bỏ sót hoàn toàn, nhánh OpenCV chỉ chạy khi có close-up chưa được
  phủ; không tự sinh box từ mọi mảng xanh để tránh bảng chữ.

## 7. Tham số mới

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `yolo_conf` | 0.45 | Ngưỡng hiển thị YOLO |
| `yolo_pad_pct` | 0.0 | Pad viền xám trước infer (0–0.20); thử 0.08–0.10 cho ảnh biển sát mép |

## 8. Đo lại

- `real_eval` (6 ảnh, 7 biển): classification **1.000**, e2e **0.714**,
  precision **0.833** — không giảm so với trước khi siết.
- Sample scenes: **12/12**.
- Hard cases: cột 4 biển P.104/P.112/P.110a/P.111a; `4Bien` chỉ còn P.107;
  ảnh đường ngang chỉ còn STOP.

## 9. Giới hạn

- Bảng chữ xanh có bố cục không dính mép hoặc không đủ nét nhỏ vẫn có thể lọt.
- STOP scan có thể bỏ sót nếu vùng đỏ bị che >60% hoặc crop không đủ 30 px.
- `yolo_pad_pct` không bật mặc định; bật thủ công cho ảnh biển sát mép.

## 10. Biển ở xa — tiling dải chân trời

`_predict_tiles` thêm **2 tile ngang** phủ `y = 30%–80%` chiều cao ảnh, mỗi
tile rộng 60% ảnh, overlap 20%, chỉ bật khi cạnh dài ≥ 480 px. Tile dải hẹp
được phóng lên cùng `imgsz`, giúp biển 10–20 px ở xa (60 km/h, cấm xe 2 bánh
trên trụ cầu) có thêm cơ hội được phát hiện. Kết quả gộp bằng NMS.

## 11. Đọc giá trị số trên biển (30t, 4,2m)

`backend/app/services/sign_value_reader.py`.

- Cắt lõi trắng (bỏ 17% mỗi cạnh), che vòng ngoài bằng mask tròn, che tam
  giác đen với P.117/P.118.
- Otsu tách chữ, bỏ chữ "t"/"m" và dấu phẩy theo chiều cao cụm.
- So khớp từng chữ số với **glyph lấy từ chính mẫu QCVN** (P.127-10…120 phủ
  đủ 0–9) + font hệ thống; ghép lại theo thứ tự trái→phải.
- Regex theo nhóm: P.115/P.116 → `30t`; P.117/P.118 → `4.2m`; P.127 lấy giá
  trị từ mã (P.127-30 → 30 km/h).
- Nếu điểm < 0.55 → không hiển thị, tránh đoán bừa.
- Kết quả trả thêm `measured_value` và `template_note = "Mẫu minh họa QCVN"`;
  tên biển hiển thị `Hạn chế trọng tải toàn bộ xe (30t)`.

Ví dụ đã kiểm tra: P.115 mẫu 10t → đọc `10t`; P.117 → `3.5m`; P.118 →
`3.2m`; ảnh 30t tổng hợp → **`30t`**; P.127-30 → `30 km/h`.

## 12. Cổng màu/hình dạng cho biển cảnh báo

Nếu contour đỏ lớn nhất là **tam giác** và có vàng ≥6%:
- chỉ đối sánh trong nhóm `W.*`;
- không chạy matcher nhóm cấm;
- nếu không khớp mẫu cảnh báo → trả **`W.UNK` — Biển báo nguy hiểm (chưa
  xác định)**, tuyệt đối không trả `P.UNK` / P.106a.

Ảnh `w211a-thuc-te (2).jpg`: trước `P.UNK`; sau **`W.UNK`** (đúng nhóm).

## 13. Veto classifier trên lớp đóng (P.105)

Với các mã dễ bị softmax đẩy lên (P.105, P.106b, P.111b/c/d), sau khi
classifier ghi đè, matcher toàn bộ mẫu cấm được chạy lại; nếu mẫu khác tốt
hơn ≥0,06 thì đổi. Điều này nhắm ca biển cấm xe 3/4 bánh bị gán P.105.

## 14. Bảng chữ xanh nhiều dòng

Thêm `_text_line_count`: đếm số dải ngang có >2% pixel trắng. Box lớn thuộc
nhóm I./R. có ≥3 dải → loại (bảng chữ), không phải biển ký hiệu. Ảnh
`bienbao-1-1493093381.jpg`: box R.420 trên bảng "PHÍA TRƯỚC / AHEAD / 150m"
đã bị loại; chỉ còn W.245a.

## 15. Đo lại sau khi siết

| Bộ đo | Kết quả |
|---|---|
| `real_eval` | classification **1.000** · e2e **0.714** · precision **1.000** · **0 box rác** |
| Sample scenes | **12/12** |
| Ảnh đường ngang | chỉ STOP R.122 |
| Ảnh 4Bien | chỉ P.107 |
| 30t tổng hợp | P.115 · `30t` · "Mẫu minh họa QCVN" |

## 16. Từ chối biển ngoài miền QCVN 41 (biển vuông viền đỏ)

Biển cấm đường bộ QCVN 41 là **hình tròn** viền đỏ; biển đường thủy / biển
hiệu là **hình vuông** viền đỏ. `_red_square_corners` lấy 4 mảnh 18%×18% ở
4 góc bounding box; nếu ≥3 góc có tỉ lệ đỏ ≥0,18 thì kết luận biển vuông.

Khi đó:
- không chạy classifier / icon / matcher P.*;
- trả `OOD-SQ` — **"Không thuộc QCVN 41 (Biển vuông viền đỏ)"**;
- `verified=false`, `needs_review=true`, confidence 0.

Kiểm tra: biển vuông viền đỏ tổng hợp → `OOD-SQ`; biển tròn P.106a → không
kích hoạt.

## 17. Không gom bảng khi nền giữa các biển không liên tục

`_detect_sign_board` thêm **Background Continuity Check**:
- Với từng cặp box kề nhau trong một hàng, lấy dải pixel ở khoảng trống.
- Nếu dải có nhiều cây xanh/tối (green >35% hoặc dark >40%) và không đủ
  pixel nền bảng (trắng/đỏ/xanh) → cặp đó **không liên tục**.
- Một hàng chỉ được coi là hàng bảng nếu có ít nhất một cặp liên tục; cần
  ≥2 hàng như vậy mới gom bảng.

Nhờ vậy 9 biển cắm trên 5 trụ rời (nền cây) không còn bị gom thành "bảng
thông tin"; bảng thật có nền trắng/đỏ liên tục vẫn được gom.

## 18. Bầu trời / mặt nước / mặt đường

- **Mask màu lấy từ ảnh sau S1** (khử nhiễu), không lấy từ S2 (CLAHE):
  CLAHE kéo tương phản cục bộ làm trời xanh đậm thêm và biến ranh giới mây
  thành biên giả khiến mask phình to (từng tới 22,86% ảnh). S2 chỉ dùng cho
  crop phân loại.
- **Xanh `S_min = 130`**: loại trời nhạt màu / bảng chữ xanh nhạt.
- **Hình học xanh (nhánh OpenCV):**
  - Biển chữ nhật: `approxPolyDP` đúng 4 đỉnh, `solidity ≥ 0,90`,
    `extent ≥ 0,80`.
  - Biển tròn: `circularity ≥ 0,78`.
  - Box xanh >2% ảnh có `y ≤ 5` (dính mép trên) → loại.
- **YOLO:** vùng gần đơn sắc xanh, `small = 0`, `edge < 0,035`,
  `blue ≥ 45%` → loại **trước classifier**. Nếu để classifier chạy, nó có
  thể "cứu" mảng trời thành I.418/R.301h.
- **Cưỡng chế màu:** nếu box YOLO đã dự đoán P.*/W.*/I.* nhưng vùng cắt
  không có chút màu đặc trưng nào (đỏ <2%, xanh <2%, vàng <3%) thì **loại
  hẳn**, không giữ lại với cờ "cần kiểm tra". Nhánh OpenCV cũng bị loại nếu
  `_color_consistency` thất bại.
- **Mặt nước:** nâng `S_min` vàng lên 95 (phản chiếu nước đục có S thấp).
- **Mặt đường:** OpenCV chỉ nhận box ≤25% diện tích ảnh (trừ close-up) và
  tỉ lệ pixel màu biển (đỏ/xanh/vàng) ≥15%.
- **Bảng chữ xanh:** `_text_line_count` ≥3 dải trắng → loại (trừ R.122).

## 19. P.124a vs P.137

`sign_symbol_refiner.py`:
- Bỏ viền đỏ + gạch chéo, lấy lõi đen.
- P.137 (chữ T): nửa trên rộng ≥90%, nửa dưới chỉ **1 cột** dọc.
- P.124a (U quay đầu): nửa dưới có **≥2 cột** dọc.
- Chỉ đổi khi đủ rõ; trả `None` nếu mơ hồ.

## 20. Quét biển hiệu lệnh tròn xanh & tam giác cảnh báo

`_scan_blue_round_signs`: tìm contour xanh có circularity ≥0.75, chạy
classifier 257 với ràng buộc `shape=circle`; chỉ nhận R.301–R.305 khi điểm
≥0.60. Bổ sung cho các ca YOLO bỏ sót R.303.

`_scan_warning_triangles`: tìm contour đỏ dạng tam giác (approx ≤5 đỉnh),
che nền ngoài tam giác rồi chạy `WarningVerifier`. Giúp bắt W.211a gắn trên
tấm nền vuông vàng — trường hợp mask vàng ngoài là hình vuông nên tìm tam
giác trên mask đỏ. Ảnh cột 4 biển đã bắt thêm W.211a ở xa (39,9%).

## 21. Kết quả cuối

| Bộ đo | Kết quả |
|---|---|
| `real_eval` | classification **1.000** · e2e **0.714** · precision **1.000** · **0 box rác** |
| Sample scenes | **12/12** |
| Biển vuông viền đỏ | `OOD-SQ`, không còn P.103a/P.117 |
| Bảng 9 biểu tượng vs 9 biển trên trụ | bảng thật gom; biển rời không gom |
| 30t | P.115 · `30t` |
| W.211a | `W.UNK` (không còn P.UNK/P.106a) |

## 22. P.115 / P.117 / P.118 — không để matcher phủ quyết nhãn đúng

Ba biển đều tròn viền đỏ có số, nhưng mẫu QCVN tĩnh mang giá trị khác
(3,5m / 10t) nên điểm so khớp toàn phần rất thấp. Vì vậy:

- `NUMBER_VARIABLE_CODES = {P.115…P.119}` và mọi mã `P.127-*` **không đi
  qua matcher toàn phần / classifier ghi đè** khi cấu trúc đã được xác nhận.
- `refine_number_sign` trả thêm `confirmed: true` khi cấu trúc khớp đúng
  nhãn hiện tại, để hệ thống chốt nhãn thay vì rơi về `P.UNK`.
- Ưu tiên chữ **"t"** trước khi đếm tam giác: P.115 có chữ `t` nhỏ ở góc
  trên-phải. Nhờ vậy crop hơi rộng dính viền biển bên cạnh (từng đếm thành
  `n=4` tam giác → P.118) vẫn giữ đúng P.115.
- Tam giác chỉ được đếm bên trong vòng tròn **0,96R** và phải **chạm mép
  trong**; chữ số ở giữa không còn bị đếm thành tam giác trái/phải.
- Nếu cấu trúc mờ, OCR đọc hậu tố `t` (P.115) hoặc `m` / số thập phân
  (P.117, P.118) cũng đủ xác nhận. `km/h` không được tính là `m`.

## 23. P.124c vs P.124e và P.124d vs P.124f

`distinguish_124_variants` kiểm tra dải **y = 16%–36%** của lõi trắng, phía
trên cung mũi tên:
- có một khối ô tô nhỏ tách rời → P.124e / P.124f;
- chỉ là nền trắng → P.124c / P.124d.

Đã kiểm trên 4 mẫu QCVN: `P.124c → P.124c`, `P.124e → P.124e`,
`P.124d → P.124d`, `P.124f → P.124f`.

## 24. Kiểm thử bổ sung

`backend/tests/test_postprocessing.py`:
- P.115 bị gán P.118 vẫn được sửa về P.115 nhờ ưu tiên chữ `t`;
- P.117/P.118 khớp cấu trúc trả `confirmed`;
- P.124c/e và P.124d/f;
- bầu trời xanh gán P.127 bị coi là "vô vọng về màu" và bị loại;
- biển vuông viền đỏ → `_red_square_corners`; biển tròn → không.



