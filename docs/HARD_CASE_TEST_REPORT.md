# Hard-case test report — 03/12/2026

> **Tài liệu lịch sử.** Đây là báo cáo hard-case cũ, không phải điểm official82/test hiện tại. Nguồn số hiện tại: `docs/EVALUATION_PROTOCOL.md`.

## 1. Model 82 — test 82 lớp

- Ảnh: **1.016**
- Precision: **0,891**
- Recall: **0,8568**
- mAP@0.5: **0,9163**
- mAP@0.5:0.95: **0,7768**

So với model 52 cũ (mAP@0.5 0,6988 / mAP@0.5:0.95 0,5149),
model 82 tốt hơn rõ rệt.

## 2. Cột 4 biển

Cả model 82 và 52 đều đúng 4/4 trên:

- ảnh gốc 1600×1066
- bản 960×639

```text
P.104   Cấm mô tô và xe máy
P.111a  Cấm xe gắn máy
P.110a  Cấm đi xe đạp
P.112   Cấm người đi bộ
```

## 3. Audit `raw/` với model 82

### Đã sửa được

| Ảnh | Kết quả |
|---|---|
| `2021_03_22_...jpg` | P.125 — Cấm vượt, 99% |
| `tphcm-bien-bao...png` | P.130, P.131a — đúng |
| `cauthanhtri...webp` | P.127-80 — đúng |
| `bien-bao-giao-thong-duong-bo-6.webp` | P.106a 97,6%, P.123a 68,7% |
| `trungtamhoanggia...jpg` | P.102, P.104, P.112 — đúng |

### Còn sai

| Ảnh | Vấn đề |
|---|---|
| `Bien-bao-cho-ngoat-phai-W_202b.jpg` | Model 82 không có lớp W.202b; đoán P.103c/CLS-81 |
| `w211a-thuc-te (2).jpg` | Model 82 không có lớp W.211a; đoán P.127-30 |
| `duong-sat.jpg` | Biển đường sắt; đoán CLS-03 |
| `duong-ngang-la-duong-gi.jpg` | Ảnh infographic; model bắn nhiều P.103c 100% |
| `Kich-thuoc-bien-bao...jpg` | Ảnh infographic; bắn nhiều P.103c |
| `dan-tri-...jpg` | Ảnh infographic; bắn nhiều P.103c |

Nguyên nhân:

1. **Thiếu lớp** trong model 82 (W.202b, W.211a, một số biển đường sắt).
2. **Ảnh infographic/diagram** khác phân bố ảnh train → model bắn box sai.
3. **Biển quá nhỏ/mờ** → tầng 2 bỏ qua.

## 4. Deploy

- `backend/models/best.pt` = model 82.
- Backup model 52: `backend/models/best_52_previous.pt`.
- `backend/models/metrics.json` cập nhật theo test 82 lớp.
- `backend/models/best_82.pt` giữ bản gốc.

## 5. Ghi chú

- `raw/` chỉ dùng làm test hard-case, không train.
- Kết quả crop 12 ảnh trong `final_metrics.json` chỉ tham khảo:
  script gọi trực tiếp bộ xác minh, không qua bước nới box như backend.
- Muốn đúng **toàn bộ biển** trên ảnh infographic hoặc biển ngoài 82 lớp,
  cần bộ so khớp 257 mẫu QCVN hoặc bổ sung lớp/dữ liệu.

## 6. Thử nghiệm model 83 lớp (không deploy)

- Thêm lớp 82 = W.211a, 900 ảnh synthetic.
- Kết quả val: mAP@0.5 0,849; mAP@0.5:0.95 0,701.
- **Lớp W.211a: recall 0, mAP@0.5 0,104** → không học được.
- Model 83 **không được deploy**; giữ model 82.

## 7. Tầng xác minh biển cảnh báo (đã tích hợp)

`backend/app/services/warning_verifier.py` — 7 mẫu:

```text
W.202a, W.202b, W.210, W.211a, W.211b, W.224, W.225
```

Chỉ chạy khi vùng cắt là **tam giác** và YOLO không chắc/không phải cảnh báo.

Kết quả trên ảnh thật:

| Ảnh | Trước | Sau |
|---|---|---|
| `W_202b.jpg` | Đường trơn | **W.202b** (score 0,857) |
| `w211a-thuc-te (2).jpg` | Cấm xe tải | **W.211a** (score 0,367) |

Ảnh `w211a` còn biển **Cấm xe tải** bị đoán thành tốc độ 30 km/h —
đây là biển tròn cấm, chưa có verifier riêng.

## 8. Bộ lọc box rác

- Cạnh nhỏ nhất 30 px (trước 10 px).
- Tỷ lệ khung 0,50–2,00 (trước 0,28–3,20).

Đã loại các box 32×25 / 67×141 trên ảnh W.202b (bị đoán P.103c 99,7%).

## 9. Verifier biển cấm tròn (đã tích hợp)

`backend/app/services/prohibitory_verifier.py` — 12 mẫu mục tiêu:

```text
P.102, P.103a, P.103c, P.106a, P.106b, P.125,
P.130, P.131a, P.123a, P.123b, P.124a, P.124b
```

Kèm 12 mẫu tốc độ P.127-10…120 làm đối chứng. Chỉ chạy khi:

- vùng cắt là biển tròn,
- YOLO < 0,75 hoặc lớp CLS,
- mẫu thắng thuộc nhóm cấm tròn,
- điểm ≥ 0,50 và hơn mẫu kế tiếp ≥ 0,005.

Kết quả: biển **Cấm xe tải** trong ảnh `w211a` được sửa từ
“Giới hạn tốc độ 30 km/h” thành **P.106a**.

## 10. Kết quả cuối trên ảnh thật

| Ảnh | Kết quả |
|---|---|
| `W_202b.jpg` | **W.202b** — đúng |
| `w211a-thuc-te (2).jpg` | **W.211a** + **P.106a** — đúng cả 2 biển |
| `pole_960.webp` | **P.104, P.111a, P.110a, P.112** — đúng 4/4 |

Model 83 không deploy; model chính vẫn là 82 lớp.

## 11. Ảnh close-up P.102

Ảnh `images (1).jpg` (447×447) là **cận cảnh biển P.102**, nhưng YOLO bắt
thanh trắng giữa biển thành P.103c 100%, và các verifier bị bỏ qua vì
confidence quá cao.

Đã sửa:

- Phát hiện **biển lớn/close-up** (diện tích ≥ 6% ảnh).
- Bỏ các box YOLO nằm lọt trong biển.
- Chạy **OpenCV + verifier QCVN trên toàn bộ biển**.
- Nới `max_side` của contour từ 0,65 → 0,98 để nhận biển chiếm gần hết ảnh.

Kết quả live:

```text
P.102  53,6%  verified  OpenCV + QCVN close-up
```

Các ảnh khác không đổi:

```text
pole_960: P.104, P.111a, P.110a, P.112
W_202b:   W.202b
w211a:    P.106a + W.211a
```

## 12. Vì sao 91,6% không phản ánh ảnh thật

Bộ `dataset/external_train` là **các khung hình dashcam liên tiếp của cùng một
tuyến**. Split được chia ngẫu nhiên theo khung hình:

- 1.016 khung test, **975 khung có khung train kề bên (±1–2 khung)**.
- Chênh lệch điểm ảnh trung bình giữa khung test và khung train kề nó:
  **median 7,5/255** (≈ 3%).

Nghĩa là mô hình đã "thấy" gần như đúng cảnh đó ngay trước đó. Điểm 91,6%
mAP@0.5 là **trong phân phối, bị rò rỉ bởi ảnh gần trùng**, không phải khả năng
tổng quát hoá đầy đủ. Tuy vậy, khi đo trên tuyến khác (mục dưới), model vẫn
làm khá tốt với các lớp nó đã học — nên nguyên nhân chính của "ảnh nào cũng sai"
không chỉ là rò rỉ, mà còn là **thiếu lớp và lệch kiểu ảnh**.

## 13. Vòng lặp dữ liệu thật (đã dựng)

| File | Vai trò |
|---|---|
| `scripts/real_eval_propose.py` | sinh đề xuất nhãn bằng pipeline hiện tại |
| `scripts/real_eval_review.py` | dựng `review.html` để sửa nhãn offline |
| `scripts/real_eval_run.py` | đo detection recall / classification acc / end-to-end |
| `scripts/real_eval_crossroute.py` | đo trên tuyến khác (`yolo_kaggle_external`) |

Quy trình: copy ảnh thật → propose → review → xuất `labels_bundle.json` →
`real_eval_run.py`. Chi tiết trong `dataset/real_eval/README.md`.

### Baseline 6 ảnh gán tay (pilot)

| Ảnh | Nhãn | Kết quả |
|---|---|---|
| `2021_03_22…jpg` | P.125 | ✅ đúng |
| `Bien-bao-cho-ngoat-phai-W_202b.jpg` (seen) | W.202b | ✅ đúng |
| `w211a-thuc-te (2).jpg` (seen) | P.106a + W.211a | ✅ P.106a · ⬜ sót W.211a |
| `duong-sat.jpg` | R.122 (STOP) | ✅ đúng (verifier STOP) |
| `Road_sign…Da_Lat.JPG` | R.303 | ⬜ sót + 1 box rác |
| `bienbao-1-1493093381.jpg` | W.245a (Đi chậm) | ❌ đoán W.210 |

Tổng: 7 biển · đúng 4 · sai lớp 1 · sót 2 · box rác 1.

| Chỉ số | Giá trị |
|---|---:|
| Detection recall | 0,714 |
| Classification acc | 0,800 |
| End-to-end recall | 0,571 |
| Precision (mọi box) | 0,667 |
| Precision (box chắc chắn: verified + không cần kiểm tra) | 0,800 |
| Coverage (biển đúng, box chắc chắn) | 0,571 |

So với trước khi làm A/B: end-to-end 0,429 → **0,571**; classification 0,600 → **0,800**.
Đây là pilot 6 ảnh, **chưa đủ để kết luận xu hướng**; giá trị chính là bộ đo
lặp lại được và phân rã lỗi (tìm biển vs phân loại).

### Đo trên tuyến khác

`yolo_kaggle_external` (3.691 ảnh 960×540, tuyến khác) — chỉ dùng 15 lớp có tên
trùng khớp chính xác giữa taxonomy 52 lớp và 82 lớp, để so sánh công bằng với
tập trong phân phối.

| Tập | Ảnh | Box | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Cùng tuyến (lọc 15 lớp) | 425 | 558 | 0,959 | 0,911 | 0,963 | 0,820 |
| **Tuyến khác** | 346 | 554 | 0,897 | 0,873 | **0,906** | 0,707 |

Kết luận: với 15 lớp mà model 82 đã học, detector vẫn đạt **90,6% mAP@0.5**
trên tuyến khác — giảm 5,7 điểm so với cùng tuyến nhưng **không sụp đổ**.
Vậy lỗi "ảnh nào cũng sai" không nằm ở khả năng tìm biển nói chung, mà tập
trung ở:

1. **Lớp chưa có trong 82** — W.211a, W.245a (Đi chậm), R.303, R.122 (STOP), …
2. **Ảnh close-up / infographic** — khác hẳn phân phối dashcam 640×640.
3. **Nhiều lớp registry chưa map mã QCVN** (trước đây 50/127) → trả `CLS-xx`, không thể đúng.

Đây là căn cứ để chọn việc tiếp theo: mở rộng **độ phủ lớp** và **kiểu ảnh**,
chứ không phải thay detector.

## 14. Hai lỗi registry đã sửa

- `Dừng lại` (STOP) từng map sang `P.122`; QCVN dùng **`R.122`**. Đã sửa ở
  `catalog.py`, `sign_registry.py`, `sample_scenes.py`.
- 50/127 lớp của registry từng chưa có mã QCVN (trong đó nhiều lớp có tên trùng
  khớp tuyệt đối với thư viện 257 mẫu, ví dụ `Cầu hẹp` → `W.212`,
  `Đường trơn` → `W.222a`, `Đi chậm` → `W.245b`). Đã nối tự động các tên trùng
  khớp **duy nhất** và map thủ công 25 lớp đã đối chiếu mẫu thật (P.107,
  P.124c/d/e, P.137, P.139, R.420, W.208, W.233, …): còn **14/127** lớp chưa
  có mã. Số lớp của model 82 được map lên mã QCVN tăng từ ~18 lên **70/82**.

## 15. Verifier biển STOP (bát giác R.122)

`backend/app/services/stop_verifier.py`.

QCVN 41:2019 chỉ có **một** biển bát giác — R.122 "Dừng lại". Hai đặc trưng
tách nó khỏi biển cấm tròn:

| Loại | redfill (nền đỏ / khung) | cụm trắng giữa |
|---|---:|---:|
| STOP thật (`duong-sat.jpg`) | 0,66–0,71 | 3–4 |
| Mẫu R.122 | 0,73 | 4 |
| P.102 (Cấm đi ngược chiều) | 0,69 | **1** (thanh trắng) |
| P.106a / P.125 | 0,42 | 1 |
| P.111a / P.110a / P.104 / P.112 | 0,47–0,48 | – |
| P.127 tốc độ | 0,30 | – |

Ngưỡng: redfill ≥ **0,58** và **2–6** cụm trắng. Kết quả test:

- `duong-sat.jpg`: `CLS-03` → **R.122**, nguồn `YOLO + QCVN STOP`.
- P.102 cận cảnh: vẫn **P.102** (không bị đổi thành STOP).
- Toàn bộ mẫu P.102/P.103a/P.106a/P.110a/P.111a/P.112/P.125/P.130/P.131a/
  P.127 và W.224/R.303: **không** kích hoạt.

### Sửa kèm: OpenCV close-up không sinh box trùng

Ảnh có hai biển cấm lớn (`Bien-Bao.jpg`) trước đây bị OpenCV close-up sinh
thêm 3 box R.122 sai. Giờ OpenCV close-up chỉ chạy cho vùng **chưa được box
YOLO phủ** (IoU ≤ 0,40), nên ảnh này chỉ còn box YOLO (dù vẫn cần kiểm tra vì
đoán sai lớp — đã gắn `needs_review`).
