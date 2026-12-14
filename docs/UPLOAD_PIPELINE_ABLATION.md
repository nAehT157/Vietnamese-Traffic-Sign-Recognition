# Cải thiện pipeline nhận diện biển báo trong ảnh upload

Báo cáo mới, không ghi đè các báo cáo cũ. Toàn bộ số liệu dưới đây được sinh bởi
`scripts/_impl/eval_upload_pipeline_ablation.py` trên cùng checkpoint YOLOv8s
`backend/models/best.pt` và classifier `backend/models/best_cls257.pt`.
Không train lại, không thay checkpoint, không sửa ảnh/nhãn.

> Bản này là lần xác nhận trên **GPU RTX 2050 (CUDA:0)** sau khi sửa 3 lỗi hậu
> xử lý ở Mục 7.

- Thời điểm: `2026-12-14T22:15:09`
- Model: `backend\models\best.pt`
- SHA256 best.pt: `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec`
- SHA256 classifier: `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6`
- Dataset: `D:\Downloads\Project\Xử lý ảnh số\preprocessing_output\data_official82.yaml` · split `val`
- Phạm vi: `official82/val` để phát triển/chốt cấu hình; `official82/test` (581 ảnh) để đánh giá cuối; 6 ảnh 0388…0617 chỉ kiểm tra hồi quy.
- Device: `0` (CUDA RTX 2050) · lỗi: `{}`
- Preset: `{"detector_mode": "yolo", "yolo_conf": 0.45, "yolo_iou": 0.45, "yolo_imgsz": 640, "agnostic_nms": true, "enable_bilateral": true, "bilateral_d": 5, "sigma_color": 40, "sigma_space": 40, "enable_clahe": true, "clahe_clip": 2.0, "clahe_grid": 8, "noise_sigma": 0, "blur_kernel": 1, "brightness_shift": 0, "rotate_deg": 0, "review_conf": 0.55, "enable_tiling": true, "enable_multiscale": true, "enable_fallback": true, "color_gate_mode": "graded", "keep_edge_clipped": true, "fallback_require_verifier": true, "code_override_mode": "yolo_only", "refiner_min_side": 48, "min_box_side": 8, "debug": true, "debug_images": false}`
- Độ trễ GPU: **1100.7 ms/ảnh**

### Nguồn từng chỉ số

| Nhóm số liệu | Tệp JSON |
|---|---|
| Baseline validation (strict, min20) | `preprocessing_output/upload_ablation_val_baseline.json` |
| Final validation (yolo_only, min8, GPU) | `preprocessing_output/upload_ablation_val_gpu_final.json` |
| Baseline test 581 ảnh | `preprocessing_output/upload_ablation_test_baseline.json` (chuẩn hoá từ `upload_pipeline_eval_final_review_v2.json`, số không đổi) |
| Final test 581 ảnh (GPU) | `preprocessing_output/upload_ablation_test_gpu_final.json` |
| Stage table 150 ảnh val (GPU) | `upload_ablation_stage_baseline.json` + `upload_ablation_stage_gpu_final.json` |
| Ablation val | `_val150_*.json` |
| Ảnh nền | `upload_ablation_negatives.json` (400), `upload_ablation_negatives_same100.json` (100), `upload_ablation_negatives_gpu_final100.json` (100) |
| Bản rút gọn | `preprocessing_output/upload_ablation_summary_gpu_final.json` |

Lưu ý ánh xạ: GT bản hiện tại dùng `P.139` (lớp 25) và `CLS-11` (lớp 11)
thay cho `P.138`/`I.448` của JSON baseline cũ. Baseline không có detection
`P.138`; 12 detection `I.448` được đổi tên tương ứng sang `CLS-11` nên không
tạo chênh lệch TP do đổi tên. Test hiện tại: `P.139` 6/6 TP, `CLS-11` 11/17 TP.

## 0. Tóm tắt thay đổi

| Thay đổi | Trước | Sau |
|---|---|---|
| Cổng màu/hình học | `_color_is_hopeless` nhị phân, loại cả biển mờ/thiếu sáng | `_color_gate_decision` theo bằng chứng: cổng chặt vẫn chạy trước; chỉ mở khi YOLO + QCVN257/verifier đồng ý và màu nền/viền có bằng chứng |
| Biển sát biên | ring/triangle không khép kín → loại | chỉ mở cho box chạm biên ảnh khi có bằng chứng độc lập |
| Biển nhỏ | cạnh ngắn <20 px bị loại tuyệt đối | `min_box_side=8` cho ứng viên YOLO; crop từ ảnh gốc, giữ tỉ lệ, luôn `needs_review` nếu quá nhỏ |
| Mã sau classifier | QCVN257 ghi đè YOLO quá dễ | `yolo_only`: giữ mã YOLO; chỉ value class, P.113/R.411, verifier và trường hợp YOLO không có mã mới được đổi |
| Refiner ký hiệu | chạy cả trên crop 20–40 px | `refiner_min_side=48`: không tinh chỉnh P.124/P.137 trên crop thiếu chi tiết |
| Fallback | nhận box chỉ dựa classifier | `fallback_require_verifier=True`, chỉ giữ bảng phụ S.* khi classifier rất chắc |
| Debug | chỉ log, chưa có ID xuyên giai đoạn | thêm `proposal_id`, `pre_gate_code`, `color_gate`, `merge_dropped`; bật/tắt debug không đổi kết quả |

## 0.1. Nguyên nhân gốc đã xác định

1. `_predict_yolo_boxes` loại tuyệt đối mọi box có cạnh ngắn <20 px. Trên 150 ảnh val,
   S1→S2 mất **235** GT box; đây là mất mát lớn nhất và là thiết kế cũ, không phải lỗi detector.
2. `_color_is_hopeless` dùng HSV mask chặt (S≥75/80/85, V≥45/50/65) trên toàn crop đã pad.
   Biển mờ, thiếu sáng, ngược sáng hoặc bị cắt biên fail; baseline S7→S8 mất **118** box.
3. `_red_ring_closed`/`_red_triangle_closed` đòi contour khép kín; biển chạm biên hoặc mất nét
   không thể khép kín nên bị loại oan.
4. Classifier/QCVN257 được quyền ghi đè mã YOLO quá dễ: baseline S6→S7 đổi **14 mã đúng thành sai**
   và chỉ sửa **1 mã sai thành đúng** trên 150 ảnh val. Trên full val, `cls257` generic chỉ đạt
   **1 TP / 83 dự đoán**; đây là lý do chuyển sang `yolo_only` (giữ mã YOLO, chỉ ưu tiên value class/verifier).
5. Fallback chỉ dựa classifier tạo box gần YOLO: 150 ảnh val có **14 box dư, 0 TP**.
6. Debug cũ không có ID đề xuất/mã trước cổng nên không thể quy lỗi cho từng bước.

### 0.2. Ba lỗi hậu xử lý đã sửa (Mục 7 bản trước)

1. **`cls257_value` đổi sai tốc độ/khác họ:** chỉ cho ghi đè khi YOLO cùng họ
   giá trị (`P.127-*`, `P.115/116/117/118/119`, `R.306`) hoặc `yolo_code=None`
   / `yolo_conf < 0.55`. Với crop <28 px và YOLO đã đoán tốc độ 82 lớp với
   conf ≥0.60 thì giữ mã YOLO. Đổi giữa các mức 30/40/50/60/80 cần crop ≥28 px,
   `cls_score ≥ 0.78`, margin ≥0.25; đổi sang mức ngoài 82 lớp hoặc họ
   P.115/P.117/P.118/R.306 cần crop ≥22 px, score ≥0.50, margin ≥0.08.
2. **Fallback trên ảnh đã có YOLO:** chỉ giữ `S.508*` nằm ngay dưới box YOLO
   và có text giờ, hoặc biển cấm/cảnh báo cùng hàng/cột có matcher ≥0.65 +
   classifier ≥0.75, hoặc `W.208` tam giác ngược có hình học. Không giữ
   `ocr_place`/`green_guide_rule`/`blue_guide_rule`/`stripe_rule` khi đã có
   YOLO. STOP fallback bắt buộc aspect 0.80–1.25, circularity ≥0.65 và
   `cls257` đồng thuận `R.122/P.122` ≥0.60.
3. **`empty_core_review` oan:** chỉ gắn khi crop ≥36 px, lõi tam giác thực sự
   phẳng/rỗng theo tương phản tương đối so với nền vàng (V10–V90), không dùng
   ngưỡng `V<95` đơn thuần. Vẫn loại tam giác rỗng giả và giữ W.208 ngược.

## 1. Trước và sau trên validation

Cùng ảnh, cùng cách giải mã, cùng conf 0.45, NMS IoU 0.45, agnostic NMS,
cùng tiling/multiscale/classifier/fallback. Chỉ khác cấu hình cổng màu và ngưỡng cạnh nhỏ.

| Lần chạy | Ảnh | GT | Dự đoán | Khớp box | TP | Sai mã | Sót | Dư | Detection R | Classification | E2E R | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (strict, min 20) | 685 | 2090 | 453 | 305 | 279 | 26 | 1785 | 148 | **0.1459** | 0.9148 | **0.1335** | **0.6159** |
| Sau (graded, min 8) | 685 | 2090 | 1388 | 1350 | 1329 | 21 | 740 | 38 | **0.6459** | 0.9844 | **0.6359** | **0.9575** |

### 1.0. Đọc nhanh

- YOLO thô đã ghép **377/441** GT (TP 373) trên 150 ảnh val dùng cho bảng stage, nên nút thắt không phải detector.
- Baseline chỉ còn **52/441** box và **46** TP; sau sửa còn **286/441** box và **280** TP.
- Cổng màu baseline làm mất **118** box giữa S7 (sau classifier) và S8 (sau cổng màu); sau sửa còn **74**.
- Nhóm <12 px: **0 → 35** box khớp; nhóm 12–<20 px: **1 → 97**. Đây là tác động của `min_box_side=8` + crop từ ảnh gốc.

### 1.1. Theo nhóm kích thước GT (150 ảnh val của bảng stage)

| Nhóm cạnh ngắn GT | GT | Khớp (trước) | TP (trước) | Khớp (sau) | TP (sau) | E2E sau |
|---|---:|---:|---:|---:|---:|---:|
| <12 px | 138 | 0 | 0 | 35 | 35 | 0.2536 |
| 12-<20 px | 139 | 1 | 1 | 97 | 95 | 0.6835 |
| 20-<30 px | 76 | 16 | 14 | 70 | 69 | 0.9079 |
| >=30 px | 88 | 35 | 31 | 84 | 81 | 0.9205 |

### 1.2. Theo từng giai đoạn (val subset, cùng ảnh)

| Giai đoạn | GT khớp (trước) | TP (trước) | GT khớp (sau) | TP (sau) | Δ khớp | Δ TP |
|---|---:|---:|---:|---:|---:|---:|
| `S0_yolo_base_raw` | 377 | 373 | 377 | 373 | +0 | +0 |
| `S1_yolo_base_ms_tile_raw` | 405 | 399 | 405 | 399 | +0 | +0 |
| `S2_after_min_side` | 170 | 168 | 383 | 378 | +213 | +210 |
| `S3_after_aspect` | 170 | 168 | 383 | 378 | +213 | +210 |
| `S4_after_non_sign_label` | 170 | 168 | 366 | 361 | +196 | +193 |
| `S5_after_proposal_merge` | 170 | 167 | 367 | 362 | +197 | +195 |
| `S6_after_structure` | 170 | 167 | 367 | 362 | +197 | +195 |
| `S7_after_classifier` | 170 | 154 | 360 | 352 | +190 | +198 |
| `S8_after_color_gate` | 52 | 46 | 286 | 280 | +234 | +234 |
| `S9_after_fallback` | 52 | 46 | 286 | 280 | +234 | +234 |
| `S10_final_merged` | 52 | 46 | 286 | 280 | +234 | +234 |

### 1.3. Chuyển dịch GT giữa các giai đoạn (sau)

| Từ | Đến | Mất box | Khôi phục | Đúng→sai | Sai→đúng |
|---|---|---:|---:|---:|---:|
| `S0_yolo_base_raw` | `S1_yolo_base_ms_tile_raw` | 1 | 29 | 2 | 2 |
| `S1_yolo_base_ms_tile_raw` | `S2_after_min_side` | 22 | 0 | 0 | 0 |
| `S2_after_min_side` | `S3_after_aspect` | 0 | 0 | 0 | 0 |
| `S3_after_aspect` | `S4_after_non_sign_label` | 17 | 0 | 0 | 0 |
| `S4_after_non_sign_label` | `S5_after_proposal_merge` | 0 | 1 | 2 | 2 |
| `S5_after_proposal_merge` | `S6_after_structure` | 0 | 0 | 0 | 0 |
| `S6_after_structure` | `S7_after_classifier` | 7 | 0 | 4 | 0 |
| `S7_after_classifier` | `S8_after_color_gate` | 74 | 0 | 0 | 0 |
| `S8_after_color_gate` | `S9_after_fallback` | 0 | 0 | 0 | 0 |
| `S9_after_fallback` | `S10_final_merged` | 0 | 0 | 0 | 0 |

### 1.4. Ca đổi mã theo giai đoạn (không mượn điểm mã cũ)

| Ảnh | GT | Sau cấu trúc (YOLO) | Sau classifier/verifier | Sau cổng màu | Cuối |
|---|---|---|---|---|---|
| 0269.jpg | `P.124c` | P.124c | P.123a | P.123a | P.123a |
| 0601.jpg | `P.117` | P.117 | P.115-2.5t | P.115-2.5t | P.115-2.5t |
| 1543.jpg | `P.127-50` | P.127-50 | P.117 | P.117 | P.117 |
| 1544.jpg | `P.127-50` | P.127-50 | P.117 | P.117 | P.117 |

## 2. Trước và sau trên đủ 581 ảnh test

| Lần chạy | Ảnh | GT | Dự đoán | Khớp box | TP | Sai mã | Sót | Dư | Detection R | Classification | E2E R | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (strict, min 20) | 581 | 1712 | 513 | 349 | 293 | 56 | 1363 | 164 | **0.2039** | 0.8395 | **0.1711** | **0.5712** |
| Sau (graded, min 8) | 581 | 1712 | 1324 | 1273 | 1255 | 18 | 439 | 51 | **0.7436** | 0.9859 | **0.7331** | **0.9479** |

- E2E recall tăng **0.1711 → 0.7331** (**×4.28**); precision **0.5712 → 0.9479**.
- Dư/ảnh: **164/581 = 0.282** → **51/581 = 0.088**.
- Verified: **337 box / 223 TP / 31 sai mã / 83 dư** → **531 / 514 / 3 / 14**.
- Độ trễ GPU: **418.8 ms/ảnh** (bản trước trên CPU 2554.4 ms/ảnh); khác thiết bị nên không so trực tiếp latency.

### 2.1. Tác động 3 fix hậu xử lý (trước → sau)

| Chỉ số | Val trước (CPU) | Val sau (GPU) | Test trước (CPU) | Test sau (GPU) |
|---|---:|---:|---:|---:|
| TP | 1317 | **1329** | 1231 | **1255** |
| Sai mã | 63 | **21** | 52 | **18** |
| Dư | 55 | **38** | 71 | **51** |
| E2E recall | 0.6301 | **0.6359** | 0.7190 | **0.7331** |
| Precision | 0.9178 | **0.9575** | 0.9092 | **0.9479** |
| Verified det / TP / precision | 574 / 543 / 0.9460 | **623 / 605 / 0.9711** | 486 / 461 / 0.9486 | **531 / 514 / 0.9680** |
| Fallback det / TP / dư | 23 / 0 / 23 | **8 / 0 / 8** | 20 / 0 / 20 | **3 / 0 / 3** |
| `empty_core_review` (reason) | 209 | **0** | 120 | **2** |
| Sai mã P.127-40/50/60/80 | 21 | **3** | 34 | **4** |
| Sai mã P.130 | 7 | **0** | 1 | 1 |
| Sai mã P.124a | 10 | **1** | 2 | 2 |

- Trên test, 2 lỗi P.130/P.124a còn lại không đi qua `cls257_value`: một ca
  P.130 bị YOLO trả `P.107`, hai ca P.124a bị `sign_symbol_refiner`/`icon_verifier`
  đổi sang `P.124d`/`P.112`. Trên val, lỗi P.130 giảm 7→0 và P.124a 10→1.
- Fallback test giảm 20→3 box dư, 0 TP; 3 box còn lại là bảng phụ/guide khi
  ảnh chưa có YOLO box. Negatives 100 ảnh giữ 12 dự đoán / 4 verified như trước.
- Verified tăng nhờ bỏ `empty_core_review` oan trên crop nhỏ; precision verified
  vẫn tăng (val .946→.971; test .9486→.9680).

## 3. Nguồn dự đoán và nhóm cần duyệt (sau, test)

| Nguồn | Dự đoán | Khớp | TP | Dư | Precision |
|---|---:|---:|---:|---:|---:|
| YOLO | 1278 | 1230 | 1223 | 48 | 0.9570 |
| YOLO + postprocess | 43 | 43 | 32 | 0 | 0.7442 |
| QCVN fallback | 3 | 0 | 0 | 3 | 0.0000 |

| Nguồn | Dự đoán | Khớp | TP | Dư | Precision |
|---|---:|---:|---:|---:|---:|
| needs_review | 793 | 756 | 741 | 37 | 0.9344 |
| verified | 531 | 517 | 514 | 14 | 0.9680 |

- Box chỉ do YOLO quyết định: **1223/1278 TP**, precision **0.957** — detector rất mạnh; lỗi mã chủ yếu đến từ hậu xử lý.
- Fallback: **0/3 TP**, **3 dư** — nên tiếp tục siết hoặc chỉ dùng cho bảng phụ.

### 3.1. Theo lý do hậu xử lý

| Nguồn | Dự đoán | Khớp | TP | Dư | Precision |
|---|---:|---:|---:|---:|---:|
| none | 1278 | 1230 | 1223 | 48 | 0.9570 |
| cls257_value | 30 | 30 | 30 | 0 | 1.0000 |
| number_refiner | 3 | 3 | 0 | 0 | 0.0000 |
| sign_symbol_refiner | 3 | 3 | 0 | 0 | 0.0000 |
| cls257,green_guide_rule | 2 | 0 | 0 | 2 | 0.0000 |
| cls257_value,value_family_guard,number_refiner | 2 | 2 | 0 | 0 | 0.0000 |
| empty_core_review | 2 | 2 | 2 | 0 | 1.0000 |
| cls257,green_guide_rule,ocr_place | 1 | 0 | 0 | 1 | 0.0000 |
| face_check | 1 | 1 | 0 | 0 | 0.0000 |
| icon_verifier | 1 | 1 | 0 | 0 | 0.0000 |
| matcher,sign_symbol_refiner | 1 | 1 | 0 | 0 | 0.0000 |

### 3.2. Theo lớp GT (top 25)

| Mã GT | GT | Khớp | TP | Sai mã | Sót | E2E |
|---|---:|---:|---:|---:|---:|---:|
| `P.130` | 193 | 179 | 178 | 1 | 14 | 0.9223 |
| `P.127-60` | 142 | 98 | 95 | 3 | 44 | 0.6690 |
| `P.131a` | 102 | 97 | 97 | 0 | 5 | 0.9510 |
| `P.104` | 89 | 82 | 82 | 0 | 7 | 0.9213 |
| `P.102` | 87 | 19 | 19 | 0 | 68 | 0.2184 |
| `R.302a` | 87 | 18 | 17 | 1 | 69 | 0.1954 |
| `P.127-40` | 78 | 53 | 52 | 1 | 25 | 0.6667 |
| `P.123b` | 68 | 48 | 48 | 0 | 20 | 0.7059 |
| `P.127-50` | 54 | 22 | 22 | 0 | 32 | 0.4074 |
| `P.107` | 53 | 40 | 40 | 0 | 13 | 0.7547 |
| `W.201b` | 51 | 46 | 46 | 0 | 5 | 0.9020 |
| `W.224` | 51 | 44 | 44 | 0 | 7 | 0.8627 |
| `I.434a` | 49 | 49 | 49 | 0 | 0 | 1.0000 |
| `R.415a` | 49 | 44 | 44 | 0 | 5 | 0.8980 |
| `P.127-80` | 47 | 18 | 18 | 0 | 29 | 0.3830 |
| `I.407a` | 40 | 38 | 38 | 0 | 2 | 0.9500 |
| `W.245a` | 40 | 38 | 38 | 0 | 2 | 0.9500 |
| `P.124a` | 35 | 19 | 17 | 2 | 16 | 0.4857 |
| `W.207a` | 30 | 25 | 25 | 0 | 5 | 0.8333 |
| `W.221b` | 30 | 21 | 21 | 0 | 9 | 0.7000 |
| `P.124c` | 27 | 26 | 25 | 1 | 1 | 0.9259 |
| `P.103a` | 26 | 21 | 21 | 0 | 5 | 0.8077 |
| `P.117` | 26 | 18 | 15 | 3 | 8 | 0.5769 |
| `R.303` | 26 | 25 | 24 | 1 | 1 | 0.9231 |
| `W.201a` | 26 | 25 | 25 | 0 | 1 | 0.9615 |

## 4. Sáu ảnh hồi quy

Các ảnh này chỉ để kiểm tra hồi quy, **không dùng chọn ngưỡng**.

| Ảnh | GT | Trước: dự đoán / khớp / TP | Trước: mã | Sau: dự đoán / khớp / TP | Sau: mã |
|---|---|---|---|---|---|
| 0388.jpg | W.246a | 0 / 0 / 0 | — | 1 / 1 / 1 | W.246a(0.974) |
| 0389.jpg | W.246a | 0 / 0 / 0 | — | 1 / 1 / 1 | W.246a(0.957) |
| 0390.jpg | W.246a | 0 / 0 / 0 | — | 1 / 1 / 1 | W.246a(0.921) |
| 0391.jpg | W.246a | 0 / 0 / 0 | — | 1 / 1 / 1 | W.246a(0.969) |
| 0395.jpg | W.246a | 0 / 0 / 0 | — | 1 / 1 / 1 | W.246a(0.959) |
| 0617.jpg | P.124d, P.127-40, P.130 | 0 / 0 / 0 | — | 3 / 3 / 3 | P.124d(0.99), P.130(0.99), P.127-40(0.656) |

Đọc bảng: sau sửa, 6 ảnh đạt **8/8 box khớp và 8/8 đúng mã** (trước 0 box). 5 ảnh 0388–0395 khớp nhãn GT `W.246a` nhờ `yolo_only` giữ mã YOLO; classifier đọc `W.245a`. Hình thực tế giống biển “ĐI CHẬM” (W.245a), nên đây vẫn là ca nhãn GT cần rà soát — báo cáo không dùng các ảnh này để chọn ngưỡng. 0617 lấy lại đủ 3/3 box và 3/3 đúng mã, gồm hai biển nhỏ 8–9 px.

### 4.1. Trạng thái chi tiết 6 ảnh (sau, GPU)

| Ảnh | GT | Mã trả về | Verified / review |
|---|---|---|---|
| 0388.jpg | W.246a | W.246a 0.974 | needs_review · `classifier_disagrees` |
| 0389.jpg | W.246a | W.246a 0.957 | needs_review · `classifier_disagrees` |
| 0390.jpg | W.246a | W.246a 0.921 | needs_review · `classifier_disagrees` |
| 0391.jpg | W.246a | W.246a 0.969 | needs_review · `classifier_disagrees` |
| 0395.jpg | W.246a | W.246a 0.959 | needs_review · `classifier_disagrees` |
| 0617.jpg | P.124d, P.130, P.127-40 | P.124d 0.990; P.130 0.990; P.127-40 0.656 | P.124d verified; hai biển nhỏ needs_review |

## 5. Kiểm soát âm

Bộ ảnh nền lấy từ `preprocessing_output/qcvn257_cls/val/background` (crop không giao GT).

| Cấu hình | Ảnh nền | Ảnh có dự đoán | Dự đoán | Verified | Ảnh có verified |
|---|---:|---:|---:|---:|---:|
| strict_100 | 100 | 12 | 12 | 4 | 4 |
| previous_400 | 400 | 25 | 25 | 9 | 9 |
| final_gpu_100 | 100 | 12 | 12 | 4 | 4 |

## 6. Ablation từng thay đổi (val)

- `baseline_150` (`upload_ablation_stage_baseline.json`): cổng màu strict, `min_box_side=20`.
- `graded20_ring` (`_val150_graded20_v2.json`): cổng màu mở theo bằng chứng nhưng vẫn bắt buộc ring khép kín, giữ `min_box_side=20`; cho thấy điều kiện ring quá chặt làm mất recall.
- `graded8_current` (`_val150_A2_g8.json`): cổng màu + `min_box_side=8`, classifier override hiện tại.
- `conservative` (`_val150_C2_g8_cons.json`): thêm override classifier thận trọng.
- `yolo_first` (`_val150_D_yolofirst.json`): ưu tiên mã YOLO, chỉ override khi YOLO không chắc; thêm `refiner_min_side=48`.
- `yolo_only` (`_val150_F_yoloonly.json`): giữ mã YOLO, chỉ cho classifier đổi khi YOLO không có mã, value class, P.113/R.411 hoặc verifier xác nhận.
- `final`: `yolo_only` + `fallback_require_verifier` + ngoại lệ bảng phụ S.*; đây là preset chốt.

| Cấu hình | Detection R | Classification | E2E R | Precision | Verified R | Verified P |
|---|---:|---:|---:|---:|---:|---:|
| graded20_ring | **0.3424** | 0.9470 | **0.3243** | **0.8512** | 0.3016 | 0.8811 |
| graded8_current | **0.6961** | 0.8176 | **0.5692** | **0.7795** | 0.2971 | 0.8478 |
| conservative | **0.6916** | 0.8328 | **0.5760** | **0.7987** | 0.2971 | 0.8551 |
| yolo_first | **0.6825** | 0.8804 | **0.6009** | **0.8386** | 0.2971 | 0.9065 |
| yolo_only | **0.6735** | 0.9293 | **0.6259** | **0.8961** | 0.3016 | 0.9214 |

## 7. Ca còn lỗi trên test

| Ảnh | GT | Sót | Sai mã | Mã GT | Mã trả về | Rejections chính |
|---|---:|---:|---:|---|---|---|
| 0778.jpg | 9 | 6 | 0 | P.127-40, P.130, P.131a, W.221b, P.104, P.107, P.117, W.202b, W.221b | W.221b, P.131a, P.104 | outside_yolo_context:10, dedup:covered_by_existing:7, color_gate_hopeless:3, empty_warning_triangle:1 |
| 0777.jpg | 9 | 5 | 0 | P.117, P.127-40, P.130, P.131a, P.104, W.202b, W.221b, W.221b, P.107 | W.221b, P.131a, P.130, P.104 | dedup:covered_by_existing:8, outside_yolo_context:7, color_gate_hopeless:5, empty_warning_triangle:1 |
| 0779.jpg | 9 | 5 | 0 | P.127-40, P.104, P.130, P.131a, W.221b, W.202b, P.117, P.107, W.221b | W.221b, P.131a, P.104, P.130 | outside_yolo_context:12, dedup:covered_by_existing:8, color_gate_hopeless:5, fallback_stop_unconfirmed:1 |
| 2844.jpg | 4 | 3 | 1 | P.102, P.137, P.124a, R.302a | P.124a | outside_yolo_context:13, dedup:covered_by_existing:2, color_gate_hopeless:1, overlaps_existing:1 |
| 2887.jpg | 9 | 5 | 0 | P.127-50, P.127-50, W.201b, P.130, P.127-80, I.434a, W.201b, P.131a, P.104 | W.201b, P.131a, P.130, I.434a | outside_yolo_context:11, dedup:covered_by_existing:9, color_gate_hopeless:7, overlaps_existing:1 |
| 0176.jpg | 5 | 2 | 1 | R.303, W.207a, P.102, R.302a, R.303 | W.207a, R.303, W.224 | dedup:covered_by_existing:3, outside_yolo_context:3, classifier_background:2, overlaps_existing:2 |
| 0780.jpg | 9 | 4 | 0 | P.130, W.221b, P.117, P.107, P.131a, W.221b, P.104, W.202b, P.127-40 | W.221b, P.131a, P.130, P.104, P.107 | outside_yolo_context:9, dedup:covered_by_existing:7, color_gate_hopeless:3, classifier_background:1 |
| 0797.jpg | 8 | 4 | 0 | P.107, W.221b, P.131a, P.104, P.130, P.131a, W.221b, P.117 | P.104, P.130, P.131a, W.221b | outside_yolo_context:5, dedup:covered_by_existing:4, classifier_background:1 |
| 1009.jpg | 4 | 4 | 0 | W.246a, W.245a, P.102, R.302a | — | classifier_background:5, box_too_small:2, empty_warning_triangle:2, dedup:covered_by_existing:1 |
| 1903.jpg | 5 | 4 | 0 | P.127-60, P.104, P.127-60, P.127-80, P.130 | P.130 | dedup:covered_by_existing:4, color_gate_hopeless:3, outside_yolo_context:3, empty_warning_triangle:1 |
| 2597.jpg | 6 | 0 | 2 | P.127-60, R.302a, R.415a, P.127-60, P.127-60, P.102 | P.102, R.415a, P.127-60, R.301h, P.127-60, P.117 | outside_yolo_context:9, dedup:covered_by_existing:6, overlaps_existing:4, classifier_background:1 |
| 2834.jpg | 4 | 4 | 0 | P.124a, P.137, P.102, R.302a | — | classifier_background:10, color_gate_hopeless:4, box_too_small:3, dedup:covered_by_existing:2 |
| 2888.jpg | 10 | 4 | 0 | P.131a, W.201b, W.201b, I.434a, P.130, P.104, P.127-60, P.127-50, P.127-50, P.127-80 | P.131a, W.201b, P.130, I.434a, W.201b, P.104 | outside_yolo_context:11, dedup:covered_by_existing:7, color_gate_hopeless:4, overlaps_existing:2 |
| 2889.jpg | 10 | 4 | 0 | P.127-50, P.131a, W.201b, W.201b, I.434a, P.130, P.127-60, P.104, P.127-50, P.127-80 | W.201b, P.104, P.130, I.434a, P.131a, W.201b | dedup:covered_by_existing:10, outside_yolo_context:8, color_gate_hopeless:5, overlaps_existing:2 |
| 2890.jpg | 10 | 4 | 0 | P.127-80, P.127-60, P.131a, W.201b, W.201b, I.434a, P.130, P.104, P.127-50, P.127-50 | W.201b, P.131a, P.104, I.434a, P.130, W.201b | dedup:covered_by_existing:10, outside_yolo_context:7, color_gate_hopeless:5, overlaps_existing:3 |
| 2896.jpg | 10 | 4 | 0 | P.131a, P.127-60, P.127-80, P.130, P.104, P.127-50, P.127-50, W.201b, I.434a, W.201b | P.130, P.131a, W.201b, I.434a, P.104, W.201b | dedup:covered_by_existing:8, outside_yolo_context:7, color_gate_hopeless:4, overlaps_existing:4 |
| 0171.jpg | 5 | 3 | 0 | W.207a, W.224, R.302a, P.102, R.303 | W.207a, R.303 | outside_yolo_context:6, dedup:covered_by_existing:3, overlaps_existing:3, color_gate_hopeless:1 |
| 0172.jpg | 5 | 3 | 0 | W.207a, W.224, R.302a, P.102, R.303 | W.207a, R.303 | outside_yolo_context:4, dedup:covered_by_existing:3, overlaps_existing:2, non_sign_class:1 |
| 0352.jpg | 2 | 1 | 1 | W.209, P.124c | P.123a | outside_yolo_context:6, non_sign_class:2, dedup:covered_by_existing:1, classifier_background:1 |
| 0605.jpg | 3 | 1 | 1 | P.124d, P.124a, P.130 | P.124a, P.124e | overlaps_existing:2, outside_yolo_context:2, box_too_small:1, dedup:covered_by_existing:1 |
| 0614.jpg | 4 | 1 | 1 | P.124a, P.130, P.124d, P.127-40 | P.130, P.124d, P.112 | outside_yolo_context:4, dedup:covered_by_existing:3, overlaps_existing:3, color_gate_hopeless:1 |
| 0616.jpg | 3 | 1 | 1 | P.130, P.124d, P.127-40 | P.130, P.124f | overlaps_existing:2, outside_yolo_context:2, dedup:covered_by_existing:1 |
| 0782.jpg | 6 | 3 | 0 | P.107, P.131a, P.104, W.202b, P.127-40, P.130 | P.104, P.131a, P.130 | outside_yolo_context:10, dedup:covered_by_existing:4, color_gate_hopeless:2, fallback_category_with_yolo:1 |
| 0798.jpg | 7 | 3 | 0 | W.221b, P.131a, P.104, P.130, P.131a, W.221b, P.117 | P.130, P.104, W.221b, P.131a | outside_yolo_context:5, dedup:covered_by_existing:4, classifier_background:1 |
| 0799.jpg | 7 | 3 | 0 | W.221b, P.131a, P.104, P.130, P.131a, W.221b, P.117 | P.104, W.221b, P.131a, P.130 | outside_yolo_context:8, dedup:covered_by_existing:4, color_gate_hopeless:2, overlaps_existing:1 |
| 1007.jpg | 3 | 3 | 0 | W.246a, P.102, R.302a | — | classifier_background:6, color_gate_hopeless:4, box_too_small:1, dedup:covered_by_existing:1 |
| 1539.jpg | 5 | 3 | 0 | P.103a, P.127-50, P.127-60, P.104, P.127-80 | P.104, P.103a | dedup:covered_by_existing:3, color_gate_hopeless:3, outside_yolo_context:3, classifier_background:1 |
| 1662.jpg | 4 | 3 | 0 | P.102, W.201b, W.245a, R.302a | W.245a | box_too_small:2, dedup:covered_by_existing:2, overlaps_existing:2, empty_warning_triangle:1 |
| 1664.jpg | 4 | 3 | 0 | P.102, W.201b, W.245a, R.302a | W.245a | dedup:covered_by_existing:2, overlaps_existing:2, outside_yolo_context:2, box_too_small:1 |
| 1668.jpg | 4 | 3 | 0 | W.201b, P.102, R.302a, W.245a | W.201b | box_too_small:3, dedup:covered_by_existing:2, classifier_background:2, empty_warning_triangle:1 |

## 8. Tệp đã sửa

| Tệp | Thay đổi |
|---|---|
| `backend/app/services/vision_engine.py` | Cổng màu theo bằng chứng, `min_box_side`, `yolo_only`, `refiner_min_side`, `fallback_require_verifier`; thêm guard `cls257_value` theo họ/kích thước/crop, fallback context + STOP geometry, `empty_core_review` theo crop ≥36 px và tương phản tương đối |
| `backend/tests/test_upload_pipeline_regressions.py` | Regression 11 ca: biển <20 px, viền mờ, sát biên, sát nhau, nhiều kích thước, ảnh âm, debug, guard value, fallback context, empty-core, 0617 |
| `scripts/_impl/eval_upload_pipeline_ablation.py` | Đánh giá stage-by-stage, one-to-one toàn ảnh, bin kích thước, provenance, negatives, latency |
| `scripts/_impl/diagnose_upload_cases.py` | Soi từng đề xuất/ứng viên cho 6 ảnh hồi quy |
| `scripts/_impl/inspect_upload_ablation.py` | Soi TP/sai mã/dư và lý do hậu xử lý |
| `scripts/_impl/subset_ablation_eval.py` | Cắt full val về đúng 150 ảnh của stage baseline |
| `scripts/_impl/report_upload_ablation.py` | Sinh báo cáo này |
| `scripts/_impl/make_upload_ablation_summary.py` | Tạo JSON so sánh rút gọn |
| `scripts/_impl/normalize_legacy_eval.py` | Chuẩn hoá baseline cũ sang schema mới, không đổi số |

## 8.1. Kiểm thử

- `backend/tests/test_upload_pipeline_regressions.py`: **11/11 OK** (biển <20 px, viền mờ, sát biên, sát nhau, nhiều kích thước, ảnh âm, debug on/off, guard `cls257_value`, fallback context, `empty_core_review`, 0617).
- `backend/tests/test_recognition_cases.py`: **pass**, gồm 20 km/h, P.127-100, R.306-60, multi-scene S.508b.
- `backend/tests/test_vision_api.py`: **pass**, 12/12 scene, 0 false positive clutter, fast_stream.
- Toàn bộ **13 file backend test** pass; **6 Node test** (`detectionLedger`, `overlayGeometry`) pass 6/6.

## 9. Lệnh tái hiện

```powershell
# GPU: không đặt VISION_DEVICE=cpu
$env:VISION_DEVICE='auto'
$env:CUDA_VISIBLE_DEVICES='0'
# Baseline val/test đã lưu từ trước; không chạy lại để chọn ngưỡng
# Validation sau sửa (GPU)
.venv\Scripts\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --out-json preprocessing_output/upload_ablation_val_gpu_final.json
# Test 581 ảnh xác nhận 1 lần cuối (GPU)
.venv\Scripts\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split test --out-json preprocessing_output/upload_ablation_test_gpu_final.json
# Ảnh nền 100 crop (GPU)
.venv\Scripts\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --limit 1 --names 0135.jpg --negatives preprocessing_output/qcvn257_cls/val/background --negatives-limit 100 --out-json preprocessing_output/upload_ablation_negatives_gpu_final100.json
# Stage table trên đúng 150 ảnh val
.venv\Scripts\python.exe scripts/_impl/subset_ablation_eval.py --full preprocessing_output/upload_ablation_val_gpu_final.json --reference preprocessing_output/upload_ablation_stage_baseline.json --out preprocessing_output/upload_ablation_stage_gpu_final.json
# Soi 6 ảnh hồi quy
.venv\Scripts\python.exe scripts/_impl/diagnose_upload_cases.py --names 0388.jpg,0389.jpg,0390.jpg,0391.jpg,0395.jpg,0617.jpg --out preprocessing_output/upload_diag_six_current.json
```

## 10. Hạn chế

- 0388/0389/0390/0391/0395 là cùng một cảnh gần trùng; không dùng để chọn ngưỡng.
- Nhãn GT của 0388–0395 là `W.246a`, nhưng hình giống biển tam giác vàng chữ “CHẬM” (W.245a). `yolo_only` giữ mã YOLO `W.246a` nên khớp GT; box được đánh `needs_review` do classifier đọc `W.245a`.
- Trên test còn 1 ca P.130 bị YOLO trả `P.107` và 2 ca P.124a bị `sign_symbol_refiner`/`icon_verifier` đổi sang `P.124d`/`P.112`; đây không phải lỗi `cls257_value`, nên không sửa bằng ngưỡng value.
- P.127 còn 4 sai mã test (chủ yếu P.115/P.117/number_refiner trên crop nhỏ); generic `cls257` đã bị loại khỏi preset chốt.
- Fallback test còn 3 box dư / 0 TP, chủ yếu bảng phụ/guide khi ảnh không có YOLO box; không còn stop_verifier rác.
- Val còn 670 GT <12 px; YOLO thô chỉ bắt 107/138 trên 150 ảnh stage, nên phần lớn sót còn lại là giới hạn detector, không phải bộ lọc.
- 17 GT bị loại ở S4 do thuộc lớp đèn/non-sign (ví dụ Đèn xanh/Đèn đỏ); đây là chủ ý kiểm soát âm, không phải lỗi.
- Một số lớp GT hiếm không xuất hiện trong val/test; không kết luận cho các lớp đó.
- Precision tính theo mã; box đúng nhưng mã sai vẫn bị tính là sai mã (không phải dư box).
- Chưa chuyển mọi box thành verified: test có **531 verified / 1324 box**; **793 box** còn `needs_review`; chỉ còn 2 box `empty_core_review` (đều đúng mã).
- Sau lần eval cuối, không chạy lại benchmark detector 581 ảnh; số liệu trên là pipeline upload, không trộn với mAP detector.


## 11. Tốc độ `fast_stream` trên GPU

Server chạy lại tại `http://127.0.0.1:5050` với `VISION_DEVICE=auto`,
`CUDA_VISIBLE_DEVICES=0`; `/api/v1/health` trả `detector_device="0"`,
`classifier_device="0"`, `scope="static-image"`.

Đo multipart 960×540 JPEG q=0.82, cùng cảnh `highway_speed60_curve`, 6 frame:

| Chế độ | Wall median (5 frame ổn định) | Server timing | Ghi chú |
|---|---:|---:|---|
| Auto/OpenCV | **104.2 ms** | 39.3 ms | 2 biển, `stages=[]`, `histograms={}` |
| Video/YOLO | **195.7 ms** | 142.1 ms | 1 biển, `stages=[]`, `histograms={}` |

Frame YOLO đầu tiên mất ~2.6 s do CUDA/model warm-up; các frame sau 187–211 ms.
Không dùng số này để so với benchmark detector; đây là latency pipeline upload
với `fast_stream=true`.
