# VN-TSR | Kiểm tra sau Fix 04, trong khi Fix 05 đang train

Ảnh chụp trạng thái lúc 23h57 ngày 15/12/2026. Yêu cầu sửa tiếp ở [prompt Fix 06](../PROMPT_OPENCODE_FIX_06_CURRENT_AUDIT.md). Các số đo trong báo cáo có phạm vi khác nhau. Điểm classifier trên box đã biết không đại diện cho khả năng phát hiện toàn ảnh.

## Kết luận

**Giữ bộ YOLOv8s và classifier v7 đang phục vụ.** V8 trượt hai nhóm kiểm tra. Detector mới còn train. Mốc val685 của bản thử nghiệm khác cấu hình phục vụ. Chưa có A/B toàn quy trình đủ độc lập để thay model hoặc công bố độ chính xác thực tế.

Các lỗi cần xử lý trước gồm mất biển tại mép vùng ảnh thật, ánh xạ nhiều lớp về cùng một mã, thiếu crop nhỏ trong báo cáo và phép so sánh chưa tách ảnh đã xuất hiện trong dữ liệu cũ. Không có cơ sở để quy mọi lỗi cho riêng model.

## 1. Model và trạng thái vận hành

GET `/api/v1/health` trên cổng 5050 báo cả hai model đã nạp trên GPU 0, 82 và 346 lớp. Đường dẫn khớp hai tệp dưới đây. Hash tính trên đĩa, API không cung cấp hash của bộ nhớ tiến trình.

| Thành phần | SHA256 | Thông tin |
|---|---|---|
| `backend/models/best.pt` | `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` | YOLOv8s, 82 lớp, data_82.yaml, 640 px, 60 epoch cấu hình, fliplr 0,5 |
| `backend/models/best_cls257.pt` | `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` | YOLO11s-cls v7, 346 lớp, ảnh 224 px, 6 epoch, fraction 0,5 |
| `runs/vn_qcvn257_cls_v8/weights/best.pt` | `1148b70325b433aeb6dae715e7bafeaf2995cb8a19d7219bb8b0eb77d1cc4c02` | V8 thử nghiệm, 16 epoch cấu hình, fraction 1, tắt lật và auto_augment |

Detector lịch sử dùng lật ngang. Nếu không đổi nhãn trái/phải tương ứng, biến đổi này có thể tạo nhãn sai. Chưa định lượng tác động trên từng dự đoán. Detector mới `runs/vn_traffic_yolov8s_clean_v2` khởi tạo từ yolov8s.pt theo log đầu, dùng clean_det_v2, 640 px, batch 8, fliplr 0. Log `train_det_v2_resume.log` ghi CUDA OOM sau epoch 21. Lúc kiểm tra `train_det_v2_resume2.log` và tiến trình cho thấy đã resume từ last.pt, đang chạy epoch 22/70. File staging det_clean lúc kiểm tra có hash bắt đầu `8752a075`, tạo từ 22h32. Có kết quả trong `_incomplete_epoch2`. Không xem đó là bản cuối.

## 2. Dữ liệu và mức độc lập

Đọc lại 9.978 ảnh thực tế của `preprocessing_output/clean_det_v2`, băm SHA256, đối chiếu manifest, kiểm tra từng nhãn YOLO, ID và biên box. Không phát hiện nhãn sai định dạng hoặc vượt biên. Tập hash khớp manifest, giao SHA256 giữa ba phần bằng 0. Chưa duyệt thủ công toàn bộ nội dung nhãn.

| Phần | Ảnh | Box | Lớp có GT | Trùng nguồn train cũ | Còn lại sau loại cả cụm có ảnh trùng |
|---|---:|---:|---:|---:|---:|
| train | 6.937 | 14.791 | 82 | 5.558 | 171 |
| val | 1.526 | 2.429 | 80 | 1.223 | 103 |
| test | 1.515 | 2.289 | 79 | 1.200 | 100 |

Nguồn cũ là 8.125 tệp hiện có tại `external_train/train` theo `data_82.yaml`. Hash chứng minh tệp trùng hôm nay. Không có danh sách hash bất biến tại thời điểm train cũ để xác nhận chính xác từng lần model thấy ảnh. Số cụm dùng `cluster_id` Fix 04, chưa tự tái tính dHash. Nếu loại thêm cụm chứa nguồn `official82/train` dùng để tạo crop, chỉ còn 85 ảnh val và 84 ảnh test. Đây là phép lọc bảo thủ, vẫn cần kiểm tra nguồn classifier khác. Tập này nhỏ và không đại diện đủ mọi lớp.

Nguồn train detector cũ cũng trùng khớp cả ảnh lẫn nhãn với 539/685 val và 440/581 test official82. Theo manifest mới, 506 ảnh mang nguồn official82/val được xếp vào train mới. Dùng val685 để phát hiện hồi quy. Không dùng làm thước đo độc lập để xếp hạng hai detector.

Train mới có 21–1.133 box mỗi lớp. Val thiếu ID 68, 73. Test thiếu 66, 68, 73. V7 có 6.526 crop thật thuộc 81 mã, 37.090 ảnh tổng hợp, 3.635 biến thể suy giảm và 1.600 nền trong thư mục train, không đồng nghĩa đã học hết khi fraction 0,5. Val v7 chỉ 40 mã có crop thật. Manifest v8 ghi 8.607 crop thật train thuộc 77 mã và 1.764 crop thật val thuộc 72 mã. 346 đầu ra gồm cả background.

## 3. Đối chiếu ảnh, ROI và hậu xử lý

Chạy Flask test client CPU trên mã nguồn có SHA256 `vision_engine.py` bắt đầu `f1897757b1`, sử dụng hai checkpoint chính và preset upload của Fix 05. Kiểm tra 14 ảnh chọn lọc với debug. Không đo lại full 685 hoặc 581 ảnh bằng phiên bản này.

- Hai bảng 316×166 và 700×367 đều trả đủ 8 mã mong đợi, toàn bộ review, không verified. Ba ROI đơn R.308b, P.138, W.201a đúng mã. Ba ảnh nền thử lại không sinh box. Những lỗi cũ này không tái hiện ở đây.
- `1424.jpg` có GT P.130 ở mép nội dung, phía trên là viền đen. Đề xuất [295,140,349,164] có YOLO 0,5316 và classifier 0,9991 cùng mã, bị loại tại `color_gate_hopeless / no_independent_evidence`. Nhánh đồng thuận tại `vision_engine.py` khoảng dòng 5203 đòi YOLO ≥0,60. Mép ảnh hữu ích ở y=140 khác mép canvas. Ngược lại, đề xuất 8×8 tại [444,350,452,358] được cứu ở dạng review dù classifier chọn P.127-80. Cần tách hai proposal khi phân tích.
- Cũng ở `1424.jpg`, GT ID 37 được chấm chung P.104 với ID 13. Biển có cả mô tô và xe ba bánh. API trả P.104 ở mức 0,99, verified. Tên/mẫu có thể mất nghĩa dù bảng điểm theo mã báo đúng. ID 31/18 cùng rủi ro P.123b. Xem `backend/app/domain/catalog.py`, `sign_registry.py` và đặc tả Fix 04.
- `0241.jpg` có biển vuông xanh quay đầu. Nhãn ID 20 quy về P.124c. YOLO, crop gốc và crop tách nền đều chọn I.409, kết quả 0,99 verified. Cần duyệt GT trước khi biến ca này thành lỗi model. `0602.jpg` có biển trên cầu bị che, GT P.124d, YOLO P.104, classifier P.123b. API giữ review. SHA ảnh 0241 nằm trong val mới, 0602 và 1424 nằm trong train mới.
- `1121.jpg` là bảng chữ có camera bị cắt một phần, GT ID 11 chưa xác nhận ánh xạ. Bản thử Fix 03 từng trả R.420. Đây là kiểm tra ảnh và kết quả lưu, chưa có lượt API mới hoàn chỉnh cho ảnh này.

### Số đo tách từng bước trên cùng checkpoint, trước Fix 01–05

Các phép thử dưới đây dùng box hoặc đầu vào cố định để tìm nguyên nhân. Không cộng các mức cải thiện vào kết quả ứng dụng.

- 596/685 ảnh từ mức sáng bình thường trong vùng có hình chuyển thành mức tối khi tính cả viền. Detector một lượt trên ảnh gốc khớp đúng 1.770/1.985 GT biển, so với 1.696 khi dùng lựa chọn S0/S2 cũ. Box dư tương ứng 139 và 94. Hiện `DEFAULT_ENABLE_LETTERBOX_TRIM=False`.
- Crop train đệm 12% từng chiều. Crop ứng dụng mặc định đệm tối thiểu 4 px mỗi phía. Box 8×8 ở giữa ảnh có thể thành crop 16×16, phần box chỉ chiếm 25% diện tích. Trên 397 box GT từ 8 đến dưới 12 px, classifier đúng 189 với kiểu đệm mặc định, 323 với đệm tương đối thử nghiệm. Từ 12 đến dưới 20 px là 423 và 465 trên 520. Đây là nhánh classifier riêng.
- Fix 03 từng bật hai tính năng cùng lúc. Báo cáo ghi TP tăng 76 nhưng box dư 42 → 58, lỗi verified 7 → 9, nên đã tắt cả hai. `val685_baseline_rescored.json` của Fix 05 lại lấy `fix_03_small_rescue_p2/val685_final.json` đó làm nguồn. Dữ liệu lưu cho thấy 636 ảnh S0, 49 ảnh S2. Chấm lại nhãn không tái hiện hai cờ đang tắt. Trong cấu hình thử, 304/407 box biển bị sót có cạnh dưới 12 px, tổng 348/407 dưới 20 px. S7 → S8 giảm ròng 125 TP all-GT, đồng thời giảm 114 box dư. Cần ghép theo từng GT để quy nguyên nhân.

## 4. Sai số trong đánh giá classifier và quyết định v8

`scripts/_impl/eval_cls_clean_holdout.py` dòng 255–259 bỏ qua crop không tạo được mà không tăng bộ đếm skipped. Đối chiếu chỉ số box với file nhãn thực, đọc lại ảnh thiếu và tính đúng kích thước sau đệm cho thấy 178 trường hợp đều dưới 8 px. Đây là lỗi hạch toán mẫu số. Báo riêng độ chính xác có điều kiện trên những crop đủ kích thước.

| Phần | Box ban đầu | Loại đèn hoặc chưa ánh xạ | Crop dưới 8 px bị bỏ | Đã chấm |
|---|---:|---:|---:|---:|
| Val | 2.429 | 148 | 107 | 2.174 |
| Test đã có kết quả | 2.289 | 157 | 71 | 2.061 |

Dữ liệu **đã lưu** của Fix 05 trên 2.174 crop val cho top-1 v7 là 86,89% và v8 là 86,52%. Dưới 20 px, v8 tăng từ 81,05% lên 87,50%. Trên val, v7 nhầm P.131a thành P.130 19 lần, P.127-80 thành P.127-60 14 lần và W.202b thành W.202a 13 lần. V8 nhầm P.127-80 thành P.127-90 28 lần, P.131a thành P.130 26 lần. Đây là dự đoán classifier trên GT, có thể bị hậu xử lý thay đổi.

Acceptance đã lưu dùng detector cũ. V7 đạt 7/7 nhóm, v8 chỉ 5/7. Trên 100 ảnh âm v8 thêm 7 IE.451, không verified. `green_guide_like` có nhánh gán mặc định IE.451 và bỏ qua cổng màu chung, cần trace để xác định nguồn từng box. Ảnh `bienbao-1-1493093381.jpg` đổi từ W.245a đúng nhờ face_check sang W.246a kèm I.408 dư. Trên 6 ảnh thực, v7 vẫn sót 1 và dư 2 theo nhãn hiện có, gồm tranh chấp Đà Lạt. Không suy rộng từ 6 ảnh.

## 5. Bằng chứng có thể kiểm lại

Các đường dẫn sau nằm dưới `preprocessing_output/`, chủ yếu là tệp cục bộ bị Git bỏ qua.

- `codex_fix05_audit/` có `audit_clean.py`, `clean_data.json`, `image_sha.json`, `account_actual.py`, `account.json`, `cpu_probe.py`, `cpu_cases.json`. Dùng bản đối chiếu từ nhãn thực `account_actual.py`. Kết quả CPU hoàn chỉnh là từ `cpu_probe.py`.
- `codex_v7_audit_20261215/` có `checkpoints.json`, `training_overlap.json`, `classifier_data.json`, `quality.json`, `probe_summary.json`, `crop_probe.json`. Phép thử đầu ngày chỉ dùng để tách biến.
- `fix_05_clean_retrain_ab/` có `acceptance_baseline.json`, `acceptance_cls_v8.json`, `cls_holdout_ab.json`, `eval_status.json`, các log train và staging manifest. Đối chiếu thêm `docs/FIX_03_SMALL_RESCUE_AND_P2.md` và `docs/FIX_04_MAPPING_AND_CLEAN_SPLIT.md`.
