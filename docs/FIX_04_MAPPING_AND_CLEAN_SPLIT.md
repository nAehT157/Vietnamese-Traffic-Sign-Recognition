# Fix 04 — Chuẩn hóa ánh xạ lớp (`ID 54/55`, `18/31`, `13/37`, `11`) và công cụ dựng holdout sạch không rò rỉ

Thực hiện đúng phạm vi Fix 04 trên working tree hiện có. **Không train model**, **không sửa/xóa ảnh hoặc nhãn gốc** trong `dataset/`,
`preprocessing_output/official82/`, `preprocessing_output/qcvn257_cls/`, `dataset/real_eval/labels_bundle.json`, **không đổi thứ tự
82 lớp / 346 lớp tại runtime**, **không dùng `rmtree` lên dữ liệu thật**. Mọi output mới nằm trong
`preprocessing_output/fix_04_mapping_and_clean_split/`.

## 0. Kết luận nhanh

- **Tách biệt `ID 54/55` (đèn xanh/đỏ) khỏi `ID 22` (`W.209`)**:
  - Runtime: `ID 54/55` có `non_sign=True`, `model_class_id=54/55`, mã riêng `CLS-54/CLS-55`, `template_code=""`,
    `verified=False`, `mapped=False`. `ID 22` vẫn là `W.209` (`non_sign` không bật, `verified=True`, `model_class_id=22`).
  - Đánh giá: `eval_upload_pipeline_ablation.py` xuất đồng thời **`all_gt_summary`** và **`sign_only_summary`** (cùng bảng
    verified tương ứng) và từng dòng ảnh có `sign_only`; `eval_sign_only.py` xuất thêm `all_gt_summary` và
    `evaluation_tables`. Sign-only bỏ GT `ID 54/55` **sau khi ghép 1-1 toàn ảnh theo `model_class_id`**, không bao giờ lọc
    theo chuỗi `"W.209"`, nên `ID 22` được giữ lại. Thiếu `gt_ids` tạo cảnh báo rõ ràng trong `warnings` /
    `missing_gt_ids_images` và đánh dấu bảng sign-only `available=False, complete=False`.
- **Đặc tả ánh xạ `18/31`, `13/37`, `11`**: có bảng số box thật + 5 crop mẫu trực quan trong
  `preprocessing_output/fix_04_mapping_and_clean_split/mapping_samples/` và `mapping_spec.json`.
  Đề xuất cho đợt train sạch sau:
  - `ID 18` giữ `P.123b` (*Cấm rẽ phải* — mũi tên đơn); `ID 31` tách nhãn riêng `CLS-31`
    (*Cấm xe máy rẽ phải* — mô tô + mũi tên), không dùng chung template `P.123b`.
  - `ID 13` giữ `P.104` (*Cấm mô tô xe máy* — một mô tô); `ID 37` tách nhãn riêng `CLS-37`
    (*Cấm xe hai và ba bánh* — mô tô + xe ba bánh), không ép `P.104`/template.
  - `ID 11` giữ tách riêng `CLS-11` (chưa xác nhận QCVN, `template_code=""`); 3 box train / 15 box val / 17 box test.
- **Công cụ dựng holdout sạch**: `scripts/_impl/build_clean_holdout_split.py` (chỉ đọc dữ liệu nguồn, chỉ ghi
  danh sách/manifest vào `--out-dir`, không copy ảnh). Dry-run thật trên 6 thư mục nguồn cho:
  - `13.169` ảnh active / `2.781` cụm; `train 9.218` / `val 1.976` / `test 1.975` ảnh (82 / 80 / 79 lớp có mẫu).
  - **Overlap kiểm chứng = 0** cho cả 3 cặp `train–val`, `train–test`, `val–test` ở **SHA256**, **dHash≤6 gốc**,
    **dHash≤6 giảm 8×** và `0` cụm trải qua nhiều split.
- **File duyệt tay**: `review_decisions_template.json` gồm 98 mục `"pending"` (3 ca đơn `0241.jpg`, `0602.jpg`, Đà Lạt;
  `8380.txt` lỗi 6 trường; 58 nhóm trùng khác nhãn `external_train/train` + 31 nhóm trùng khác nhãn bổ sung phát hiện khi
  quét toàn bộ split `external_train`; 5 quyết định ánh xạ `ID 11/18/31/13/37`). Mặc định builder bỏ qua mục pending,
  đồng thời loại `8380.txt` và toàn bộ nhóm trùng khác nhãn cho đến khi có quyết định.
- **Kiểm thử**: test mới `backend/tests/test_fix_04_mapping_and_clean_split.py` **3/3 PASS**; toàn bộ backend CPU
  **21/21 file PASS**; Node **11/11 PASS**. 3 checkpoint không thay đổi SHA256.

## 1. Ràng buộc dữ liệu & checkpoint

- Không sửa/xóa ảnh hoặc file nhãn nguồn; script holdout chỉ mở nguồn ở chế độ đọc.
- Không chạy `rmtree` trên thư mục dữ liệu thật; thư mục `proposal/` chỉ chứa `.json` / `.txt` / `.log`.
- Không train model, không ghi đè checkpoint. SHA256 kiểm tra lại:

| Checkpoint | SHA256 |
|---|---|
| `backend/models/best.pt` | `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec` |
| `backend/models/best_cls257.pt` | `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6` |
| `backend/models/best_cls257_prev.pt` | `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6` |

- Thứ tự 82 lớp detector (`preprocessing_output/data_82.yaml`) và 346 lớp classifier runtime không đổi. Thay đổi runtime
  duy nhất là metadata catalog cho `ID 54/55` (vốn là lớp non-sign) để không còn dùng chung mã/template `W.209` với `ID 22`.

## 2. Ánh xạ `ID 54/55` vs `ID 22` và báo cáo all-GT / sign-only

### 2.1 Runtime (`backend/app/domain/catalog.py`, `sign_registry.py`)

| ID | Nhãn | Code | Template | `non_sign` | `verified` | `model_class_id` |
|---:|---|---|---|---|---|---|
| 22 | Giao nhau với đèn giao thông | `W.209` | `W.209` | không bật | `True` | 22 |
| 54 | Đèn xanh | `CLS-54` | `""` | `True` | `False` | 54 |
| 55 | Đèn đỏ | `CLS-55` | `""` | `True` | `False` | 55 |

- `catalog.py` đăng ký thêm alias tra cứu `CLS-54` / `CLS-55`; box của lớp non-sign vẫn bị runtime loại ở bước
  kiểm tra `non_sign` trước nhận diện.
- `resolve_class` giữ `mapped=False` cho `ID 54/55` và `model_class_id` đúng ID gốc.

### 2.2 Công cụ đánh giá

- `scripts/_impl/real_eval_common.py`: hằng số dùng chung `NON_SIGN_MODEL_CLASS_IDS = {54, 55}` và hàm
  `missing_gt_ids_warning(rows)`.
- `scripts/_impl/eval_upload_pipeline_ablation.py`:
  - `gt_for` lấy `model_class_id` từ `resolve_class`.
  - Mỗi dòng ảnh có khóa `sign_only` (tính từ ghép 1-1 toàn ảnh all-GT; bỏ GT có `model_class_id` 54/55, bỏ detection
    khớp GT bị bỏ khỏi mẫu số precision; giữ `ID 22`; detection chưa khớp vẫn là spurious).
  - Payload có `stages` / `final` (all-GT như cũ), thêm `all_gt_summary`, `sign_only_summary`,
    `sign_only_verified_summary`, `evaluation_tables.{all_gt, sign_only, all_gt_verified, sign_only_verified}`,
    `warnings`, `sign_only_meta`. Nếu thiếu `gt_ids`, `sign_only_summary.available=false`, `complete=false`, cảnh báo
    nêu số ảnh thiếu và không lọc theo `W.209`.
  - Không phá vỡ cấu trúc `stages` / `final` / `detections` / `gt_ids` cũ mà các script phân tích trước đây đang đọc.
- `scripts/_impl/eval_sign_only.py`:
  - Dùng chung `NON_SIGN_MODEL_CLASS_IDS`; đọc `model_class_id` từ `resolve_class`; ghép all-GT trước rồi mới bỏ GT
    54/55.
  - Xuất thêm `all_gt_summary` và `evaluation_tables.{all_gt, sign_only}` bên cạnh `summary`/`verified_summary` cũ.
  - Ghi `missing_gt_ids_images`, `gt_ids_mismatch_images`, `warnings`; không lọc theo chuỗi `W.209`.
- `scripts/_impl/eval_target.py`: bổ sung `reporting_contract` mô tả quy ước 2 bảng all-GT/sign-only, ID bỏ qua
  `[54, 55]`, giữ `ID 22 W.209`, cảnh báo khi thiếu `gt_ids` (không đổi logic chọn YAML/split).
- Kiểm chứng hồi quy trên JSON đánh giá val GPU đã có (`upload_ablation_val_gpu_final.json`, chỉ chấm lại không chạy
  model): `all_gt` có `gt=2090, det=1388, matched=1350, tp=1329, wrong=21, missed=740, spurious=38`;
  `sign_only` có `gt=1985` (bỏ đúng `105` GT đèn), `ignored_det=1`, `matched=1349, tp=1329, wrong=20, missed=636,
  spurious=38`, `precision=0.9582`; `warnings=[]`, `missing_gt_ids_images=[]`, `gt_ids_mismatch_images=[]`. Toàn bộ
  `summary` sign-only trùng khớp từng khóa với `preprocessing_output/gpu_regression_2026-12-14/sign_only_val.json`.

## 3. Đặc tả ánh xạ `ID 18/31`, `13/37`, `11` (kèm số box và crop mẫu)

Số box thật:

| ID | Nhãn dataset | Code/template runtime | clean_ext_verified (`8005` ảnh / `14607` box) | official82/val (`685` / `2090`) | official82/test (`581` / `1712`) |
|---:|---|---|---:|---:|---:|
| 11 | Đường có camera giám sát | `CLS-11` / `""` (unconfirmed) | 3 | 15 | 17 |
| 13 | Cấm mô tô xe máy | `P.104` / `P.104` | 139 | 6 | 4 |
| 18 | Cấm rẽ phải | `P.123b` / `P.123b` | 174 | 28 | 43 |
| 22 | Giao nhau với đèn giao thông | `W.209` / `W.209` | 112 | 0 | 0 |
| 31 | Cấm xe máy rẻ phải | `P.123b` / `P.123b` (xung đột) | 21 | 0 | 25 |
| 37 | Cấm xe hai và ba bánh | `P.104` / `None` (xung đột) | 298 | 121 | 85 |
| 54 | Đèn xanh | `CLS-54` / `""` (`non_sign`) | 420 | 43 | 13 |
| 55 | Đèn đỏ | `CLS-55` / `""` (`non_sign`) | 308 | 62 | 2 |

Ghi chú: `official82/val` có 105 box đèn (`43` xanh + `62` đỏ) và `0` box `W.209`; `official82/test` có 15 box đèn
(`13` xanh + `2` đỏ) và `0` box `W.209`.

### 3.1 `ID 31` khác `ID 18` ở đâu trong ảnh thật

- `ID 18` (*Cấm rẽ phải*): biển tròn viền đỏ, nền trắng, **mũi tên rẽ phải đơn**, không có hình phương tiện.
- `ID 31` (*Cấm xe máy rẻ phải*): cùng dạng biển tròn viền đỏ nhưng có **hình mô tô + mũi tên rẽ phải**.
- Đề xuất train sạch sau:
  - `ID 18`: giữ `P.123b` / *Cấm rẽ phải* / template `P.123b`.
  - `ID 31`: giữ lớp riêng ID 31 với mã đề xuất **`CLS-31`**, tên *Cấm xe máy rẽ phải* (sửa lỗi chính tả hiển thị
    `rẻ` → `rẽ`), `template_code=""`, **không dùng chung template `P.123b`** cho đến khi người duyệt xác nhận mã QCVN
    tương ứng. Không đổi thứ tự 82 lớp runtime.

### 3.2 `ID 37` vs `ID 13`

- `ID 13` (*Cấm mô tô xe máy*): biển tròn viền đỏ với **một hình mô tô**; giữ `P.104` / template `P.104`.
- `ID 37` (*Cấm xe hai và ba bánh*): biển tròn viền đỏ với **hai hình: mô tô ở trên + xe ba bánh có thùng ở dưới**;
  hiện bị ép code `P.104` nhưng `template_code=None`. Đề xuất tách nhãn riêng **`CLS-37`** / *Cấm xe hai và ba bánh*,
  `template_code=""`, không ép `P.104`/dùng chung template với `ID 13`.

### 3.3 `ID 11` (*Đường có camera giám sát* — `CLS-11`)

- Là biển chữ nhật xanh có hình camera và dòng chữ *Tuyến đường có camera giám sát...*; không phải biển mẫu QCVN
  thông thường, mapping hiện `unconfirmed_mapping=True`, `template_code=""`, `verified=False`, `mapped=False`.
- Thống kê: **3 box train** (`official82/train`, cũng nằm trong `clean_ext_verified`), **15 box val**, **17 box test**.
- Đề xuất: **giữ tách riêng lớp `CLS-11`** (không ép sang mã QCVN/P/I/R nào, không gán template I.448); nếu người duyệt
  muốn loại khỏi đợt train sạch vì support quá thấp thì dùng quyết định `mapping_ID11 = drop_class` trong template.
  Không tự xóa/sửa nguồn.

### 3.4 5 crop mẫu trực quan

Thư mục `preprocessing_output/fix_04_mapping_and_clean_split/mapping_samples/` gồm đúng 5 crop mẫu + contact sheet:

| File | ID / nguồn | Box gốc (px) | Ghi chú |
|---|---|---:|---|
| `ID11_camera_CLS11.jpg` | `ID 11`, `official82/val/1120.jpg` | `151×184` | Bảng chữ xanh camera giám sát |
| `ID13_no_motorcycle_P104.jpg` | `ID 13`, `external_train/val/8582.jpg` (clean_ext_verified) | `62×116` | Một mô tô trong vòng cấm |
| `ID18_no_right_turn_P123b.jpg` | `ID 18`, `official82/test/0837.jpg` | `76×74` | Mũi tên rẽ phải đơn |
| `ID31_no_motorcycle_right_turn_P123b.jpg` | `ID 31`, `official82/train/0345.jpg` (clean_ext_verified) | `84×95` | Mô tô + mũi tên rẽ phải |
| `ID37_no_2_3_wheel_P104.jpg` | `ID 37`, `official82/val/0817.jpg` | `102×90` | Mô tô + xe ba bánh |

Contact sheet: `mapping_samples/mapping_samples_contact_sheet.jpg`. Metadata crop: `mapping_samples.json`; đặc tả đầy đủ:
`mapping_spec.json`.

## 4. Công cụ `build_clean_holdout_split.py`

File mới `scripts/_impl/build_clean_holdout_split.py`. Đặc điểm chính:

- **Chỉ đọc nguồn**: mở ảnh/nhãn ở chế độ đọc; ghi duy nhất vào `--out-dir` (manifest + list `.txt` + báo cáo kiểm chứng).
  Từ chối `--out-dir` trùng/inside/ancestor của bất kỳ thư mục nguồn nào; từ chối ghi đè thư mục không rỗng nếu không có
  `--allow-overwrite`. Không copy ảnh, không gọi `rmtree`.
- **Nguồn mặc định**: 6 cặp `images/labels` của `dataset/external_train/dataset/{train,val,test}` và
  `preprocessing_output/official82/{train,val,test}` (`13.348` file ảnh). Hỗ trợ `--source images::labels` và
  `--source-root` cho fixture/tùy chọn khác.
- **Gom cụm Union-Find** (`UnionFind`):
  1. `SHA256` trùng byte.
  2. Hai loại `dHash ≤ 6` (Hamming 64-bit): **ảnh gốc** (`IMREAD_GRAYSCALE`, resize 9×8) và **giảm 8×**
     (`IMREAD_REDUCED_GRAYSCALE_8`), tìm cặp gần đúng bằng LSH chia 7 khối (pigeonhole 10+6×9 bit) rồi kiểm tra Hamming
     chính xác trước khi union.
  3. Chuỗi frame liên tiếp cùng tên/cảnh: tên có tiền tố khác rỗng + số cuối liên tiếp (ví dụ `scene_0001.jpg` →
     `scene_0002.jpg`) luôn được gom chung kể cả khác thư mục split. Với tên số thuần (`0001.jpg`, `0002.jpg`):
     - thư mục nhỏ (`<= 500` ảnh nguồn): gom liên tiếp theo tên;
     - thư mục lớn (dữ liệu thật dùng dải ID số liền mạch `1..10157`): chỉ gom theo bằng chứng gần trùng
       `SHA256`/`dHash ≤ 6` ở trên, tránh nối mọi số liên tiếp thành một cụm khổng lồ giả tạo. Quy tắc này được ghi rõ
       trong `config.frame_sequence_rule` của manifest.
- **Quyết định duyệt tay**: `--review-decisions <path.json>` nhận `items[]` hoặc mapping id→decision; mục `decision` là
  `null`/`""`/`"pending"` bị bỏ qua.
  - Mặc định (không có quyết định): bỏ ảnh có nhãn lỗi cấu trúc (`8380.txt` 6 trường) và toàn bộ nhóm trùng nguyên
    SHA256 khác nhãn; ghi lý do trong `excluded_cases.json` / `manifest.excluded_cases`.
  - Quyết định nhãn lỗi: `exclude`, `include_as_background`, `include_with_corrected_label` (dùng
    `corrected_label`/`override_labels`).
  - Quyết định nhóm trùng khác nhãn: `exclude`, `keep_all`, `keep_representative` (kèm `keep_path`/`representative`).
  - Ca đơn `0241.jpg`, `0602.jpg` (và tên khóa `single_0241`/`single_0602`): `keep`/`accept`, `exclude`, `relabel` +
    `override_labels`. Ca Đà Lạt nằm ở `dataset/real_eval` (không thuộc nguồn split) nên được liệt kê trong template để
    duyệt riêng, không tự sửa `labels_bundle.json`.
  - Quyết định ánh xạ `mapping_ID11/18/31/13/37`: `keep_separate` (không đổi nhãn), `drop_class` (bỏ box lớp đó trong
    bản đề xuất, không sửa nguồn), `remap` kèm `target_class_id` (0..81). Kết quả áp dụng ghi ở
    `review_decisions_applied.json` / `manifest.review_decisions`.
- **Chia split theo cụm**: sắp cụm theo độ hiếm lớp, cân đối 70/15/15 theo số ảnh và ưu tiên độ phủ lớp
  (`new_gain * 20 + balance * 4`). Mỗi cụm chỉ vào đúng một split.
- **Tự kiểm chứng bắt buộc**: sau khi chia, tính lại trên từng cặp `train–val`, `train–test`, `val–test`:
  - `0` giao nhau SHA256;
  - `0` cặp `dHash ≤ 6` với cả ảnh gốc và ảnh giảm 8×;
  - `0` cụm trải nhiều split.
  Nếu bất kỳ điều kiện khác 0, script raise lỗi và không ghi manifest. Kết quả lưu trong
  `manifest.overlap_verification` + alias `manifest.leakage_checks` + file `overlap_checks.txt`.
- **Manifest**: `clean_split_manifest.json` ghi cấu hình, quyết định duyệt, summary, `overlap_verification`,
  `conflict_groups`, `excluded_cases`, `mapping_decisions`; mỗi split có `images`, `unique_sha256`, `unique_clusters`,
  `boxes`, `classes_with_boxes`, `per_class` (số box + số ảnh theo lớp) và `images_list` chứa **SHA256 từng ảnh**,
  `dhash_original/reduced8` (số + hex), kích thước ảnh, `cluster_id`, `box_count`, `classes`, `boxes`. Xuất thêm
  `train_files.txt`, `val_files.txt`, `test_files.txt`, `excluded_cases.json`, `review_decisions_applied.json`,
  `overlap_checks.txt`.

## 5. Dry-run trên dữ liệu thật (`proposal/`)

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe scripts\_impl\build_clean_holdout_split.py `
  --out-dir preprocessing_output\fix_04_mapping_and_clean_split\proposal
```

Kết quả (`build_proposal.log`, `proposal/clean_split_manifest.json`):

| Hạng mục | Giá trị |
|---|---:|
| File nguồn quét | 13.348 |
| Ảnh active đưa vào chia | 13.169 |
| Ảnh bị loại mặc định | 179 |
| — `invalid_label_pending_review` (`8380.jpg`) | 1 |
| — `duplicate_label_conflict_pending_review` | 178 ảnh thuộc 89 nhóm SHA256 khác nhãn |
| Số cụm Union-Find | 2.781 |
| Cụm lớn nhất | 2.659 ảnh (thành phần liên thông `dHash ≤ 6`, nằm trọn 1 split) |

Chi tiết nhóm trùng khác nhãn: **58 nhóm** khớp đúng danh sách baseline trong `external_train/train`; khi quét toàn bộ
`external_train/{train,val,test}` phát hiện thêm **31 nhóm** trùng khác nhãn khác (17 nhóm train+val, 10 nhóm train+test,
2 nhóm val, 1 nhóm test, 1 nhóm test+val). Tất cả 89 nhóm được cảnh báo và loại mặc định cho đến khi duyệt; template liệt kê
đủ 58 baseline trước rồi 31 nhóm bổ sung.

Phân bố 3 split:

| Split | Ảnh | SHA256 khác nhau | Cụm | Box | Lớp có box |
|---|---:|---:|---:|---:|---:|
| train | 9.218 | 6.937 | 1.450 | 21.499 | 82 |
| val | 1.976 | 1.526 | 670 | 3.313 | 80 |
| test | 1.975 | 1.515 | 661 | 3.110 | 79 |

Ghi chú: `official82` là bản sao đúng byte của các ảnh `external_train` (cùng tên số), nên 3.191 file official trùng SHA256
được giữ trong **cùng cụm / cùng split** với bản external tương ứng và được ghi đầy đủ trong `images_list` (tổng active
13.169 = 9.978 SHA256 khác nhau + 3.191 bản sao). Khi dựng dataset train thật ở bước sau, nên khử trùng lặp theo SHA256
trong từng split để tránh lặp ảnh.

Bảng kiểm chứng bắt buộc (in từ `proposal/overlap_checks.txt`):

| Cặp split | SHA256 overlap | dHash gốc ≤6 | dHash giảm 8× ≤6 | dHash tổng hợp ≤6 |
|---|---:|---:|---:|---:|
| train–val | **0** | **0** | **0** | **0** |
| train–test | **0** | **0** | **0** | **0** |
| val–test | **0** | **0** | **0** | **0** |

`clusters_spanning_splits = 0`, `overlap_zero = true`, `leakage_checks_zero = true`.

Artifact trong `proposal/` chỉ gồm manifest JSON và các file list/JSON/TXT nhỏ (không copy ảnh; tổng ~17 MB, chủ yếu manifest
16 MB do chứa SHA256/hash/box từng ảnh); dữ liệu nguồn không đổi.

## 6. Template duyệt tay

`preprocessing_output/fix_04_mapping_and_clean_split/review_decisions_template.json`:

- `schema_version: fix04-review-decisions-v1`, tất cả mục có `status: pending`, `decision: pending`.
- 98 mục:
  - 3 ca đơn: `single_0241` (`0241.jpg`), `single_0602` (`0602.jpg`), `single_da_lat` (Đà Lạt — ghi rõ nằm ở
    `dataset/real_eval`, không thuộc clean split, cần duyệt riêng `labels_bundle.json`).
  - 1 nhãn lỗi: `label_8380` (`8380.txt`); kèm raw label, lý do 6 trường và `corrected_label` gợi ý (bỏ số `0` thừa ở dòng
    cuối — chỉ áp dụng nếu người dùng đổi `decision` sang `include_with_corrected_label`).
  - 89 nhóm trùng khác nhãn: 58 baseline `external_train/train` + 31 nhóm bổ sung; mỗi mục có `sha256`, `images`,
    `labels`, `keep_path` và hướng dẫn `keep_all` / `keep_representative` / `exclude`.
  - 5 quyết định ánh xạ `mapping_ID11`, `mapping_ID18`, `mapping_ID31`, `mapping_ID13`, `mapping_ID37` với
    `recommended_decision`, `allowed_decisions` (`keep_separate`, `drop_class`, `remap` + `target_class_id`), metadata
    runtime hiện tại và ghi chú khác biệt thị giác.
- File template hiện tại vẫn 100% `pending`: builder bỏ qua mọi mục pending và vẫn xuất đúng proposal mặc định (đã kiểm tra
  `load_decisions(template)` trả 0 quyết định áp dụng). Khi người dùng điền quyết định, chỉ cần truyền
  `--review-decisions <file.json>` là builder áp dụng ngay (và ghi lại trong manifest).

## 7. Kiểm thử Fix 04

File mới `backend/tests/test_fix_04_mapping_and_clean_split.py` (log `test_fix_04.log`, **3/3 PASS**):

1. `test_runtime_id54_55_separate_from_id22`: kiểm tra `resolve_class`/`resolve_yolo_label` cho ID 22 (`W.209`), ID 54
   (`CLS-54`, `non_sign`, `model_class_id=54`, template rỗng), ID 55 (`CLS-55`, `non_sign`, `model_class_id=55`).
2. `test_sign_only_tables_use_model_class_id_not_w209_string`: dựng GT cố ý gán cùng chuỗi `"W.209"` cho cả ID 22 và
   ID 54/55; chứng minh sign-only chỉ bỏ ID 54/55 theo `model_class_id`, giữ ID 22, loại detection khớp GT đèn khỏi
   spurious; thiếu `gt_ids` sinh cảnh báo và đánh dấu incomplete; chạy CLI `eval_sign_only.py` trên fixture thật kiểm
   tra cả `all_gt_summary` và `summary` sign-only.
3. `test_clean_split_builder_synthetic_no_leak_and_safe`: fixture có ảnh trùng SHA256, ảnh gần trùng `dHash ≤ 6`, chuỗi
   frame liên tiếp `scene_0001/0002`, nhãn 6 trường lỗi, nhóm trùng SHA khác nhãn; kiểm tra mặc định loại đúng, chia 3
   split không rỗng, **0 leak SHA256**, **0 leak dHash≤6 cả 2 độ phân giải** (kiểm trực tiếp từng cặp ảnh khác split),
   ảnh trùng/gần trùng/frame cùng cụm, out-dir chỉ chứa JSON/TXT (không copy ảnh), byte nguồn không đổi, từ chối
   out-dir inside/equal/ancestor nguồn và từ chối ghi đè thư mục không rỗng, và file quyết định duyệt áp dụng được
   (nhãn lỗi sửa + nhóm trùng chọn đại diện).

Kết quả chạy đầy đủ (log trong `preprocessing_output/fix_04_mapping_and_clean_split/`):

- Backend CPU (`VISION_DEVICE=cpu`, từng file `backend/tests/test_*.py`): **21/21 PASS**
  (`tests_backend_cpu.json`, `tests_backend_cpu.log`), gồm file mới `test_fix_04_mapping_and_clean_split.py`.
- Node (`node --test frontend\tests\*.test.mjs`): **11 pass / 0 fail** (`tests_node.log`).

## 8. File thay đổi / artifact

Code:

- `backend/app/domain/catalog.py` — metadata non-sign `ID 54/55` (`CLS-54/55`, template rỗng, alias).
- `backend/tests/test_root_cause_metadata.py` — cập nhật kỳ vọng code `CLS-54/55` cho đèn.
- `scripts/_impl/real_eval_common.py` — `NON_SIGN_MODEL_CLASS_IDS`, `missing_gt_ids_warning`.
- `scripts/_impl/eval_upload_pipeline_ablation.py` — bảng all-GT + sign-only, cảnh báo `gt_ids`.
- `scripts/_impl/eval_sign_only.py` — all_gt_summary, cảnh báo, dùng `model_class_id`.
- `scripts/_impl/eval_target.py` — `reporting_contract`.
- `scripts/_impl/build_clean_holdout_split.py` — công cụ mới.
- `backend/tests/test_fix_04_mapping_and_clean_split.py` — test mới.

Artifact mới trong `preprocessing_output/fix_04_mapping_and_clean_split/`:

- `mapping_spec.json`, `mapping_samples.json`, `mapping_samples/` (5 crop + contact sheet).
- `review_decisions_template.json`.
- `proposal/{clean_split_manifest.json, train_files.txt, val_files.txt, test_files.txt, excluded_cases.json,
  review_decisions_applied.json, overlap_checks.txt}`.
- `build_proposal.log`, `test_fix_04.log`, `tests_backend_cpu.json`, `tests_backend_cpu.log`, `tests_node.log`.

## 9. Giới hạn & việc người dùng cần duyệt

- Chưa có quyết định người dùng: `0241.jpg`, `0602.jpg`, Đà Lạt, `8380.txt`, 89 nhóm trùng khác nhãn và ánh xạ
  `ID 11/18/31/13/37` vẫn `pending`; dữ liệu nguồn chưa bị sửa.
- `dHash ≤ 6` là heuristic gần trùng theo ảnh xám 9×8 (gốc và giảm 8×); thành phần liên thông Union-Find trên dữ liệu thật
  có một cụm lớn 2.659 ảnh do chuỗi gần trùng nối tiếp — đây là hệ quả trực tiếp của yêu cầu gom cụm `dHash ≤ 6` và được
  giữ trọn trong một split để bảo đảm 0 rò rỉ (do đó val/test chỉ phủ 80/79 lớp thay vì tối đa lý thuyết 82 do 2 lớp chỉ nằm
  trong cụm đó).
- Với tên file số thuần trong thư mục lớn, công cụ không nối mọi số liền tiếp mà dựa vào `SHA256`/`dHash ≤ 6`; nếu người
  dùng có danh sách nguồn video/hành trình riêng, có thể bổ sung quyết định/cụm thủ công ở đợt sau. Kiểm tra chéo cuối cùng
  luôn bắt buộc `overlap == 0` trước khi ghi manifest.
- Chưa train lại model và chưa sửa `official82`/`qcvn257_cls`/`best.pt`/`best_cls257.pt`; các đề xuất ánh xạ `CLS-31`,
  `CLS-37` và quyết định `CLS-11` chờ người dùng duyệt trong template trước khi dùng cho Fix 05.
