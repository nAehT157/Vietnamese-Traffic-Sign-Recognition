# Stage 2.2 — Train classifier sạch `vn_qcvn257_cls_v9` & kiểm định `val` + Acceptance

Ngày: 17/12/2026. Artifact: `preprocessing_output/stage2_2_cls_v9/`, run: `runs/vn_qcvn257_cls_v9/`.
Thực hiện tuần tự Phần 1 → 2 → 3 theo `PROMPT_OPENCODE_STAGE2_2_TRAIN_CLS_V9.md`.

Ràng buộc đã giữ nguyên 100%:

- Không sửa/xóa/tạo `.cache` trong `preprocessing_output/qcvn257_cls_v9/`, `preprocessing_output/clean_det_v3/`,
  `DATA_FREEZE_V3_MANIFEST.json`, `dataset/`, `official82/`, `clean_det_v2/`, `qcvn257_cls/`, `qcvn257_cls_v8/`.
- Không ghi đè `backend/models/` (`best.pt`, `best_cls257.pt`, `best_cls257_prev.pt`, `metrics.json`) và không sửa logic
  suy luận trong `backend/app/`.
- Không chạm `clean_det_v3/test` (chỉ đếm thư mục: 1.560 ảnh / 1.560 nhãn).
- Không ghi đè `runs/vn_qcvn257_cls_v8/` hay `runs/vn_traffic_yolov8s_clean_v3/`; mọi artifact mới trong
  `runs/vn_qcvn257_cls_v9/`, `preprocessing_output/stage2_2_cls_v9/`, `docs/STAGE2_2_CLS_V9_REPORT.md`.
- Khóa cứng augmentation: `auto_augment=None`, `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `scale=0.1`, `fraction=1.0`.

---

## PHẦN 1 — Preflight & nâng cấp `scripts/_impl/train_qcvn257_cls.py`

Artifact: `preprocessing_output/stage2_2_cls_v9/preflight.json` — 12/12 checks PASS.

- SHA256 `preprocessing_output/qcvn257_cls_v9/_build_manifest.json`
  (`2f2c624fce7f57a348efb7b9808dc8c2f7d6c7b19dffff36a6b3fc61eea1f7cd`, 205.110 B) và
  `preprocessing_output/data_cleaning_v3/cls_v9_validation.json`
  (`6a1fb9b7c0e3bc84c3c8d4d709197634ded723f6f3def24f6e163257e21bb9a4`, 16.525 B) khớp 100% với
  `DATA_FREEZE_V3_MANIFEST.json`.
- GPU: CUDA khả dụng, `NVIDIA GeForce RTX 2050`, 4.294.508.544 B (~4 GB), torch `2.6.0+cu124`.
- Trọng số khởi tạo sạch `preprocessing_output/fix_05_clean_retrain_ab/weights_base/yolo11s-cls.pt`:
  13.630.112 B, SHA256 `e2b605d1c8c212b434a75a32759a6f7adf1d2b29c35f76bdccd4c794cb653cf2`; khác
  `backend/models/best_cls257.pt` (`09b5bd8d…90e6`), `inherits_official82_overlap=false`.
- Đã chụp SHA256 4 file `backend/models/` trước train; `qcvn257_cls_v9`: 346 class folder train/val,
  53.475 ảnh train / 4.630 ảnh val, 0 file `.cache`/`.npy`; `clean_det_v3/test`: 1.560 ảnh / 1.560 nhãn (chỉ đếm).

Thay đổi trong `scripts/_impl/train_qcvn257_cls.py` (giữ tương thích ngược):

- Thêm cờ `--batch` (default 32), `--lr0` (default 0.0005), `--seed` (default 0), `--cache` (default False),
  truyền vào `model.train(...)` cùng `epochs`, `patience`, `workers`, `fraction`, `scale`, `auto_augment`,
  `fliplr=0.0`, `flipud=0.0`, `erasing=0.0`, `amp=True`, `cos_lr=True`, `plots=True`.
- Thêm `_install_frozen_dataset_cache_guard()`: monkeypatch `ultralytics.data.dataset.save_dataset_cache_file`
  chặn ghi `train.cache`/`val.cache` (và mọi `.cache` khác) dưới `preprocessing_output/qcvn257_cls_v9/` và
  `clean_det_v3/`, vẫn gán `x["version"] = version` để Ultralytics chạy bình thường.
- Metrics JSON bổ sung: `best_epoch`, `best_top1`, `best_top5`, `best_val_loss`, `best_checkpoint_sha256`,
  `inherits_official82_overlap` (so sánh `init_weights` với `backend/models/best_cls257.pt`), `train_elapsed_s`,
  cùng `batch`, `lr0`, `seed`, `cache`.
- Test: `backend/tests/test_root_cause_metadata.py` 5/5 PASS; `backend/tests/test_fix_05_clean_retrain.py` 3/3 PASS.
  (Đã di chuyển file `yolov8s.pt` tải nhầm ở project root từ lượt Stage 2.1 vào
  `preprocessing_output/stage2_1_det_v3/yolov8s_unintended_root_download_20261216.pt` — cùng SHA với bản cache
  `fix_05/weights_base/yolov8s.pt` — để test init-weights của detector PASS trở lại.)

---

## PHẦN 2 — Train classifier `vn_qcvn257_cls_v9`

Lệnh train đúng prompt, GPU 0, workers=2 chạy bình thường (không phải hạ workers/batch):

```text
--run-name vn_qcvn257_cls_v9 --data preprocessing_output/qcvn257_cls_v9
--init-weights preprocessing_output/fix_05_clean_retrain_ab/weights_base/yolo11s-cls.pt
--device 0 --epochs 18 --patience 6 --batch 32 --workers 2 --fraction 1.0
--scale 0.1 --auto-augment none --seed 0 --metrics-dir preprocessing_output/stage2_2_cls_v9
```

Kết quả thực tế (`runs/vn_qcvn257_cls_v9/args.yaml`, `results.csv`, `train_cls_v9.log`,
`preprocessing_output/stage2_2_cls_v9/vn_qcvn257_cls_v9_metrics.json`):

| Hạng mục | Giá trị |
|---|---|
| Số epoch | **18/18** (không dừng sớm; patience 6 không kích hoạt) |
| Best epoch ghi nhận | **18** — epoch 15 có cùng top1/top5 (0.96782/0.99136) nhưng val_loss thấp hơn (0.22707); Ultralytics `save_model()` ghi đè `best.pt` khi `fitness == best_fitness` nên `best.pt` cuối cùng trùng `last.pt` epoch 18 (val_loss 0.24678) |
| Best top-1 / top-5 | **0.9678 / 0.9914** (0,96782 / 0,99136) |
| Best val loss | 0.2468 (epoch 18; epoch 15: 0.2271) |
| Thời gian | **3.121,86 s** (~52 phút; log Ultralytics ghi 0.844 giờ) |
| Cấu hình | `imgsz=224`, `batch=32`, `workers=2`, `AdamW`, `lr0=0.0005`, `fraction=1.0`, `scale=0.1`, `auto_augment=None`, `seed=0`, `cache=False`, `fliplr/flipud/erasing=0.0`, `amp=True`, `cos_lr=True`, `plots=True` |
| `best.pt` | `runs/vn_qcvn257_cls_v9/weights/best.pt`, 11.926.036 B, SHA256 **`cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`** (giống hệt `last.pt`) |
| Class names | **346/346** khớp 100% thứ tự và tên với `backend/models/best_cls257.pt` (0 mismatch) |
| Init weights | `yolo11s-cls.pt` SHA `e2b605d1…3cf2`; `inherits_official82_overlap=false` |
| Dataset stats | train 53.475 ảnh (real_r 8.336 / degraded_d 7.529 / synthetic_s 37.090 / background 520; 346 lớp); val 4.630 (real_r 2.160 / synthetic_s 2.070 / background 400; 346 lớp) |
| Artifact run | `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`, `results.png`, `confusion_matrix*.png`, `val_batch*_{labels,pred}.jpg`, `train_batch*.jpg` |
| Metrics summary | `preprocessing_output/stage2_2_cls_v9/vn_qcvn257_cls_v9_metrics.json` |
| Frozen cache | **0** file `.cache`/`.npy` trong `qcvn257_cls_v9/`; không file nào mtime sau freeze (`2026-12-16T21:18:56`) |

Đường cong theo epoch (`results.csv`): top1 tăng 0.69028 (ep1) → 0.89482 (ep2) → 0.93629 (ep4) → 0.96782 (ep15/18);
top5 đạt 0.99136 từ ep9 và giữ ổn định; val_loss thấp nhất 0.2058 (ep6), 0.19156 (ep8), 0.22707 (ep15), 0.24678 (ep18).

---

## PHẦN 3 — Phân tích `qcvn257_cls_v9/val` & Acceptance 7/7

### 3.1. Val breakdown (`4.630` ảnh, không dùng cache, không chạm test)

Artifact: `preprocessing_output/stage2_2_cls_v9/cls_v9_val_breakdown.json` (+ log `cls_v9_val_breakdown.log`).
Suy luận `best.pt` (`imgsz=224`, GPU 0) trên đúng 4.630 ảnh `qcvn257_cls_v9/val`, tách theo tên file
(`_r` real, `_s` synthetic, `background/` hoặc `bg_`):

| Nhóm | Ảnh | Top-1 | Top-5 | Ghi chú |
|---|---:|---:|---:|---|
| **All** | 4.630 | **96.78%** (0.967819) | **99.14%** (0.991361) | 346 lớp |
| **Real `_r`** | 2.160 / 77 lớp | **97.22%** (0.972222) | **98.24%** (0.982407) | Macro-F1 **97.97%** (0.979695); macro Precision 98.31%; macro Recall 97.99%; trung bình top-1/lớp 97.99% |
| **Synthetic `_s`** | 2.070 | **96.04%** (0.960386) | **99.95%** (0.999517) | 346 lớp (gồm 268 lớp không có crop thật trong val) |
| **Background** | 400 | Acc nền **98.25%** (393/400) | — | Báo nhầm thành biển báo **1.75%** (7/400) |

**Background chi tiết:** 7 ảnh báo nhầm, top-1 confidence trung bình 0.6676 / median 0.5576 / p90 0.9288 / max 0.9635;
phân bố confidence FP: [0.34–0.45) 1, [0.45–0.55) 2, [0.55–0.70) 1, [0.70–0.85) 1, [0.85–0.95) 1, [0.95–1.0] 1;
số ca `conf >= 0.70`: **3** (trong đó `>=0.85`: 2; `>=0.55`: 4). Danh sách 7 ảnh:

| Ảnh | Pred | Conf | P(background) |
|---|---|---:|---:|
| `background/bg_v9_00135.jpg` | S.503b | 0.9635 | 0.0159 |
| `background/bg_v9_00219.jpg` | I.418 | 0.9057 | 0.0147 |
| `background/bg_v9_00306.jpg` | S.508a | 0.8495 | 0.1263 |
| `background/bg_v9_00197.jpg` | R.310b | 0.5576 | — |
| `background/bg_v9_00343.jpg` | W.243b | 0.5354 | 0.2984 |
| `background/bg_v9_00379.jpg` | R.415a | 0.4990 | 0.4132 |
| `background/bg_v9_00285.jpg` | R.310b | 0.3626 | 0.3421 |

**Top 15 lớp thật yếu nhất theo Top-1 trên Real `_r`:**

| # | Lớp | Ảnh real | Top-1 | Top-5 | F1 | Nhầm chính |
|---:|---|---:|---:|---:|---:|---|
| 1 | **P.117** | 60 | **51.67%** | 51.67% | 0.674 | → P.106a: 29 |
| 2 | P.127-20 | 4 | 75.00% | 100% | 0.857 | → P.123b: 1 |
| 3 | R.303 | 52 | 90.38% | 90.38% | 0.949 | → R.415a: 2; I.409/I.426/P.127-80: 1 |
| 4 | W.201b | 34 | 91.18% | 97.06% | 0.939 | → P.123b/W.233/W.235: 1 |
| 5 | P.127-40 | 49 | 91.84% | 95.92% | 0.947 | → P.117/P.127-10/P.127-80/W.224: 1 |
| 6 | P.127-30 | 14 | 92.86% | 100% | 0.963 | → P.127-90: 1 |
| 7 | W.207a | 60 | 93.33% | 100% | 0.957 | → W.224: 4 |
| 8 | P.107 | 15 | 93.33% | 100% | 0.966 | → W.221b: 1 |
| 9 | P.127-10 | 16 | 93.75% | 100% | 0.938 | → P.127-40: 1 |
| 10 | P.104 | 19 | 94.74% | 100% | 0.973 | → P.127-80: 1 |
| 11 | P.127-60 | 60 | 95.00% | 100% | 0.974 | → P.127-50: 2; W.202b: 1 |
| 12 | P.124a | 30 | 96.67% | 100% | 0.983 | → P.137: 1 |
| 13 | P.137 | 35 | 97.14% | 97.14% | 0.971 | → background: 1 |
| 14 | W.225 | 35 | 97.14% | 100% | 0.986 | → W.245a: 1 |
| 15 | W.205a | 38 | 97.37% | 100% | 0.987 | → W.201b: 1 |

**Top 15 cặp nhầm lẫn thật (GT → Pred, real `_r`):**

| # | GT → Pred | Số lần |
|---:|---|---:|
| 1 | **P.117 → P.106a** | **29** |
| 2 | W.207a → W.224 | 4 |
| 3 | P.127-60 → P.127-50 | 2 |
| 4 | R.303 → R.415a | 2 |
| 5 | P.104 → P.127-80 | 1 |
| 6 | P.107 → W.221b | 1 |
| 7 | P.124a → P.137 | 1 |
| 8 | P.127-10 → P.127-40 | 1 |
| 9 | P.127-20 → P.123b | 1 |
| 10 | P.127-30 → P.127-90 | 1 |
| 11 | P.127-40 → P.117 | 1 |
| 12 | P.127-40 → P.127-10 | 1 |
| 13 | P.127-40 → P.127-80 | 1 |
| 14 | P.127-40 → W.224 | 1 |
| 15 | P.127-60 → W.202b | 1 |

**Kiểm tra các nhóm dễ nhầm theo prompt:**

- **P.117 vs P.106a (nghiêm trọng):** P.117 real 60 ảnh chỉ đúng 31 (51.67%), **29 ảnh bị đọc thành P.106a** với
  confidence rất cao (~1.0; top-5 cũng không chứa P.117), synth 6/6 đúng. P.106a real 60/60 đúng nhưng Precision
  tụt còn 0.674 do hút 29 ca P.117 → Macro-F1 real bị kéo xuống bởi đúng cặp này. Cần kiểm tra nhãn/mapping/template
  P.117 vs P.106a trước khi dùng cls_v9 cho lớp P.117.
- **P.127-\* (15 mã, 380 ảnh val):** Top-1 96.58% / Top-5 99.47%; các mã kém: P.127-20 75.0% (3/4, 1 nhầm P.123b),
  P.127-40 91.84% (4 ca sai khác mã), P.127-30 92.86%, P.127-10 93.75%, P.127-60 95.0% (2→P.127-50);
  các mã P.127-50/70/90/100/110/120 đạt 100% real. Cặp nhầm trong họ chỉ 1–2 ca, không lan rộng.
- **P.130:** real 60/60 = 100% (synth 6/6), mean conf 0.9928; không có nhầm lẫn.
- **W.245a vs W.246a:** W.245a real 60/60 = 100%; synth 6 ảnh chỉ 2/6 đúng (4 ảnh synth bị đọc thành W.245b,
  top-5 vẫn 100%), **0 ca W.245a↔W.246a**. W.246a real 11/11 + synth 6/6 = 100%. Cặp W.245a↔W.246a: 0.
- **P.139 vs P.112:** val P.139 real 14/14 + synth 6/6 = 100%; P.112 chỉ có synth 6/6 = 100%; cặp P.139↔P.112: 0.
  Gate asset `P.112.png` cls_v9 top-1 P.112 0.9999. (Trên cell preview 2×4 nhỏ, cls_v9 đọc crop ô `1:3` thành
  P.106a top-1 0.76/0.53, P.139 chỉ 0.045 → xem 3.2.)
- **R.308b:** val chỉ có 6 ảnh synthetic (0 real) và đúng 6/6 = 100%; trên ảnh ROI đơn thực `roi_R308b.png`
  cls_v9 top-1 R.308b 0.5579 nhưng R.301f 0.4151 (margin rất hẹp); pipeline hạ xuống cls_best R.308b score 0.4877,
  margin 0.0086 → bị loại `no_code_after_verifiers`; crop ô preview `0:1` bị đọc thành R.301f (0.959/0.952) →
  sai/mất R.308b trên cả 2 tổ hợp Acceptance.

**Control checks riêng:**

- `bienbao-1-1493093381.jpg` (GT `W.245a`, bbox `[425,3,498,63]`): cắt đúng GT bbox cls_v9 → **W.245a 0.9907**
  (P(W.246a)=0.0002); pad 10% → W.245a 0.9996; pad 20% → W.245a 0.9417. **Đã sửa lỗi cls_v8 W.245a→W.246a ở Fix 07.**
  Trên Acceptance, cả `serving+cls_v9` và `det_v3+cls_v9` đều ra W.245a 0.99 verified=true (TP).
- `P.139`: val real/synth 100%; nhưng cell `1:3` ảnh preview 316/700 cls_v9 top-1 P.106a (0.76/0.529),
  P.139 chỉ 0.0447/0.0452 → ở S1 `preview_316` cell 1:3 thành P.112 0.465 (verifier, low_confidence); S2 không có box.
- `P.112`: gate asset & val synth 100%; Acceptance gate 6/6 PASS cả 2 tổ hợp.
- `R.308b`: val synth 100%; nhưng ROI đơn và ô preview `0:1` thất bại (cls_v9 đọc thành R.301f/d, margin thấp).

### 3.2. Acceptance 7/7 + `negatives_extra_50` — 2 tổ hợp mới & đối chiếu 4 tổ hợp

Staging tạm (`acceptance_serving_cls_v9/staging/S1_serving_cls_v9/`:
serving `best.pt` `a57ea692…94ec` + cls_v9 `cf915d69…285a`; `acceptance_det_v3_cls_v9/staging/S2_det_v3_cls_v9/`:
det_v3 `best.pt` `0c1905ac…2618` + cls_v9 `cf915d69…285a`). Manifest: `stage2_2_cls_v9/staging_manifest.json`
và từng thư mục. Chạy `eval_gpu_regression_acceptance.py --negatives-strict-zero` + `fix07_eval_negatives.py`
trên `negatives_extra_50.json`; `backend/models/` không đổi.

Artifact: `acceptance_serving_cls_v9/` và `acceptance_det_v3_cls_v9/` (`acceptance.json`, `acceptance.log`,
`negatives_extra_50.json`, `negatives_extra_50.log`, `failure_traces.json`, `failure_traces.md`,
`failure_traces_debug.json`, `staging_manifest.json`), tổng hợp 4 chiều tại
`preprocessing_output/stage2_2_cls_v9/acceptance_comparison_4way.json`.

**Bảng đối chiếu 4 tổ hợp:**

| Hạng mục | `serving+cls_v7` | `serving+cls_v9` (S1) | `det_v3+cls_v7` | **`det_v3+cls_v9` (S2)** |
|---|---|---|---|---|
| `constructed_board` | PASS 8/8 cả 2 cỡ | **PASS** 8/8 cả 2 | PASS 8/8 cả 2 | **PASS** 8/8 cả 2 |
| `user_screenshot_rois` | **PASS**: preview 8/8 board 2×4; 3 ROI PASS | **FAIL**: preview_316 **7 box / 6/8 mã đúng**, board=True count=7; preview_700 **7 box / 6/8**, board count=7; ROI_W201a/P138 PASS, **roi_R308b FAIL 0 box** | **FAIL**: preview 5 box/5 mã đúng, board=None; ROI PASS cả 3 | **FAIL**: preview_316 **5 box / 4/8** (ô `0:1`→R.301d), preview_700 **5 box / 4/8** (ô `0:1`→R.301d), board=None; **roi_R308b FAIL 0 box** |
| `real_eval_6` | **PASS**: TP6/wrong0/missed1/spurious2; verified TP6 | **PASS**: TP6/wrong0/missed1/spurious2; verified TP4/det5, review 3 (w211a W.211a 0.362 review; duong-sat R.122 0.925 review) | **FAIL**: TP5/wrong0/missed2/spurious1 | **FAIL**: **TP4/wrong1**/missed2/spurious1; verified TP4/det5/spurious1 |
| `official82_focus_6` | PASS 8/8 | **PASS** 8/8 | PASS 8/8 | **PASS** 8/8 |
| `gate_recognition_ab_6` | PASS 6/6 | **PASS 6/6** | PASS 6/6 | **PASS 6/6** |
| `negatives100` strict-zero | **PASS 0/0/0** | **FAIL 9 ảnh / 19 det / 0 verified** (review) | FAIL 1 ảnh / 1 det / 1 verified | **FAIL 2 ảnh / 2 det / 1 verified** |
| `debug_parity` | PASS 5/5 | **PASS 5/5** | PASS 5/5 | **PASS 5/5** |
| **OVERALL** | **PASS 7/7** | **FAIL 5/7** | FAIL 4/7 | **FAIL 4/7** |
| `fast_stream` (bổ sung) | full 284.9 ms (1 det P.125) / fast 104.8 ms | full 287.6 ms (1 det P.125) / fast 100.9 ms | full 1499.8 ms (0 det) / fast 97.9 ms | full 506.1 ms (0 det) / fast 84.0 ms |
| `negatives_extra_50` | **PASS** 0 ảnh / 0 det / 0 verified (50 zero) | **FAIL** 9 ảnh / 15 det / 0 verified (41 zero) | **PASS** 0/0/0 (50 zero) | **PASS** 0/0/0 (50 zero) |

**Đối chiếu từng điểm chỉ định:**

- **`bienbao-1` (W.245a):** `serving+cls_v7` TP W.245a 0.99; **`serving+cls_v9` TP W.245a 0.99** (code_source face_check);
  `det_v3+cls_v7` TP W.245a 0.99; **`det_v3+cls_v9` TP W.245a 0.99**. cls_v9 khắc phục hoàn toàn lỗi cls_v8
  (`W.245a→W.246a`); classifier trực tiếp W.245a 0.9907 / W.246a 0.0002.
- **`w211a`:** `serving+cls_v7` TP W.211a 0.944 verified; `serving+cls_v9` TP W.211a 0.362 (review, verified=false);
  `det_v3+cls_v7` TP W.211a 0.779; **`det_v3+cls_v9` sai `W.211a→W.221a`** 0.559 (review classifier_disagrees,
  wrong=1, TP chỉ còn 4). Trace trực tiếp: cls_v9 trên crop W.211a đọc **W.221a 0.9943 / P(W.211a)=0.0**;
  W.211a chỉ có 6 ảnh synthetic trong val (6/6 đúng), **0 ảnh real** → lỗ hổng miền thực.
- **`negatives100`:**
  - `serving+cls_v9`: 19 det/9 ảnh, **0 verified** — **7 ảnh P.103c (17 det)** (bg_00051/00125/00258/00323/00342/00353/00396)
    từ nhánh `small_sign_rescue` (YOLO multiscale tiny edge box yolo_conf~1.0 class P.103c; color_gate nhận
    `small_sign_rescue` path `yolo_confirmed` vì cls_v9 không còn dự đoán `background` cho crop — cls_v7 dự đoán
    background 0.995 → `color_gate_hopeless` chặn; tất cả review, verified=false) + **2 ảnh R.122 (2 det)**
    (`bg_00028`, `bg_00136`; đã trace `bg_00028` R.122 0.888 stop_verifier review classifier_disagrees —
    cls_v9 cls_best P.122 0.904; cls_v7 background 0.977 → chặn).
  - `det_v3+cls_v9`: **`bg_00012` → R.415a 0.99 YOLO verified=true** (det_v3 false-positive class 14
    "Biển phân làn", yolo_conf 0.6335 base / 0.8688 multiscale, classifier score 1.0 — lỗi còn lại từ det_v3,
    đã có ở Stage 2.1) + **`bg_00028` → R.122 0.888 review** (fallback stop_verifier, cls_v9 cls_best P.122 0.904;
    cls_v7 chặn bằng background 0.977).
  - `det_v3+cls_v7`: 1 ảnh `bg_00012` R.415a verified (như Stage 2.1). `serving+cls_v7`: 0/0/0 PASS.
- **`negatives_extra_50`:**
  - `serving+cls_v9`: **FAIL** 9 ảnh/15 det/0 verified: 8 ảnh P.103c (small_sign_rescue, đã trace `bg_00217`: 2x P.103c 0.99
    review small_sign_rescue) + `bg_00096` P.122 0.475 YOLO multiscale review classifier_disagrees.
  - `det_v3+cls_v9`: **PASS 0 det / 0 verified** (50/50 zero-detection). `serving+cls_v7` và `det_v3+cls_v7`: 0/0/0.
- **`preview 2×4`:**
  - `serving+cls_v9`: preview_316 7 box, 6/8 đúng, board=True count 7 (không đủ 8): thiếu ô `0:1` R.308b
    (fallback [92,15,148,72] cls_best R.301f 0.5532 margin 0.1255 → `fallback_no_verifier`; cls_v7 đọc R.308b 0.7179),
    ô `1:3` P.139→**P.112 0.465** verifier low_confidence (cls_v9 cls_best P.139 0.4221 margin 0.0599; cls_v7 0.8282);
    preview_700 7 box, 6/8 đúng: thiếu `0:1` R.308b, ô `1:0` W.201a→**W.203c 0.865** YOLO/threshold.
  - `det_v3+cls_v9`: preview 316/700 5 box, 4/8 đúng, board=None (hàng `[4,1]` → `_detect_sign_board` trả None,
    `vision_engine.py:5204-5206`): ô `0:1` R.308b→**R.301d** 0.700/0.698 (YOLO classifier_disagrees;
    direct crop cls_v9 top-1 R.301f 0.959/0.952, P(R.308b)=0.039/0.045); thiếu 3 ô hàng dưới `1:1 W.210`
    (`fallback_no_verifier`), `1:2 R.303` (`fallback_category_with_yolo`, fallback đúng mã 0.99),
    `1:3 P.139` (`outside_yolo_context`). Nguyên nhân gốc: det_v3 không sinh YOLO proposal cho 3 ô hàng dưới;
    cls_v9 làm ô `0:1` sai thêm (S1 chỉ mất ô, S2 còn sai mã).
- **`roi_R308b`:** fail 0 box ở cả S1 và S2: fallback [0,3,105,105] cls_best R.308b score 0.4877 margin 0.0086
  (cls_v7: 0.5297 margin 0.2868 → accepted face_check 0.53 low_confidence) → `no_code_after_verifiers`;
  [68,42,95,72] → `classifier_background`.
- **`real_eval_6` S1 PASS** dù verified giảm: `w211a` W.211a 0.362 review (verified=false), `duong-sat` R.122 0.925
  review (verified=false), `Da_Lat` vẫn 1 missed + 2 spurious (R.303 box lệch IoU 0.378 + R.420 0.655 review),
  `bienbao-1` TP W.245a 0.99, `W_202b` TP, `P.125` TP, `w211a` P.106a TP.
- **`real_eval_6` S2 FAIL:** ngoài 2 missed (`duong-sat` R.122 không có proposal; `Da_Lat` R.303 lệch box IoU 0.378)
  và 1 spurious (`Da_Lat` R.303), có **1 wrong do cls_v9: `w211a` W.211a→W.221a**; `bienbao-1` vẫn TP W.245a 0.99.

Bảng truy vết đầy đủ từng ca: `acceptance_serving_cls_v9/failure_traces.md` (kèm `.json` + debug),
`acceptance_det_v3_cls_v9/failure_traces.md`; chẩn đoán đối chiếu S1 vs serving+cls_v7:
`preprocessing_output/stage2_2_cls_v9/diag_s1_vs_serving_cls_v7.json`.

### 3.3. Kiểm chứng toàn vẹn

Artifact: `preprocessing_output/stage2_2_cls_v9/integrity_verification.json` — **14/14 checks PASS**.

| Kiểm tra | Kết quả |
|---|---|
| SHA256 `DATA_FREEZE_V3_MANIFEST.json` | Không đổi: `a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d` |
| 8/8 file trong `file_sha256` | size + SHA khớp 100% (gồm `qcvn257_cls_v9/_build_manifest.json`, `cls_v9_validation.json`, `clean_det_v3/data.yaml`, `_cleaning_manifest.json`, ...) |
| 4 file `backend/models/` | Nguyên vẹn: `best.pt` `a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec`; `best_cls257.pt` `09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6`; `best_cls257_prev.pt` `89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6`; `metrics.json` `3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728` (khớp preflight & freeze manifest) |
| `qcvn257_cls_v9/` | 0 file `.cache`/`.npy`; không file nào mtime sau freeze (`latest_mtime=2026-12-16T21:16:16`); counts train 53.475/346 lớp, val 4.630/346 lớp |
| `clean_det_v3/` | 0 file `.cache`/`.npy`; không file nào mtime sau freeze (`2026-12-16T18:53:27`) |
| `clean_det_v3/test` | **Chưa bị chạm**: 1.560 ảnh / 1.560 nhãn, mtime mới nhất `2026-12-16T18:51:05` (trước freeze); chỉ đếm thư mục |
| `runs/vn_qcvn257_cls_v8/`, `runs/vn_traffic_yolov8s_clean_v3/`, `fix_05_clean_retrain_ab/` | Không file nào thay đổi sau mốc bắt đầu Stage 2.2 |
| `best.pt` vs metrics JSON | SHA `cf915d69…285a` khớp `best_checkpoint_sha256`; 346 names khớp 100% `backend/models/best_cls257.pt` |

## Kết luận

- `vn_qcvn257_cls_v9` train sạch đủ 18 epoch trên GPU từ `yolo11s-cls.pt` ImageNet (không kế thừa `best_cls257.pt`),
  `best.pt` SHA `cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a`, 346 lớp khớp runtime,
  0 cache trong dữ liệu đóng băng; val tổng 96.78% top-1 / 99.14% top-5, real `_r` 97.22% / macro-F1 97.97%,
  synthetic 96.04%, background acc 98.25% (7 FP, 3 ca conf >= 0.70).
- Điểm mạnh: sửa lỗi `bienbao-1` W.245a→W.246a của cls_v8 (W.245a 0.9907, W.246a 0.0002; TP ở cả S1/S2);
  P.130, W.246a, P.139 val, P.112 đều 100%; giữ `serving+cls_v9` PASS `real_eval_6` (TP6/wrong0) và PASS 5/7.
- Điểm yếu nghiêm trọng phát hiện: **P.117 real bị nhầm P.106a 29/60 (top-1 chỉ 51.67%, conf ~1.0)** — cần audit
  nhãn/mapping/template trước khi dùng; background/tiny crop yếu hơn cls_v7 làm `small_sign_rescue` bật P.103c trên
  nhiễm nền của serving detector (`serving+cls_v9` FAIL `negatives100` 19 det + `negatives_extra_50` 15 det, 0 verified);
  R.308b mất/ sai mã do margin thấp (`roi_R308b`, ô preview `0:1`); W.211a chỉ có synth val nên `det_v3+cls_v9`
  nhầm `W.211a→W.221a` trên `w211a-thuc-te` (wrong=1, `real_eval_6` FAIL).
- Kết quả Acceptance: `serving+cls_v9` **FAIL 5/7**; `det_v3+cls_v9` **FAIL 4/7** (extra50 PASS 0/0; negatives100 còn
  2 ảnh/2 det/1 verified gồm lỗi det_v3 `bg_00012` + fallback cls_v9 `bg_00028`). Vì vậy **chưa thay
  `backend/models/`**; `backend/models/` nguyên trạng 100%, `clean_det_v3/test` vẫn niêm phong cho Bước 2.3.

Artifact chính:

- `docs/STAGE2_2_CLS_V9_REPORT.md` (báo cáo này)
- `preprocessing_output/stage2_2_cls_v9/preflight.json`, `staging_manifest.json`,
  `vn_qcvn257_cls_v9_metrics.json`, `train_cls_v9.log`
- `preprocessing_output/stage2_2_cls_v9/cls_v9_val_breakdown.json`, `cls_v9_val_breakdown.log`
- `preprocessing_output/stage2_2_cls_v9/acceptance_serving_cls_v9/` và `acceptance_det_v3_cls_v9/`
  (`acceptance.json`, `acceptance.log`, `negatives_extra_50.json`, `negatives_extra_50.log`,
  `failure_traces.json`, `failure_traces.md`, `failure_traces_debug.json`, `staging_manifest.json`, `staging/`)
- `preprocessing_output/stage2_2_cls_v9/acceptance_comparison_4way.json` (và `acceptance_comparison_brief.json`),
  `diag_s1_vs_serving_cls_v7.json`, `integrity_verification.json`
- `runs/vn_qcvn257_cls_v9/` (`weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`, `results.png`,
  `confusion_matrix*.png`, batch plots)
