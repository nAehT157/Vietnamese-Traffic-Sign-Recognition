"""
Tạo bộ dữ liệu huấn luyện Tầng 2 — CNN phân loại chi tiết 257 lớp QCVN 41:2019.
Kết hợp:
  1. ROI biển báo THẬT (cắt từ `preprocessing_output/cnn_rois/{train,val}/<CODE>/` — nếu có).
  2. 257 mẫu QCVN 41:2019 chính thức (`backend/app/assets/qcvn/`) qua Domain Randomization thực tế:
     - Phối cảnh 3D (perspective tilt) + xoay nhẹ ±14° (TUYỆT ĐỐI KHÔNG lật ngang!)
     - Bóng râm xéo & lóa nắng cục bộ
     - Nền đường phố/bầu trời/cây xanh tự nhiên + biên crop lệch (tight/loose YOLO box)
     - Suy giảm độ phân giải thật (thu về 24–64 px rồi phóng lại 224 px), mờ chuyển động, nhiễu JPEG

Ví dụ chạy:
    python scripts/prepare_cnn_dataset.py --real-roi-dir preprocessing_output/cnn_rois --synth-per-class 40
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QCVN_DIR = PROJECT_ROOT / "backend" / "app" / "assets" / "qcvn"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _random_street_bg(size: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Generates a realistic soft street/sky/foliage/wall background patch (BGR)."""
    palettes = [
        (185, 165, 145),  # overcast sky
        (215, 180, 130),  # blue sky
        (85, 90, 92),     # asphalt / concrete
        (65, 95, 68),     # roadside trees
        (130, 135, 140),  # urban wall
        (52, 56, 60),     # dusk / shadow
        (165, 160, 155),  # bright facade
    ]
    c1 = np.array(rng.choice(palettes), dtype=np.float32)
    c2 = np.array(rng.choice(palettes), dtype=np.float32)
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)
    if rng.random() < 0.5:
        grad = (1.0 - t[:, None, None]) * c1 + t[:, None, None] * c2
        bg = np.broadcast_to(grad, (size, size, 3)).copy()
    else:
        grad = (1.0 - t[None, :, None]) * c1 + t[None, :, None] * c2
        bg = np.broadcast_to(grad, (size, size, 3)).copy()
    noise = np_rng.normal(0.0, rng.uniform(3.0, 11.0), bg.shape).astype(np.float32)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def _domain_randomize_template(
    rgba_or_bgr: np.ndarray,
    out_size: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Applies traffic-sign-safe 3D perspective, lighting, low-res, blur & JPEG randomization."""
    if rgba_or_bgr.ndim == 3 and rgba_or_bgr.shape[2] == 4:
        fg = rgba_or_bgr[:, :, :3].copy()
        alpha = rgba_or_bgr[:, :, 3].copy()
    else:
        fg = rgba_or_bgr.copy()
        # Treat pure white corners as exterior when alpha channel is missing
        gray = cv2.cvtColor(fg, cv2.COLOR_BGR2GRAY)
        alpha = np.where(gray < 252, 255, 0).astype(np.uint8)
        if np.count_nonzero(alpha) < fg.size // 20:
            alpha = np.full(fg.shape[:2], 255, dtype=np.uint8)

    # Composite sign onto a padded square canvas before geometric transforms
    sh, sw = fg.shape[:2]
    fill_ratio = rng.uniform(0.70, 0.94)
    canvas_sz = int(round(max(sh, sw) / fill_ratio))
    canvas_sz = max(canvas_sz, max(sh, sw) + 8)
    bg = _random_street_bg(canvas_sz, rng, np_rng)

    ox = (canvas_sz - sw) // 2 + int(rng.uniform(-0.06, 0.06) * canvas_sz)
    oy = (canvas_sz - sh) // 2 + int(rng.uniform(-0.06, 0.06) * canvas_sz)
    ox = max(0, min(canvas_sz - sw, ox))
    oy = max(0, min(canvas_sz - sh, oy))

    roi = bg[oy:oy + sh, ox:ox + sw].astype(np.float32)
    a_f = (alpha.astype(np.float32) / 255.0)[..., None]
    bg[oy:oy + sh, ox:ox + sw] = np.clip(fg.astype(np.float32) * a_f + roi * (1.0 - a_f), 0, 255).astype(np.uint8)

    # 1. Perspective 3D tilt (NO horizontal flip!)
    if rng.random() < 0.75:
        d = canvas_sz * rng.uniform(0.02, 0.11)
        src_pts = np.array([[0, 0], [canvas_sz, 0], [canvas_sz, canvas_sz], [0, canvas_sz]], dtype=np.float32)
        dst_pts = np.array([
            [rng.uniform(-d, d), rng.uniform(-d, d)],
            [canvas_sz + rng.uniform(-d, d), rng.uniform(-d, d)],
            [canvas_sz + rng.uniform(-d, d), canvas_sz + rng.uniform(-d, d)],
            [rng.uniform(-d, d), canvas_sz + rng.uniform(-d, d)],
        ], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bg = cv2.warpPerspective(bg, H, (canvas_sz, canvas_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Mild camera rotation (±14°)
    if rng.random() < 0.75:
        angle = rng.uniform(-14.0, 14.0)
        M = cv2.getRotationMatrix2D((canvas_sz / 2.0, canvas_sz / 2.0), angle, rng.uniform(0.92, 1.06))
        bg = cv2.warpAffine(bg, M, (canvas_sz, canvas_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    img = cv2.resize(bg, (out_size, out_size), interpolation=cv2.INTER_AREA)

    # 3. Directional shadow or sunlight glare gradient
    if rng.random() < 0.65:
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32) / float(out_size)
        ang = rng.uniform(0.0, 2.0 * np.pi)
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        proj = (proj - proj.min()) / max(1e-5, proj.max() - proj.min())
        gain_lo = rng.uniform(0.55, 0.90)
        gain_hi = rng.uniform(1.00, 1.28)
        mask = (gain_lo + proj * (gain_hi - gain_lo))[..., None]
        img = np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)

    # 4. Global brightness / contrast / saturation jitter (conservative to preserve QCVN hue)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-3.0, 3.0)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.72, 1.25), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.60, 1.25) + rng.uniform(-18.0, 18.0), 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 5. Low-resolution distant-sign degradation (28..80px -> 224px)
    if rng.random() < 0.55:
        low_sz = rng.randint(28, 84)
        img = cv2.resize(img, (low_sz, low_sz), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    # 6. Blur (Gaussian or motion blur)
    blur_roll = rng.random()
    if blur_roll < 0.25:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    elif blur_roll < 0.40:
        k = rng.choice([3, 5, 7])
        kern = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kern[k // 2, :] = 1.0 / k
        else:
            kern[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kern)

    # 7. Sensor noise + JPEG compression artifacts
    if rng.random() < 0.50:
        sigma = rng.uniform(2.0, 10.0)
        noise = np_rng.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.65:
        q = rng.randint(38, 88)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img = dec

    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-2 CNN 257-class QCVN dataset (real ROIs + domain randomization)")
    parser.add_argument(
        "--real-roi-dir",
        type=str,
        default=str(PROJECT_ROOT / "preprocessing_output" / "cnn_rois"),
        help="Thư mục ROI thật ({train,val}/<QCVN_CODE>/) xuất từ prepare_4group_dataset.py",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "preprocessing_output" / "cnn_qcvn257"),
        help="Thư mục đầu ra cho tập train/val CNN",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Kích thước ảnh ROI đầu ra (mặc định 224)")
    parser.add_argument("--synth-per-class", type=int, default=36, help="Số ảnh domain-randomized cho lớp chưa có ROI thật")
    parser.add_argument("--synth-for-real-class", type=int, default=16, help="Số ảnh domain-randomized bổ trợ cho lớp đã có ROI thật")
    parser.add_argument("--val-synth-per-class", type=int, default=4, help="Số ảnh val tổng hợp nếu lớp không có ROI val thật")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    index_path = QCVN_DIR / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy thư viện 257 mẫu QCVN tại: {index_path}")
    qcvn_index: dict[str, dict] = json.loads(index_path.read_text(encoding="utf-8"))

    out_dir = Path(args.output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    real_root = Path(args.real_roi_dir)
    real_train_total = 0
    real_val_total = 0
    synth_train_total = 0
    synth_val_total = 0
    classes_with_real = 0

    for code, entry in sorted(qcvn_index.items()):
        tpl_path = QCVN_DIR / str(entry.get("file", f"{code}.png"))
        if not tpl_path.is_file():
            continue
        tpl_img = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if tpl_img is None:
            continue

        tr_out = out_dir / "train" / code
        va_out = out_dir / "val" / code
        tr_out.mkdir(parents=True, exist_ok=True)
        va_out.mkdir(parents=True, exist_ok=True)

        # 1. Copy real ROIs if available (preserving original train/val split with _r suffix)
        n_real_tr = 0
        n_real_va = 0
        for sp_name, dst_dir in (("train", tr_out), ("val", va_out)):
            src_cls = real_root / sp_name / code
            if src_cls.is_dir():
                for idx, rp in enumerate(sorted(src_cls.iterdir())):
                    if rp.suffix.lower() not in IMAGE_EXTS:
                        continue
                    im = cv2.imread(str(rp))
                    if im is None or min(im.shape[:2]) < 14:
                        continue
                    im_rs = cv2.resize(im, (args.img_size, args.img_size), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(dst_dir / f"{rp.stem}_r{idx}.jpg"), im_rs, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if sp_name == "train":
                        n_real_tr += 1
                    else:
                        n_real_va += 1

        if n_real_tr > 0 or n_real_va > 0:
            classes_with_real += 1
        real_train_total += n_real_tr
        real_val_total += n_real_va

        # 2. Generate domain-randomized samples from official QCVN template
        n_synth_tr = args.synth_for_real_class if n_real_tr >= 10 else args.synth_per_class
        for i in range(n_synth_tr):
            aug = _domain_randomize_template(tpl_img, args.img_size, rng, np_rng)
            cv2.imwrite(str(tr_out / f"syn_tr_{i:03d}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            synth_train_total += 1

        n_synth_va = max(1, args.val_synth_per_class if n_real_va == 0 else 2)
        for i in range(n_synth_va):
            aug = _domain_randomize_template(tpl_img, args.img_size, rng, np_rng)
            cv2.imwrite(str(va_out / f"syn_va_{i:03d}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            synth_val_total += 1

    print("\n========== HOÀN TẤT DATASET TẦNG 2 CNN (257 LỚP QCVN) ==========")
    print(f"  Tổng số lớp QCVN      : {len(qcvn_index)}")
    print(f"  Số lớp có ROI thật    : {classes_with_real}")
    print(f"  TRAIN (thật / synth)  : {real_train_total} / {synth_train_total}")
    print(f"  VAL   (thật / synth)  : {real_val_total} / {synth_val_total}")
    print(f"  Thư mục đầu ra        : {out_dir}")


if __name__ == "__main__":
    main()
