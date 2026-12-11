"""
Chuẩn bị bộ dữ liệu Tầng 1 — YOLO 4 siêu nhóm QCVN 41:2019 (gộp đa nguồn dữ liệu VN):
  0: prohibitory  (Biển báo cấm: tròn viền đỏ, P.*, DP.*)
  1: warning      (Biển cảnh báo nguy hiểm: tam giác vàng viền đỏ, W.*)
  2: mandatory    (Biển hiệu lệnh: tròn xanh lam / bát giác STOP, R.*)
  3: informatory  (Biển chỉ dẫn & biển phụ: vuông/chữ nhật xanh/trắng, I.*, S.*)

Cải tiến chống rò rỉ và tăng độ chính xác thực tế:
  1. Gộp nhiều bộ dữ liệu YOLO khác nhau (Kaggle 52 lớp, Official 82 lớp, Zalo AI, v.v.)
     mà không cần đồng bộ tên lớp chi tiết.
  2. Khử trùng ảnh dashcam gần giống (pHash) + chia train/val theo nhóm tuyến/clip (Group Split)
     để chấm dứt rò rỉ khung hình kề nhau.
  3. Sinh ảnh cận cảnh (Close-up / Scale Crop: biển chiếm 25%–85% khung hình) cho tập train
     để mô hình nhận tốt cả ảnh chụp điện thoại / ảnh tải từ mạng.
  4. Hỗ trợ nạp thư mục Hard Negatives (ảnh đường phố không biển, biển quảng cáo, infographic
     với nhãn rỗng) để triệt tiêu box rác.
  5. Đồng thời trích xuất ROI ảnh thật theo mã QCVN vào `preprocessing_output/cnn_rois/`
     (giữ nguyên ranh giới train/val) phục vụ huấn luyện Tầng 2 CNN.

Ví dụ chạy:
    python scripts/prepare_4group_dataset.py --sources preprocessing_output/data.yaml preprocessing_output/data_82.yaml --hard-negatives-dir dataset/hard_negatives
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.domain.supergroups import SUPERGROUP_ID_TO_KEY, label_to_supergroup  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _phash(img_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:hash_size, :hash_size]
    med = float(np.median(low[1:, 1:]))
    return low > med


def _group_key_from_stem(source_tag: str, stem: str) -> str:
    """
    Extracts a clip/route group key from filename stems so consecutive dashcam frames
    (e.g. 'route01_frame_0012' & 'route01_frame_0013') stay in the same split.
    """
    cleaned = re.sub(r"(_frame)?[_-]?\d{2,}$", "", stem, flags=re.IGNORECASE)
    if len(cleaned) >= 3:
        return f"{source_tag}::{cleaned}"
    # Fallback: bucket numeric filenames by blocks of 25 consecutive frames
    digits = re.findall(r"\d+", stem)
    if digits:
        bucket = int(digits[-1]) // 25
        return f"{source_tag}::blk_{bucket}"
    return f"{source_tag}::{stem}"


def _read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.is_file():
        return []
    out: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            continue
        if bw <= 0 or bh <= 0:
            continue
        x1 = max(0.0, xc - bw / 2.0)
        y1 = max(0.0, yc - bh / 2.0)
        x2 = min(1.0, xc + bw / 2.0)
        y2 = min(1.0, yc + bh / 2.0)
        nw, nh = x2 - x1, y2 - y1
        if nw <= 1e-4 or nh <= 1e-4:
            continue
        out.append((cls_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh))
    return out


def _write_yolo_labels(label_path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w", encoding="utf-8") as f:
        for cid, xc, yc, bw, bh in rows:
            f.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")


def _parse_yaml_names(cfg: dict) -> dict[int, str]:
    raw = cfg.get("names", {})
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {}


def _resolve_split_dirs(yaml_path: Path, cfg: dict) -> list[tuple[str, Path, Path]]:
    base = Path(cfg.get("path", yaml_path.parent))
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    pairs: list[tuple[str, Path, Path]] = []
    for split_key in ("train", "val", "test"):
        rel = cfg.get(split_key)
        if not rel:
            continue
        img_dir = Path(rel)
        if not img_dir.is_absolute():
            img_dir = (base / img_dir).resolve()
        if not img_dir.is_dir():
            continue
        # Standard YOLO label directory resolution: images -> labels
        lbl_dir = Path(str(img_dir).replace("\\images", "\\labels").replace("/images", "/labels"))
        if not lbl_dir.is_dir():
            lbl_dir = img_dir.parent / "labels"
        pairs.append((split_key, img_dir, lbl_dir))
    return pairs


def _generate_closeup_crop(
    img: np.ndarray,
    boxes_4g: list[tuple[int, float, float, float, float]],
    rng: random.Random,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]] | None:
    """
    Creates a realistic close-up / scale-augmented crop centered on one sign so the sign
    occupies 25%–80% of the resulting image. Fixes close-up photo domain gap without flipping!
    """
    if not boxes_4g:
        return None
    h, w = img.shape[:2]
    target = rng.choice(boxes_4g)
    _, xc, yc, bw, bh = target
    tx1, ty1 = (xc - bw / 2.0) * w, (yc - bh / 2.0) * h
    tx2, ty2 = (xc + bw / 2.0) * w, (yc + bh / 2.0) * h
    sign_side = max(tx2 - tx1, ty2 - ty1)
    if sign_side < 18:
        return None

    # Desired sign-to-crop ratio in [0.25, 0.78]
    target_ratio = rng.uniform(0.25, 0.78)
    crop_side = int(round(sign_side / target_ratio))
    crop_w = max(96, min(w, int(crop_side * rng.uniform(0.85, 1.35))))
    crop_h = max(96, min(h, int(crop_side * rng.uniform(0.80, 1.20))))

    cx = (tx1 + tx2) / 2.0 + rng.uniform(-0.18, 0.18) * crop_w
    cy = (ty1 + ty2) / 2.0 + rng.uniform(-0.18, 0.18) * crop_h
    x0 = int(max(0, min(w - crop_w, cx - crop_w / 2.0)))
    y0 = int(max(0, min(h - crop_h, cy - crop_h / 2.0)))
    x1, y1 = x0 + crop_w, y0 + crop_h
    if x1 - x0 < 64 or y1 - y0 < 64:
        return None

    cropped = img[y0:y1, x0:x1]
    cw, ch = float(x1 - x0), float(y1 - y0)
    new_boxes: list[tuple[int, float, float, float, float]] = []
    for sg_id, bxc, byc, bbw, bbh in boxes_4g:
        bx1, by1 = (bxc - bbw / 2.0) * w, (byc - bbh / 2.0) * h
        bx2, by2 = (bxc + bbw / 2.0) * w, (byc + bbh / 2.0) * h
        orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        ix1, iy1 = max(float(x0), bx1), max(float(y0), by1)
        ix2, iy2 = min(float(x1), bx2), min(float(y1), by2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        vis = ((ix2 - ix1) * (iy2 - iy1)) / orig_area
        if vis < 0.45:
            continue
        nxc = ((ix1 + ix2) / 2.0 - x0) / cw
        nyc = ((iy1 + iy2) / 2.0 - y0) / ch
        nbw = (ix2 - ix1) / cw
        nbh = (iy2 - iy1) / ch
        if nbw > 0.02 and nbh > 0.02:
            new_boxes.append((sg_id, nxc, nyc, nbw, nbh))

    if not new_boxes:
        return None
    return cropped, new_boxes


def _export_roi_crops(
    img: np.ndarray,
    raw_boxes: list[tuple[int, float, float, float, float]],
    names_map: dict[int, str],
    roi_root: Path,
    split: str,
    stem: str,
    min_px: int = 20,
) -> int:
    """Exports tight padded real sign ROIs by canonical QCVN code for Stage-2 CNN training."""
    h, w = img.shape[:2]
    saved = 0
    for idx, (cid, xc, yc, bw, bh) in enumerate(raw_boxes):
        raw_label = names_map.get(cid, "")
        meta = resolve_yolo_label(raw_label)
        if meta is None:
            continue
        code = meta["code"]
        px_w, px_h = bw * w, bh * h
        if min(px_w, px_h) < min_px:
            continue
        pad_x, pad_y = px_w * 0.08, px_h * 0.08
        x1 = int(max(0, round(xc * w - px_w / 2.0 - pad_x)))
        y1 = int(max(0, round(yc * h - px_h / 2.0 - pad_y)))
        x2 = int(min(w, round(xc * w + px_w / 2.0 + pad_x)))
        y2 = int(min(h, round(yc * h + px_h / 2.0 + pad_y)))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = img[y1:y2, x1:x2]
        out_dir = roi_root / split / code
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{stem}_r{idx}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified 4-Supergroup YOLO dataset + real CNN ROIs")
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="Danh sách tệp data.yaml nguồn (ví dụ: preprocessing_output/data.yaml preprocessing_output/data_82.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "preprocessing_output" / "yolo_4group"),
        help="Thư mục đầu ra cho dataset YOLO 4 siêu nhóm",
    )
    parser.add_argument(
        "--cnn-roi-dir",
        type=str,
        default=str(PROJECT_ROOT / "preprocessing_output" / "cnn_rois"),
        help="Thư mục xuất ROI ảnh thật theo mã QCVN cho Tầng 2 CNN",
    )
    parser.add_argument(
        "--hard-negatives-dir",
        type=str,
        default="",
        help="Thư mục chứa ảnh nền không có biển báo (biển quảng cáo, đường phố, infographic) để giảm FP",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Tỷ lệ tập val theo nhóm clip (mặc định 0.15)")
    parser.add_argument("--closeup-ratio", type=float, default=0.25, help="Tỷ lệ sinh ảnh cận cảnh trên tập train")
    parser.add_argument("--phash-thresh", type=int, default=5, help="Ngưỡng Hamming pHash loại ảnh trùng (0 để tắt)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-cnn-rois", action="store_true", help="Không xuất ROI cho Tầng 2 CNN")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    roi_dir = Path(args.cnn_roi_dir)
    if not args.no_cnn_rois:
        if roi_dir.exists():
            shutil.rmtree(roi_dir)
        (roi_dir / "train").mkdir(parents=True, exist_ok=True)
        (roi_dir / "val").mkdir(parents=True, exist_ok=True)

    # 1. Gather all images across all source datasets & map labels -> 4 supergroups
    grouped_samples: dict[str, list[dict]] = defaultdict(list)
    unmapped_labels: Counter[str] = Counter()
    sg_counts: Counter[int] = Counter()

    for src_idx, src_str in enumerate(args.sources):
        yaml_path = Path(src_str).resolve()
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy data.yaml: {yaml_path}")
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names_map = _parse_yaml_names(cfg)
        source_tag = f"src{src_idx}_{yaml_path.stem}"

        # Precompute class_id -> supergroup_id mapping for this source
        cid_to_sg: dict[int, int] = {}
        for cid, lbl in names_map.items():
            mapped = label_to_supergroup(lbl)
            if mapped is not None:
                cid_to_sg[cid] = mapped[0]
            else:
                unmapped_labels[lbl] += 1

        split_dirs = _resolve_split_dirs(yaml_path, cfg)
        for split_key, img_dir, lbl_dir in split_dirs:
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                raw_boxes = _read_yolo_labels(lbl_path)
                mapped_boxes: list[tuple[int, float, float, float, float]] = []
                for cid, xc, yc, bw, bh in raw_boxes:
                    sg_id = cid_to_sg.get(cid)
                    if sg_id is not None:
                        mapped_boxes.append((sg_id, xc, yc, bw, bh))
                        sg_counts[sg_id] += 1
                gkey = _group_key_from_stem(source_tag, img_path.stem)
                grouped_samples[gkey].append({
                    "img_path": img_path,
                    "raw_boxes": raw_boxes,
                    "boxes_4g": mapped_boxes,
                    "names_map": names_map,
                    "source_tag": source_tag,
                    "orig_split": split_key,
                })

    # 2. Anti-leakage group-level train/val split
    group_keys = list(grouped_samples.keys())
    rng.shuffle(group_keys)
    total_imgs = sum(len(v) for v in grouped_samples.values())
    target_val = max(1, int(total_imgs * args.val_ratio))

    val_samples: list[dict] = []
    train_samples: list[dict] = []
    for gk in group_keys:
        if len(val_samples) < target_val:
            val_samples.extend(grouped_samples[gk])
        else:
            train_samples.extend(grouped_samples[gk])

    print(f"[INFO] Tổng hợp {total_imgs} ảnh từ {len(args.sources)} nguồn ({len(group_keys)} nhóm clip).")
    print(f"[INFO] Chia theo nhóm chống rò rỉ: TRAIN={len(train_samples)} · VAL={len(val_samples)}")
    for sg_id, sg_key in SUPERGROUP_ID_TO_KEY.items():
        print(f"       Nhóm {sg_id} ({sg_key:11s}): {sg_counts[sg_id]} boxes")
    if unmapped_labels:
        print(f"[INFO] Bỏ qua {len(unmapped_labels)} nhãn không phải biển báo: {list(unmapped_labels.keys())[:10]}")

    # 3. Write train (with pHash dedup + close-up scale crops) and val
    stats = Counter()
    seen_hashes: list[np.ndarray] = []

    for split_name, samples in (("train", train_samples), ("val", val_samples)):
        for idx, item in enumerate(samples):
            img = cv2.imread(str(item["img_path"]))
            if img is None:
                continue

            if split_name == "train" and args.phash_thresh > 0:
                h_vec = _phash(img)
                if any(int(np.count_nonzero(h_vec != prev)) <= args.phash_thresh for prev in seen_hashes):
                    stats["dedup_dropped"] += 1
                    continue
                seen_hashes.append(h_vec)

            stem = f"{item['source_tag']}_{idx:06d}_{item['img_path'].stem}"
            dst_img = out_dir / "images" / split_name / f"{stem}.jpg"
            dst_lbl = out_dir / "labels" / split_name / f"{stem}.txt"
            cv2.imwrite(str(dst_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            _write_yolo_labels(dst_lbl, item["boxes_4g"])
            stats[f"{split_name}_images"] += 1

            if not args.no_cnn_rois and item["raw_boxes"]:
                stats[f"{split_name}_rois"] += _export_roi_crops(
                    img, item["raw_boxes"], item["names_map"], roi_dir, split_name, stem
                )

            # Generate close-up scale-augmented crop for train only
            if split_name == "train" and item["boxes_4g"] and rng.random() < args.closeup_ratio:
                cu = _generate_closeup_crop(img, item["boxes_4g"], rng)
                if cu is not None:
                    cu_img, cu_boxes = cu
                    cu_stem = f"{stem}_closeup"
                    cv2.imwrite(
                        str(out_dir / "images" / "train" / f"{cu_stem}.jpg"),
                        cu_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    _write_yolo_labels(out_dir / "labels" / "train" / f"{cu_stem}.txt", cu_boxes)
                    stats["train_closeups"] += 1

    # 4. Optional Hard Negatives (empty labels -> crush false positives on billboards/lights/infographics)
    if args.hard_negatives_dir:
        hn_dir = Path(args.hard_negatives_dir)
        if hn_dir.is_dir():
            for idx, hn_path in enumerate(sorted(hn_dir.rglob("*"))):
                if hn_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                img = cv2.imread(str(hn_path))
                if img is None:
                    continue
                hn_stem = f"hardneg_{idx:05d}_{hn_path.stem}"
                cv2.imwrite(str(out_dir / "images" / "train" / f"{hn_stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                _write_yolo_labels(out_dir / "labels" / "train" / f"{hn_stem}.txt", [])
                stats["hard_negatives"] += 1
        else:
            print(f"[WARN] Không tìm thấy thư mục hard negatives: {hn_dir}")

    # 5. Write data_4group.yaml
    yaml_out = out_dir.parent / "data_4group.yaml"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 4,
        "names": {k: v for k, v in SUPERGROUP_ID_TO_KEY.items()},
    }
    yaml_out.write_text(yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print("\n========== HOÀN TẤT DATASET YOLO 4 SIÊU NHÓM ==========")
    for k, v in sorted(stats.items()):
        print(f"  {k:20s}: {v}")
    print(f"  YAML cấu hình       : {yaml_out}")
    if not args.no_cnn_rois:
        print(f"  ROI thật cho CNN    : {roi_dir}")


if __name__ == "__main__":
    main()
