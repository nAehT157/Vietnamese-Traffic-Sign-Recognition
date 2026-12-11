"""
Huấn luyện Tầng 2 — CNN phân loại chi tiết (ConvNeXt-Tiny / EfficientNet-B0 / MobileNetV3-Large)
với Cosine/ArcFace Margin Head cho hệ thống 2 giai đoạn (YOLO 4 siêu nhóm -> CNN).

Đặc điểm chuẩn cho biển báo giao thông:
  - TUYỆT ĐỐI KHÔNG dùng RandomHorizontalFlip (bảo toàn hướng rẽ trái/phải và chữ số tốc độ).
  - WeightedRandomSampler cân bằng xác suất lấy mẫu giữa lớp hiếm và lớp phổ biến.
  - Cosine/ArcFace Margin + Label Smoothing giúp tách rõ các cặp biển rất giống nhau
    (P.123a/b, P.124c/d/e/f, P.127-40/50/60/80, P.130/P.131a, W.201a/b...).
  - Tự động lưu checkpoint tự chứa tại `backend/models/best_cnn.pt` + `backend/models/cnn_metrics.json`.

Ví dụ chạy (GPU / Kaggle):
    python scripts/train_cnn_classifier.py --data preprocessing_output/cnn_qcvn257 --arch convnext_tiny --epochs 35 --batch 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.cnn_classifier import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_CNN_ARCHS,
    TrafficSignCosineCNN,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SignROIDataset(Dataset):
    """Folder-based traffic sign ROI dataset with traffic-sign-safe online augmentations (NO flip)."""

    def __init__(self, split_dir: Path, class_to_idx: dict[str, int], img_size: int = 224, train: bool = True):
        self.img_size = img_size
        self.train = train
        self.samples: list[tuple[Path, int, bool]] = []
        for cls_name, cls_idx in sorted(class_to_idx.items(), key=lambda kv: kv[1]):
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                is_real = "_r" in p.stem and not p.stem.startswith("syn_")
                self.samples.append((p, cls_idx, is_real))

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_safe(self, bgr: np.ndarray) -> np.ndarray:
        """Traffic-sign-safe online augmentation: slight rotation, crop jitter, color jitter. NEVER flips!"""
        h, w = bgr.shape[:2]
        # Mild rotation (±10°) + scale jitter
        if np.random.rand() < 0.60:
            angle = float(np.random.uniform(-10.0, 10.0))
            scale = float(np.random.uniform(0.90, 1.08))
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            bgr = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Conservative brightness/contrast/saturation jitter
        if np.random.rand() < 0.70:
            alpha = float(np.random.uniform(0.80, 1.22))
            beta = float(np.random.uniform(-18.0, 18.0))
            bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Occasional mild Gaussian blur
        if np.random.rand() < 0.20:
            bgr = cv2.GaussianBlur(bgr, (3, 3), 0)

        return bgr

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, bool]:
        path, label, is_real = self.samples[idx]
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        if self.train:
            bgr = self._augment_safe(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))))
        return tensor, label, is_real


@torch.no_grad()
def evaluate(
    model: TrafficSignCosineCNN,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total = top1 = top5 = 0
    real_total = real_top1 = 0

    for x, y, is_real in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, _ = model(x, labels=None)
        k = min(5, logits.shape[1])
        preds = torch.topk(logits, k=k, dim=1).indices
        correct_1 = preds[:, 0].eq(y)
        correct_5 = preds.eq(y.view(-1, 1)).any(dim=1)

        total += int(y.size(0))
        top1 += int(correct_1.sum().item())
        top5 += int(correct_5.sum().item())

        real_mask = torch.as_tensor(is_real, dtype=torch.bool, device=device)
        if real_mask.any():
            real_total += int(real_mask.sum().item())
            real_top1 += int((correct_1 & real_mask).sum().item())

    return {
        "val_top1": round(top1 / max(1, total), 4),
        "val_top5": round(top5 / max(1, total), 4),
        "real_val_samples": real_total,
        "real_val_top1": round(real_top1 / max(1, real_total), 4) if real_total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 Cosine/ArcFace CNN Classifier (NO horizontal flip)")
    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "preprocessing_output" / "cnn_qcvn257"),
        help="Thư mục tập train/val (xuất từ scripts/prepare_cnn_dataset.py)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="convnext_tiny",
        choices=list(SUPPORTED_CNN_ARCHS),
        help="Kiến trúc CNN backbone (mặc định convnext_tiny)",
    )
    parser.add_argument("--epochs", type=int, default=35, help="Số epoch huấn luyện")
    parser.add_argument("--batch", type=int, default=64, help="Batch size (GPU 4GB nên dùng 32)")
    parser.add_argument("--img-size", type=int, default=224, help="Kích thước ảnh đầu vào (mặc định 224)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--scale", type=float, default=24.0, help="Cosine logit temperature scale")
    parser.add_argument("--margin", type=float, default=0.20, help="ArcFace angular margin (rad)")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số ImageNet pretrained")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "best_cnn.pt"),
        help="Đường dẫn lưu checkpoint tốt nhất",
    )
    args = parser.parse_args()

    data_root = Path(args.data)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy {train_dir} và {val_dir}.\n"
            "Hãy chạy `python scripts/prepare_cnn_dataset.py` trước."
        )

    class_names = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    if not class_names:
        raise ValueError(f"Không tìm thấy thư mục lớp nào trong {train_dir}")
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_ds = SignROIDataset(train_dir, class_to_idx, img_size=args.img_size, train=True)
    val_ds = SignROIDataset(val_dir, class_to_idx, img_size=args.img_size, train=False)
    print(f"[INFO] CNN Tầng 2 ({args.arch}) | {len(class_names)} lớp | train={len(train_ds)} | val={len(val_ds)}")

    # Class-balanced sampler (with mild 1.5x boost for real street ROIs over synthetic samples)
    cls_counts = Counter(lbl for _, lbl, _ in train_ds.samples)
    sample_weights = [
        (1.5 if is_real else 1.0) / float(max(1, cls_counts[lbl]))
        for _, lbl, is_real in train_ds.samples
    ]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = TrafficSignCosineCNN(
        arch=args.arch,
        num_classes=len(class_names),
        embedding_dim=args.embedding_dim,
        dropout=0.2,
        scale=args.scale,
        margin=args.margin,
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        steps = 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(x, labels=y)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        # Prioritize real ROI top-1 when real validation crops are present
        score = (
            0.70 * metrics["real_val_top1"] + 0.30 * metrics["val_top1"]
            if metrics["real_val_samples"] >= 20
            else metrics["val_top1"]
        )
        dt = time.perf_counter() - t0
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] loss={loss_sum / max(1, steps):.4f} "
            f"| val_top1={metrics['val_top1']:.4f} | val_top5={metrics['val_top5']:.4f} "
            f"| real_top1={metrics['real_val_top1']:.4f} ({metrics['real_val_samples']}) | {dt:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_metrics = dict(metrics)
            payload = {
                "checkpoint_type": "vn_tsr_cnn",
                "arch": args.arch,
                "class_names": class_names,
                "embedding_dim": args.embedding_dim,
                "img_size": args.img_size,
                "scale": args.scale,
                "margin": args.margin,
                "epoch": epoch,
                "metrics": best_metrics,
                "state_dict": model.state_dict(),
            }
            torch.save(payload, str(out_path))

    summary = {
        "stage": "stage2_cnn_classifier",
        "arch": args.arch,
        "num_classes": len(class_names),
        "img_size": args.img_size,
        "embedding_dim": args.embedding_dim,
        "arcface_margin": args.margin,
        "fliplr": 0.0,
        "epochs": args.epochs,
        "checkpoint": str(out_path),
        **best_metrics,
    }
    metrics_file = out_path.parent / "cnn_metrics.json"
    metrics_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SUCCESS] Đã lưu mô hình CNN Tầng 2 tốt nhất tại: {out_path}")
    print(f"[SUCCESS] Đã lưu kết quả đánh giá tại: {metrics_file}")


if __name__ == "__main__":
    main()
