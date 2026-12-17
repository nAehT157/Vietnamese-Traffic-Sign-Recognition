"""
Fine-tune classifier QCVN mở rộng (345 biển + background = 346 lớp).

Mặc định an toàn cho lần build/train tiếp theo:
  - auto_augment=None (không bật RandAugment/Solarize/Rotate)
  - scale=0.1 (không cắt mất 50% mặt biển như scale=0.5 của v7)
  - fraction=1.0 (dùng toàn bộ ảnh thật, không bỏ nửa dữ liệu)
  - epochs=16 (có thể ghi đè qua CLI)
  - fliplr=0.0, flipud=0.0, erasing=0.0 để bảo toàn hướng mũi tên/chữ số

Script chỉ ghi vào runs/<run_name> và
preprocessing_output/cls_runs/<run_name>_metrics.json; không ghi đè
backend/models/best_cls257.pt. Không chạy train trong lượt sửa này.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"
PRETRAINED = PROJECT / "backend" / "models" / "best_cls257.pt"
METRICS_DIR = PROJECT / "preprocessing_output" / "cls_runs"
FROZEN_DATASET_ROOTS = (
    PROJECT / "preprocessing_output" / "qcvn257_cls_v9",
    PROJECT / "preprocessing_output" / "clean_det_v3",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_frozen_dataset_cache_guard() -> None:
    """Prevent Ultralytics from writing train.cache/val.cache into frozen V3 trees.

    ClassificationDataset.verify_images() writes <root>.cache next to the split
    directory (e.g. qcvn257_cls_v9/train.cache, qcvn257_cls_v9/val.cache) via
    ultralytics.data.dataset.save_dataset_cache_file. DATA FREEZE V3 forbids any
    write inside the frozen dataset trees, so cache writes targeting those roots
    are skipped while in-memory scanning continues normally.
    """
    try:
        import ultralytics.data.dataset as _ul_dataset
    except Exception:
        return
    if getattr(_ul_dataset, "_vn_tsr_frozen_cls_cache_guard", False):
        return
    _orig_save = _ul_dataset.save_dataset_cache_file
    _frozen_roots = tuple(p.resolve() for p in FROZEN_DATASET_ROOTS)

    def _safe_save_cache(prefix, path, x, version):
        try:
            target = Path(path).resolve()
            if any(target == root or root in target.parents for root in _frozen_roots):
                # Match Ultralytics in-place contract without writing to disk.
                x["version"] = version
                return None
        except Exception:
            pass
        return _orig_save(prefix, path, x, version)

    _ul_dataset.save_dataset_cache_file = _safe_save_cache
    _ul_dataset._vn_tsr_frozen_cls_cache_guard = True


def _inherits_old_checkpoint(raw: str, model_path: Path) -> bool:
    """True if init_weights points at backend/models/best_cls257.pt (leaky v7)."""
    raw_norm = str(raw or "").strip().lower().replace("\\", "/")
    if raw_norm in ("best_cls257.pt", "backend/models/best_cls257.pt"):
        return True
    try:
        return model_path.resolve() == PRETRAINED.resolve()
    except Exception:
        return False


def _normalize_auto_augment(value):
    """CLI 'none' / '' / 'null' -> None; other strings pass through."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in ("", "none", "null"):
        return None
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune classifier QCVN257 (không deploy)")
    parser.add_argument("--run-name", default=None, help="Tên run riêng; mặc định timestamp")
    parser.add_argument("--device", default="0", help="Thiết bị train: 0, cpu, …")
    parser.add_argument("--epochs", type=int, default=16, help="Số epoch")
    parser.add_argument("--patience", type=int, default=6, help="Patience early stopping")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (mặc định 32)")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Learning rate ban đầu (mặc định 0.0005)")
    parser.add_argument("--seed", type=int, default=0, help="Seed (mặc định 0)")
    parser.add_argument("--cache", action="store_true", default=False, help="Bật cache RAM của Ultralytics (mặc định False)")
    parser.add_argument("--workers", type=int, default=0, help="Số DataLoader workers")
    parser.add_argument("--fraction", type=float, default=1.0, help="Tỷ lệ dữ liệu train (mặc định 1.0)")
    parser.add_argument("--scale", type=float, default=0.1, help="Ultralytics scale augmentation (mặc định 0.1)")
    parser.add_argument(
        "--auto-augment",
        type=_normalize_auto_augment,
        default=None,
        help="auto_augment của Ultralytics; none/''/mặc định -> None (tắt RandAugment/Solarize/Rotate)",
    )
    parser.add_argument(
        "--init-weights",
        default=None,
        help="Trọng số khởi tạo (vd yolo11s-cls.pt); mặc định best_cls257.pt nếu bỏ trống",
    )
    parser.add_argument("--data", default=str(DATA), help="Thư mục dataset classifier đã build")
    parser.add_argument("--metrics-dir", default=str(METRICS_DIR), help="Thư mục ghi metrics theo run_name")
    return parser


def _split_counts(split_dir: Path) -> dict[str, int]:
    counts = {
        "total": 0,
        "real": 0,
        "degraded": 0,
        "real_total": 0,
        "synthetic": 0,
        "background": 0,
        "other": 0,
        "classes": 0,
    }
    if not split_dir.is_dir():
        return counts
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        counts["classes"] += 1
        is_background = class_dir.name.lower() == "background"
        for path in class_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                continue
            counts["total"] += 1
            stem = path.stem
            if is_background or stem.startswith("bg_"):
                counts["background"] += 1
                continue
            match = re.search(r"_([rds])\d+$", stem)
            kind = match.group(1) if match else ""
            if kind == "r":
                counts["real"] += 1
            elif kind == "d":
                counts["degraded"] += 1
            elif kind == "s":
                counts["synthetic"] += 1
            else:
                counts["other"] += 1
        counts["real_total"] = counts["real"] + counts["degraded"]
    return counts


def dataset_stats(data_dir: Path) -> dict:
    return {
        "dataset_dir": str(data_dir),
        "train": _split_counts(data_dir / "train"),
        "val": _split_counts(data_dir / "val"),
        "notes": "real = crop thật _r; degraded = biến thể _d của crop thật; real_total = real + degraded; synthetic = ảnh tổng hợp _s; background = lớp background.",
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_name = args.run_name or f"vn_qcvn257_cls_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)

    model_path = Path(args.init_weights) if args.init_weights else PRETRAINED
    if not model_path.is_absolute():
        cand = PROJECT / model_path
        if cand.is_file():
            model_path = cand
        else:
            model_path = Path(args.init_weights)
    if not model_path.is_file():
        raise FileNotFoundError(f"Thiếu classifier khởi tạo {model_path}")
    data_dir = Path(args.data)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Thiếu thư mục dataset classifier {data_dir}")

    import torch
    import ultralytics
    from ultralytics import YOLO

    _install_frozen_dataset_cache_guard()
    t0 = time.perf_counter()
    model = YOLO(str(model_path))
    model.train(
        data=str(data_dir),
        imgsz=224,
        epochs=args.epochs,
        batch=args.batch,
        optimizer="AdamW",
        lr0=args.lr0,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        fraction=args.fraction,
        scale=args.scale,
        auto_augment=_normalize_auto_augment(args.auto_augment),
        amp=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        cos_lr=True,
        plots=True,
        seed=args.seed,
        cache=bool(args.cache),
        project=str(PROJECT / "runs"),
        name=run_name,
        exist_ok=False,
    )
    train_elapsed_s = round(time.perf_counter() - t0, 2)
    best_path = PROJECT / "runs" / run_name / "weights" / "best.pt"
    results_csv = best_path.parents[1] / "results.csv"
    top1 = top5 = None
    best_epoch = best_top1 = best_top5 = best_val_loss = None
    if results_csv.exists():
        rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
        if rows:
            top1 = round(float(rows[-1]["metrics/accuracy_top1"]), 4)
            top5 = round(float(rows[-1]["metrics/accuracy_top5"]), 4)
            # Ultralytics ClassifyMetrics.fitness = (top1 + top5) / 2 and save_model()
            # writes best.pt whenever best_fitness == fitness (ties overwrite later).
            best_row = None
            best_fitness = None
            for row in rows:
                fit = (float(row["metrics/accuracy_top1"]) + float(row["metrics/accuracy_top5"])) / 2.0
                if best_fitness is None or fit >= best_fitness:
                    best_fitness = fit
                    best_row = row
            # results.csv rounds to 5 decimals; confirm the epoch from best.pt metrics.
            if best_path.is_file():
                try:
                    ckpt = torch.load(str(best_path), map_location="cpu", weights_only=False)
                    tm = ckpt.get("train_metrics") or {}
                    if "metrics/accuracy_top1" in tm and "metrics/accuracy_top5" in tm:
                        ck_t1 = round(float(tm["metrics/accuracy_top1"]), 4)
                        ck_t5 = round(float(tm["metrics/accuracy_top5"]), 4)
                        ck_vl = round(float(tm.get("val/loss", -1.0)), 4)
                        matched = [
                            r for r in rows
                            if round(float(r["metrics/accuracy_top1"]), 4) == ck_t1
                            and round(float(r["metrics/accuracy_top5"]), 4) == ck_t5
                            and abs(round(float(r.get("val/loss", -1.0)), 4) - ck_vl) < 1e-9
                        ]
                        if matched:
                            best_row = matched[-1]
                except Exception:
                    pass
            if best_row is not None:
                best_epoch = int(float(best_row["epoch"]))
                best_top1 = round(float(best_row["metrics/accuracy_top1"]), 4)
                best_top5 = round(float(best_row["metrics/accuracy_top5"]), 4)
                if "val/loss" in best_row and str(best_row["val/loss"]).strip() != "":
                    best_val_loss = round(float(best_row["val/loss"]), 4)

    inherits_overlap = _inherits_old_checkpoint(str(args.init_weights or ""), model_path)
    stats = dataset_stats(data_dir)
    result = {
        "run_name": run_name,
        "top1": top1,
        "top5": top5,
        "best_epoch": best_epoch,
        "best_top1": best_top1,
        "best_top5": best_top5,
        "best_val_loss": best_val_loss,
        "best_checkpoint_sha256": _sha256(best_path) if best_path.is_file() else None,
        "inherits_official82_overlap": inherits_overlap,
        "train_elapsed_s": train_elapsed_s,
        "classes": stats["train"]["classes"],
        "best": str(best_path),
        "base": str(model_path),
        "init_weights": str(model_path),
        "init_weights_sha256": _sha256(model_path),
        "data": str(data_dir),
        "ultralytics_version": getattr(ultralytics, "__version__", None),
        "torch_version": getattr(torch, "__version__", None),
        "dataset_stats": stats,
        "auto_augment": _normalize_auto_augment(args.auto_augment),
        "scale": args.scale,
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "lr0": args.lr0,
        "seed": args.seed,
        "cache": bool(args.cache),
        "workers": args.workers,
        "fraction": args.fraction,
        "deployed": False,
        "note": "Fine-tune classifier QCVN257; top1/top5 là epoch cuối, best_* là epoch tốt nhất theo fitness=(top1+top5)/2. Không ghi backend/models.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{run_name}_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Wrote {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
