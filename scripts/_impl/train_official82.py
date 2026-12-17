"""
Fine-tune YOLOv8s trên bộ dữ liệu 82 lớp, an toàn cho GPU 4 GB.

Bắt buộc tắt lật ảnh / erasing để bảo toàn hướng mũi tên và chữ số.
Thử imgsz 768 batch 4 trước; nếu OOM tự hạ về 640 batch 8.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "clean_det_v2" / "data.yaml"
if not DATA.exists():
    DATA = PROJECT / "preprocessing_output" / "data_official82_clean_ext_verified.yaml"
if not DATA.exists():
    DATA = PROJECT / "preprocessing_output" / "data_official82_clean_ext.yaml"
BEST_CHECKPOINT = PROJECT / "backend" / "models" / "best.pt"
DEFAULT_INIT_WEIGHTS = "yolov8s.pt"
FIX05_DIR = PROJECT / "preprocessing_output" / "fix_05_clean_retrain_ab"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_init_weights(raw: str) -> tuple[str, Path | None, bool, str]:
    raw = str(raw or DEFAULT_INIT_WEIGHTS).strip() or DEFAULT_INIT_WEIGHTS
    path = Path(raw)
    if not path.is_absolute():
        candidate = PROJECT / path
        if candidate.is_file():
            path = candidate
    exists = path.is_file()
    resolved_path = path.resolve() if exists else None
    inherits_overlap = bool(
        raw.lower() in ("best.pt", "backend/models/best.pt")
        or (resolved_path is not None and resolved_path == BEST_CHECKPOINT.resolve())
    )
    warning = ""
    if inherits_overlap:
        warning = (
            "CẢNH BÁO: khởi tạo từ best.pt sẽ kế thừa overlap dữ liệu "
            "(official82/val 539/685 và official82/test 440/581 trùng SHA256 với external_train). "
            "Dùng yolov8s.pt cho lần train sạch trên holdout độc lập."
        )
    return (str(resolved_path) if resolved_path is not None else raw), resolved_path, inherits_overlap, warning


def _install_frozen_dataset_cache_guard() -> None:
    """Prevent Ultralytics from writing labels.cache inside frozen clean_det_v3.

    YOLO's dataset scan normally writes <split>/labels.cache next to labels/.
    DATA FREEZE V3 forbids any write inside preprocessing_output/clean_det_v3/,
    so cache writes targeting that tree are skipped (labels are still scanned
    and used normally in memory).
    """
    try:
        import ultralytics.data.dataset as _ul_dataset
    except Exception:
        return
    if getattr(_ul_dataset, "_vn_tsr_frozen_cache_guard", False):
        return
    _orig_save = _ul_dataset.save_dataset_cache_file
    _frozen_root = (PROJECT / "preprocessing_output" / "clean_det_v3").resolve()

    def _safe_save_cache(prefix, path, x, version):
        try:
            target = Path(path).resolve()
            if target == _frozen_root or _frozen_root in target.parents:
                # Match Ultralytics in-place contract without writing to disk.
                x["version"] = version
                return None
        except Exception:
            pass
        return _orig_save(prefix, path, x, version)

    _ul_dataset.save_dataset_cache_file = _safe_save_cache
    _ul_dataset._vn_tsr_frozen_cache_guard = True


def _train_once(
    imgsz: int, batch: int, run_name: str, device: str, epochs: int, init_weights: str,
    data_yaml: Path | None = None, workers: int = 2,
    *, mosaic: float = 0.3, close_mosaic: int = 12, patience: int = 15,
    hsv_h: float = 0.015, hsv_s: float = 0.6, hsv_v: float = 0.4,
    degrees: float = 5.0, translate: float = 0.1, scale: float = 0.5,
    seed: int = 0, resume: str = "",
):
    _install_frozen_dataset_cache_guard()
    from ultralytics import YOLO

    data_yaml = Path(data_yaml) if data_yaml is not None else DATA
    resume_raw = str(resume or "").strip()
    if resume_raw:
        resume_path = Path(resume_raw)
        if not resume_path.is_absolute():
            resume_path = PROJECT / resume_path
        if not resume_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {resume_path}")
        model = YOLO(str(resume_path))
        model.train(
            resume=True,
            fliplr=0.0,
            flipud=0.0,
            erasing=0.0,
            mixup=0.0,
            copy_paste=0.0,
            amp=True,
            cos_lr=True,
            plots=True,
        )
        return model
    model = YOLO(init_weights)
    model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        patience=patience,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        degrees=degrees,
        translate=translate,
        scale=scale,
        seed=seed,
        device=device,
        workers=workers,
        cache=False,
        amp=True,
        pretrained=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        mixup=0.0,
        copy_paste=0.0,
        cos_lr=True,
        plots=True,
        project=str(PROJECT / "runs"),
        name=run_name,
        exist_ok=False,
    )
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO official82 (không deploy)")
    parser.add_argument("--run-name", default=None, help="Tên run riêng; mặc định timestamp")
    parser.add_argument("--device", default="0", help="Thiết bị train: 0, cpu, …")
    parser.add_argument("--epochs", type=int, default=70, help="Số epoch")
    parser.add_argument(
        "--init-weights",
        default=DEFAULT_INIT_WEIGHTS,
        help="Trọng số khởi tạo (mặc định yolov8s.pt; nếu chọn best.pt sẽ cảnh báo kế thừa overlap)",
    )
    parser.add_argument(
        "--data",
        default=str(DATA),
        help="YAML dataset detector (mặc định clean_det_v2/data.yaml nếu có)",
    )
    parser.add_argument("--workers", type=int, default=2, help="Số DataLoader workers")
    parser.add_argument("--imgsz", type=int, default=0, help="0 = auto thử 768/4 rồi 640/8")
    parser.add_argument("--batch", type=int, default=0, help="0 = auto theo imgsz")
    parser.add_argument("--mosaic", type=float, default=0.3, help="Mosaic augmentation (mặc định 0.3; v3 dùng 0.85)")
    parser.add_argument("--close-mosaic", type=int, default=12, help="Đóng mosaic ở N epoch cuối (mặc định 12)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (mặc định 15; v3 dùng 20)")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV-H augmentation (mặc định 0.015)")
    parser.add_argument("--hsv-s", type=float, default=0.6, help="HSV-S augmentation (mặc định 0.6)")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV-V augmentation (mặc định 0.4)")
    parser.add_argument("--degrees", type=float, default=5.0, help="Xoay ảnh tối đa độ (mặc định 5.0)")
    parser.add_argument("--translate", type=float, default=0.1, help="Dịch ảnh (mặc định 0.1)")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation (mặc định 0.5)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (mặc định 0)")
    parser.add_argument("--resume", default="", help="Đường dẫn checkpoint last.pt để nối tiếp nếu gián đoạn")
    parser.add_argument("--summary-out", default="", help="Đường dẫn ghi summary tùy chọn (không ghi đè fix_05 khi được truyền)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    init_weights, init_path, inherits_overlap, init_warning = _resolve_init_weights(args.init_weights)
    if init_warning:
        print(f"[WARN] {init_warning}", flush=True)
    run_name = args.run_name or f"vn_traffic_yolov8s_official82_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"[INFO] Run directory name: {run_name}", flush=True)
    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Thiếu YAML dataset detector: {data_yaml}")

    train_extra = dict(
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        patience=args.patience,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        seed=args.seed,
        resume=args.resume,
    )
    import time as _time
    _train_t0 = _time.time()
    if args.imgsz > 0:
        batch = args.batch if args.batch > 0 else (4 if args.imgsz >= 768 else 8)
        model = _train_once(
            args.imgsz, batch, run_name, args.device, args.epochs, init_weights, data_yaml, args.workers,
            **train_extra,
        )
        used = {"imgsz": args.imgsz, "batch": batch}
    else:
        try:
            model = _train_once(
                768, 4, run_name, args.device, args.epochs, init_weights, data_yaml, args.workers,
                **train_extra,
            )
            used = {"imgsz": 768, "batch": 4}
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print(f"[WARN] 768/4 lỗi VRAM ({exc}); hạ về 640/8")
            gc.collect()
            import torch
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            model = _train_once(
                640, 8, run_name, args.device, args.epochs, init_weights, data_yaml, args.workers,
                **train_extra,
            )
            used = {"imgsz": 640, "batch": 8}
    train_elapsed_s = round(_time.time() - _train_t0, 2)

    run_dir = PROJECT / "runs" / run_name
    best = run_dir / "weights" / "best.pt"
    summary = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "best": str(best),
        "exists": best.exists(),
        "checkpoint_sha256": _sha256(best) if best.exists() else None,
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": _sha256(data_yaml),
        "imgsz": used["imgsz"],
        "batch": used["batch"],
        "init_weights": init_weights,
        "init_weights_sha256": _sha256(init_path) if init_path is not None else None,
        "inherits_official82_overlap": bool(inherits_overlap),
        "init_weights_warning": init_warning,
        "fliplr": 0.0,
        "flipud": 0.0,
        "erasing": 0.0,
        "epochs": args.epochs,
        "workers": args.workers,
        "mosaic": float(args.mosaic),
        "close_mosaic": int(args.close_mosaic),
        "patience": int(args.patience),
        "hsv_h": float(args.hsv_h),
        "hsv_s": float(args.hsv_s),
        "hsv_v": float(args.hsv_v),
        "degrees": float(args.degrees),
        "translate": float(args.translate),
        "scale": float(args.scale),
        "seed": int(args.seed),
        "resume": str(args.resume or ""),
        "mixup": 0.0,
        "copy_paste": 0.0,
        "amp": True,
        "cos_lr": True,
        "plots": True,
        "train_elapsed_s": float(train_elapsed_s),
        "deployed": False,
        "note": "Script này chỉ ghi vào runs/<run_name>; không ghi backend/models/best.pt.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_out = str(getattr(args, "summary_out", "") or "").strip()
    if summary_out:
        summary_path = Path(summary_out)
        if not summary_path.is_absolute():
            summary_path = PROJECT / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        FIX05_DIR.mkdir(parents=True, exist_ok=True)
        (FIX05_DIR / "detector_train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
