"""Đo classifier trên crop THẬT của official val (bỏ ảnh sinh)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"
sys.path.insert(0, str(PROJECT / "backend"))
from app.domain.value_classes import VALUE_CLASSES  # noqa: E402


def matches(truth: str, pred: str) -> bool:
    """Truth là lớp giá trị thì phải đúng mức; truth là lớp gốc thì nhận lớp con."""
    if truth in VALUE_CLASSES:
        return pred == truth
    return pred == truth or pred.startswith(f"{truth}-")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(PROJECT / "backend" / "models" / "best_cls257.pt"),
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT / "preprocessing_output" / "qcvn257_cls_real_metrics.json"),
    )
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        model_path = PROJECT / "runs" / "vn_qcvn257_cls_v4" / "weights" / "best.pt"
    model = YOLO(str(model_path))
    names = {int(k): str(v) for k, v in dict(model.names).items()}

    samples: list[tuple[Path, str]] = []
    for class_dir in sorted((DATA / "val").iterdir()):
        if not class_dir.is_dir():
            continue
        for img in class_dir.glob("*_r*.jpg"):
            samples.append((img, class_dir.name))
    print(f"[INFO] real val crops: {len(samples)}")

    top1 = top5 = top1_exact = 0
    per_class_total: dict[str, int] = defaultdict(int)
    per_class_ok: dict[str, int] = defaultdict(int)
    chunk_size = 200
    for start in range(0, len(samples), chunk_size):
        chunk = samples[start:start + chunk_size]
        chunk_paths = [str(p) for p, _ in chunk]
        results = model.predict(
            source=chunk_paths, imgsz=224, batch=args.batch, verbose=False, stream=True
        )
        for result, (_, truth) in zip(results, chunk):
            probs = result.probs
            top = [names[int(i)] for i in probs.top5]
            per_class_total[truth] += 1
            if top and matches(truth, top[0]):
                top1 += 1
                per_class_ok[truth] += 1
            if top and top[0] == truth:
                top1_exact += 1
            if any(matches(truth, candidate) for candidate in top):
                top5 += 1

    n = max(1, len(samples))
    per_class = []
    for code, total in per_class_total.items():
        if total >= 5:
            per_class.append({
                "code": code,
                "support": total,
                "top1": round(per_class_ok[code] / total, 3),
            })
    per_class.sort(key=lambda r: (r["top1"], -r["support"]))

    all_classes = sorted(per_class, key=lambda r: r["code"])
    payload = {
        "model": str(model_path),
        "real_val_crops": len(samples),
        "top1": round(top1 / n, 4),
        "top1_exact": round(top1_exact / n, 4),
        "top5": round(top5 / n, 4),
        "classes_with_real": len(per_class_total),
        "worst_classes": per_class[:20],
        "best_classes": per_class[-5:][::-1],
        "per_class": all_classes,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
