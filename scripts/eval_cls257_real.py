"""Đo classifier 257 lớp trên crop THẬT của official val (bỏ ảnh sinh)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "preprocessing_output" / "qcvn257_cls"


def main() -> None:
    model_path = PROJECT / "backend" / "models" / "best_cls257.pt"
    if not model_path.exists():
        model_path = PROJECT / "runs" / "vn_qcvn257_cls" / "weights" / "best.pt"
    model = YOLO(str(model_path))
    names = {int(k): str(v) for k, v in dict(model.names).items()}

    samples: list[tuple[Path, str]] = []
    for class_dir in sorted((DATA / "val").iterdir()):
        if not class_dir.is_dir():
            continue
        for img in class_dir.glob("*_r*.jpg"):
            samples.append((img, class_dir.name))
    print(f"[INFO] real val crops: {len(samples)}")

    top1 = top5 = 0
    per_class_total: dict[str, int] = defaultdict(int)
    per_class_ok: dict[str, int] = defaultdict(int)
    paths = [str(p) for p, _ in samples]
    results = model.predict(source=paths, imgsz=224, batch=32, verbose=False, stream=True)
    for result, (_, truth) in zip(results, samples):
        probs = result.probs
        top = [names[int(i)] for i in probs.top5]
        per_class_total[truth] += 1
        if top and top[0] == truth:
            top1 += 1
            per_class_ok[truth] += 1
        if truth in top:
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

    payload = {
        "model": str(model_path),
        "real_val_crops": len(samples),
        "top1": round(top1 / n, 4),
        "top5": round(top5 / n, 4),
        "classes_with_real": len(per_class_total),
        "worst_classes": per_class[:15],
        "best_classes": per_class[-5:][::-1],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    (PROJECT / "preprocessing_output" / "qcvn257_cls_real_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
