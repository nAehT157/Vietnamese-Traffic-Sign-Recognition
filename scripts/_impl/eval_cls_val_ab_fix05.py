"""Classifier v7 vs v8 same-list A/B on qcvn257_cls_v8/val.

Reports the exact same 344 common-class image list (mapped by class name)
and the 2 new classes P.115-3t/P.115-4t separately, saving per-image top5
predictions for both models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
NEW_CLASSES = ("P.115-3t", "P.115-4t")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def names_of(model: YOLO) -> dict[int, str]:
    raw = model.names
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {i: str(v) for i, v in enumerate(raw or [])}


def evaluate(model_path: Path, samples: list[tuple[Path, str]], device: str, batch: int, tag: str) -> dict:
    model = YOLO(str(model_path))
    names = names_of(model)
    rows_common, rows_new = [], []
    chunk = 256
    for start in range(0, len(samples), chunk):
        part = samples[start:start + chunk]
        paths = [str(p) for p, _ in part]
        results = model.predict(source=paths, imgsz=224, batch=batch, verbose=False, device=device, stream=True)
        for res, (img, truth) in zip(results, part):
            probs = res.probs
            if probs is None:
                top_codes = []
            else:
                top_codes = [names.get(int(i), f"class_{i}") for i in probs.top5]
            row = {
                "image": str(img.relative_to(PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "val")),
                "truth": truth,
                "top1": top_codes[0] if top_codes else None,
                "top5": top_codes,
            }
            if truth in NEW_CLASSES:
                rows_new.append(row)
            else:
                rows_common.append(row)
        print(f"[{tag}] {min(start+chunk, len(samples))}/{len(samples)}", flush=True)

    def score(rows: list[dict]) -> dict:
        n = len(rows)
        if not n:
            return {"images": 0, "top1": None, "top5": None}
        top1 = sum(1 for r in rows if r["top1"] == r["truth"])
        top5 = sum(1 for r in rows if r["truth"] in (r["top5"] or []))
        return {
            "images": n,
            "top1": round(top1 / n, 6),
            "top5": round(top5 / n, 6),
        }
    return {
        "path": str(model_path),
        "sha256": sha256_file(model_path),
        "names": len(names),
        "all_images": len(samples),
        "common_344_classes": score(rows_common),
        "new_2_classes": score(rows_new),
        "per_image_common": rows_common,
        "per_image_new": rows_new,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-root", default=str(PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "val"))
    parser.add_argument("--old-model", default=str(PROJECT / "backend" / "models" / "best_cls257.pt"))
    parser.add_argument("--new-model", default=str(PROJECT / "runs" / "vn_qcvn257_cls_v8" / "weights" / "best.pt"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)

    val = Path(args.val_root)
    samples: list[tuple[Path, str]] = []
    for cls_dir in sorted(p for p in val.iterdir() if p.is_dir()):
        for img in sorted(p for p in cls_dir.iterdir() if p.is_file()):
            samples.append((img, cls_dir.name))
    all_classes = sorted({truth for _, truth in samples})
    common_classes = [c for c in all_classes if c not in NEW_CLASSES]
    common_samples = [(p, t) for p, t in samples if t in set(common_classes)]
    new_samples = [(p, t) for p, t in samples if t in NEW_CLASSES]
    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "val_root": str(val),
            "all_val_images": len(samples),
            "common_classes": len(common_classes),
            "common_images": len(common_samples),
            "new_classes": list(NEW_CLASSES),
            "new_images": len(new_samples),
            "note": "Exact same image list for both models mapped by class name; 2 new classes scored separately.",
        },
        "v7": evaluate(Path(args.old_model), samples, args.device, args.batch, "v7"),
        "v8": evaluate(Path(args.new_model), samples, args.device, args.batch, "v8"),
    }
    out["delta_v8_minus_v7"] = {
        "common_344_classes": {
            k: round(out["v8"]["common_344_classes"][k] - out["v7"]["common_344_classes"][k], 6)
            for k in ("top1", "top5")
        },
        "new_2_classes": {
            k: round(out["v8"]["new_2_classes"][k] - out["v7"]["new_2_classes"][k], 6)
            for k in ("top1", "top5")
        },
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("protocol", "v7", "v8", "delta_v8_minus_v7") if k != "v7" and k != "v8"}, ensure_ascii=False, indent=2))
    print(json.dumps({
        "v7": {k: out["v7"][k] for k in ("path", "sha256", "names", "common_344_classes", "new_2_classes")},
        "v8": {k: out["v8"][k] for k in ("path", "sha256", "names", "common_344_classes", "new_2_classes")},
        "delta": out["delta_v8_minus_v7"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
