"""Fix 07: evaluate an explicit negative-image manifest once (no tuning).

Used for negatives_extra_50.json with a staging model directory selected by
YOLO_MODELS_DIR before the process starts.  Never writes backend/models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "auto")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.core.config import MODELS_DIR  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402
from scripts._impl.fix06_eval_context import build_eval_context  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def apply_overrides(base: dict, overrides: list[str]) -> dict:
    params = dict(base)
    for item in overrides:
        key, _, raw = str(item).partition("=")
        key, raw = key.strip(), raw.strip()
        if not key:
            continue
        if raw.lower() in ("true", "false"):
            params[key] = raw.lower() == "true"
            continue
        try:
            number = float(raw)
        except ValueError:
            number = None
        if number is not None and key not in ("detector_mode",):
            params[key] = (
                int(number)
                if number.is_integer() and key.endswith(("imgsz", "_d", "grid", "calls", "side"))
                else number
            )
        else:
            params[key] = raw
    return params


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--tag", default="extra_negative_50")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    items = manifest.get("items") or manifest.get("images") or manifest.get("names") or []
    if not isinstance(items, list) or not items:
        raise RuntimeError(f"No negative items in {manifest_path}")
    entries = []
    for item in items:
        if isinstance(item, dict):
            path = Path(item.get("path") or "")
            name = str(item.get("image") or path.name)
        else:
            path = Path(str(item))
            name = path.name
        if not path.is_absolute():
            path = PROJECT / path
        entries.append((name, path))

    params = apply_overrides(UPLOAD_PARAMS, args.set)
    params["debug"] = False
    params["debug_images"] = False
    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    started = time.perf_counter()
    rows = []
    for idx, (name, path) in enumerate(entries, 1):
        if not path.is_file():
            rows.append({"image": name, "missing": True, "status": "MISSING"})
            continue
        t0 = time.perf_counter()
        bgr = load_bgr(path)
        res = engine.process_frame(bgr, params)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        dets = res.get("detections") or []
        compact = [
            {
                k: d.get(k)
                for k in (
                    "code", "confidence", "bbox_px", "verified", "needs_review",
                    "review_reason", "code_source", "model_class_id",
                )
                if k in d
            }
            for d in dets
        ]
        rows.append({
            "image": name,
            "path": str(path),
            "sha256": sha256_file(path),
            "box_count": len(dets),
            "codes": [d.get("code") for d in dets],
            "verified_true": sum(
                1 for d in dets if bool(d.get("verified")) and not bool(d.get("needs_review"))
            ),
            "verified_flag_true": sum(1 for d in dets if d.get("verified") is True),
            "needs_review_true": sum(1 for d in dets if d.get("needs_review") is True),
            "detections": compact,
            "elapsed_ms": elapsed_ms,
            "status": "PASS" if not dets else "NONZERO",
        })
        if idx % 10 == 0 or idx == len(entries):
            print(f"[{idx}/{len(entries)}] {name} dets={len(dets)}", flush=True)

    elapsed = time.perf_counter() - started
    valid = [r for r in rows if not r.get("missing")]
    dets_total = sum(int(r.get("box_count") or 0) for r in valid)
    verified_total = sum(int(r.get("verified_true") or 0) for r in valid)
    images_with_det = sum(1 for r in valid if int(r.get("box_count") or 0) > 0)
    summary = {
        "images": len(valid),
        "missing": sum(1 for r in rows if r.get("missing")),
        "images_with_detections": images_with_det,
        "images_with_verified": sum(1 for r in valid if int(r.get("verified_true") or 0) > 0),
        "detections": dets_total,
        "verified": verified_total,
        "zero_detection_images": sum(1 for r in valid if int(r.get("box_count") or 0) == 0),
    }
    payload = {
        "schema": "fix07-negatives-eval-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag,
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "params": params,
        "weights": {
            "models_dir": str(MODELS_DIR),
            "best.pt": sha256_file(MODELS_DIR / "best.pt") if (MODELS_DIR / "best.pt").is_file() else None,
            "best_cls257.pt": (
                sha256_file(MODELS_DIR / "best_cls257.pt")
                if (MODELS_DIR / "best_cls257.pt").is_file() else None
            ),
        },
        "evaluation_context": build_eval_context(
            data_yaml=PROJECT / "preprocessing_output" / "data_official82.yaml",
            params=params,
            split=f"negatives:{args.tag}",
            device=(engine._yolo_device if getattr(engine, "_yolo_device", None) else None),
            detector_path=engine.yolo_model_path,
            classifier_path=engine.cls_model_path,
            image_list=[name for name, _ in entries],
            extra={
                "evaluation_type": "negatives_manifest",
                "negatives_manifest_sha256": sha256_file(manifest_path),
            },
        ),
        "elapsed_s": round(elapsed, 2),
        "ms_per_image": round(elapsed * 1000.0 / max(1, len(rows)), 1),
        "summary": summary,
        "items": rows,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out), "summary": summary, "elapsed_s": payload["elapsed_s"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
