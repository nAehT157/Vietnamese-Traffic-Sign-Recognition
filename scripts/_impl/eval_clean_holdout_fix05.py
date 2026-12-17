"""Full-pipeline A/B evaluation on the Fix 04 clean holdout.

Mirrors the upload-pipeline preset used by eval_upload_pipeline_ablation.py,
but disables debug/trace collection so the holdout can be evaluated without
the large stage payload.  Reports all-GT and sign-only tables by size bins
(<12, 12-<20, 20-<30, >=30), signed directional groups, and verified subset.

Usage:
    YOLO_MODELS_DIR=<staging> VISION_DEVICE=0 .venv\\Scripts\\python.exe ^
        scripts/_impl/eval_clean_holdout_fix05.py --split test ^
        --out-json preprocessing_output/fix_05_clean_retrain_ab/holdout_test_<tag>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

os.environ.setdefault("VISION_DEVICE", "auto")

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import (  # noqa: E402
    BIN_LABELS,
    UPLOAD_PARAMS,
    _bin_index,
    _evaluate_final,
    _evaluate_sign_only_row,
)
from scripts._impl.fix06_eval_context import build_eval_context  # noqa: E402
from scripts._impl.real_eval_common import NON_SIGN_MODEL_CLASS_IDS, greedy_match  # noqa: E402

DATA_YAML = PROJECT / "preprocessing_output" / "clean_det_v2" / "data.yaml"
DIRECTIONAL_CODES = {
    "P.123a", "P.123b", "P.124c", "P.124d",
    "W.201a", "W.201b", "W.202a", "W.202b",
    "P.138", "P.139",
}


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


def _label_for_image(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def _read_boxes(label_path: Path, image_path: Path, names: list[str]) -> dict | None:
    try:
        with Image.open(image_path) as im:
            w, h = im.size
    except Exception:
        return None
    boxes, codes, ids, sizes = [], [], [], []
    if not label_path.is_file():
        return {"boxes": boxes, "codes": codes, "ids": ids, "sizes": sizes, "size_px": [w, h]}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            return None
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            return None
        if not (0 <= cid <= 81 and bw > 0 and bh > 0 and math.isfinite(cx) and math.isfinite(cy)):
            return None
        box = [
            (cx - bw / 2) * w, (cy - bh / 2) * h,
            (cx + bw / 2) * w, (cy + bh / 2) * h,
        ]
        meta = resolve_class(names[cid], cid)
        boxes.append(box)
        codes.append(str(meta.get("code") or f"CLS-{cid:02d}"))
        ids.append(int(meta.get("model_class_id", cid)))
        sizes.append(float(min(box[2] - box[0], box[3] - box[1])))
    return {"boxes": boxes, "codes": codes, "ids": ids, "sizes": sizes, "size_px": [w, h]}


def _empty_bins() -> dict[str, dict[str, int]]:
    return {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}


def _all_gt_bins(gt: dict, pairs: list[tuple[int, int]], detections: list[dict]) -> dict[str, dict[str, int]]:
    bins = _empty_bins()
    pair_by_gt = {gi: di for gi, di in pairs}
    for gi, code in enumerate(gt["codes"]):
        size = float(gt["sizes"][gi])
        bl = BIN_LABELS[_bin_index(size)]
        bins[bl]["gt"] += 1
        di = pair_by_gt.get(gi)
        if di is None:
            bins[bl]["missed"] += 1
            continue
        bins[bl]["matched"] += 1
        pred = str(detections[di].get("code") or "")
        if pred == str(code):
            bins[bl]["tp"] += 1
        else:
            bins[bl]["wrong"] += 1
    return bins


def _directional(gt: dict, pairs: list[tuple[int, int]], detections: list[dict]) -> dict[str, dict[str, int]]:
    pair_by_gt = {gi: di for gi, di in pairs}
    out = {code: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for code in sorted(DIRECTIONAL_CODES)}
    for gi, code in enumerate(gt["codes"]):
        if code not in out:
            continue
        out[code]["gt"] += 1
        di = pair_by_gt.get(gi)
        if di is None:
            out[code]["missed"] += 1
            continue
        out[code]["matched"] += 1
        pred = str(detections[di].get("code") or "")
        if pred == str(code):
            out[code]["tp"] += 1
        else:
            out[code]["wrong"] += 1
    return out


def _compact_det(d: dict) -> dict:
    keys = (
        "code", "model_class_id", "class_id", "bbox_px", "confidence", "verified", "needs_review",
        "source_engine", "code_source", "detection_reason", "review_reason",
        "board", "classifier_score", "value_text", "has_template",
    )
    return {k: d.get(k) for k in keys if k in d}


def _aggregate_rows(rows: list[dict]) -> dict:
    def aggregate_metrics(key: str) -> dict:
        totals = Counter()
        bins = _empty_bins()
        by_class: dict[str, dict[str, int]] = {}
        for row in rows:
            part = row[key]
            for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious"):
                totals[k] += int(part.get(k) or 0)
            for label in BIN_LABELS:
                for k in bins[label]:
                    bins[label][k] += int((part.get("bins") or {}).get(label, {}).get(k, 0))
            for code, vals in (part.get("by_class") or {}).items():
                entry = by_class.setdefault(code, {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
                for k in entry:
                    entry[k] += int(vals.get(k, 0))
        n_gt, n_det = totals["gt"], totals["det"]
        out = {
            "images": len(rows),
            **{k: totals[k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
            "detection_recall": round(totals["matched"] / n_gt, 4) if n_gt else None,
            "classification_acc": round(totals["tp"] / totals["matched"], 4) if totals["matched"] else None,
            "end_to_end_recall": round(totals["tp"] / n_gt, 4) if n_gt else None,
            "precision": round(totals["tp"] / n_det, 4) if n_det else None,
            "bins": bins,
            "by_class": [
                {"code": code, **vals}
                for code, vals in sorted(by_class.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
            ],
        }
        return out

    def aggregate_verified(key: str) -> dict:
        totals = Counter()
        for row in rows:
            v = row.get(key) or {}
            for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "ignored_detections"):
                totals[k] += int(v.get(k) or 0)
        n_gt, n_det = totals["gt"], totals["det"]
        return {
            "images": len(rows),
            **{k: totals[k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
            "detection_recall": round(totals["matched"] / n_gt, 4) if n_gt else None,
            "classification_acc": round(totals["tp"] / totals["matched"], 4) if totals["matched"] else None,
            "end_to_end_recall": round(totals["tp"] / n_gt, 4) if n_gt else None,
            "precision": round(totals["tp"] / n_det, 4) if n_det else None,
        }

    dir_totals = {
        code: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0}
        for code in sorted(DIRECTIONAL_CODES)
    }
    for row in rows:
        for code, vals in (row.get("directional") or {}).items():
            for k in dir_totals.setdefault(code, {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0}):
                dir_totals[code][k] += int(vals.get(k, 0))
    for vals in dir_totals.values():
        vals["detection_recall"] = round(vals["matched"] / vals["gt"], 4) if vals["gt"] else None
        vals["classification_acc"] = round(vals["tp"] / vals["matched"], 4) if vals["matched"] else None
        vals["end_to_end_recall"] = round(vals["tp"] / vals["gt"], 4) if vals["gt"] else None

    return {
        "all_gt": aggregate_metrics("all_gt"),
        "sign_only": aggregate_metrics("sign_only"),
        "all_gt_verified": aggregate_verified("all_gt_verified"),
        "sign_only_verified": aggregate_verified("sign_only_verified"),
        "directional_sign_only": dir_totals,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Full-pipeline clean holdout evaluator")
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--data", default=str(DATA_YAML))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--save-detections", action="store_true")
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir).resolve()
    data_path = Path(args.data)
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (data.get("names") or [])]
    root = Path(str(data.get("path") or data_path.parent))
    if not root.is_absolute():
        root = data_path.parent / root
    split = args.split
    img_dir = root / split / "images"
    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    )
    if args.limit > 0 and args.limit < len(images):
        images = images[: args.limit]

    engine = TrafficSignVisionEngine(models_dir, PROJECT)
    params = dict(UPLOAD_PARAMS)
    params["debug"] = False
    params["debug_images"] = False

    rows: list[dict] = []
    errors: Counter[str] = Counter()
    started = time.perf_counter()
    for idx, image in enumerate(images, 1):
        gt = _read_boxes(_label_for_image(image), image, names)
        if gt is None:
            errors["invalid_label"] += 1
            continue
        t_image = time.perf_counter()
        bgr = load_bgr(image)
        res = engine.process_frame(bgr, params)
        elapsed_image_ms = round((time.perf_counter() - t_image) * 1000.0, 1)
        inf = res.get("inference") or {}
        status = str(inf.get("status") or "")
        if status not in ("ok", "no_sign") or inf.get("errors"):
            errors[f"{status}:{len(inf.get('errors') or [])}"] += 1
        detections = res.get("detections") or []
        final = _evaluate_final(gt, detections)
        sign_only = _evaluate_sign_only_row(gt, detections, final)
        # all-GT bins and verified subset
        all_gt_bins = _all_gt_bins(gt, final.get("pairs") or [], detections)
        all_gt = {
            "gt": final["gt"], "det": final["det"], "matched": final["matched"],
            "tp": final["tp"], "wrong": final["wrong"], "missed": final["missed"],
            "spurious": final["spurious"],
            "bins": all_gt_bins,
            "by_class": {},
        }
        # by_class all-GT
        byclass_all: dict[str, dict[str, int]] = {}
        pair_by_gt = {gi: di for gi, di in (final.get("pairs") or [])}
        for gi, code in enumerate(gt["codes"]):
            ent = byclass_all.setdefault(code, {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
            ent["gt"] += 1
            di = pair_by_gt.get(gi)
            if di is None:
                ent["missed"] += 1
            else:
                ent["matched"] += 1
                if str(detections[di].get("code") or "") == str(code):
                    ent["tp"] += 1
                else:
                    ent["wrong"] += 1
        all_gt["by_class"] = byclass_all
        keep_v = {
            i for i, d in enumerate(detections)
            if bool(d.get("verified")) and not bool(d.get("needs_review"))
        }
        pairs_v = [(gi, di) for gi, di in (final.get("pairs") or []) if di in keep_v]
        v_gt = len(gt["boxes"])
        v_det = len(keep_v)
        v_tp = sum(1 for gi, di in pairs_v if str(detections[di].get("code") or "") == str(gt["codes"][gi]))
        all_gt_verified = {
            "gt": v_gt, "det": v_det, "matched": len(pairs_v), "tp": v_tp,
            "wrong": len(pairs_v) - v_tp, "missed": v_gt - len(pairs_v),
            "spurious": v_det - len(pairs_v),
        }
        if sign_only.get("available"):
            so_ver = dict(sign_only["verified"])
            so_summary = sign_only["summary"]
            so_bins = sign_only["bins"]
            so_by_class = {item["code"]: {k: item[k] for k in ("gt", "matched", "tp", "wrong", "missed")} for item in sign_only["by_class"]}
            ignored_gt = {gi for gi, cid in enumerate(gt["ids"]) if int(cid) in NON_SIGN_MODEL_CLASS_IDS}
            pairs_so = [(gi, di) for gi, di in (final.get("pairs") or []) if gi not in ignored_gt]
            directional = _directional(gt, pairs_so, detections)
        else:
            errors["missing_gt_ids"] += 1
            so_summary = {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0, "bins": _empty_bins(), "by_class": {}}
            so_ver = {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0}
            so_bins = _empty_bins()
            so_by_class = {}
            directional = {code: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for code in sorted(DIRECTIONAL_CODES)}
        row = {
            "image": image.name,
            "elapsed_ms": elapsed_image_ms,
            "gt_boxes": len(gt["boxes"]),
            "gt_codes": gt["codes"],
            "gt_ids": gt["ids"],
            "all_gt": all_gt,
            "sign_only": {**so_summary, "bins": so_bins, "by_class": so_by_class},
            "all_gt_verified": all_gt_verified,
            "sign_only_verified": so_ver,
            "directional": directional,
        }
        if args.save_detections:
            row["detections"] = [_compact_det(d) for d in detections]
        rows.append(row)
        if idx % 25 == 0 or idx == len(images):
            elapsed = time.perf_counter() - started
            print(f"[{idx}/{len(images)}] {image.name} elapsed={elapsed:.1f}s ({elapsed/idx*1000:.0f}ms/img)", flush=True)

    elapsed = time.perf_counter() - started
    summary = _aggregate_rows(rows)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "clean-holdout-full-pipeline",
        "tag": args.tag,
        "split": split,
        "dataset": {
            "root": str(root),
            "data_yaml": str(data_path),
            "data_yaml_sha256": sha256_file(data_path),
            "images": len(images),
            "evaluated_images": len(rows),
            "deduped_clean_dataset": True,
        },
        "models": {
            "models_dir": str(models_dir),
            "detector_path": engine.yolo_model_path,
            "detector_sha256": (
                sha256_file(Path(engine.yolo_model_path)) if engine.yolo_model_path and Path(engine.yolo_model_path).is_file()
                else sha256_file(models_dir / "best.pt") if (models_dir / "best.pt").is_file() else None
            ),
            "classifier_path": engine.cls_model_path,
            "classifier_sha256": (
                sha256_file(Path(engine.cls_model_path)) if engine.cls_model_path and Path(engine.cls_model_path).is_file()
                else sha256_file(models_dir / "best_cls257.pt") if (models_dir / "best_cls257.pt").is_file() else None
            ),
        },
        "config": {
            "params": params,
            "bins": list(BIN_LABELS),
            "match_iou": 0.5,
            "matching_policy": (
                "one-to-one greedy by IoU>=0.5 descending; equal IoU keeps earlier "
                "insertion order (lower GT index, then lower detection index)"
            ),
        },
        "evaluation_context": build_eval_context(
            data_yaml=data_path,
            params=params,
            split=split,
            device=(engine._yolo_device if getattr(engine, "_yolo_device", None) else None),
            detector_path=engine.yolo_model_path,
            classifier_path=engine.cls_model_path,
            image_list=[p.name for p in images],
        ),
        "inference_errors": dict(errors),
        "elapsed_s": round(elapsed, 2),
        "ms_per_image": round(elapsed * 1000 / max(1, len(rows)), 1),
        "summary": summary,
        "images": rows,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_json": str(out),
        "images": len(rows),
        "elapsed_s": payload["elapsed_s"],
        "all_gt": {k: summary["all_gt"][k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision", "detection_recall", "classification_acc")},
        "sign_only": {k: summary["sign_only"][k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision", "detection_recall", "classification_acc")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
