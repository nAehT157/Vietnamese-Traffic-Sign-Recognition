"""Stage 3.3 Part 1 — full E2E evaluation on clean_det_v3/test (1,560 images).

Uses the active C2 deployed checkpoints (backend/models) and the selected
Stage 3.3 config from eval_stage3_3_c2_recall_tiling.CONFIGS.  Output schema
matches Stage 2.3's test_C2_det_v3_cls_v9.json (mode clean-holdout-full-pipeline)
so the comparison is directly apples-to-apples (same images, sign-only 2753 GT,
65 strictly-unseen subset, match_iou=0.5).

Progress is appended per image to <out>.progress.jsonl so an interrupted run
(e.g. host restart) resumes without repeating completed images.  fast_stream
timing uses a separate resumable progress file.

Usage:
    VISION_DEVICE=0 CUDA_VISIBLE_DEVICES=0 .venv\\Scripts\\python.exe ^
        scripts/_impl/eval_stage3_3_full_test.py --config-key A2 ^
        --out-json preprocessing_output/stage3_3_c2_recall_tiling/full_test_A2.json ^
        --fast-stream-eval
"""
from __future__ import annotations

import os

os.environ.setdefault("VISION_DEVICE", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import gc
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.core.config import MODELS_DIR  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_clean_holdout_fix05 import (  # noqa: E402
    _aggregate_rows,
    _all_gt_bins,
    _compact_det,
    _directional,
    _empty_bins,
    _label_for_image,
    _read_boxes,
    load_bgr,
    sha256_file,
)
from scripts._impl.eval_stage3_3_c2_recall_tiling import CONFIGS, make_params  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import (  # noqa: E402
    BIN_LABELS,
    _evaluate_final,
    _evaluate_sign_only_row,
)
from scripts._impl.fix06_eval_context import build_eval_context  # noqa: E402
from scripts._impl.real_eval_common import NON_SIGN_MODEL_CLASS_IDS  # noqa: E402

DEFAULT_DATA = PROJECT / "preprocessing_output" / "clean_det_v3" / "data.yaml"


def _load_progress(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            image = str(row.get("image") or "")
            if image:
                rows[image] = row
        except Exception:
            continue
    return rows


def _append_progress(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3.3 full clean_det_v3/test evaluator")
    parser.add_argument("--config-key", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fast-stream-eval", action="store_true")
    parser.add_argument("--fast-stream-limit", type=int, default=0)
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

    cfg = CONFIGS[args.config_key]
    params = make_params(cfg, debug=False)
    engine = TrafficSignVisionEngine(models_dir, PROJECT)
    print(
        f"[init] config={args.config_key} params={params} "
        f"detector_device={engine._yolo_device} classifier_device={engine._cls_device}",
        flush=True,
    )

    out = Path(args.out_json)
    progress_path = out.with_name(out.stem + ".progress.jsonl")
    rows_by_image = _load_progress(progress_path)
    cached_n = sum(1 for p in images if p.name in rows_by_image)
    if cached_n:
        print(f"[resume] {cached_n}/{len(images)} images already cached in {progress_path}", flush=True)

    errors: Counter[str] = Counter()
    started = time.perf_counter()
    computed = 0
    for idx, image in enumerate(images, 1):
        if image.name in rows_by_image:
            continue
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
        all_gt_bins = _all_gt_bins(gt, final.get("pairs") or [], detections)
        all_gt = {
            "gt": final["gt"], "det": final["det"], "matched": final["matched"],
            "tp": final["tp"], "wrong": final["wrong"], "missed": final["missed"],
            "spurious": final["spurious"],
            "bins": all_gt_bins,
            "by_class": {},
        }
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
            so_by_class = {
                item["code"]: {k: item[k] for k in ("gt", "matched", "tp", "wrong", "missed")}
                for item in sign_only["by_class"]
            }
            ignored_gt = {gi for gi, cid in enumerate(gt["ids"]) if int(cid) in NON_SIGN_MODEL_CLASS_IDS}
            pairs_so = [(gi, di) for gi, di in (final.get("pairs") or []) if gi not in ignored_gt]
            directional = _directional(gt, pairs_so, detections)
        else:
            errors["missing_gt_ids"] += 1
            so_summary = {
                "gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0,
                "spurious": 0, "bins": _empty_bins(), "by_class": {},
            }
            so_ver = {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0}
            so_bins = _empty_bins()
            so_by_class = {}
            directional = {}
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
            "detections": [_compact_det(d) for d in detections],
        }
        rows_by_image[image.name] = row
        _append_progress(progress_path, row)
        computed += 1
        if computed % 25 == 0:
            gc.collect()
        if idx % 50 == 0 or idx == len(images):
            elapsed = time.perf_counter() - started
            print(
                f"[{idx}/{len(images)}] {image.name} elapsed={elapsed:.1f}s "
                f"done={len(rows_by_image)} last_tp={final['tp']}/{final['gt']} det={final['det']}",
                flush=True,
            )

    rows = [rows_by_image[p.name] for p in images if p.name in rows_by_image]
    total_ms = sum(float(r.get("elapsed_ms") or 0.0) for r in rows)
    elapsed_s = round(total_ms / 1000.0, 2)
    summary = _aggregate_rows(rows)
    payload: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "clean-holdout-full-pipeline",
        "tag": args.tag or f"stage3_3_{args.config_key}_clean_det_v3_test",
        "config_key": args.config_key,
        "stage3_3_config": dict(cfg),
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
                sha256_file(Path(engine.yolo_model_path))
                if engine.yolo_model_path and Path(engine.yolo_model_path).is_file()
                else sha256_file(models_dir / "best.pt")
            ),
            "classifier_path": engine.cls_model_path,
            "classifier_sha256": (
                sha256_file(Path(engine.cls_model_path))
                if engine.cls_model_path and Path(engine.cls_model_path).is_file()
                else sha256_file(models_dir / "best_cls257.pt")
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
        "elapsed_s": elapsed_s,
        "ms_per_image": round(total_ms / max(1, len(rows)), 1),
        "summary": summary,
        "images": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if args.fast_stream_eval:
        fs_images = images
        if args.fast_stream_limit > 0 and args.fast_stream_limit < len(fs_images):
            fs_images = fs_images[: args.fast_stream_limit]
        fs_progress_path = out.with_name(out.stem + ".fast_stream_progress.jsonl")
        fs_by_image = _load_progress(fs_progress_path)
        fs_cached = sum(1 for p in fs_images if p.name in fs_by_image)
        if fs_cached:
            print(f"[fast_stream resume] {fs_cached}/{len(fs_images)} cached", flush=True)
        fs_params = {**params, "fast_stream": True}
        fs_started = time.perf_counter()
        fs_computed = 0
        for idx, image in enumerate(fs_images, 1):
            if image.name in fs_by_image:
                continue
            bgr = load_bgr(image)
            t0 = time.perf_counter()
            engine.process_frame(bgr, fs_params)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            row = {"image": image.name, "elapsed_ms": ms}
            fs_by_image[image.name] = row
            _append_progress(fs_progress_path, row)
            fs_computed += 1
            if fs_computed % 3 == 0:
                gc.collect()
            if idx % 100 == 0 or idx == len(fs_images):
                print(
                    f"[fast_stream {idx}/{len(fs_images)}] computed={fs_computed} "
                    f"elapsed={time.perf_counter() - fs_started:.1f}s",
                    flush=True,
                )
        fs_times = [
            float(fs_by_image[p.name]["elapsed_ms"])
            for p in fs_images if p.name in fs_by_image
        ]
        fs_elapsed = time.perf_counter() - fs_started
        payload["fast_stream_eval"] = {
            "images": len(fs_times),
            "full_test_set": len(fs_times) == len(images),
            "mean_ms": round(statistics.mean(fs_times), 2) if fs_times else None,
            "p50_ms": round(statistics.median(fs_times), 2) if fs_times else None,
            "p95_ms": round(sorted(fs_times)[int(0.95 * (len(fs_times) - 1))], 2) if fs_times else None,
            "max_ms": round(max(fs_times), 2) if fs_times else None,
            "elapsed_s": round(fs_elapsed, 2),
            "params": fs_params,
        }
        out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"[fast_stream] {payload['fast_stream_eval']}", flush=True)

    print(json.dumps({
        "out_json": str(out),
        "images": len(rows),
        "computed_this_run": computed,
        "cached_reused": len(rows) - computed,
        "elapsed_s": payload["elapsed_s"],
        "ms_per_image": payload["ms_per_image"],
        "sign_only": {
            k: summary["sign_only"][k]
            for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision",
                      "detection_recall", "classification_acc", "end_to_end_recall")
        },
        "sign_only_verified": {
            k: summary["sign_only_verified"][k]
            for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision",
                      "detection_recall", "classification_acc", "end_to_end_recall")
        },
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
