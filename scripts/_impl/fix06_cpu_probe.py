"""Small CPU-limited probe for Fix 06 dev set (training-safe, 2 threads).

Runs the real /api/v1/process Flask test-client path with UI upload defaults and
saves compact detections + debug candidates + optional stable-ID JSONL trace.
No GPU calls; no server restart; no model/checkpoint changes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

# Force CPU + limited threads BEFORE importing backend/torch.
os.environ["VISION_DEVICE"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("EVAL_TORCH_THREADS", "2")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

cv2.setNumThreads(2)

from scripts._impl.fix06_trace_jsonl import build_trace_records, write_trace_jsonl  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_critical(name: str) -> tuple[Path, str]:
    dirs = {
        "gpu_regression_2026-12-14": [
            "preview_316x166.png", "preview_700x367.png", "roi_R308b.png",
            "roi_P138.png", "roi_W201a.png",
        ],
        "qcvn257_cls/val/background": ["bg_00044.jpg", "bg_00136.jpg", "bg_00311.jpg"],
        "official82/val/images": [
            "0241.jpg", "0599.jpg", "0602.jpg", "1062.jpg", "1424.jpg", "2481.jpg",
        ],
    }
    for d, files in dirs.items():
        if name in files:
            return PROJECT / "preprocessing_output" / d / name, "critical_known_case"
    raise FileNotFoundError(name)


def gt_for_image(img_path: Path, names: list[str], resolver=None) -> dict | None:
    resolve_fn = resolver
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if not lbl.is_file():
        return None
    with Image.open(img_path) as im:
        w, h = im.size
    boxes, codes, ids, sizes = [], [], [], []
    for line in lbl.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        box = [
            (cx - bw / 2) * w, (cy - bh / 2) * h,
            (cx + bw / 2) * w, (cy + bh / 2) * h,
        ]
        meta = resolve_fn(names[cid], cid) if resolve_fn else {"code": "", "model_class_id": cid}
        boxes.append(box)
        codes.append(str(meta.get("code") or f"CLS-{cid:02d}"))
        ids.append(int(meta.get("model_class_id", cid)))
        sizes.append(float(min(box[2] - box[0], box[3] - box[1])))
    return {"boxes": boxes, "codes": codes, "ids": ids, "sizes": sizes, "size_px": [w, h]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-manifest", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--trace-jsonl", default="")
    parser.add_argument("--selection", choices=("new", "all"), default="new")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--models-dir", default=str(PROJECT / "backend" / "models"))
    parser.add_argument("--debug-images", action="store_true")
    parser.add_argument("--set", action="append", default=[], help="override param key=value (experiment flag)")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["YOLO_MODELS_DIR"] = str(Path(args.models_dir).resolve())
    cv2.setNumThreads(args.threads)
    try:
        import torch
        torch.set_num_threads(args.threads)
    except Exception:
        pass

    # Import app/torch-dependent modules only after env configuration
    # (app.domain import would lock backend/app/core/config.py MODELS_DIR early).
    from app.domain.sign_registry import resolve_class
    from backend.main import app
    from scripts._impl import eval_upload_pipeline_ablation as ablation
    from scripts._impl.fix06_eval_context import library_versions
    from scripts._impl.real_eval_common import greedy_match, NON_SIGN_MODEL_CLASS_IDS

    def _resolve_sign_class(name: str, cid: int) -> dict:
        return resolve_class(name, cid)

    manifest = json.loads(Path(args.dev_manifest).read_text(encoding="utf-8"))
    names = [str(x) for x in yaml.safe_load((PROJECT / "preprocessing_output/data_82.yaml").read_text(encoding="utf-8"))["names"]]

    items: list[dict] = []
    for r in manifest.get("scene_items", []):
        items.append({"name": r["image"], "path": r["image_path"], "role": "dev_scene_val", "expected_sha": r.get("sha256")})
    for r in manifest.get("extra_negative_smoke", []):
        items.append({"name": r["image"], "path": r["path"], "role": "extra_negative", "expected_sha": r.get("sha256")})
    if args.selection == "all":
        for r in manifest.get("critical_cpu_cases", []):
            path, role = resolve_critical(r["image"])
            items.append({"name": r["image"], "path": str(path), "role": role, "expected_sha": r.get("sha256")})

    client = app.test_client()
    health = client.get("/api/v1/health").get_json()
    params = dict(ablation.UPLOAD_PARAMS)
    for item in args.set:
        key, _, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not key:
            continue
        if raw.lower() in ("true", "false"):
            params[key] = raw.lower() == "true"
        else:
            try:
                params[key] = int(raw)
            except ValueError:
                try:
                    params[key] = float(raw)
                except ValueError:
                    params[key] = raw
    params.update({"debug": True, "debug_images": bool(args.debug_images)})
    all_trace_records: list[dict] = []
    images_out: dict[str, dict] = {}
    aggregate = {
        "scene_images": 0, "all_gt": {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0},
        "sign_only": {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0},
        "extra_negative_images": 0, "extra_negative_detections": 0, "extra_negative_verified": 0,
    }
    start_all = time.perf_counter()
    for idx, item in enumerate(items, 1):
        path = Path(item["path"])
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if item.get("expected_sha") and item["expected_sha"] != digest:
            raise RuntimeError(f"SHA mismatch for {item['name']}: {digest} != {item['expected_sha']}")
        t0 = time.perf_counter()
        resp = client.post(
            "/api/v1/process",
            data={"params": json.dumps(params), "image": (io.BytesIO(raw), item["name"])},
            content_type="multipart/form-data",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code != 200:
            raise RuntimeError(f"process failed {item['name']}: HTTP {resp.status_code}")
        result = resp.get_json()
        dets_full = result.get("detections") or []
        dets = []
        for d in dets_full:
            compact = {
                k: d.get(k)
                for k in (
                    "code", "model_class_id", "class_id", "confidence", "verified", "needs_review",
                    "board", "confidence_source", "code_source", "source_engine", "detection_reason",
                    "review_reason", "bbox_px", "bbox_yolo", "value_text", "value_confidence",
                    "detected_geometry",
                )
            }
            compact["bbox_px"] = d.get("bbox_px")
            compact["bbox"] = d.get("bbox_px")
            compact["name_vi"] = d.get("name_vi")
            dets.append(compact)
        trace_records = build_trace_records(
            result,
            image_name=item["name"],
            image_sha256=digest,
            params={**params, "debug": False, "debug_images": False},
            include_images=bool(args.debug_images),
        )
        all_trace_records.extend(trace_records)
        candidates = [
            {k: v for k, v in rec.items() if k not in ("record_type", "image", "classifier_input_images_present")}
            for rec in trace_records if rec.get("record_type") == "proposal"
        ]
        entry = {
            "name": item["name"],
            "role": item["role"],
            "sha256": digest,
            "elapsed_ms": elapsed_ms,
            "board": result.get("board"),
            "dets": dets,
            "candidates": candidates,
            "inference": result.get("inference"),
            "trace_records_count": len(trace_records),
        }
        if item["role"] == "dev_scene_val":
            gt = gt_for_image(path, names, resolver=_resolve_sign_class)
            if gt is not None:
                eval_dets = [
                    {"code": d.get("code"), "bbox_px": d.get("bbox_px"), "confidence": d.get("confidence"),
                     "verified": bool(d.get("verified")), "needs_review": bool(d.get("needs_review")),
                     "source_engine": d.get("source_engine"), "code_source": d.get("code_source")}
                    for d in dets
                ]
                final = ablation._evaluate_final(gt, eval_dets)
                sign_row = ablation._evaluate_sign_only_row(gt, eval_dets, final)
                # store compact all_gt/sign_only counts + per-GT matches
                entry["gt"] = {
                    "codes": gt["codes"], "ids": gt["ids"],
                    "boxes": gt["boxes"], "sizes": gt["sizes"],
                }
                entry["all_gt"] = {k: final.get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")}
                entry["all_gt_pairs"] = final.get("pairs") or []
                so_summary = sign_row.get("summary") if sign_row.get("available") else None
                entry["sign_only"] = {
                    k: (so_summary or {}).get(k, 0)
                    for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")
                } if so_summary else None
                aggregate["scene_images"] += 1
                for k in aggregate["all_gt"]:
                    aggregate["all_gt"][k] += int(entry["all_gt"].get(k) or 0)
                if entry["sign_only"]:
                    for k in aggregate["sign_only"]:
                        aggregate["sign_only"][k] += int(entry["sign_only"].get(k) or 0)
        elif item["role"] == "extra_negative":
            aggregate["extra_negative_images"] += 1
            aggregate["extra_negative_detections"] += len(dets)
            aggregate["extra_negative_verified"] += sum(1 for d in dets if d.get("verified"))
        images_out[item["name"]] = entry
        print(
            f"[{idx}/{len(items)}] {item['name']} ({item['role']}) dets={len(dets)} "
            f"codes={[d.get('code') for d in dets[:6]]} {elapsed_ms}ms",
            flush=True,
        )

    payload = {
        "schema": "fix06-cpu-probe-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "selection": args.selection,
        "threads": args.threads,
        "device_forced": "cpu",
        "models_dir": str(Path(args.models_dir).resolve()),
        "health": health,
        "params": params,
        "library_versions": library_versions(),
        "elapsed_s": round(time.perf_counter() - start_all, 1),
        "aggregate": aggregate,
        "images": images_out,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.trace_jsonl:
        write_trace_jsonl(Path(args.trace_jsonl), all_trace_records)
    print(json.dumps({"out_json": str(out), "aggregate": aggregate, "elapsed_s": payload["elapsed_s"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
