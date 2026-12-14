"""Summarize S7 (after classifier) -> S8 (after colour gate) losses from saved GPU JSON.

Only reads the already-stored full val/test evaluation JSON; does not rerun
inference. Per-proposal rejection reasons come from the separate 150-image
trace (`val150_s7_s8_trace.json`).

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/analyze_s7_s8_loss.py ^
        --val preprocessing_output/upload_ablation_val_gpu_final.json ^
        --test preprocessing_output/upload_ablation_test_gpu_final.json ^
        --trace preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json ^
        --out preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def bin_label(size: float) -> str:
    if size < 12:
        return "<12"
    if size < 20:
        return "12-<20"
    if size < 30:
        return "20-<30"
    return ">=30"


def analyze_split(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    stages = {s["stage"]: s for s in payload.get("stages") or []}
    s7 = stages.get("S7_after_classifier") or {}
    s8 = stages.get("S8_after_color_gate") or {}
    lost_tp = lost_box = 0
    by_class: dict[str, dict] = {}
    by_bin: dict[str, dict] = {}
    by_image = Counter()
    records = []
    rejection_context = Counter()
    for row in payload.get("images") or []:
        st7 = row.get("stages", {}).get("S7_after_classifier") or {}
        st8 = row.get("stages", {}).get("S8_after_color_gate") or {}
        codes7 = st7.get("matched_codes") or []
        codes8 = st8.get("matched_codes") or []
        gt_codes = row.get("gt_codes") or []
        gt_ids = row.get("gt_ids") or []
        gt_sizes = row.get("gt_sizes") or []
        row_lost = 0
        for i, gt_code in enumerate(gt_codes):
            c7 = codes7[i] if i < len(codes7) else None
            c8 = codes8[i] if i < len(codes8) else None
            if c7 is None or c8 is not None:
                continue
            lost_box += 1
            row_lost += 1
            is_tp = str(c7) == str(gt_code)
            if is_tp:
                lost_tp += 1
            size = float(gt_sizes[i]) if i < len(gt_sizes) else 0.0
            b = bin_label(size)
            cls_row = by_class.setdefault(str(gt_code), {"lost_box": 0, "lost_tp": 0})
            cls_row["lost_box"] += 1
            bin_row = by_bin.setdefault(b, {"lost_box": 0, "lost_tp": 0})
            bin_row["lost_box"] += 1
            if is_tp:
                cls_row["lost_tp"] += 1
                bin_row["lost_tp"] += 1
                records.append({
                    "image": row["image"],
                    "gt_index": i,
                    "gt_id": int(gt_ids[i]) if i < len(gt_ids) else None,
                    "gt_code": str(gt_code),
                    "gt_size": round(size, 2),
                    "size_bin": b,
                    "s7_matched_code": str(c7),
                    "s8_matched_code": None,
                    "blocked_at": "S7_after_classifier -> S8_after_color_gate",
                })
        if row_lost:
            by_image[row["image"]] = row_lost
            for reason, count in (row.get("rejections") or {}).items():
                rejection_context[reason] += int(count)
    return {
        "source_json": str(path),
        "split": payload.get("split"),
        "images": len(payload.get("images") or []),
        "s7": {k: s7.get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
        "s8": {k: s8.get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
        "lost_boxes": lost_box,
        "lost_tp": lost_tp,
        "lost_tp_net": int(s7.get("tp", 0)) - int(s8.get("tp", 0)),
        "images_with_loss": len(by_image),
        "by_class": [
            {"code": code, **vals}
            for code, vals in sorted(by_class.items(), key=lambda kv: (-kv[1]["lost_tp"], -kv[1]["lost_box"], kv[0]))
        ],
        "by_size_bin": by_bin,
        "top_images": by_image.most_common(20),
        "row_rejection_context": rejection_context.most_common(20),
        "lost_tp_records": records,
    }


def trace_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    by_reason = Counter(str(r.get("reject_reason") or "") for r in records)
    by_gate = Counter(str(r.get("gate_reason") or "") for r in records)
    by_class = Counter(r.get("gt_code") for r in records)
    by_bin = Counter(r.get("size_bin") for r in records)
    by_yolo = Counter(str(r.get("s7_yolo_code") or "") for r in records)
    by_proposal = Counter(r.get("s7_proposal_id") for r in records)
    return {
        "source_trace": str(path),
        "split": payload.get("split"),
        "images": payload.get("images"),
        "records": len(records),
        "by_reject_reason": by_reason.most_common(),
        "by_gate_reason": by_gate.most_common(),
        "by_gt_class": by_class.most_common(),
        "by_size_bin": dict(by_bin),
        "by_s7_yolo_class": by_yolo.most_common(),
        "unique_proposal_ids": len(by_proposal),
        "sample_records": records[:25],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", default="preprocessing_output/upload_ablation_val_gpu_final.json")
    parser.add_argument("--test", default="preprocessing_output/upload_ablation_test_gpu_final.json")
    parser.add_argument("--trace", default="preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json")
    parser.add_argument("--out", default="preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json")
    args = parser.parse_args()
    out = {
        "val": analyze_split(Path(args.val)),
        "test": analyze_split(Path(args.test)),
        "trace_150": trace_summary(Path(args.trace)),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    for split in ("val", "test"):
        d = out[split]
        print(split, "S7", d["s7"], "S8", d["s8"], "lost_tp", d["lost_tp"], "lost_boxes", d["lost_boxes"])
        print("  top classes", d["by_class"][:10])
        print("  bins", d["by_size_bin"])
    if out["trace_150"]:
        t = out["trace_150"]
        print("trace150 records", t["records"], "reasons", t["by_reject_reason"], "gate", t["by_gate_reason"],
              "bins", t["by_size_bin"])


if __name__ == "__main__":
    main()
