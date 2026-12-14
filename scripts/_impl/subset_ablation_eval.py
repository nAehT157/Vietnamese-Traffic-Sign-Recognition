"""Subset an ablation JSON to the image list of another run and re-aggregate.

Used to compare stage tables on exactly the same 150 val images when the final
full-val JSON was produced with a different image list.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/subset_ablation_eval.py ^
        --full preprocessing_output/upload_ablation_val_final.json ^
        --reference preprocessing_output/upload_ablation_stage_baseline.json ^
        --out preprocessing_output/upload_ablation_stage_final.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

BIN_LABELS = ("<12", "12-<20", "20-<30", ">=30")


def aggregate_stage(rows: list[dict], stage: str) -> dict:
    bins = {label: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for label in BIN_LABELS}
    gt = det = matched = tp = wrong = missed = spurious = 0
    for row in rows:
        s = row["stages"][stage]
        gt += s.get("gt", 0)
        det += s.get("det", 0)
        matched += s.get("matched", 0)
        tp += s.get("tp", 0)
        wrong += s.get("wrong", 0)
        missed += s.get("missed", 0)
        spurious += s.get("spurious", 0)
        for label in BIN_LABELS:
            for key in bins[label]:
                bins[label][key] += (s.get("bins") or {}).get(label, {}).get(key, 0)
    return {
        "stage": stage,
        "images": len(rows),
        "gt": gt,
        "det": det,
        "matched": matched,
        "tp": tp,
        "wrong": wrong,
        "missed": missed,
        "spurious": spurious,
        "detection_recall": round(matched / gt, 4) if gt else None,
        "classification_acc": round(tp / matched, 4) if matched else None,
        "end_to_end_recall": round(tp / gt, 4) if gt else None,
        "precision": round(tp / det, 4) if det else None,
        "bins": bins,
    }


def status_from_codes(gt_codes: list[str], stage: dict) -> list[int]:
    codes = stage.get("matched_codes") or []
    out = []
    for idx, gt in enumerate(gt_codes):
        code = codes[idx] if idx < len(codes) else None
        if code is None:
            out.append(0)
        elif code == gt:
            out.append(2)
        else:
            out.append(1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    full = json.loads(Path(args.full).read_text(encoding="utf-8"))
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    names = {row["image"] for row in reference["images"]}
    rows = [row for row in full["images"] if row["image"] in names]
    stage_order = full["config"]["stage_order"]
    stages = [aggregate_stage(rows, stage) for stage in stage_order]

    transitions = []
    for prev, nxt in zip(stage_order, stage_order[1:]):
        agg = Counter()
        for row in rows:
            a = status_from_codes(row.get("gt_codes") or [], row["stages"][prev])
            b = status_from_codes(row.get("gt_codes") or [], row["stages"][nxt])
            for x, y in zip(a, b):
                if x > 0 and y == 0:
                    agg["lost_box"] += 1
                elif x == 0 and y > 0:
                    agg["recovered_box"] += 1
                elif x == 2 and y == 1:
                    agg["correct_to_wrong"] += 1
                elif x == 1 and y == 2:
                    agg["wrong_to_correct"] += 1
        transitions.append({"from": prev, "to": nxt, **agg})

    payload = {
        "generated_at": full.get("generated_at"),
        "mode": "upload-pipeline-ablation-subset",
        "split": full.get("split"),
        "dataset": full.get("dataset"),
        "weights": full.get("weights"),
        "config": full.get("config"),
        "inference": full.get("inference"),
        "images_count": len(rows),
        "stages": stages,
        "transitions": transitions,
        "verified_summary": None,
        "rejections": {},
        "final_by_class": [],
        "final_by_source": [],
        "final_by_review": [],
        "final_by_reason": [],
        "focus_images": [
            row for row in rows
            if row.get("image") in {"0388.jpg", "0389.jpg", "0390.jpg", "0391.jpg", "0395.jpg", "0617.jpg"}
        ],
        "images": rows,
        "notes": [
            "Subset of the full final run, restricted to the image names in the reference run.",
            "Used only for the stage table; final full-split metrics come from the full JSON.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "images": len(rows),
        "final": stages[-1],
        "transitions": transitions,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
