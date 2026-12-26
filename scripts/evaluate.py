"""Score saved xyxy predictions without running YOLO again."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import detection_metrics


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(out, split, runs):
    cfg = json.loads((out / "config.json").read_text())
    names = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text("utf8"))["names"]
    rows = []
    reference = None
    for run in runs:
        folder = out / split / run
        records = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
        manifest = [(r["file"], r["size"], r["gt"]) for r in records]
        if reference is not None and manifest != reference:
            raise ValueError(f"Different samples or labels in {run}")
        reference = manifest
        result, classes, matrix, curves = detection_metrics(records, cfg, names)
        table(folder / "per_class.csv", classes)
        with (folder / "confusion.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            labels = list(names.values()) + ["background"]
            writer.writerow(["true/predicted", *labels])
            for label, values in zip(labels, matrix):
                writer.writerow([label, *values])
        np.savetxt(folder / "curves.csv", curves, delimiter=",", fmt="%.8f", comments="",
                   header="confidence,precision,recall,macro_f1,recall_axis,pr_precision")
        rows.append({"run": run, **result})
        print(split, run, "mAP50-95", round(result["map50_95"], 5), flush=True)
    table(out / split / "summary.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    runs = sorted(p.parent.name for p in (args.run / args.split).glob("*/predictions.jsonl"))
    if not runs:
        parser.error("No predictions found")
    evaluate(args.run, args.split, runs)
