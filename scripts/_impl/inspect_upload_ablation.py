"""Inspect per-detection code provenance from an ablation JSON.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/inspect_upload_ablation.py ^
        --eval-json preprocessing_output/upload_ablation_val_final.json --only-wrong
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for  # noqa: E402
from scripts._impl.real_eval_common import greedy_match  # noqa: E402


def gt_boxes_for(image: Path, names: list[str]):
    size = _image_size(image)
    raw, _ = _valid_boxes(_label_for(image), size)
    boxes, codes = [], []
    for cid, vals in raw:
        cx, cy, bw, bh = (float(v) for v in vals)
        boxes.append([
            (cx - bw / 2) * size[0], (cy - bh / 2) * size[1],
            (cx + bw / 2) * size[0], (cy + bh / 2) * size[1],
        ])
        name = names[cid] if 0 <= cid < len(names) else f"class {cid}"
        codes.append(str(resolve_class(name, cid).get("code") or f"CLS-{cid:02d}"))
    return boxes, codes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--image", default="")
    parser.add_argument("--only-wrong", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    data_path = Path(payload["dataset"]["yaml"])
    import yaml
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = data["names"]
    root = Path(payload["dataset"]["root"])
    split = payload["split"]
    rows = [r for r in payload["images"] if not args.image or r["image"] == args.image]
    shown = 0
    counters: Counter[str] = Counter()
    for row in rows:
        image = root / split / "images" / row["image"]
        boxes, codes = gt_boxes_for(image, names)
        dets = row["detections"]
        pairs = greedy_match(boxes, [d["bbox_px"] for d in dets], iou_thr=0.5)
        by_gt = {gi: di for gi, di in pairs}
        matched = {di for _, di in pairs}
        for di, det in enumerate(dets):
            gi_list = [gi for gi, d in by_gt.items() if d == di]
            if gi_list:
                gi = gi_list[0]
                status = "TP" if det["code"] == codes[gi] else "WRONG"
                gt_code = codes[gi]
            else:
                status = "SPURIOUS"
                gt_code = ""
            counters[status] += 1
            counters[f"reason:{det.get('detection_reason') or 'none'}"] += 1
            if args.only_wrong and status == "TP":
                continue
            if shown < args.limit:
                print(
                    f"{row['image']:<12} {status:<8} gt={gt_code:<9} pred={str(det['code']):<9} "
                    f"conf={det['confidence']} verified={det['verified']} review={det['needs_review']} "
                    f"src={det['source_engine']} reason={det.get('detection_reason') or '-'} bbox={det['bbox_px']}"
                )
                shown += 1
    print(json.dumps(dict(counters.most_common()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
