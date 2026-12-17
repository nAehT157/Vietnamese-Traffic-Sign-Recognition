"""Fix 06: compute coverage/unconditional accuracy from existing Fix05 per-crop predictions.

Reads saved Fix05 cls_holdout_ab.json (per_crop predictions) and complete box
accounting generated from the actual clean_det_v2 labels.  Does not rewrite the
old artifact; writes a new JSON + CSV under the caller-provided output dir.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PROJECT))
from scripts._impl.eval_cls_clean_holdout import match_code  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved-ab", default=str(PROJECT / "preprocessing_output/fix_05_clean_retrain_ab/cls_holdout_ab.json"))
    parser.add_argument("--accounting", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit/cls_box_accounting.json"))
    parser.add_argument("--out-json", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit/cls_holdout_coverage_recomputed.json"))
    parser.add_argument("--out-csv", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit/cls_holdout_coverage_recomputed.csv"))
    args = parser.parse_args(argv)

    ab = json.loads(Path(args.saved_ab).read_text(encoding="utf-8"))
    acc = json.loads(Path(args.accounting).read_text(encoding="utf-8"))["box_accounting"]
    rows = ab["per_crop"]
    coverage = {}
    csv_rows = []
    for split in ("val", "test"):
        srows = [r for r in rows if r["split"] == split]
        a = acc[split]
        eligible = int(a["eligible_boxes"])
        scored = len(srows)
        entry = {
            "total_boxes": int(a["total_boxes"]),
            "out_of_scope_boxes": int(a["out_of_scope_boxes"]),
            "eligible_boxes": eligible,
            "scored_boxes": scored,
            "unassessed_eligible_boxes": max(0, eligible - scored),
            "skipped_by_reason": a["skipped_by_reason"],
            "coverage_on_eligible": round(scored / eligible, 6) if eligible else None,
            "coverage_on_total": round(scored / int(a["total_boxes"]), 6) if a["total_boxes"] else None,
            "balanced": bool(a.get("balanced_at_extract")),
            "models": {},
        }
        for prefix, label in (("v7", "v7"), ("v8", "v8")):
            top1 = sum(1 for r in srows if r.get("v7_top1_match" if prefix == "v7" else "v8_top1_match"))
            top5 = sum(1 for r in srows if any(
                match_code(r["truth"], p)
                for p in (r.get(f"{prefix}_top5") or [])
            ))
            entry["models"][label] = {
                "top1_scored": round(top1 / scored, 6) if scored else None,
                "top5_scored": round(top5 / scored, 6) if scored else None,
                "top1_all_eligible": round(top1 / eligible, 6) if eligible else None,
                "top5_all_eligible": round(top5 / eligible, 6) if eligible else None,
                "hits_top1": top1,
                "hits_top5": top5,
                "unassessed_eligible": max(0, eligible - scored),
            }
            csv_rows.append({
                "split": split, "model": label, "total_boxes": entry["total_boxes"],
                "out_of_scope_boxes": entry["out_of_scope_boxes"],
                "eligible_boxes": eligible, "scored_boxes": scored,
                "unassessed_eligible": entry["unassessed_eligible_boxes"],
                "coverage_on_eligible": entry["coverage_on_eligible"],
                "top1_scored": entry["models"][label]["top1_scored"],
                "top5_scored": entry["models"][label]["top5_scored"],
                "top1_all_eligible": entry["models"][label]["top1_all_eligible"],
                "top5_all_eligible": entry["models"][label]["top5_all_eligible"],
                "skipped_reasons_json": json.dumps(entry["skipped_by_reason"], ensure_ascii=False),
            })
        coverage[split] = entry
    # combined all splits
    tot_total = sum(coverage[s]["total_boxes"] for s in ("val", "test"))
    tot_elig = sum(coverage[s]["eligible_boxes"] for s in ("val", "test"))
    tot_scored = sum(coverage[s]["scored_boxes"] for s in ("val", "test"))
    combined = {
        "total_boxes": tot_total,
        "out_of_scope_boxes": tot_total - tot_elig,
        "eligible_boxes": tot_elig,
        "scored_boxes": tot_scored,
        "unassessed_eligible_boxes": tot_elig - tot_scored,
        "skipped_by_reason": dict(sum((Counter(coverage[s]["skipped_by_reason"]) for s in ("val", "test")), Counter())),
        "coverage_on_eligible": round(tot_scored / tot_elig, 6),
        "coverage_on_total": round(tot_scored / tot_total, 6),
        "models": {},
    }
    for label in ("v7", "v8"):
        h1 = sum(coverage[s]["models"][label]["hits_top1"] for s in ("val", "test"))
        h5 = sum(coverage[s]["models"][label]["hits_top5"] for s in ("val", "test"))
        combined["models"][label] = {
            "top1_scored": round(h1 / tot_scored, 6),
            "top5_scored": round(h5 / tot_scored, 6),
            "top1_all_eligible": round(h1 / tot_elig, 6),
            "top5_all_eligible": round(h5 / tot_elig, 6),
            "hits_top1": h1, "hits_top5": h5,
        }
    payload = {
        "schema": "fix06-cls-coverage-recomputed-v1",
        "source_ab": args.saved_ab,
        "source_accounting": args.accounting,
        "note": (
            "Re-read of saved Fix05 per-crop predictions processed with fixed "
            "all-box accounting (legacy Fix05 code map for unresolved ID37/31). "
            "No new inference; old artifact untouched."
        ),
        "splits": coverage,
        "combined": combined,
    }
    out = Path(args.out_json); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with Path(args.out_csv).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print(json.dumps(payload["combined"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
