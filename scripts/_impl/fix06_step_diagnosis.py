"""Export per-GT step diagnosis from the existing pre-Fix06 audit JSON.

Read-only reuse of codex_v7_audit_20261215/gt_diagnosis.json (val685, not an
independent confirmation set). No model inference. Writes versioned JSON/CSV
under the Fix 06 run directory so every missed/wrong GT has a step trail.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit"))
    parser.add_argument("--audit-dir", default=str(PROJECT / "preprocessing_output/codex_v7_audit_20261215"))
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    audit_dir = Path(args.audit_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    source = audit_dir / "gt_diagnosis.json"
    stage_source = audit_dir / "stage_summary.json"
    rows = load(source)
    stage_summary = load(stage_source)

    results = Counter(str(r.get("result")) for r in rows)
    changes = Counter(str(r.get("change")) for r in rows)
    attributions = Counter(str(r.get("attribution")) for r in rows)
    transitions = []
    previous_matches = [bool(r["stages"][0] == r["code"]) for r in rows]
    matched_by_stage = {"S0": sum(previous_matches)}
    for j in range(1, 11):
        current = [bool(r["stages"][j] == r["code"]) for r in rows]
        gained = sum(1 for a, b in zip(previous_matches, current) if not a and b)
        lost = sum(1 for a, b in zip(previous_matches, current) if a and not b)
        transitions.append({"from": f"S{j-1}", "to": f"S{j}", "gained": gained, "lost": lost})
        matched_by_stage[f"S{j}"] = sum(current)
        previous_matches = current

    by_size = {}
    for bucket in sorted({str(r.get("bucket")) for r in rows}):
        subset = [r for r in rows if str(r.get("bucket")) == bucket]
        by_size[bucket] = {
            "total": len(subset),
            "result": dict(Counter(str(r.get("result")) for r in subset)),
            "wrong_code_rows": [
                {"image": r["image"], "gt": r["gt"], "truth": r["code"], "pred": r["final"]}
                for r in subset if r.get("result") == "wrong"
            ],
        }

    payload = {
        "schema": "fix06-step-diagnosis-v1",
        "source_gt_diagnosis": str(source),
        "source_stage_summary": str(stage_source),
        "scope": "historical pre-Fix06 val685 audit (not independent; read-only reuse, no new inference)",
        "total_gt": len(rows),
        "result_counts": dict(results),
        "change_counts_vs_previous_final": dict(changes),
        "attribution_counts": dict(attributions),
        "matched_by_stage": matched_by_stage,
        "transitions": transitions,
        "last_matched_summary": stage_summary.get("last_matched"),
        "by_size": by_size,
        "by_size_gate_loss_S7_to_S8": stage_summary.get("by_size_gate_loss"),
        "crop_comparison_probe": stage_summary.get("crop_comparison"),
        "wrong_code_rows": stage_summary.get("wrong") or [
            {"image": r["image"], "gt": r["gt"], "truth": r["code"], "pred": r["final"]}
            for r in rows if r.get("result") == "wrong"
        ],
        "note": "Each row keeps S0..S10 matched code so wrong-code GT (7) is distinct from missed-box GT.",
    }
    (run_dir / "val685_step_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    stage_names = [f"S{j}" for j in range(11)]
    with (run_dir / "val685_gt_step_diagnosis.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image", "gt", "class_id", "truth_code", "box_px", "size_bucket", "final_code", "prev_final",
            "result", "attribution", "change_vs_prev", *stage_names,
        ])
        for r in rows:
            writer.writerow([
                r["image"], r["gt"], r.get("id"), r["code"], r.get("px"), r.get("bucket"),
                r.get("final"), r.get("prev"), r.get("result"), r.get("attribution"), r.get("change"),
                *[r["stages"][j] or "" for j in range(11)],
            ])
    print(json.dumps({
        "total_gt": len(rows),
        "result_counts": dict(results),
        "matched_by_stage": matched_by_stage,
        "transitions": [t for t in transitions if t["gained"] or t["lost"]],
        "wrong_rows": len(payload["wrong_code_rows"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
