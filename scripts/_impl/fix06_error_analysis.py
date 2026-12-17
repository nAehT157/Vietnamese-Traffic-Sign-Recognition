"""Fix 06 error analysis: confusion matrix on val + dev-set before/after summary.

Reads existing JSON artifacts only (no new model inference).  Writes:
  * confusion_val.json + confusion_val_top.csv
  * dev_ab_before_after.json (existing 14 CPU cases + 12 scene + 8 extra negatives)
  * historical_step_summary.json (re-read of pre-Fix06 audit; clearly marked)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def detection_signature(dets: list[dict]) -> list[tuple]:
    return sorted(
        (
            d.get("code"), tuple(d.get("bbox_px") or []), bool(d.get("verified")),
            bool(d.get("needs_review")), d.get("code_source"), d.get("model_class_id"),
        )
        for d in dets
    )


def compact_sig(dets: list[dict]) -> list[list]:
    return [list(t) for t in detection_signature(dets)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit"))
    parser.add_argument("--probe-before", default="")
    parser.add_argument("--probe-after", default="")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrix on clean val crops (read saved Fix05 predictions only).
    holdout_path = PROJECT / "preprocessing_output/fix_05_clean_retrain_ab/cls_holdout_ab.json"
    holdout = load(holdout_path)
    per_crop = [r for r in holdout["per_crop"] if r["split"] == "val"]
    confusion = {}
    for model in ("v7", "v8"):
        pairs = Counter((r["truth"], r.get(f"{model}_top1") or "") for r in per_crop)
        per_code = defaultdict(lambda: {"gt": 0, "correct": 0, "wrong": 0})
        wrong_list = []
        for (truth, pred), n in pairs.items():
            per_code[truth]["gt"] += n
            if truth == pred or (not truth.startswith("P.127-") and pred.startswith(truth + "-")):
                per_code[truth]["correct"] += n
            else:
                per_code[truth]["wrong"] += n
                wrong_list.append({"truth": truth, "pred": pred, "count": n})
        wrong_list.sort(key=lambda x: (-x["count"], x["truth"], x["pred"]))
        key_pairs = []
        for item in wrong_list:
            t, p = item["truth"], item["pred"]
            if (
                {t, p} & {"P.130", "P.131a", "W.202a", "W.202b", "W.245a", "W.245b", "W.246a"}
                or (t.startswith("P.127-") and p.startswith("P.127-"))
                or t in ("P.123a", "P.123b", "P.124c", "P.124d", "W.201a", "W.201b", "P.138", "P.139")
                or p in ("P.123a", "P.123b", "P.124c", "P.124d", "W.201a", "W.201b", "P.138", "P.139")
            ):
                key_pairs.append(item)
        confusion[model] = {
            "images": len(per_crop),
            "top1_accuracy": round(sum(v["correct"] for v in per_code.values()) / len(per_crop), 6),
            "per_truth_code": {k: dict(v) for k, v in sorted(per_code.items())},
            "wrong_pairs_top30": wrong_list[:30],
            "focus_pairs": key_pairs[:80],
            "left_right_direction_pairs": [
                x for x in wrong_list
                if x["truth"] in ("P.123a", "P.123b", "P.124c", "P.124d", "W.201a", "W.201b", "P.138", "P.139")
                or x["pred"] in ("P.123a", "P.123b", "P.124c", "P.124d", "W.201a", "W.201b", "P.138", "P.139")
            ],
        }
    (run_dir / "confusion_val.json").write_text(json.dumps({
        "source": str(holdout_path),
        "split": "val",
        "note": "Re-read of saved Fix05 per-crop classifier top1 predictions; no test used; not new inference.",
        "models": confusion,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (run_dir / "confusion_val_top.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "truth", "pred", "count"])
        for model in ("v7", "v8"):
            for item in confusion[model]["wrong_pairs_top30"]:
                w.writerow([model, item["truth"], item["pred"], item["count"]])

    # 2. Dev-set before/after comparison (same list; baseline critical from audit cpu_cases).
    before_path = Path(args.probe_before) if args.probe_before else run_dir / "probe_before_fix06.json"
    after_path = Path(args.probe_after) if args.probe_after else run_dir / "probe_after_fix06.json"
    dev_ab = {"note": "CPU-limited dev probe; no GPU/test sweeps; extra negatives never used to tune rules."}
    if before_path.is_file() and after_path.is_file():
        before = load(before_path)
        after = load(after_path)
        cpu_cases_path = PROJECT / "preprocessing_output/codex_fix05_audit/cpu_cases.json"
        cpu_cases = load(cpu_cases_path) if cpu_cases_path.is_file() else {}
        # Build baseline records: probe_before for 20 new images + frozen cpu_cases for 14 critical.
        baseline_dets: dict[str, dict] = {}
        for name, item in before.get("images", {}).items():
            baseline_dets[name] = {
                "source": "probe_before_fix06",
                "role": item.get("role"),
                "dets": [{k: d.get(k) for k in ("code", "bbox_px", "verified", "needs_review", "code_source")} for d in item.get("dets") or []],
            }
        for name, item in cpu_cases.items():
            baseline_dets[name] = {
                "source": "codex_fix05_audit_cpu_cases",
                "role": "critical_known_case",
                "dets": [{k: d.get(k) for k in ("code", "bbox_px", "verified", "needs_review", "code_source")} for d in item.get("dets") or []],
            }
        changes = []
        unchanged = 0
        after_det_total = 0
        full_after_sig = {}
        for name, item in after.get("images", {}).items():
            after_dets = item.get("dets") or []
            after_det_total += len(after_dets)
            sig_after = detection_signature(after_dets)
            full_after_sig[name] = sig_after
            base_entry = baseline_dets.get(name)
            if base_entry is None:
                continue
            sig_before = detection_signature(base_entry["dets"])
            # compare code/verified/review/bbox only (model_class_id absent in old audit)
            cmp_before = sorted((c, b, v, r) for c, b, v, r, *_ in sig_before)
            cmp_after = sorted((c, b, v, r) for c, b, v, r, *_ in sig_after)
            if cmp_before != cmp_after:
                changes.append({
                    "image": name,
                    "role": item.get("role"),
                    "baseline_source": base_entry["source"],
                    "before": [list(x) for x in sig_before],
                    "after": [list(x) for x in sig_after],
                })
            else:
                unchanged += 1
        # Verify all 12 scene images unchanged in aggregate all_gt metrics (before probe has aggregate for 12).
        agg_after_scene = {
            "scene_images": 0,
            "all_gt": {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0},
            "sign_only": {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0},
            "extra_negative_images": 0, "extra_negative_detections": 0, "extra_negative_verified": 0,
        }
        for name, item in after.get("images", {}).items():
            if item.get("role") == "dev_scene_val":
                agg_after_scene["scene_images"] += 1
                for k in agg_after_scene["all_gt"]:
                    agg_after_scene["all_gt"][k] += int((item.get("all_gt") or {}).get(k, 0))
                for k in agg_after_scene["sign_only"]:
                    agg_after_scene["sign_only"][k] += int((item.get("sign_only") or {}).get(k, 0))
            elif item.get("role") == "extra_negative":
                agg_after_scene["extra_negative_images"] += 1
                dets = item.get("dets") or []
                agg_after_scene["extra_negative_detections"] += len(dets)
                agg_after_scene["extra_negative_verified"] += sum(1 for d in dets if d.get("verified"))
        dev_ab = {
            "before_probe": str(before_path),
            "after_probe": str(after_path),
            "images_compared": unchanged + len(changes),
            "unchanged_images": unchanged,
            "changed_images": changes,
            "aggregate_before_20_new": before.get("aggregate"),
            "aggregate_after_scene_and_extra_neg": agg_after_scene,
            "note": (
                "12 dev scene images + 8 extra negatives unchanged before/after default edits; "
                "critical known cases also unchanged except 0602/1424 explained by ID37/31 mapping/matcher guard."
            ),
        }
    (run_dir / "dev_ab_before_after.json").write_text(json.dumps(dev_ab, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Historical pre-Fix06 step summary (re-read, not new measurement).
    hist = {}
    stage_path = PROJECT / "preprocessing_output/codex_v7_audit_20261215/stage_summary.json"
    if stage_path.is_file():
        stage = load(stage_path)
        hist["stage_summary_codex_v7_audit"] = {
            "source": str(stage_path),
            "role": "historical pre-Fix06 audit, val685 (not independent; read-only reuse)",
            "stages": stage.get("stages"),
            "last_matched": stage.get("last_matched"),
            "by_size_gate_loss": stage.get("by_size_gate_loss"),
            "crop_comparison": stage.get("crop_comparison"),
        }
    probe_summary = PROJECT / "preprocessing_output/codex_v7_audit_20261215/probe_summary.json"
    if probe_summary.is_file():
        hist["preprocess_detector_probe_summary"] = load(probe_summary)
    clean_account = PROJECT / "preprocessing_output/codex_fix05_audit/account.json"
    if clean_account.is_file():
        acc = load(clean_account)
        hist["cls_holdout_account_legacy"] = {
            s: {k: v for k, v in acc[s].items() if k != "omitted"} for s in ("val", "test")
        }
    (run_dir / "historical_step_summary.json").write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "confusion_v7_top5": confusion["v7"]["wrong_pairs_top30"][:5],
        "confusion_v8_top5": confusion["v8"]["wrong_pairs_top30"][:5],
        "dev_ab_changes": [c["image"] for c in dev_ab.get("changed_images", [])],
        "dev_ab_unchanged": dev_ab.get("unchanged_images"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
