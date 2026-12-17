"""Fix 08: measure proposal-line TP losses at S1->S2 and S7->S8 by GT size.

Reads the stored Fix 07 B1 val685 trace (no new inference) and writes a JSON +
CSV report plus the detailed 1424 stage row.  Per-GT state is read from
``matched_codes`` (aligned with ``gt_codes``/``gt_sizes``); ``_detected`` in the
trace stores matched detection indices, not GT indices, so it is not used for
per-bin attribution.  Surplus boxes do not have per-box sizes in the stored
trace, so the number of surplus boxes avoided is reported at aggregate level
from the stage summaries.  A separate stored run (s7_s8_loss.json, different
source run) is attached as an explicitly labelled supplement.

Run:
    .venv\\Scripts\\python.exe scripts\\_impl\\fix08_stage_loss_report.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE = PROJECT / "preprocessing_output" / "fix_07_post_train_ab" / "val685_b1_green_guide.json"
DEFAULT_SUPPLEMENT = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14" / "s7_s8_loss.json"
DEFAULT_OUT = PROJECT / "preprocessing_output" / "fix_08" / "20261216_fix08_recognition"

SIZE_BINS = ("<12", "12-<20", "20-<30", ">=30")


def _size_bin(size: float) -> str:
    if size < 12:
        return "<12"
    if size < 20:
        return "12-<20"
    if size < 30:
        return "20-<30"
    return ">=30"


def _stage_map(image: dict[str, Any]) -> dict[str, dict[str, Any]]:
    stages = image.get("stages", {})
    if isinstance(stages, dict):
        return {str(key): value for key, value in stages.items()}
    return {str(item["stage"]): item for item in stages}


def _pair_report(images: list[dict[str, Any]], stages: dict[str, Any], src: str, dst: str) -> dict[str, Any]:
    summary_src = next(s for s in stages["_summary"] if s["stage"] == src)
    summary_dst = next(s for s in stages["_summary"] if s["stage"] == dst)

    lost_total = 0
    lost_tp = 0
    lost_wrong = 0
    recovered_total = 0
    recovered_tp = 0
    recovered_wrong = 0
    wrong_to_tp = 0
    tp_to_wrong = 0
    lost_by_bin: dict[str, Counter] = {b: Counter() for b in SIZE_BINS}
    recovered_by_bin: dict[str, Counter] = {b: Counter() for b in SIZE_BINS}
    lost_by_code = Counter()
    images_with_loss = 0
    examples: list[dict[str, Any]] = []
    lost_indices: dict[str, list[int]] = {}

    for image in images:
        per_stage = _stage_map(image)
        a = per_stage.get(src)
        b = per_stage.get(dst)
        if not a or not b:
            continue
        codes_a = a.get("matched_codes") or []
        codes_b = b.get("matched_codes") or []
        gt_codes = image.get("gt_codes") or []
        gt_sizes = image.get("gt_sizes") or []
        row_lost: list[int] = []
        for index, gt_code_raw in enumerate(gt_codes):
            gt_code = str(gt_code_raw)
            ca = codes_a[index] if index < len(codes_a) else None
            cb = codes_b[index] if index < len(codes_b) else None
            bin_name = _size_bin(float(gt_sizes[index])) if index < len(gt_sizes) else "unknown"
            if ca is not None and cb is None:
                is_tp = str(ca) == gt_code
                lost_total += 1
                lost_by_bin.setdefault(bin_name, Counter())["lost_matched"] += 1
                if is_tp:
                    lost_tp += 1
                    lost_by_bin[bin_name]["lost_tp"] += 1
                else:
                    lost_wrong += 1
                    lost_by_bin[bin_name]["lost_wrong"] += 1
                lost_by_code[gt_code] += 1
                row_lost.append(index)
                if len(examples) < 60:
                    examples.append(
                        {
                            "image": image.get("image"),
                            "gt_index": index,
                            "gt_code": gt_code,
                            "gt_size": gt_sizes[index] if index < len(gt_sizes) else None,
                            "size_bin": bin_name,
                            "pred_code": ca,
                            "is_tp": is_tp,
                        }
                    )
            elif ca is None and cb is not None:
                recovered_total += 1
                recovered_by_bin.setdefault(bin_name, Counter())["recovered_matched"] += 1
                if str(cb) == gt_code:
                    recovered_tp += 1
                    recovered_by_bin[bin_name]["recovered_tp"] += 1
                else:
                    recovered_wrong += 1
                    recovered_by_bin[bin_name]["recovered_wrong"] += 1
            elif ca is not None and cb is not None and str(ca) != str(cb):
                a_tp = str(ca) == gt_code
                b_tp = str(cb) == gt_code
                if not a_tp and b_tp:
                    wrong_to_tp += 1
                elif a_tp and not b_tp:
                    tp_to_wrong += 1
        if row_lost:
            images_with_loss += 1
            lost_indices[str(image.get("image"))] = row_lost

    def _delta(key: str) -> int:
        return int(summary_src.get(key, 0)) - int(summary_dst.get(key, 0))

    det_dropped = _delta("det")
    matched_lost_agg = _delta("matched")
    tp_lost_agg = _delta("tp")
    wrong_lost_agg = _delta("wrong")
    surplus_avoided = _delta("spurious")
    reconciled_tp_lost = lost_tp - recovered_tp - wrong_to_tp + tp_to_wrong
    reconciled_matched_lost = lost_total - recovered_total

    return {
        "from_stage": src,
        "to_stage": dst,
        "aggregate": {
            "src": {k: summary_src.get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
            "dst": {k: summary_dst.get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")},
            "det_dropped": det_dropped,
            "matched_lost": matched_lost_agg,
            "tp_lost": tp_lost_agg,
            "wrong_lost": wrong_lost_agg,
            "surplus_boxes_avoided": surplus_avoided,
            "reconciliation": {
                "per_gt_matched_lost": lost_total,
                "per_gt_matched_recovered": recovered_total,
                "net_matched_lost": reconciled_matched_lost,
                "per_gt_lost_tp": lost_tp,
                "per_gt_recovered_tp": recovered_tp,
                "wrong_to_tp": wrong_to_tp,
                "tp_to_wrong": tp_to_wrong,
                "net_tp_lost": reconciled_tp_lost,
                "check_matched_lost": (
                    det_dropped == matched_lost_agg + surplus_avoided
                    and reconciled_matched_lost == matched_lost_agg
                ),
                "check_tp_lost": reconciled_tp_lost == tp_lost_agg,
            },
            "surplus_box_size_note": (
                "Stored per-image stage rows do not carry surplus-box sizes; "
                "surplus removal is aggregate only."
            ),
            "bins_src": summary_src.get("bins"),
            "bins_dst": summary_dst.get("bins"),
            "bins_tp_lost": {
                b: int((summary_src.get("bins") or {}).get(b, {}).get("tp", 0))
                - int((summary_dst.get("bins") or {}).get(b, {}).get("tp", 0))
                for b in SIZE_BINS
            },
            "bins_matched_lost": {
                b: int((summary_src.get("bins") or {}).get(b, {}).get("matched", 0))
                - int((summary_dst.get("bins") or {}).get(b, {}).get("matched", 0))
                for b in SIZE_BINS
            },
        },
        "per_image": {
            "images_with_loss": images_with_loss,
            "lost_matched_total": lost_total,
            "lost_tp": lost_tp,
            "lost_wrong": lost_wrong,
            "recovered_matched_total": recovered_total,
            "recovered_tp": recovered_tp,
            "recovered_wrong": recovered_wrong,
            "wrong_to_tp": wrong_to_tp,
            "tp_to_wrong": tp_to_wrong,
            "by_size_bin": {
                b: {k: int(v) for k, v in sorted(lost_by_bin.get(b, Counter()).items())}
                for b in SIZE_BINS
            },
            "recovered_by_size_bin": {
                b: {k: int(v) for k, v in sorted(recovered_by_bin.get(b, Counter()).items())}
                for b in SIZE_BINS
            },
            "by_gt_code": dict(lost_by_code.most_common()),
            "examples": examples,
            "lost_indices_sample": dict(list(lost_indices.items())[:20]),
        },
    }


def _case_1424(doc: dict[str, Any]) -> dict[str, Any] | None:
    for image in doc.get("images", []):
        name = str(image.get("image", ""))
        if name.endswith("1424.jpg") or name == "1424.jpg":
            stage_rows = []
            per_stage = _stage_map(image)
            for stage_name in sorted(per_stage.keys(), key=lambda n: int(n.split("_", 1)[0][1:])):
                stage = per_stage[stage_name]
                stage_rows.append(
                    {
                        "stage": stage.get("stage") or stage_name,
                        "det": stage.get("det"),
                        "tp": stage.get("tp"),
                        "wrong": stage.get("wrong"),
                        "missed": stage.get("missed"),
                        "spurious": stage.get("spurious"),
                        "matched_codes": stage.get("matched_codes"),
                    }
                )
            final = image.get("final") or {}
            return {
                "image": name,
                "gt_codes": image.get("gt_codes"),
                "gt_ids": image.get("gt_ids"),
                "gt_sizes": image.get("gt_sizes"),
                "stages": stage_rows,
                "final": final,
                "proposal_rejections": image.get("proposal_rejections"),
                "detections": [
                    {k: v for k, v in det.items() if k != "template_data_url"}
                    for det in image.get("detections", [])
                ],
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--supplement", type=Path, default=DEFAULT_SUPPLEMENT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    doc = json.loads(args.trace.read_text(encoding="utf-8"))
    raw_stages = doc.get("stages") or []
    images = doc.get("images") or []
    staged = {"_summary": raw_stages}
    report: dict[str, Any] = {
        "schema": "fix08.stage-loss-report.v1",
        "source_trace": str(args.trace),
        "source_role": "Fix 07 B1 val685 stored trace (no new inference)",
        "total_images": len(images),
        "total_gt": raw_stages[-1].get("gt") if raw_stages else None,
        "pairs": {},
        "case_1424": _case_1424(doc),
    }
    for src, dst in (
        ("S1_yolo_base_ms_tile_raw", "S2_after_min_side"),
        ("S7_after_classifier", "S8_after_color_gate"),
    ):
        report["pairs"][f"{src}->{dst}"] = _pair_report(images, staged, src, dst)

    if args.supplement.exists():
        supp = json.loads(args.supplement.read_text(encoding="utf-8"))
        val = supp.get("val") or {}
        report["supplement_s7_s8_other_run"] = {
            "source": str(args.supplement),
            "source_json": val.get("source_json"),
            "note": (
                "Different stored run (upload_ablation_val_gpu_final.json / Fix 06 audit), "
                "not mixed with the B1 val685 numbers; includes box-level size bins."
            ),
            "s7": val.get("s7"),
            "s8": val.get("s8"),
            "lost_boxes": val.get("lost_boxes"),
            "lost_tp": val.get("lost_tp"),
            "by_size_bin": val.get("by_size_bin"),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "stage_loss_proposal_lines.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = args.out_dir / "stage_loss_proposal_lines.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "pair", "size_bin", "src_tp", "dst_tp", "tp_lost_agg",
            "lost_tp_per_image", "lost_wrong_per_image", "lost_matched_per_image",
            "surplus_boxes_avoided_agg",
        ])
        for pair_key, pair in report["pairs"].items():
            agg = pair["aggregate"]
            per = pair["per_image"]
            for b in SIZE_BINS:
                bin_src = int((agg.get("bins_src") or {}).get(b, {}).get("tp", 0))
                bin_dst = int((agg.get("bins_dst") or {}).get(b, {}).get("tp", 0))
                lost_bin = per["by_size_bin"].get(b) or {}
                writer.writerow([
                    pair_key, b, bin_src, bin_dst, agg["bins_tp_lost"][b],
                    lost_bin.get("lost_tp", 0),
                    lost_bin.get("lost_wrong", 0),
                    lost_bin.get("lost_matched", 0),
                    agg["surplus_boxes_avoided"],
                ])

    print(json.dumps({
        "json": str(json_path),
        "csv": str(csv_path),
        "pairs": {
            key: {
                "tp_lost": value["aggregate"]["tp_lost"],
                "matched_lost": value["aggregate"]["matched_lost"],
                "wrong_lost": value["aggregate"]["wrong_lost"],
                "surplus_boxes_avoided": value["aggregate"]["surplus_boxes_avoided"],
                "bins_tp_lost": value["aggregate"]["bins_tp_lost"],
                "reconciliation": value["aggregate"]["reconciliation"],
            }
            for key, value in report["pairs"].items()
        },
        "case_1424_present": report["case_1424"] is not None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
