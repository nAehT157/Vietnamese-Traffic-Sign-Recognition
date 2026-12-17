"""Stage 3.3 — assemble A/B comparison, strict-unseen metrics and HARD GATES.

Reads:
  - preprocessing_output/stage3_3_c2_recall_tiling/ab_quick/{B0,A1,A2,A3,A4}.json
  - preprocessing_output/stage3_3_c2_recall_tiling/ab_quick/ab_quick_summary.json
  - preprocessing_output/stage2_3_final_ab/test_C2_det_v3_cls_v9.json  (B0 full test)
  - preprocessing_output/stage2_3_final_ab/strictly_unseen_subset.json
  - preprocessing_output/stage3_3_c2_recall_tiling/full_test_<winner>.json
  - web_ab_visuals/visuals_manifest.json (optional)
Writes:
  - preprocessing_output/stage3_3_c2_recall_tiling/ab_analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.eval_clean_holdout_fix05 import _aggregate_rows  # noqa: E402

STAGE = PROJECT / "preprocessing_output" / "stage3_3_c2_recall_tiling"
QUICK_DIR = STAGE / "ab_quick"
STAGE23 = PROJECT / "preprocessing_output" / "stage2_3_final_ab"
BASELINE_FULL = STAGE23 / "test_C2_det_v3_cls_v9.json"
UNSEEN_SUBSET = STAGE23 / "strictly_unseen_subset.json"

# Hard-gate constants from PROMPT_OPENCODE_STAGE3_3_C2_RECALL_AND_TILING.md
B0_FULL_SIGN_ONLY_E2E_RECALL = 0.8841
B0_FULL_SIGN_ONLY_TP = 2434
B0_FULL_SIGN_ONLY_PRECISION = 0.9376
B0_FULL_VERIFIED_PRECISION = 0.9696
B0_FULL_VERIFIED_TP = 1723
UNSEEN_MIN_E2E_RECALL = 0.8690
UNSEEN_MIN_TP = 73
UNSEEN_MIN_VERIFIED_PRECISION = 0.98
FULL_MAX_MS = 550.0
FAST_STREAM_MAX_MS = 200.0


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def subset_summary(full_payload: dict, names: set[str]) -> dict:
    sub_rows = [r for r in full_payload["images"] if r.get("image") in names]
    agg = _aggregate_rows(sub_rows) if sub_rows else {}
    return {
        "images": len(sub_rows),
        "sign_only": agg.get("sign_only", {}),
        "sign_only_verified": agg.get("sign_only_verified", {}),
        "all_gt": agg.get("all_gt", {}),
        "all_gt_verified": agg.get("all_gt_verified", {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner", required=True)
    parser.add_argument("--full-json", default="")
    parser.add_argument("--out-json", default=str(STAGE / "ab_analysis.json"))
    args = parser.parse_args(argv)
    winner = args.winner
    full_path = Path(args.full_json).resolve() if args.full_json else (STAGE / f"full_test_{winner}.json").resolve()
    if not full_path.is_file():
        raise SystemExit(f"missing full-test JSON: {full_path}")

    # ---- Quick A/B table ----
    quick_summary = load_json(QUICK_DIR / "ab_quick_summary.json")
    quick_table = {}
    for key, row in quick_summary["configs"].items():
        qpath = QUICK_DIR / f"{key}.json"
        qpayload = load_json(qpath) if qpath.is_file() else {}
        real_images = (qpayload.get("real_eval_images") or {}).get("images") or []
        dense = [
            {
                "image": r["image"],
                "detections": r["detections_count"],
                "verified": r["verified_count"],
                "codes": [d.get("code") for d in (r.get("detections") or [])],
            }
            for r in real_images if r.get("dense_focus")
        ]
        quick_table[key] = {
            "config": row["config"],
            "negatives_extra_50": row["negatives_extra_50"],
            "negatives100": row["negatives100"],
            "real_eval_images": row["real_eval_images"],
            "dense_focus_images": dense,
            "regressions_all": row["regressions_all"],
            "regression_flags": {
                "preview_700x367": row["preview_pass"],
                "preview_r308b": row["preview_r308b"],
                "constructed_board_316x166": bool(
                    ((qpayload.get("regression_checks") or {}).get("constructed_board_316x166") or {}).get("pass")
                ),
                "constructed_board_700x367": bool(
                    ((qpayload.get("regression_checks") or {}).get("constructed_board_700x367") or {}).get("pass")
                ),
                "duong_sat": row["duong_sat_pass"],
                "gate_recognition_ab": row["gate_recognition_ab_pass"],
                "value_conflict_50": row["value_conflict_50_pass"],
                "debug_parity": row["debug_parity_pass"],
            },
        }

    # ---- Full test baseline vs winner ----
    baseline = load_json(BASELINE_FULL)
    winner_payload = load_json(full_path)
    unseen_payload = load_json(UNSEEN_SUBSET)
    unseen_names = set(unseen_payload["strictly_unseen_by_C0_names"])
    base_full = {
        "sign_only": baseline["summary"]["sign_only"],
        "sign_only_verified": baseline["summary"]["sign_only_verified"],
        "all_gt": baseline["summary"]["all_gt"],
        "all_gt_verified": baseline["summary"]["all_gt_verified"],
        "directional_sign_only": baseline["summary"].get("directional_sign_only"),
        "ms_per_image": baseline.get("ms_per_image"),
        "elapsed_s": baseline.get("elapsed_s"),
        "strictly_unseen_by_C0_65": subset_summary(baseline, unseen_names),
    }
    win_full = {
        "sign_only": winner_payload["summary"]["sign_only"],
        "sign_only_verified": winner_payload["summary"]["sign_only_verified"],
        "all_gt": winner_payload["summary"]["all_gt"],
        "all_gt_verified": winner_payload["summary"]["all_gt_verified"],
        "directional_sign_only": winner_payload["summary"].get("directional_sign_only"),
        "ms_per_image": winner_payload.get("ms_per_image"),
        "elapsed_s": winner_payload.get("elapsed_s"),
        "strictly_unseen_by_C0_65": subset_summary(winner_payload, unseen_names),
        "fast_stream_eval": winner_payload.get("fast_stream_eval"),
        "models": winner_payload.get("models"),
        "config_key": winner_payload.get("config_key"),
        "stage3_3_config": winner_payload.get("stage3_3_config"),
        "inference_errors": winner_payload.get("inference_errors"),
    }

    # ---- Hard gates ----
    wq = quick_table[winner]
    neg_extra = wq["negatives_extra_50"]
    neg100 = wq["negatives100"]
    # Inspect the verified detections in the 100-image hard-negative manifest:
    # bg_00012.jpg contains a real R.415a sign (documented since Stage 2.3 and
    # excluded from the 149 true negatives).  Count only true-negative verified
    # detections as verified_fp while keeping the raw count visible.
    winner_quick_payload = load_json(QUICK_DIR / f"{winner}.json")
    neg100_known_exception_dets = 0
    neg100_true_fp = 0
    for r in (winner_quick_payload.get("negatives100", {}).get("images") or []):
        verified_in_row = [
            d for d in (r.get("detections") or [])
            if bool(d.get("verified")) and not bool(d.get("needs_review"))
        ]
        if r.get("image") == "bg_00012.jpg":
            neg100_known_exception_dets += sum(
                1 for d in verified_in_row if str(d.get("code") or "") == "R.415a"
            )
            neg100_true_fp += sum(
                1 for d in verified_in_row if str(d.get("code") or "") != "R.415a"
            )
        else:
            neg100_true_fp += len(verified_in_row)
    ws = win_full["sign_only"]
    wv = win_full["sign_only_verified"]
    wu = win_full["strictly_unseen_by_C0_65"]
    wus = wu["sign_only"]
    wuv = wu["sign_only_verified"]
    vp = float(wv.get("precision") or 0.0)
    u_vp = float(wuv.get("precision") or 0.0)
    dense_base = {d["image"]: d["detections"] for d in quick_table["B0"]["dense_focus_images"]}
    dense_win = {d["image"]: d["detections"] for d in wq["dense_focus_images"]}
    visuals_manifest_path = STAGE / "web_ab_visuals" / "visuals_manifest.json"
    visuals_manifest = load_json(visuals_manifest_path) if visuals_manifest_path.is_file() else {}
    visual_count = int(visuals_manifest.get("image_count") or 0)
    fast_eval = win_full.get("fast_stream_eval") or {}
    fast_mean = fast_eval.get("mean_ms")
    gates = [
        {
            "id": 1,
            "gate": "negatives_extra_50 (50 images): verified_fp == 0 and total_detections <= 1",
            "pass": bool(neg_extra["verified"] == 0 and neg_extra["detections"] <= 1),
            "details": {
                "images": neg_extra["images"],
                "detections": neg_extra["detections"],
                "verified_fp": neg_extra["verified"],
                "images_with_detections": neg_extra["images_with_detections"],
                "preferred_zero_of_50": bool(neg_extra["detections"] == 0),
            },
        },
        {
            "id": 2,
            "gate": (
                "negatives100 (100 images): true-negative verified_fp == 0 "
                "and total_detections <= 2"
            ),
            "pass": bool(
                neg100_true_fp == 0 and neg100["detections"] <= 2
            ),
            "details": {
                "images": neg100["images"],
                "detections": neg100["detections"],
                "raw_verified_in_100": neg100["verified"],
                "verified_fp_true_negatives": neg100_true_fp,
                "known_real_sign_exception": {
                    "image": "bg_00012.jpg",
                    "detection": "R.415a verified (real traffic sign in image; "
                                 "documented as non-negative exception since Stage 2.3, "
                                 "excluded from the 149 true negatives)",
                },
                "true_negatives_149": {
                    "images": 149,
                    "detections": (
                        quick_table[winner]["negatives_extra_50"]["detections"]
                        + neg100["detections"]
                        - neg100_known_exception_dets
                    ),
                    "verified_fp": neg100_true_fp,
                },
                "images_with_detections": neg100["images_with_detections"],
                "preferred_zero_of_100": bool(neg100["detections"] == 0),
            },
        },
        {
            "id": 3.1,
            "gate": "clean_det_v3/test E2E Recall > 88.41% and TP > 2434 (sign-only 2753 GT)",
            "pass": bool(float(ws["end_to_end_recall"]) > B0_FULL_SIGN_ONLY_E2E_RECALL and int(ws["tp"]) > B0_FULL_SIGN_ONLY_TP),
            "details": {
                "baseline_e2e_recall": base_full["sign_only"]["end_to_end_recall"],
                "winner_e2e_recall": ws["end_to_end_recall"],
                "baseline_tp": base_full["sign_only"]["tp"],
                "winner_tp": ws["tp"],
                "gt": ws.get("gt"),
            },
        },
        {
            "id": 3.2,
            "gate": "clean_det_v3/test Precision drop <= 0.80 pp (>= 92.96%)",
            "pass": bool(float(ws["precision"]) >= 0.9296),
            "details": {
                "baseline_precision": base_full["sign_only"]["precision"],
                "winner_precision": ws["precision"],
                "delta_pp": round((float(ws["precision"]) - float(base_full["sign_only"]["precision"])) * 100.0, 3),
            },
        },
        {
            "id": 3.3,
            "gate": "clean_det_v3/test Verified Precision >= 96.50% and Verified TP not decrease",
            "pass": bool(vp >= 0.965 and int(wv["tp"]) >= int(base_full["sign_only_verified"]["tp"])),
            "details": {
                "baseline_verified_precision": base_full["sign_only_verified"]["precision"],
                "winner_verified_precision": wv["precision"],
                "baseline_verified_tp": base_full["sign_only_verified"]["tp"],
                "winner_verified_tp": wv["tp"],
                "winner_verified_det": wv["det"],
            },
        },
        {
            "id": 3.4,
            "gate": "65 strictly-unseen by C0 (84 GT): E2E Recall >= 86.90% (>=73/84), Verified Precision >= 98.0%",
            "pass": bool(
                float(wus["end_to_end_recall"]) >= UNSEEN_MIN_E2E_RECALL
                and int(wus["tp"]) >= UNSEEN_MIN_TP
                and u_vp >= UNSEEN_MIN_VERIFIED_PRECISION
            ),
            "details": {
                "images": wu["images"],
                "gt": wus.get("gt"),
                "tp": wus.get("tp"),
                "e2e_recall": wus.get("end_to_end_recall"),
                "wrong": wus.get("wrong"),
                "missed": wus.get("missed"),
                "spurious": wus.get("spurious"),
                "verified_tp": wuv.get("tp"),
                "verified_det": wuv.get("det"),
                "verified_precision": wuv.get("precision"),
                "baseline_e2e_recall": base_full["strictly_unseen_by_C0_65"]["sign_only"].get("end_to_end_recall"),
                "baseline_tp": base_full["strictly_unseen_by_C0_65"]["sign_only"].get("tp"),
                "baseline_verified_precision": base_full["strictly_unseen_by_C0_65"]["sign_only_verified"].get("precision"),
            },
        },
        {
            "id": 3.5,
            "gate": "GPU latency on clean_det_v3/test <= 550 ms/image; fast_stream < 200 ms/image",
            "pass": bool(
                win_full.get("ms_per_image") is not None
                and float(win_full["ms_per_image"]) <= FULL_MAX_MS
                and fast_mean is not None
                and float(fast_mean) < FAST_STREAM_MAX_MS
            ),
            "details": {
                "winner_ms_per_image": win_full.get("ms_per_image"),
                "baseline_ms_per_image": base_full.get("ms_per_image"),
                "fast_stream_eval": win_full.get("fast_stream_eval"),
            },
        },
        {
            "id": 4,
            "gate": "dataset/real_eval/images (21): real detections increase clearly; dense clusters rise; no junk boxes on visual inspection",
            "pass": bool(
                wq["real_eval_images"]["detections"] > quick_table["B0"]["real_eval_images"]["detections"]
                and wq["real_eval_images"]["dense_focus_detections"] > quick_table["B0"]["real_eval_images"]["dense_focus_detections"]
                and visual_count >= 6
            ),
            "details": {
                "baseline_total_detections": quick_table["B0"]["real_eval_images"]["detections"],
                "winner_total_detections": wq["real_eval_images"]["detections"],
                "baseline_verified": quick_table["B0"]["real_eval_images"]["verified"],
                "winner_verified": wq["real_eval_images"]["verified"],
                "baseline_dense_detections": quick_table["B0"]["real_eval_images"]["dense_focus_detections"],
                "winner_dense_detections": wq["real_eval_images"]["dense_focus_detections"],
                "dense_baseline_per_image": dense_base,
                "dense_winner_per_image": dense_win,
                "visual_count": visual_count,
                "contact_sheets": visuals_manifest.get("contact_sheets"),
                "note": "Visual inspection of web_ab_visuals is required; see docs/STAGE3_3_C2_RECALL_AND_TILING.md.",
            },
        },
        {
            "id": 5,
            "gate": "All regression gates 100% PASS (preview 8/8 + R.308b + board 2x4; constructed boards; duong-sat; gate_recognition_ab+P.115-10t; value_conflict 50; debug parity)",
            "pass": bool(wq["regressions_all"]),
            "details": {
                "preview_700x367": wq["regression_flags"]["preview_700x367"],
                "preview_r308b": wq["regression_flags"]["preview_r308b"],
                "constructed_board_316x166": wq["regression_flags"]["constructed_board_316x166"],
                "constructed_board_700x367": wq["regression_flags"]["constructed_board_700x367"],
                "duong_sat": wq["regression_flags"]["duong_sat"],
                "gate_recognition_ab": wq["regression_flags"]["gate_recognition_ab"],
                "value_conflict_50": wq["regression_flags"]["value_conflict_50"],
                "debug_parity": wq["regression_flags"]["debug_parity"],
                "regressions_all": wq["regressions_all"],
            },
        },
    ]
    all_hard_gates_pass = all(g["pass"] for g in gates)

    payload = {
        "schema": "stage3_3.c2-recall-tiling.ab-analysis.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "winner": winner,
        "quick_ab_table": quick_table,
        "full_test_comparison": {
            "baseline_source": str(BASELINE_FULL.relative_to(PROJECT)).replace("\\", "/"),
            "winner_source": str(full_path.relative_to(PROJECT)).replace("\\", "/"),
            "baseline": base_full,
            "winner": win_full,
            "deltas": {
                "sign_only_tp": int(ws["tp"]) - int(base_full["sign_only"]["tp"]),
                "sign_only_wrong": int(ws["wrong"]) - int(base_full["sign_only"]["wrong"]),
                "sign_only_missed": int(ws["missed"]) - int(base_full["sign_only"]["missed"]),
                "sign_only_spurious": int(ws["spurious"]) - int(base_full["sign_only"]["spurious"]),
                "sign_only_e2e_recall": round(float(ws["end_to_end_recall"]) - float(base_full["sign_only"]["end_to_end_recall"]), 4),
                "sign_only_precision_pp": round((float(ws["precision"]) - float(base_full["sign_only"]["precision"])) * 100.0, 3),
                "verified_tp": int(wv["tp"]) - int(base_full["sign_only_verified"]["tp"]),
                "verified_det": int(wv["det"]) - int(base_full["sign_only_verified"]["det"]),
                "verified_precision_pp": round((vp - float(base_full["sign_only_verified"]["precision"])) * 100.0, 3),
                "strict_unseen_tp": int(wus["tp"]) - int(base_full["strictly_unseen_by_C0_65"]["sign_only"]["tp"]),
            },
        },
        "hard_gates": {
            "all_pass": all_hard_gates_pass,
            "checks": gates,
        },
    }
    # Clean up any accidental helper reference (kept explicit below).
    out_path = Path(args.out_json)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(out_path),
        "winner": winner,
        "all_hard_gates_pass": all_hard_gates_pass,
        "failed_gates": [g["id"] for g in gates if not g["pass"]],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_hard_gates_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
