"""Stage 3.4 — assemble comparison, Hard Gates and final analysis.

Reads Stage 3.4 artifacts from preprocessing_output/stage3_4_real_bugs_and_c2_tests/
and the Stage 3.3 A4 baseline from preprocessing_output/stage3_3_c2_recall_tiling/.
Writes preprocessing_output/stage3_4_real_bugs_and_c2_tests/stage3_4_analysis.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.eval_clean_holdout_fix05 import _aggregate_rows  # noqa: E402

STAGE34 = PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests"
STAGE33 = PROJECT / "preprocessing_output" / "stage3_3_c2_recall_tiling"
STAGE23 = PROJECT / "preprocessing_output" / "stage2_3_final_ab"
UNSEEN_SUBSET = STAGE23 / "strictly_unseen_subset.json"

BASELINE_QUICK = STAGE33 / "ab_quick" / "A4.json"
BASELINE_FULL = STAGE33 / "full_test_A4_final.json"
NEW_QUICK = STAGE34 / "ab_quick" / "A4.json"
NEW_FULL = STAGE34 / "full_test_A4.json"

# Stage 3.4 Hard Gate constants from PROMPT_OPENCODE_STAGE3_4_REAL_BUGS_AND_C2_TESTS.md
MIN_TP = 2444
MIN_E2E_RECALL = 0.8875
BASELINE_E2E_RECALL = 0.8888
MIN_PRECISION = 0.9320
MIN_VERIFIED_PRECISION = 0.9650
UNSEEN_MIN_TP = 73
UNSEEN_MIN_E2E_RECALL = 0.8690
UNSEEN_MIN_VERIFIED_PRECISION = 0.98
FULL_MAX_MS = 550.0
FAST_STREAM_MAX_MS = 200.0
REAL_EVAL_MIN_DET = 83


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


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


def full_metrics(payload: dict, unseen_names: set[str]) -> dict:
    return {
        "models": payload.get("models"),
        "config_key": payload.get("config_key"),
        "stage_config": payload.get("stage3_3_config") or payload.get("stage3_4_config"),
        "sign_only": payload["summary"]["sign_only"],
        "sign_only_verified": payload["summary"]["sign_only_verified"],
        "all_gt": payload["summary"]["all_gt"],
        "all_gt_verified": payload["summary"]["all_gt_verified"],
        "directional_sign_only": payload["summary"].get("directional_sign_only"),
        "ms_per_image": payload.get("ms_per_image"),
        "elapsed_s": payload.get("elapsed_s"),
        "inference_errors": payload.get("inference_errors"),
        "strictly_unseen_by_C0_65": subset_summary(payload, unseen_names),
        "fast_stream_eval": payload.get("fast_stream_eval"),
        "image_count": len(payload.get("images") or []),
    }


def quick_metrics(payload: dict | None) -> dict | None:
    if payload is None:
        return None
    reg = payload.get("regression_checks") or {}
    return {
        "negatives_extra_50": payload["negatives_extra_50"]["summary"],
        "negatives100": payload["negatives100"]["summary"],
        "real_eval_images": payload["real_eval_images"]["summary"],
        "regressions_all": bool(reg.get("all_regression_checks")),
        "regression_checks": {
            "preview_700x367": bool((reg.get("preview_700x367") or {}).get("pass")),
            "preview_r308b": bool((reg.get("preview_700x367") or {}).get("has_r308b")),
            "constructed_board_316x166": bool(
                (reg.get("constructed_board_316x166") or {}).get("pass")
            ),
            "constructed_board_700x367": bool(
                (reg.get("constructed_board_700x367") or {}).get("pass")
            ),
            "duong_sat": bool((reg.get("duong_sat") or {}).get("pass")),
            "gate_recognition_ab": bool((reg.get("gate_recognition_ab") or {}).get("pass")),
            "gate_recognition_ab_six_cases": bool(
                (reg.get("gate_recognition_ab") or {}).get("six_cases_pass")
            ),
            "p115_10t": bool(
                ((reg.get("gate_recognition_ab") or {}).get("p115_10t") or {}).get("pass")
            ),
            "value_conflict_50": bool((reg.get("value_conflict_50") or {}).get("pass")),
            "debug_parity": bool((reg.get("debug_parity") or {}).get("pass")),
        },
    }


def negatives_true_detail(payload: dict) -> dict:
    extra = payload["negatives_extra_50"]
    neg100 = payload["negatives100"]
    known_exception_dets = 0
    true_fp = 0
    true_det_non_verified = 0
    for row in (neg100.get("images") or []):
        verified_in_row = [
            d for d in (row.get("detections") or [])
            if bool(d.get("verified")) and not bool(d.get("needs_review"))
        ]
        if row.get("image") == "bg_00012.jpg":
            known_exception_dets += sum(
                1 for d in verified_in_row if str(d.get("code") or "") == "R.415a"
            )
            true_fp += sum(
                1 for d in verified_in_row if str(d.get("code") or "") != "R.415a"
            )
        else:
            true_fp += len(verified_in_row)
    # Review-only detections in the 149 true-negative images (exclude known
    # bg_00012 R.415a real-sign exception).
    for row in (extra.get("images") or []):
        true_det_non_verified += sum(
            1 for d in (row.get("detections") or [])
            if not bool(d.get("verified")) or bool(d.get("needs_review"))
        )
    for row in (neg100.get("images") or []):
        for d in (row.get("detections") or []):
            is_exception = bool(
                row.get("image") == "bg_00012.jpg"
                and str(d.get("code") or "") == "R.415a"
                and bool(d.get("verified"))
                and not bool(d.get("needs_review"))
            )
            if is_exception:
                continue
            if not (bool(d.get("verified")) and not bool(d.get("needs_review"))):
                true_det_non_verified += 1
    true_det_total = int(extra["summary"]["detections"]) + int(neg100["summary"]["detections"]) - known_exception_dets
    return {
        "extra50_detections": int(extra["summary"]["detections"]),
        "extra50_verified": int(extra["summary"]["verified"]),
        "neg100_detections": int(neg100["summary"]["detections"]),
        "neg100_raw_verified": int(neg100["summary"]["verified"]),
        "neg100_known_exception_R415a_bg00012": known_exception_dets,
        "neg100_true_negative_verified_fp": true_fp,
        "true_negatives_149_images": 149,
        "true_negatives_149_detections": true_det_total,
        "true_negatives_149_review_only_detections": true_det_non_verified,
        "true_negatives_149_verified_fp": true_fp,
    }


def main() -> int:
    unseen_payload = load_json(UNSEEN_SUBSET)
    unseen_names = set(unseen_payload["strictly_unseen_by_C0_names"])
    baseline_quick_payload = load_json(BASELINE_QUICK)
    new_quick_payload = load_json(NEW_QUICK)
    baseline_full_payload = load_json(BASELINE_FULL)
    new_full_payload = load_json(NEW_FULL)
    bug_evidence = load_json(STAGE34 / "bug_evidence.json")
    backend_results = load_json(STAGE34 / "backend_test_results.json")
    node_results = load_json(STAGE34 / "node_test_results.json")
    api_smoke = load_json(STAGE34 / "api_smoke_test.json")
    integrity = load_json(STAGE34 / "integrity_verification.json")

    base_quick = quick_metrics(baseline_quick_payload)
    new_quick = quick_metrics(new_quick_payload)
    base_full = full_metrics(baseline_full_payload, unseen_names)
    new_full = full_metrics(new_full_payload, unseen_names) if new_full_payload else None

    base_neg = negatives_true_detail(baseline_quick_payload)
    new_neg = negatives_true_detail(new_quick_payload)

    gates: list[dict] = []

    def add_gate(gid, name, passed, details):
        gates.append({"id": gid, "gate": name, "pass": bool(passed), "details": details})

    # Gate 1: 3 real bug fixes
    be = bug_evidence or {}
    bug1 = bool((be.get("bug1_roi_default_clahe") or {}).get("all_pass"))
    bug2_conf = bool((be.get("bug2_speed_value_audit") or {}).get("conflicts_all_pass"))
    bug2_pos = bool((be.get("bug2_speed_value_audit") or {}).get("positive_controls_all_pass"))
    bug3 = bool((be.get("bug3_unpin_c0") or {}).get("pass"))
    preview_ok = bool((be.get("preview_700x367_regression") or {}).get("pass"))
    stage34_test_pass = bool(
        backend_results
        and any(
            r.get("file") == "test_stage3_4_real_bugs_and_c2_audit.py"
            and r.get("status") == "PASS"
            for r in (backend_results.get("results") or [])
        )
    )
    add_gate(
        1,
        "3 real bugs fixed: roi_R308b default CLAHE R.308b; 3715/4393 value_conflict demoted; 0/7 C0-pinned tests",
        bug1 and bug2_conf and bug2_pos and bug3 and preview_ok and stage34_test_pass,
        {
            "bug1_roi_default_clahe_all_pass": bug1,
            "bug1_cases": {
                k: {
                    "codes": [d.get("code") for d in v.get("default_detections", [])],
                    "pass": v.get("pass"),
                    "debug_flags": v.get("debug_flags"),
                }
                for k, v in ((be.get("bug1_roi_default_clahe") or {}).get("cases") or {}).items()
            },
            "bug2_speed_conflicts_2_of_2": bug2_conf,
            "bug2_speed_conflicts": (be.get("bug2_speed_value_audit") or {}).get("conflicts"),
            "bug2_positive_controls_5_of_5": bug2_pos,
            "bug3_0_of_7_archive_c0_serving": bug3,
            "bug3_offenders": (be.get("bug3_unpin_c0") or {}).get("offenders"),
            "preview_700x367_8_of_8_R308b_board2x4": preview_ok,
            "stage3_4_test_file_pass": stage34_test_pass,
            "ui_value_conflict_compat": be.get("ui_value_conflict_compat"),
        },
    )

    # Gate 2: negatives & 149 true negatives
    add_gate(
        2.1,
        "negatives_extra_50 (50 images): 0 detections / 0 verified",
        bool(new_neg["extra50_detections"] == 0 and new_neg["extra50_verified"] == 0),
        new_neg,
    )
    add_gate(
        2.2,
        "negatives100 (100 images): total detections <= 2 and true-negative verified FP == 0",
        bool(new_neg["neg100_detections"] <= 2 and new_neg["neg100_true_negative_verified_fp"] == 0),
        new_neg,
    )
    add_gate(
        2.3,
        "149 true negatives: <= 1 detection review-only and 0 verified FP",
        bool(
            new_neg["true_negatives_149_detections"] <= 1
            and new_neg["true_negatives_149_review_only_detections"] <= 1
            and new_neg["true_negatives_149_verified_fp"] == 0
        ),
        {
            **new_neg,
            "review_only_rows": [
                {
                    "image": r.get("image"),
                    "detections": r.get("detections"),
                }
                for r in ((new_quick_payload or {}).get("negatives100", {}).get("images") or [])
                if r.get("detections_count", 0) > 0 and r.get("image") != "bg_00012.jpg"
            ],
        },
    )

    # Gate 3: full test metrics
    if new_full and base_full:
        ws = new_full["sign_only"]
        wv = new_full["sign_only_verified"]
        bs = base_full["sign_only"]
        bv = base_full["sign_only_verified"]
        wu = new_full["strictly_unseen_by_C0_65"]
        wus = wu["sign_only"]
        wuv = wu["sign_only_verified"]
        bus = base_full["strictly_unseen_by_C0_65"]["sign_only"]
        buv = base_full["strictly_unseen_by_C0_65"]["sign_only_verified"]
        fast = new_full.get("fast_stream_eval") or {}
        fast_mean = fast.get("mean_ms")

        add_gate(
            3.1,
            "clean_det_v3/test: TP >= 2444, E2E Recall >= 88.75% and no drop vs Stage 3.3 (88.88%)",
            bool(
                int(ws["tp"]) >= MIN_TP
                and float(ws["end_to_end_recall"]) >= MIN_E2E_RECALL
                and float(ws["end_to_end_recall"]) >= float(bs["end_to_end_recall"])
            ),
            {
                "baseline_tp": int(bs["tp"]),
                "new_tp": int(ws["tp"]),
                "baseline_e2e_recall": bs["end_to_end_recall"],
                "new_e2e_recall": ws["end_to_end_recall"],
                "gt": ws.get("gt"),
                "delta_tp": int(ws["tp"]) - int(bs["tp"]),
            },
        )
        add_gate(
            3.2,
            "clean_det_v3/test: Precision >= 93.20% (drop <= 0.23 pp after Stage 3.3)",
            bool(float(ws["precision"]) >= MIN_PRECISION),
            {
                "baseline_precision": bs["precision"],
                "new_precision": ws["precision"],
                "delta_pp": round((float(ws["precision"]) - float(bs["precision"])) * 100.0, 3),
            },
        )
        add_gate(
            3.3,
            "clean_det_v3/test: Verified Precision >= 96.50%",
            bool(float(wv["precision"]) >= MIN_VERIFIED_PRECISION),
            {
                "baseline_verified_precision": bv["precision"],
                "new_verified_precision": wv["precision"],
                "baseline_verified_tp": int(bv["tp"]),
                "new_verified_tp": int(wv["tp"]),
                "baseline_verified_det": int(bv["det"]),
                "new_verified_det": int(wv["det"]),
                "delta_verified_tp": int(wv["tp"]) - int(bv["tp"]),
                "delta_verified_precision_pp": round(
                    (float(wv["precision"]) - float(bv["precision"])) * 100.0, 3
                ),
            },
        )
        add_gate(
            3.4,
            "65 strictly-unseen by C0 (84 GT): E2E Recall >= 86.90% (>=73/84) and Verified Precision >= 98.0%",
            bool(
                int(wus["tp"]) >= UNSEEN_MIN_TP
                and float(wus["end_to_end_recall"]) >= UNSEEN_MIN_E2E_RECALL
                and float(wuv["precision"]) >= UNSEEN_MIN_VERIFIED_PRECISION
            ),
            {
                "images": wu["images"],
                "gt": wus.get("gt"),
                "baseline_tp": int(bus["tp"]),
                "new_tp": int(wus["tp"]),
                "baseline_e2e_recall": bus.get("end_to_end_recall"),
                "new_e2e_recall": wus.get("end_to_end_recall"),
                "baseline_verified_precision": buv.get("precision"),
                "new_verified_precision": wuv.get("precision"),
                "new_verified_tp": int(wuv.get("tp") or 0),
                "new_verified_det": int(wuv.get("det") or 0),
                "wrong": wus.get("wrong"),
                "missed": wus.get("missed"),
                "spurious": wus.get("spurious"),
            },
        )
        add_gate(
            3.5,
            "GPU latency clean_det_v3/test <= 550 ms/image; fast_stream < 200 ms/image",
            bool(
                new_full.get("ms_per_image") is not None
                and float(new_full["ms_per_image"]) <= FULL_MAX_MS
                and fast_mean is not None
                and float(fast_mean) < FAST_STREAM_MAX_MS
            ),
            {
                "baseline_ms_per_image": base_full.get("ms_per_image"),
                "new_ms_per_image": new_full.get("ms_per_image"),
                "baseline_fast_stream_mean_ms": (
                    (base_full.get("fast_stream_eval") or {}).get("mean_ms")
                ),
                "new_fast_stream_mean_ms": fast_mean,
                "new_fast_stream_eval": fast,
            },
        )
        add_gate(
            3.6,
            "dataset/real_eval/images (21 images): >= 83 detections, no regression vs Stage 3.3",
            bool(
                new_quick is not None
                and int(new_quick["real_eval_images"]["detections"]) >= REAL_EVAL_MIN_DET
                and int(new_quick["real_eval_images"]["detections"])
                >= int(base_quick["real_eval_images"]["detections"])
            ),
            {
                "baseline_detections": int(base_quick["real_eval_images"]["detections"]),
                "new_detections": int(new_quick["real_eval_images"]["detections"]),
                "baseline_verified": int(base_quick["real_eval_images"]["verified"]),
                "new_verified": int(new_quick["real_eval_images"]["verified"]),
                "baseline_dense_focus_detections": int(
                    base_quick["real_eval_images"]["dense_focus_detections"]
                ),
                "new_dense_focus_detections": int(
                    new_quick["real_eval_images"]["dense_focus_detections"]
                ),
                "labelled6": new_quick["real_eval_images"].get("labelled6"),
            },
        )
    else:
        add_gate(3.1, "clean_det_v3/test full metrics available", False, {"missing": True})
        add_gate(3.2, "clean_det_v3/test precision available", False, {"missing": True})
        add_gate(3.3, "clean_det_v3/test verified precision available", False, {"missing": True})
        add_gate(3.4, "65 unseen metrics available", False, {"missing": True})
        add_gate(3.5, "latency metrics available", False, {"missing": True})
        add_gate(3.6, "real_eval metrics available", False, {"missing": True})

    # Gate 4: prior-stage regression invariants
    add_gate(
        4,
        "Preserved Stage 3.3 / prior regression gates (preview 8/8 + R.308b + board 2x4; boards; duong-sat R.122; gate_recognition_ab 6/6 + P.115-10t; value_conflict 50; debug parity)",
        bool(new_quick and new_quick["regressions_all"]),
        (new_quick or {}).get("regression_checks"),
    )

    # Gate 5: backend tests 28/28
    backend_pass = bool(
        backend_results
        and backend_results.get("total_files") == 28
        and backend_results.get("pass_count") == 28
        and backend_results.get("fail_count") == 0
        and backend_results.get("timeout_count") == 0
    )
    add_gate(
        5,
        "Full Backend CPU tests: 28/28 PASS, 0 FAIL (excluding test_fix_08_recognition.py historical exception)",
        backend_pass,
        {
            "total_files": (backend_results or {}).get("total_files"),
            "pass_count": (backend_results or {}).get("pass_count"),
            "fail_count": (backend_results or {}).get("fail_count"),
            "timeout_count": (backend_results or {}).get("timeout_count"),
            "excluded_files": (backend_results or {}).get("excluded_files"),
            "failed_files": [
                r.get("file") for r in ((backend_results or {}).get("results") or [])
                if r.get("status") != "PASS"
            ],
        },
    )

    # Gate 6: Node tests 13/13
    node_pass = bool(
        node_results
        and node_results.get("exit_code") == 0
        and node_results.get("tests") == 13
        and node_results.get("pass") == 13
        and node_results.get("fail") == 0
    )
    add_gate(
        6,
        "Node frontend tests: 13/13 PASS",
        node_pass,
        {
            "tests": (node_results or {}).get("tests"),
            "pass": (node_results or {}).get("pass"),
            "fail": (node_results or {}).get("fail"),
            "exit_code": (node_results or {}).get("exit_code"),
            "log": (node_results or {}).get("log"),
        },
    )

    # Gate 7: API smoke
    api_checks = {}
    for key in (
        "health", "metrics", "process_0005", "process_preview_700x367",
        "process_roi_R308b", "process_3715", "process_4393", "process_bg_00162",
    ):
        api_checks[key] = bool(((api_smoke or {}).get(key) or {}).get("pass"))
    api_pass = bool(api_smoke and api_smoke.get("all_pass") and all(api_checks.values()))
    add_gate(
        7,
        "API smoke via Flask test client (health, metrics SHA, 0005, preview 8/8+R.308b, roi_R308b, 3715/4393 value_conflict, bg_00162 0 det)",
        api_pass,
        {
            "checks": api_checks,
            "all_pass": (api_smoke or {}).get("all_pass"),
            "live_health_127_0_0_1_5050": (api_smoke or {}).get("live_health_127_0_0_1_5050"),
        },
    )

    # Gate 8: Integrity
    integrity_pass = bool(integrity and integrity.get("all_checks_pass"))
    add_gate(
        8,
        "SHA256 integrity: DATA_FREEZE_V3 (a9d066c1...26e7d) + 8/8 files + 0 cache; MODEL_FREEZE_V3 (35aee709...f17a) + all checkpoints/ONNX/archive unchanged",
        integrity_pass,
        {
            "passed": (integrity or {}).get("passed"),
            "total": (integrity or {}).get("total"),
            "data_freeze_v3": (integrity or {}).get("data_freeze_v3"),
            "model_freeze_v3": (integrity or {}).get("model_freeze_v3"),
            "failed_checks": [
                c.get("check") for c in ((integrity or {}).get("checks") or [])
                if not c.get("pass")
            ],
        },
    )

    all_pass = all(g["pass"] for g in gates)

    # Comparison table Stage 3.3 vs Stage 3.4
    def row_pair(base_val, new_val):
        return {"stage3_3": base_val, "stage3_4": new_val}

    comparison = {
        "negatives_extra_50": row_pair(
            base_quick["negatives_extra_50"] if base_quick else None,
            new_quick["negatives_extra_50"] if new_quick else None,
        ),
        "negatives100": row_pair(
            base_quick["negatives100"] if base_quick else None,
            new_quick["negatives100"] if new_quick else None,
        ),
        "true_negatives_149": row_pair(base_neg, new_neg),
        "real_eval_21_images": row_pair(
            base_quick["real_eval_images"] if base_quick else None,
            new_quick["real_eval_images"] if new_quick else None,
        ),
        "full_test_clean_det_v3_test": row_pair(
            {
                "sign_only": base_full["sign_only"] if base_full else None,
                "sign_only_verified": base_full["sign_only_verified"] if base_full else None,
                "strictly_unseen_by_C0_65": (
                    base_full["strictly_unseen_by_C0_65"] if base_full else None
                ),
                "ms_per_image": base_full.get("ms_per_image") if base_full else None,
                "fast_stream_eval": base_full.get("fast_stream_eval") if base_full else None,
            },
            {
                "sign_only": new_full["sign_only"] if new_full else None,
                "sign_only_verified": new_full["sign_only_verified"] if new_full else None,
                "strictly_unseen_by_C0_65": (
                    new_full["strictly_unseen_by_C0_65"] if new_full else None
                ),
                "ms_per_image": new_full.get("ms_per_image") if new_full else None,
                "fast_stream_eval": new_full.get("fast_stream_eval") if new_full else None,
            },
        ),
        "regressions": row_pair(
            base_quick["regression_checks"] if base_quick else None,
            new_quick["regression_checks"] if new_quick else None,
        ),
    }

    payload = {
        "schema": "stage3_4.real-bugs-and-c2-tests.analysis.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "winner_config": "A4 (preserved Stage 3.3 defaults; backend default params)",
        "sources": {
            "stage3_3_baseline_full": rel(BASELINE_FULL),
            "stage3_3_baseline_quick": rel(BASELINE_QUICK),
            "stage3_4_quick": rel(NEW_QUICK),
            "stage3_4_full": rel(NEW_FULL),
            "bug_evidence": rel(STAGE34 / "bug_evidence.json"),
            "backend_tests": rel(STAGE34 / "backend_test_results.json"),
            "node_tests": rel(STAGE34 / "node_test_results.json"),
            "api_smoke": rel(STAGE34 / "api_smoke_test.json"),
            "integrity": rel(STAGE34 / "integrity_verification.json"),
        },
        "hard_gates": {
            "all_pass": all_pass,
            "passed": sum(1 for g in gates if g["pass"]),
            "total": len(gates),
            "checks": gates,
        },
        "comparison_stage3_3_vs_stage3_4": comparison,
    }
    out_path = STAGE34 / "stage3_4_analysis.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(out_path),
        "all_pass": all_pass,
        "passed": payload["hard_gates"]["passed"],
        "total": payload["hard_gates"]["total"],
        "failed_gates": [g["id"] for g in gates if not g["pass"]],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
