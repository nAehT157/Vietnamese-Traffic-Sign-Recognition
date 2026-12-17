"""Fix 07 metrics extraction, hard-gate checks and clean-holdout A/B summaries."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.eval_clean_holdout_fix05 import _aggregate_rows  # noqa: E402


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def p50_p95_mean(values: list[float]) -> dict[str, float | None]:
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    def pct(p: float) -> float:
        k = (len(vals) - 1) * p / 100.0
        f, c = math.floor(k), math.ceil(k)
        if f == c:
            return vals[int(k)]
        return vals[f] + (vals[c] - vals[f]) * (k - f)
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 2),
        "p50": round(pct(50), 2),
        "p95": round(pct(95), 2),
    }


def _ver_errors(v: dict[str, Any]) -> int:
    return int(v.get("wrong") or 0) + int(v.get("spurious") or 0)


def _ver_precision(v: dict[str, Any]) -> float | None:
    if v.get("precision") is not None:
        return float(v["precision"])
    det = int(v.get("det") or 0)
    return round(int(v.get("tp") or 0) / det, 4) if det else None


def upload_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload.get("images") or []
    all_gt = payload.get("all_gt_summary") or payload.get("stages", {}).get("S10_final_merged") or {}
    sign_only = payload.get("sign_only_summary") or {}
    tables = payload.get("evaluation_tables") or {}
    ver_all = payload.get("verified_summary") or tables.get("all_gt_verified") or {}
    ver_sign = payload.get("sign_only_verified_summary") or tables.get("sign_only_verified") or {}
    lat = p50_p95_mean([r.get("elapsed_ms") for r in rows if isinstance(r, dict)])
    zero_conf = 0
    for r in rows:
        for d in r.get("detections") or []:
            conf = d.get("confidence")
            if conf is not None and float(conf) == 0.0:
                zero_conf += 1
    ie_gt = ie_tp = 0
    for r in rows:
        gt_codes = r.get("gt_codes") or []
        gt_ids = r.get("gt_ids") or []
        matched_codes = (r.get("final") or {}).get("matched_codes") or []
        for i, code in enumerate(gt_codes):
            if not str(code).startswith("IE."):
                continue
            if i < len(gt_ids) and int(gt_ids[i]) in (54, 55):
                continue
            ie_gt += 1
            if i < len(matched_codes) and matched_codes[i] == code:
                ie_tp += 1
    def with_derived(d: dict[str, Any]) -> dict[str, Any]:
        out = dict(d or {})
        out["precision"] = out.get("precision")
        return out
    return {
        "images": len(rows),
        "all_gt": with_derived(all_gt),
        "sign_only": with_derived(sign_only),
        "all_gt_verified": with_derived(ver_all),
        "sign_only_verified": with_derived(ver_sign),
        "all_gt_verified_errors": _ver_errors(ver_all),
        "sign_only_verified_errors": _ver_errors(ver_sign),
        "all_gt_verified_precision": _ver_precision(ver_all),
        "sign_only_verified_precision": _ver_precision(ver_sign),
        "zero_confidence_detections": zero_conf,
        "ie_gt": ie_gt,
        "ie_tp": ie_tp,
        "latency_ms": lat,
    }


def acceptance_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    checks = payload.get("checks") or []
    sets = payload.get("sets") or {}
    neg = sets.get("negatives100") or {}
    real = sets.get("real_eval_6") or {}
    debug = sets.get("debug_parity") or {}
    focus = sets.get("official82_focus_6") or {}
    gate = sets.get("gate_recognition_ab_6") or {}
    walls: list[float] = []
    for set_name in ("real_eval_6", "official82_focus_6"):
        for row in (sets.get(set_name) or {}).get("images") or []:
            w = (row.get("result_meta") or {}).get("wall_ms")
            if isinstance(w, (int, float)):
                walls.append(float(w))
    for row in (sets.get("gate_recognition_ab_6") or {}).get("items", {}).values():
        w = (row.get("result") or {}).get("wall_ms")
        if isinstance(w, (int, float)):
            walls.append(float(w))
    return {
        "overall_status": payload.get("overall_status"),
        "status_counts": payload.get("status_counts"),
        "checks": [{"set": c.get("set"), "status": c.get("status")} for c in checks],
        "negatives100": {
            "status": neg.get("status"),
            "images": neg.get("images"),
            "images_with_detections": neg.get("images_with_detections"),
            "images_with_verified": neg.get("images_with_verified"),
            "detections": neg.get("detections"),
            "verified": neg.get("verified"),
            "fail_reasons": neg.get("fail_reasons"),
        },
        "real_eval_6": {
            "status": real.get("status"),
            "summary": real.get("summary"),
            "verified_flags": real.get("verified_flags"),
        },
        "official82_focus_6": {"status": focus.get("status"), "summary": focus.get("summary")},
        "gate_recognition_ab_6": {"status": gate.get("status")},
        "debug_parity": {"status": debug.get("status"), "equal": debug.get("equal")},
        "fast_stream": sets.get("fast_stream"),
        "result_wall_ms": p50_p95_mean(walls),
        "params": payload.get("params"),
        "weights": payload.get("weights"),
        "evaluation_context": {
            k: (payload.get("evaluation_context") or {}).get(k)
            for k in ("detector_sha256", "classifier_sha256", "code_fingerprint", "resolved_params")
        },
    }


def clean_holdout_metrics(payload: dict[str, Any], subsets: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = payload.get("images") or []
    def summarize(rs: list[dict[str, Any]]) -> dict[str, Any]:
        agg = _aggregate_rows(rs) if rs else {
            "all_gt": {}, "sign_only": {}, "all_gt_verified": {}, "sign_only_verified": {},
            "directional_sign_only": {},
        }
        zero = 0
        for r in rs:
            for d in r.get("detections") or []:
                conf = d.get("confidence")
                if conf is not None and float(conf) == 0.0:
                    zero += 1
        lat = p50_p95_mean([r.get("elapsed_ms") for r in rs])
        directional = agg.get("directional_sign_only") or {}
        dir_total = {k: 0 for k in ("gt", "matched", "tp", "wrong", "missed")}
        for vals in directional.values():
            for k in dir_total:
                dir_total[k] += int(vals.get(k) or 0)
        dir_total["detection_recall"] = round(dir_total["matched"] / dir_total["gt"], 4) if dir_total["gt"] else None
        dir_total["end_to_end_recall"] = round(dir_total["tp"] / dir_total["gt"], 4) if dir_total["gt"] else None
        return {
            "images": len(rs),
            "all_gt": agg.get("all_gt"),
            "sign_only": agg.get("sign_only"),
            "all_gt_verified": agg.get("all_gt_verified"),
            "sign_only_verified": agg.get("sign_only_verified"),
            "all_gt_verified_errors": _ver_errors(agg.get("all_gt_verified") or {}),
            "sign_only_verified_errors": _ver_errors(agg.get("sign_only_verified") or {}),
            "directional_sign_only": directional,
            "directional_group_total": dir_total,
            "zero_confidence_detections": zero,
            "latency_ms": lat,
        }
    out = {
        "images": len(rows),
        "full": summarize(rows),
        "models": payload.get("models"),
        "dataset": payload.get("dataset"),
        "elapsed_s": payload.get("elapsed_s"),
        "ms_per_image": payload.get("ms_per_image"),
        "params": (payload.get("config") or {}).get("params"),
    }
    if subsets:
        sets = {
            "no_old_detector_clusters_103": set((subsets.get("subset_no_old_detector_clusters") or {}).get("images") or []),
            "no_both_old_model_source_clusters_85": set((subsets.get("subset_no_both_old_model_source_clusters") or {}).get("images") or []),
        }
        out["subsets"] = {}
        for key, names in sets.items():
            sub_rows = [r for r in rows if r.get("image") in names]
            info = summarize(sub_rows)
            expected = subsets.get("subset_no_old_detector_clusters" if "103" in key else "subset_no_both_old_model_source_clusters") or {}
            info["expected_images"] = expected.get("image_count")
            info["expected_boxes"] = expected.get("boxes")
            info["expected_classes_present"] = expected.get("classes_present_count")
            out["subsets"][key] = info
    return out


def hard_gate(base_upload: dict[str, Any], cand_upload: dict[str, Any], flag: str,
              base_acc: dict[str, Any], cand_acc: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    for table in ("all_gt", "sign_only"):
        b = (base_upload.get(table) or {})
        c = (cand_upload.get(table) or {})
        bv = base_upload.get(f"{table}_verified") or {}
        cv = cand_upload.get(f"{table}_verified") or {}
        wrong_ok = int(c.get("wrong") or 0) <= int(b.get("wrong") or 0)
        precision_ok = float(c.get("precision") or 0.0) >= float(b.get("precision") or 0.0) - 0.0035 - 1e-9
        tp_ok = int(c.get("tp") or 0) >= int(b.get("tp") or 0)
        e2e_ok = float(c.get("end_to_end_recall") or 0.0) >= float(b.get("end_to_end_recall") or 0.0) - 1e-9
        bve = _ver_errors(bv)
        cve = _ver_errors(cv)
        bvp = _ver_precision(bv)
        cvp = _ver_precision(cv)
        ver_err_ok = cve <= bve
        ver_prec_ok = (cvp is not None and bvp is not None and cvp >= bvp - 0.002 - 1e-9)
        checks[f"{table}.wrong_le"] = wrong_ok
        checks[f"{table}.precision_drop_le_0.35pp"] = precision_ok
        checks[f"{table}.tp_ge"] = tp_ok
        checks[f"{table}.e2e_recall_ge"] = e2e_ok
        checks[f"{table}.verified_errors_le"] = ver_err_ok
        checks[f"{table}.verified_precision_ge_b0_minus_0.002"] = ver_prec_ok
        details[table] = {
            "base": {k: b.get(k) for k in ("gt", "det", "tp", "wrong", "missed", "spurious", "precision", "end_to_end_recall", "detection_recall")},
            "cand": {k: c.get(k) for k in ("gt", "det", "tp", "wrong", "missed", "spurious", "precision", "end_to_end_recall", "detection_recall")},
            "verified_base": {"errors": bve, "precision": bvp, "wrong": bv.get("wrong"), "spurious": bv.get("spurious"), "det": bv.get("det"), "tp": bv.get("tp")},
            "verified_cand": {"errors": cve, "precision": cvp, "wrong": cv.get("wrong"), "spurious": cv.get("spurious"), "det": cv.get("det"), "tp": cv.get("tp")},
            "precision_drop": round(float(b.get("precision") or 0.0) - float(c.get("precision") or 0.0), 6),
        }
    checks["zero_confidence_detections_eq_0"] = int(cand_upload.get("zero_confidence_detections") or 0) == 0
    if flag == "green_guide_require_cls":
        checks["ie_real_tp_not_lost"] = int(cand_upload.get("ie_tp") or 0) >= int(base_upload.get("ie_tp") or 0)
        checks["ie_tp_ge"] = int(cand_upload.get("ie_tp") or 0) >= int(base_upload.get("ie_tp") or 0)
        for table in ("all_gt", "sign_only"):
            checks[f"{table}.spurious_le"] = int((cand_upload.get(table) or {}).get("spurious") or 0) <= int((base_upload.get(table) or {}).get("spurious") or 0)
        details["ie"] = {"base_ie_gt": base_upload.get("ie_gt"), "cand_ie_gt": cand_upload.get("ie_gt"), "base_ie_tp": base_upload.get("ie_tp"), "cand_ie_tp": cand_upload.get("ie_tp")}
    acc_checks = {
        "acceptance_overall_pass": cand_acc.get("overall_status") == "PASS",
        "negatives100_strict_zero": (
            (cand_acc.get("negatives100") or {}).get("images_with_detections") == 0
            and (cand_acc.get("negatives100") or {}).get("detections") == 0
            and (cand_acc.get("negatives100") or {}).get("verified") == 0
            and (cand_acc.get("negatives100") or {}).get("status") == "PASS"
        ),
        "real_eval_6_tp_ge_6_wrong_0": (
            int(((cand_acc.get("real_eval_6") or {}).get("summary") or {}).get("tp") or 0) >= 6
            and int(((cand_acc.get("real_eval_6") or {}).get("summary") or {}).get("wrong") or 0) == 0
        ),
        "debug_parity_equal": bool((cand_acc.get("debug_parity") or {}).get("equal"))
        and (cand_acc.get("debug_parity") or {}).get("status") == "PASS",
    }
    checks.update(acc_checks)
    return {"flag": flag, "pass": all(checks.values()), "checks": checks, "details": details,
            "acceptance": {"base": base_acc, "cand": cand_acc}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("upload")
    p.add_argument("--json", required=True)
    p.add_argument("--out-json", required=True)
    p = sub.add_parser("acceptance")
    p.add_argument("--json", required=True)
    p.add_argument("--out-json", required=True)
    p = sub.add_parser("gate")
    p.add_argument("--baseline-upload", required=True)
    p.add_argument("--candidate-upload", required=True)
    p.add_argument("--baseline-acceptance", required=True)
    p.add_argument("--candidate-acceptance", required=True)
    p.add_argument("--flag", required=True)
    p.add_argument("--out-json", required=True)
    p = sub.add_parser("clean-ab")
    p.add_argument("--serving-json", required=True)
    p.add_argument("--clean-json", required=True)
    p.add_argument("--subsets-json", required=True)
    p.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "upload":
        out = upload_metrics(load_json(Path(args.json)))
    elif args.cmd == "acceptance":
        out = acceptance_metrics(load_json(Path(args.json)))
    elif args.cmd == "gate":
        bu = upload_metrics(load_json(Path(args.baseline_upload)))
        cu = upload_metrics(load_json(Path(args.candidate_upload)))
        ba = acceptance_metrics(load_json(Path(args.baseline_acceptance)))
        ca = acceptance_metrics(load_json(Path(args.candidate_acceptance)))
        out = hard_gate(bu, cu, args.flag, ba, ca)
    else:
        subsets = load_json(Path(args.subsets_json))
        serving = clean_holdout_metrics(load_json(Path(args.serving_json)), subsets)
        clean = clean_holdout_metrics(load_json(Path(args.clean_json)), subsets)
        out = {"serving": serving, "clean_v2": clean}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": args.out_json, "summary": {
        k: out.get(k) for k in ("overall_status", "status_counts", "pass", "flag", "checks")
        if k in out
    }}, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()
