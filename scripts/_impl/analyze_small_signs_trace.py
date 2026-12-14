"""Analyze extended small-sign trace (proposal-level and GT-level).

Reads the trace JSON produced by eval_upload_pipeline_ablation.py --trace-json
plus the corresponding eval JSON, without running inference.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _inc(c: Counter, key) -> None:
    c[str(key)] += 1


def _bin_runtime(side) -> str:
    try:
        v = float(side)
    except (TypeError, ValueError):
        return "missing"
    if v < 12:
        return "<12"
    if v < 20:
        return "12-<20"
    if v < 30:
        return "20-<30"
    return ">=30"


def analyze(trace_path: Path, eval_path: Path | None) -> dict:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    records = trace.get("records") or []
    candidates = trace.get("candidates") or []
    gt_records = trace.get("gt_records") or []
    out: dict = {
        "trace_path": str(trace_path),
        "eval_path": str(eval_path) if eval_path else None,
        "images": trace.get("images"),
        "counts": {
            "loss_records": len(records),
            "gt_records": len(gt_records),
            "candidates": len(candidates),
        },
    }
    if eval_path and eval_path.is_file():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        stages = {s["stage"]: s for s in ev.get("stages") or []}
        out["eval"] = {
            "final": ev["stages"][-1],
            "verified_summary": ev.get("verified_summary"),
            "source": ev.get("final_by_source"),
            "review": ev.get("final_by_review"),
            "reason": ev.get("final_by_reason"),
            "ms_per_image": ev.get("ms_per_image"),
            "stages": {
                name: {k: stages[name].get(k) for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")}
                for name in ("S7_after_classifier", "S8_after_color_gate", "S10_final_merged")
                if name in stages
            },
        }
        elapsed = sorted(float(r.get("elapsed_ms")) for r in ev.get("images") or [] if r.get("elapsed_ms") is not None)
        if elapsed:
            def pct(p):
                idx = min(len(elapsed) - 1, max(0, int(round((p / 100.0) * (len(elapsed) - 1)))))
                return elapsed[idx]
            out["eval"]["latency_ms"] = {
                "count": len(elapsed), "p50": pct(50), "p95": pct(95),
                "min": elapsed[0], "max": elapsed[-1],
            }

    # Loss record breakdown (S7 TP -> S8 not TP)
    reason_c = Counter(); gate_c = Counter(); cause_c = Counter(); cls_c = Counter()
    branch_c = Counter(); cls_status_c = Counter(); cls_zero_c = Counter()
    runtime_bin_c = Counter(); gt_bin_c = Counter(); tag_c = Counter()
    inner_strict_c = Counter(); padded_strict_c = Counter()
    inner_vs_padded_blue = []
    classes = Counter(); sources = Counter()
    for r in records:
        _inc(reason_c, r.get("reject_reason") or "none")
        gate = r.get("gate_reason") or "none"
        _inc(gate_c, gate)
        _inc(cause_c, r.get("loss_cause") or "unknown")
        _inc(gt_bin_c, r.get("size_bin"))
        _inc(runtime_bin_c, _bin_runtime(r.get("source_min_side")))
        _inc(tag_c, r.get("tag") or "unknown")
        _inc(classes, r.get("gt_code"))
        cls = r.get("classifier") or {}
        gate_cls = cls.get("gate") or {}
        _inc(branch_c, cls.get("branch") or "missing")
        _inc(cls_status_c, gate_cls.get("status") or "missing")
        if gate_cls.get("score") == 0.0:
            cls_zero_c["zero"] += 1
        elif gate_cls.get("score") is None:
            cls_zero_c["missing"] += 1
        else:
            cls_zero_c["positive"] += 1
        if gate_cls.get("code"):
            _inc(cls_c, gate_cls.get("code"))
        pd = r.get("padding_diag") or {}
        inner = pd.get("inner") or {}
        padded = pd.get("padded") or {}
        if "strict_hopeless" in inner:
            _inc(inner_strict_c, inner.get("strict_hopeless"))
        if "strict_hopeless" in padded:
            _inc(padded_strict_c, padded.get("strict_hopeless"))
        ir = inner.get("relaxed") or {}
        pr = padded.get("relaxed") or {}
        if ir and pr:
            inner_vs_padded_blue.append({
                "image": r.get("image"), "gt_code": r.get("gt_code"),
                "gt_size": r.get("gt_size"),
                "source_min_side": r.get("source_min_side"),
                "inner_red": ir.get("red_core"), "padded_red": pr.get("red_core"),
                "inner_blue": ir.get("blue_core"), "padded_blue": pr.get("blue_core"),
                "inner_warm": ir.get("warm_core"), "padded_warm": pr.get("warm_core"),
                "inner_white": ir.get("white_core"), "padded_white": pr.get("white_core"),
                "inner_strict": inner.get("strict_hopeless"),
                "padded_strict": padded.get("strict_hopeless"),
            })
    out["s7_s8_loss"] = {
        "reject_reason": dict(reason_c),
        "gate_reason": dict(gate_c),
        "loss_cause": dict(cause_c),
        "gt_size_bin": dict(gt_bin_c),
        "runtime_source_side_bin": dict(runtime_bin_c),
        "tag": dict(tag_c),
        "classifier_branch": dict(branch_c),
        "classifier_gate_status": dict(cls_status_c),
        "classifier_gate_score_presence": dict(cls_zero_c),
        "classifier_gate_codes": dict(cls_c),
        "inner_strict_hopeless": {str(k): v for k, v in inner_strict_c.items()},
        "padded_strict_hopeless": {str(k): v for k, v in padded_strict_c.items()},
        "top_classes": classes.most_common(20),
        "inner_vs_padded": inner_vs_padded_blue,
    }

    # Candidate-level breakdown.
    decision_c = Counter(); decision_s7_c = Counter(); decision_stage_c = Counter()
    rejected_gate_s7_c = Counter(); rejected_gate_tags = Counter()
    stage_presence = Counter()
    rescued_list = []
    rescued_by_s10 = Counter(); rescued_by_path = Counter()
    color_gate_reason_by_s7 = defaultdict(Counter)

    def source_side_of(c: dict) -> int | None:
        side = c.get("source_min_side")
        if side is None:
            side = ((c.get("padding_diag") or {}).get("source_min_side_raw"))
        if side is None:
            side = (((c.get("stages") or {}).get("S7") or {}).get("source_min_side"))
        return side

    candidate_summary = []
    s10_status_c = Counter()
    for c in candidates:
        dec = c.get("decision") or "unknown"
        _inc(decision_c, dec)
        s7 = (c.get("stages") or {}).get("S7") or {}
        s7_res = s7.get("result") or ("missing" if not s7.get("present") else "matched_unknown")
        s10 = (c.get("stages") or {}).get("S10") or {}
        s10_res = s10.get("result") if s10.get("present") else "missed"
        gate_all = c.get("color_gate") or {}
        if gate_all.get("reason") == "small_sign_rescue":
            if not s10.get("present") and c.get("decision") == "kept" and c.get("final_detection"):
                s8 = (c.get("stages") or {}).get("S8") or {}
                if s8.get("present") and s8.get("result"):
                    s10_res = s8.get("result")
            pd = c.get("padding_diag") or {}
            cls = c.get("classifier") or {}
            gate_cls = cls.get("gate") or {}
            rescue = gate_all.get("rescue") or {}
            rpath = rescue.get("path") or "unknown"
            _inc(rescued_by_s10, s10_res)
            _inc(rescued_by_path, rpath)
            rescued_list.append({
                "image": c.get("image"), "proposal_id": c.get("proposal_id"),
                "source": c.get("source"), "tag": c.get("tag"),
                "s7_result": s7_res, "s7_gt_code": s7.get("gt_code"),
                "s10_result": s10_res,
                "pre_gate_code": c.get("pre_gate_code"),
                "final_code": c.get("final_code"),
                "yolo_code": c.get("yolo_code"), "yolo_conf": c.get("yolo_conf"),
                "source_min_side": source_side_of(c),
                "source_size_raw": c.get("source_size_raw"),
                "box": c.get("det_bbox"),
                "rescue_path": rpath,
                "gate_reason": gate_all.get("reason"),
                "classifier_branch": cls.get("branch"),
                "classifier_gate": gate_cls,
                "inner_shape": (pd.get("inner") or {}).get("shape"),
                "padded_shape": (pd.get("padded") or {}).get("shape"),
                "inner_relaxed": (pd.get("inner") or {}).get("relaxed"),
                "verified": (c.get("final_detection") or {}).get("verified"),
                "needs_review": (c.get("final_detection") or {}).get("needs_review"),
                "review_reason": (c.get("final_detection") or {}).get("review_reason"),
                "detection_reason": (c.get("final_detection") or {}).get("detection_reason"),
                "final_detection": c.get("final_detection"),
            })
        key = f"{dec}|S7={s7_res}"
        _inc(decision_s7_c, key)
        for st in ("S7", "after_gate", "S8", "S9", "S10"):
            if ((c.get("stages") or {}).get(st) or {}).get("present"):
                _inc(stage_presence, st)
        gate = c.get("color_gate") or {}
        if dec == "rejected_color_gate":
            _inc(rejected_gate_s7_c, s7_res)
            _inc(rejected_gate_tags, c.get("tag"))
            _inc(color_gate_reason_by_s7[s7_res], gate.get("reason") or "none")
            pd = c.get("padding_diag") or {}
            inner = pd.get("inner") or {}
            padded = pd.get("padded") or {}
            cls = c.get("classifier") or {}
            gate_cls = cls.get("gate") or {}
            candidate_summary.append({
                "image": c.get("image"), "proposal_id": c.get("proposal_id"),
                "tag": c.get("tag"), "s7_result": s7_res,
                "s7_gt_code": s7.get("gt_code"), "s7_gt_index": s7.get("gt_index"),
                "pre_gate_code": c.get("pre_gate_code"),
                "final_code": c.get("final_code"),
                "yolo_code": c.get("yolo_code"), "yolo_conf": c.get("yolo_conf"),
                "source_min_side": source_side_of(c),
                "source_size_raw": c.get("source_size_raw"),
                "box": c.get("det_bbox"),
                "gate_reason": gate.get("reason"), "gate_evidence": gate.get("evidence"),
                "gate_relaxed": {k: v for k, v in gate.items() if str(k).startswith("relaxed_")},
                "classifier_branch": cls.get("branch"),
                "classifier_gate": gate_cls,
                "classifier_raw": cls.get("raw"),
                "classifier_seg": cls.get("seg"),
                "inner_strict_hopeless": inner.get("strict_hopeless"),
                "inner_relaxed": inner.get("relaxed"),
                "padded_strict_hopeless": padded.get("strict_hopeless"),
                "padded_relaxed": padded.get("relaxed"),
                "padding_added": (padded.get("padding_added_px") or {}),
                "face": c.get("face"),
            })
    out["candidates"] = {
        "decision": dict(decision_c),
        "decision_by_s7_result": dict(decision_s7_c),
        "stage_presence": dict(stage_presence),
        "rejected_color_gate_by_s7_result": dict(rejected_gate_s7_c),
        "rejected_color_gate_tags": dict(rejected_gate_tags),
        "gate_reason_by_s7_result": {k: dict(v) for k, v in color_gate_reason_by_s7.items()},
        "rejected_color_gate_details_count": len(candidate_summary),
        "rejected_color_gate_details": candidate_summary,
    }
    out["rescued"] = {
        "count": len(rescued_list),
        "by_s10_result": dict(rescued_by_s10),
        "by_path": dict(rescued_by_path),
        "verified_true": sum(1 for r in rescued_list if r.get("verified")),
        "review_true": sum(1 for r in rescued_list if r.get("needs_review")),
        "details": rescued_list,
    }

    # GT-level events.
    events = Counter(); cause_s7s8 = Counter(); cause_s8final = Counter()
    wrong_c = Counter(); spurious_c = Counter()
    for g in gt_records:
        for e in g.get("events") or []:
            _inc(events, e.get("event"))
        if g.get("loss_cause_s7_s8"):
            _inc(cause_s7s8, g.get("loss_cause_s7_s8"))
        if g.get("loss_cause_s8_final"):
            _inc(cause_s8final, g.get("loss_cause_s8_final"))
        st = g.get("states") or {}
        if (st.get("S7") or {}).get("result") == "wrong":
            _inc(wrong_c, g.get("gt_code"))
        for name in ("S7", "after_gate", "S8", "S10"):
            if (st.get(name) or {}).get("result") == "wrong":
                _inc(spurious_c, f"{name}:{(st.get(name) or {}).get('code')}")
    out["gt"] = {
        "events": dict(events),
        "loss_cause_s7_s8": dict(cause_s7s8),
        "loss_cause_s8_final": dict(cause_s8final),
        "s7_wrong_gt_classes": dict(wrong_c),
    }
    # Extra aggregate: all candidate wrong/spurious at S7 for both sides.
    s7_cand = Counter()
    for c in candidates:
        s7 = (c.get("stages") or {}).get("S7") or {}
        if s7.get("present"):
            _inc(s7_cand, s7.get("result"))
    out["s7_candidate_result_counts"] = dict(s7_cand)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--eval-json", default="")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    out = analyze(Path(args.trace), Path(args.eval_json) if args.eval_json else None)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}")
    print(json.dumps({
        "eval_final": out.get("eval", {}).get("final"),
        "latency": out.get("eval", {}).get("latency_ms"),
        "loss": {k: v for k, v in out.get("s7_s8_loss", {}).items() if k != "inner_vs_padded"},
        "candidate_decision": out.get("candidates", {}).get("decision"),
        "rejected_gate_by_s7": out.get("candidates", {}).get("rejected_color_gate_by_s7_result"),
        "gate_reason_by_s7": out.get("candidates", {}).get("gate_reason_by_s7_result"),
        "s7_candidate_result_counts": out.get("s7_candidate_result_counts"),
        "rescued": {k: v for k, v in (out.get("rescued") or {}).items() if k != "details"},
        "gt_events": out.get("gt", {}).get("events"),
    }, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
