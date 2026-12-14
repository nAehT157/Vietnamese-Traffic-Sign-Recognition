"""Summarize pre/post small-sign baseline and candidate runs into one JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "preprocessing_output" / "small_signs_2026-12-15"


def _load(name: str):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _latency(eval_payload: dict) -> dict:
    values = sorted(
        float(row["elapsed_ms"])
        for row in eval_payload.get("images") or []
        if row.get("elapsed_ms") is not None
    )
    if not values:
        return {}
    def pct(p: float) -> float:
        idx = min(len(values) - 1, max(0, int(round((p / 100.0) * (len(values) - 1)))))
        return round(values[idx], 1)
    return {
        "count": len(values), "p50": pct(50), "p95": pct(95),
        "min": round(values[0], 1), "max": round(values[-1], 1),
    }


def _eval_summary(eval_payload: dict) -> dict:
    final = eval_payload["stages"][-1]
    verified = eval_payload.get("verified_summary") or {}
    review_dets = sum(
        1 for row in eval_payload.get("images") or []
        for det in row.get("detections") or []
        if det.get("needs_review") or det.get("board") or det.get("verified") is False
    )
    return {
        "final": {
            k: final.get(k)
            for k in (
                "images", "gt", "det", "matched", "tp", "wrong", "missed",
                "spurious", "detection_recall", "classification_acc",
                "end_to_end_recall", "precision",
            )
        },
        "bins": final.get("bins"),
        "verified": {
            k: verified.get(k)
            for k in ("images", "gt", "det", "matched", "tp", "wrong", "missed",
                      "spurious", "precision", "end_to_end_recall")
        },
        "review_det": review_dets,
        "review_rate": round(review_dets / final.get("det", 1), 4) if final.get("det") else None,
        "ms_per_image": eval_payload.get("ms_per_image"),
        "latency_ms": _latency(eval_payload),
        "by_source": eval_payload.get("final_by_source"),
        "by_review": eval_payload.get("final_by_review"),
        "by_reason": eval_payload.get("final_by_reason"),
    }


def _per_image(b: dict, c: dict) -> list[dict]:
    bm = {r["image"]: r for r in b.get("images") or []}
    cm = {r["image"]: r for r in c.get("images") or []}
    rows = []
    for image in sorted(set(bm) | set(cm)):
        br, cr = bm.get(image), cm.get(image)
        if br is None or cr is None:
            continue
        bf, cf = br["final"], cr["final"]
        def _review_verified(row, key):
            for item in row.get("review_breakdown") or []:
                if item.get("key") == key:
                    return {
                        "det": item.get("det"), "tp": item.get("tp"),
                        "spurious": item.get("spurious"),
                        "wrong": (item.get("matched") or 0) - (item.get("tp") or 0),
                        "precision": item.get("precision"),
                    }
            return None
        rows.append({
            "image": image,
            "gt": bf.get("gt"),
            "baseline": {
                "det": bf.get("det"), "tp": bf.get("tp"), "wrong": bf.get("wrong"),
                "missed": bf.get("missed"), "spurious": bf.get("spurious"),
                "verified": _review_verified(br, "verified"),
                "review": _review_verified(br, "needs_review"),
                "elapsed_ms": br.get("elapsed_ms"),
            },
            "candidate": {
                "det": cf.get("det"), "tp": cf.get("tp"), "wrong": cf.get("wrong"),
                "missed": cf.get("missed"), "spurious": cf.get("spurious"),
                "verified": _review_verified(cr, "verified"),
                "review": _review_verified(cr, "needs_review"),
                "elapsed_ms": cr.get("elapsed_ms"),
            },
            "delta": {
                "tp": (cf.get("tp") or 0) - (bf.get("tp") or 0),
                "wrong": (cf.get("wrong") or 0) - (bf.get("wrong") or 0),
                "missed": (cf.get("missed") or 0) - (bf.get("missed") or 0),
                "spurious": (cf.get("spurious") or 0) - (bf.get("spurious") or 0),
                "det": (cf.get("det") or 0) - (bf.get("det") or 0),
            },
        })
    return rows


def _rescued(trace_path: Path) -> dict:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    items = []
    for cand in trace.get("candidates") or []:
        gate = cand.get("color_gate") or {}
        if gate.get("reason") != "small_sign_rescue":
            continue
        s7 = (cand.get("stages") or {}).get("S7") or {}
        s8 = (cand.get("stages") or {}).get("S8") or {}
        s10 = (cand.get("stages") or {}).get("S10") or {}
        det = cand.get("final_detection") or {}
        pd = cand.get("padding_diag") or {}
        if s10.get("present") and s10.get("result"):
            s10_res = s10.get("result")
        elif cand.get("decision") == "kept" and det and s8.get("present") and s8.get("result"):
            # Saved trace from the pre-final_proposal_id-fix trace script had no
            # per-proposal S10 lookup; kept final_detection + S8 result is the
            # same 1-1 match on the same box/code.
            s10_res = s8.get("result")
        else:
            s10_res = "missed"
        items.append({
            "image": cand.get("image"),
            "proposal_id": cand.get("proposal_id"),
            "s7_result": s7.get("result") if s7.get("present") else "missed",
            "s10_result": s10_res,
            "pre_gate_code": cand.get("pre_gate_code"),
            "final_code": cand.get("final_code"),
            "yolo_code": cand.get("yolo_code"),
            "yolo_conf": cand.get("yolo_conf"),
            "source_min_side": ((pd.get("source_min_side_raw"))),
            "source_size_raw": cand.get("source_size_raw"),
            "box": cand.get("det_bbox"),
            "rescue_path": (gate.get("rescue") or {}).get("path"),
            "inner_relaxed": ((pd.get("inner") or {}).get("relaxed")),
            "classifier_gate": ((cand.get("classifier") or {}).get("gate")),
            "final_detection": det,
            "verified": det.get("verified"),
            "needs_review": det.get("needs_review"),
            "review_reason": det.get("review_reason"),
            "detection_reason": det.get("detection_reason"),
        })
    out_counts = Counter(x["s10_result"] for x in items)
    tp = out_counts.get("tp", 0)
    nontp = len(items) - tp
    return {
        "count": len(items),
        "by_s10_result": dict(out_counts),
        "by_path": dict(Counter(x["rescue_path"] for x in items)),
        "rescued_precision": round(tp / len(items), 4) if items else None,
        "all_verified_false": all(x["verified"] is False for x in items),
        "all_needs_review_true": all(x["needs_review"] is True for x in items),
        "all_review_reason_small_sign_rescue": all(
            x["review_reason"] == "small_sign_rescue" for x in items
        ),
        "details": items,
        "note": f"rescued_tp={tp}, rescued_non_tp={nontp}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default=str(OUT / "small_signs_summary.json"))
    args = parser.parse_args()
    v_b = _load("val150_baseline.json")
    v_c = _load("val150_candidate.json")
    c_b = _load("crosscheck80_baseline.json")
    c_c = _load("crosscheck80_candidate.json")
    n_b = _load("negatives100_baseline.json")
    n_c = _load("negatives100_candidate.json")
    summary: dict = {
        "task": "small_signs_2026-12-15",
        "git_head": "c0d97fc424675268b497a5b8266b17d336732bfa",
        "checkpoints_sha256": {
            "backend/models/best.pt": _sha(PROJECT / "backend/models/best.pt"),
            "backend/models/best_cls257.pt": _sha(PROJECT / "backend/models/best_cls257.pt"),
        },
        "source_sha256_after": {
            name: _sha(PROJECT / name) for name in (
                "backend/app/services/vision_engine.py",
                "backend/app/services/face_evidence.py",
                "scripts/_impl/eval_upload_pipeline_ablation.py",
                "scripts/_impl/analyze_small_signs_trace.py",
                "scripts/_impl/build_small_signs_review_queue.py",
                "scripts/_impl/probe_r308b_blue_background.py",
                "scripts/_impl/summarize_small_signs_results.py",
                "backend/tests/test_upload_pipeline_regressions.py",
                "backend/tests/test_icon_regression.py",
                "frontend/src/components/detectionLedger.js",
                "frontend/tests/detectionLedger.test.mjs",
            )
        },
        "artifacts": {},
        "val150": {},
        "crosscheck80": {},
        "negatives100": {},
        "review_queue": _load("review_queue.json"),
        "r308b_blue_probe": _load("r308b_blue_probe.json"),
        "acceptance_candidate": _load("acceptance_candidate.json"),
        "tests_status": _load("tests_status.json"),
    }
    if v_b and v_c:
        summary["val150"] = {
            "baseline": _eval_summary(v_b),
            "candidate": _eval_summary(v_c),
            "per_image": _per_image(v_b, v_c),
            "sign_only_baseline": _load("sign_only_val150_baseline.json"),
            "sign_only_candidate": _load("sign_only_val150_candidate.json"),
            "candidate_rescued": _rescued(OUT / "val150_candidate_trace.json"),
        }
    if c_b and c_c:
        summary["crosscheck80"] = {
            "baseline": _eval_summary(c_b),
            "candidate": _eval_summary(c_c),
            "per_image": _per_image(c_b, c_c),
            "candidate_rescued": _rescued(OUT / "crosscheck80_candidate_trace.json"),
        }
    if n_b and n_c:
        def _neg(d):
            base = d.get("negatives") or {}
            return {
                k: base.get(k) for k in (
                    "images", "images_with_detections", "images_with_verified",
                    "detections", "verified", "ms_per_image",
                )
            }
        summary["negatives100"] = {"baseline": _neg(n_b), "candidate": _neg(n_c)}
    # Criteria evaluation against the fixed acceptance threshold.
    criteria = {}
    if v_b and v_c and c_b and c_c and n_b and n_c:
        vb, vc = v_b["stages"][-1], v_c["stages"][-1]
        cb, cc = c_b["stages"][-1], c_c["stages"][-1]
        vvb, vvc = v_b.get("verified_summary") or {}, v_c.get("verified_summary") or {}
        cvb, cvc = c_b.get("verified_summary") or {}, c_c.get("verified_summary") or {}
        small_b = (vb["bins"]["<12"]["tp"] + vb["bins"]["12-<20"]["tp"])
        small_c = (vc["bins"]["<12"]["tp"] + vc["bins"]["12-<20"]["tp"])
        v_errors_c = int(vvc.get("wrong") or 0) + int(vvc.get("spurious") or 0)
        cv_errors_c = int(cvc.get("wrong") or 0) + int(cvc.get("spurious") or 0)
        criteria = {
            "val150_small_tp_increase": {
                "baseline_lt20_tp": small_b, "candidate_lt20_tp": small_c,
                "delta": small_c - small_b, "pass": small_c > small_b,
            },
            "val150_precision_ge_0.96": {
                "baseline": vb.get("precision"), "candidate": vc.get("precision"),
                "pass": float(vc.get("precision") or 0) >= 0.96,
            },
            "verified_tp_at_least_121": {
                "baseline": vvb.get("tp"), "candidate": vvc.get("tp"),
                "pass": int(vvc.get("tp") or 0) >= 121,
            },
            "verified_errors_le_3": {
                "baseline": (int(vvb.get("wrong") or 0) + int(vvb.get("spurious") or 0)),
                "candidate": v_errors_c, "pass": v_errors_c <= 3,
            },
            "negative_verified_fp_not_increased": {
                "baseline": (n_b.get("negatives") or {}).get("verified"),
                "candidate": (n_c.get("negatives") or {}).get("verified"),
                "pass": int((n_c.get("negatives") or {}).get("verified") or 0)
                <= int((n_b.get("negatives") or {}).get("verified") or 0),
            },
            "crosscheck_no_tp_decrease_and_no_verified_error_increase": {
                "baseline_tp": cb.get("tp"), "candidate_tp": cc.get("tp"),
                "baseline_verified_errors": (int(cvb.get("wrong") or 0) + int(cvb.get("spurious") or 0)),
                "candidate_verified_errors": cv_errors_c,
                "pass": int(cc.get("tp") or 0) >= int(cb.get("tp") or 0)
                and cv_errors_c <= (int(cvb.get("wrong") or 0) + int(cvb.get("spurious") or 0)),
            },
        }
        if summary.get("val150", {}).get("candidate_rescued"):
            r = summary["val150"]["candidate_rescued"]
            criteria["rescued_flags_and_precision"] = {
                "count": r["count"], "by_s10_result": r["by_s10_result"],
                "precision": r["rescued_precision"],
                "all_verified_false": r["all_verified_false"],
                "all_needs_review_true": r["all_needs_review_true"],
                "all_reason_small_sign_rescue": r["all_review_reason_small_sign_rescue"],
                "pass": bool(
                    r["all_verified_false"] and r["all_needs_review_true"]
                    and r["all_review_reason_small_sign_rescue"]
                ),
            }
        acc = summary.get("acceptance_candidate") or {}
        old_acc_path = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14" / "acceptance.json"
        old_acc = json.loads(old_acc_path.read_text(encoding="utf-8")) if old_acc_path.is_file() else None
        upload_same = None
        if acc and old_acc:
            def _sig(res):
                return [
                    (d.get("code"), d.get("bbox_px"), d.get("verified"),
                     d.get("needs_review"), d.get("review_reason"),
                     d.get("code_source"), d.get("detection_reason"))
                    for d in res.get("detections") or []
                ]
            same = True
            for name, item in (old_acc.get("sets", {}).get("user_screenshot_rois") or {}).items():
                new_item = (acc.get("sets", {}).get("user_screenshot_rois") or {}).get(name) or {}
                if _sig(item.get("result") or {}) != _sig(new_item.get("result") or {}):
                    same = False
            for key in ("real_eval_6", "official82_focus_6"):
                old_rows = (old_acc.get("sets", {}).get(key) or {}).get("images") or []
                new_rows = (acc.get("sets", {}).get(key) or {}).get("images") or []
                if len(old_rows) != len(new_rows):
                    same = False
                else:
                    for a, b in zip(old_rows, new_rows):
                        if _sig({"detections": a.get("detections")}) != _sig({"detections": b.get("detections")}):
                            same = False
            upload_same = same
        boards = (acc.get("sets") or {}).get("constructed_board") or []
        rois = (acc.get("sets") or {}).get("user_screenshot_rois") or {}
        debug_parity = (acc.get("sets") or {}).get("debug_parity") or {}
        preview_ok = all(
            len((rois.get(name, {}).get("result") or {}).get("detections") or []) == 8
            and all(
                d.get("board") and d.get("needs_review") and not d.get("verified")
                for d in ((rois.get(name, {}).get("result") or {}).get("detections") or [])
            )
            for name in ("preview_316x166", "preview_700x367")
        )
        single_roi_expected = {"roi_W201a": "W.201a", "roi_R308b": "R.308b", "roi_P138": "P.138"}
        single_rois_ok = all(
            len((rois.get(name, {}).get("result") or {}).get("detections") or []) == 1
            and ((rois.get(name, {}).get("result") or {}).get("detections") or [{}])[0].get("code") == code
            for name, code in single_roi_expected.items()
        )
        criteria["upload_regression"] = {
            "boards_codes_ok": [r.get("codes_ok") for r in boards],
            "boards_all_review": [r.get("all_board_review") for r in boards],
            "boards_count": [r.get("board_count") for r in boards],
            "boards_detections": [len((r.get("result") or {}).get("detections") or []) for r in boards],
            "previews_8_of_8_all_review": preview_ok,
            "roi_detection_counts": {
                name: len((item.get("result") or {}).get("detections") or [])
                for name, item in rois.items()
            },
            "single_rois_exact": single_rois_ok,
            "upload_sets_equal_previous_acceptance": upload_same,
            "focus6_and_real_eval6_equal_previous_acceptance": upload_same,
            "debug_parity_equal": debug_parity.get("equal"),
            "pass": bool(
                all(r.get("codes_ok") and r.get("all_board_review") and r.get("board_count") == 8
                    for r in boards)
                and preview_ok and single_rois_ok
                and upload_same is True
                and debug_parity.get("equal") is True
            ),
        }
        summary["criteria"] = criteria
        summary["decision"] = {
            "enable_default": all(
                bool(v.get("pass")) for v in criteria.values()
            ),
            "reason": "all fixed criteria passed" if all(
                bool(v.get("pass")) for v in criteria.values()
            ) else "one or more fixed criteria failed",
        }
    # Artifact listing (names/sizes) for provenance.
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            summary["artifacts"][path.name] = {
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    for key in ("val150", "crosscheck80"):
        block = summary.get(key) or {}
        if block:
            b = block["baseline"]["final"]
            c = block["candidate"]["final"]
            print(key, "baseline", b)
            print(key, "candidate", c)


if __name__ == "__main__":
    main()
