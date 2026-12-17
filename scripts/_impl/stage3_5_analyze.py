"""Stage 3.5 before/after analysis (baseline vs tag) over fixed prediction JSONLs.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/stage3_5_analyze.py --tag p0_all
    .venv\\Scripts\\python.exe scripts/_impl/stage3_5_analyze.py --tag final
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl import stage3_5_core as C  # noqa: E402


def load_rows(tag: str) -> dict[tuple[str, str], dict]:
    path = C.STAGE / f"{tag}_predictions.jsonl"
    out: dict[tuple[str, str], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[(r["set"], r["name"])] = r
    return out


def det_sig(d: dict) -> tuple:
    return (
        d.get("code"),
        bool(d.get("verified") is True and not d.get("needs_review") and not d.get("board")),
        bool(d.get("needs_review")),
        d.get("review_reason"),
        d.get("value_confirmed"),
        bool(d.get("value_conflict")),
        d.get("value_text"),
    )


def is_verified(d: dict) -> bool:
    return bool(d.get("verified") is True and not d.get("needs_review") and not d.get("board"))


def code_group(code: str) -> str:
    for pref in ("P.127-", "R.306-", "P.115-", "P.118-"):
        if code.startswith(pref):
            return pref
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--baseline", default="baseline")
    args = ap.parse_args()
    base_sum = C.load_json(C.STAGE / f"{args.baseline}_summary.json")
    after_sum = C.load_json(C.STAGE / f"{args.tag}_summary.json")
    base = load_rows(args.baseline)
    after = load_rows(args.tag)
    manifest = C.load_json(C.STAGE / "sets_manifest.json")

    out: dict = {"tag": args.tag, "baseline": args.baseline, "generated_snapshot": C.sha256_file(C.STAGE / "sets_manifest.json")}
    # 1) per-set summary
    sets = {}
    for name in sorted(set(base_sum["sets"]) | set(after_sum["sets"])):
        b = base_sum["sets"].get(name, {})
        a = after_sum["sets"].get(name, {})
        sets[name] = {
            "before": {k: b.get(k) for k in ("images", "detections", "verified", "review_rate", "ocr_calls_total", "ocr_calls_per_image", "ms_per_image", "max_ms")},
            "after": {k: a.get(k) for k in ("images", "detections", "verified", "review_rate", "ocr_calls_total", "ocr_calls_per_image", "ms_per_image", "max_ms")},
            "before_labelled": b.get("labelled"),
            "after_labelled": a.get("labelled"),
        }
    out["sets"] = sets

    # 2) diag 36 table
    diag_items = manifest["sets"]["diag_train_speed36"]["items"]
    diag_rows = []
    target5 = {"3706.jpg", "3717.jpg", "3741.jpg", "3753.jpg", "3755.jpg"}
    for it in diag_items:
        key = ("diag_train_speed36", it["name"])
        b = base.get(key, {})
        a = after.get(key, {})
        def fmt(row):
            return [
                {
                    "code": d.get("code"),
                    "verified": is_verified(d),
                    "review": bool(d.get("needs_review")),
                    "reason": d.get("review_reason"),
                    "value_text": d.get("value_text"),
                    "value_confirmed": d.get("value_confirmed"),
                    "value_conflict": d.get("value_conflict"),
                    "votes": [
                        {
                            "source": v.get("source"),
                            "value": v.get("value"),
                            "confidence": v.get("confidence"),
                            "usable": v.get("usable"),
                            "accepted": v.get("accepted"),
                            "reason": v.get("reason"),
                        }
                        for v in ((d.get("value_evidence") or {}).get("votes") or [])
                    ],
                }
                for d in (row.get("detections") or [])
            ]
        rec = {
            "name": it["name"],
            "source_label": it.get("source_label"),
            "gt_index": it.get("gt_index"),
            "cluster": it.get("cluster"),
            "source_sha256": it.get("source_sha256"),
            "is_target5": it["name"] in target5,
            "before": fmt(b),
            "after": fmt(a),
        }
        diag_rows.append(rec)
    out["diag36"] = diag_rows
    out["diag36_totals"] = {
        "images": len(diag_rows),
        "before_dets": sum(len(r["before"]) for r in diag_rows),
        "after_dets": sum(len(r["after"]) for r in diag_rows),
        "before_verified": sum(1 for r in diag_rows for d in r["before"] if d["verified"]),
        "after_verified": sum(1 for r in diag_rows for d in r["after"] if d["verified"]),
        "after_value_conflict": sum(1 for r in diag_rows for d in r["after"] if d["value_conflict"]),
        "target5_after": [
            {"name": r["name"], "after": r["after"]} for r in diag_rows if r["is_target5"]
        ],
    }
    # write CSV table
    csv_path = C.STAGE / f"{args.tag}_diag36.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "name", "source_label", "gt_index", "cluster", "source_sha256",
            "before_codes_verified", "after_codes_verified", "after_reasons",
            "after_value_conflict", "after_votes",
        ])
        for r in diag_rows:
            btxt = ";".join(f"{d['code']}|{'V' if d['verified'] else 'R'}" for d in r["before"])
            atxt = ";".join(f"{d['code']}|{'V' if d['verified'] else 'R'}" for d in r["after"])
            votes = ";".join(
                f"{v['source']}:{v['value'] or '-'}:{v['confidence']}:{'usable' if v['usable'] else 'unusable'}:{v['reason']}"
                for d in r["after"] for v in d["votes"]
            )
            w.writerow([
                r["name"], r["source_label"], r["gt_index"], r["cluster"], r["source_sha256"],
                btxt, atxt, ";".join(str(d["reason"]) for d in r["after"]),
                ";".join(str(d["value_conflict"]) for d in r["after"]), votes,
            ])

    # 3) val_fixed positive speed controls by code
    gt_val = {
        it["name"]: it.get("gt_labels") or []
        for it in manifest["sets"]["val_fixed"]["items"]
    }
    def val_code_stats(rows):
        stats = defaultdict(lambda: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0,
                                     "verified_tp": 0, "verified_wrong": 0, "review_dets": 0})
        for (set_name, name), row in rows.items():
            if set_name != "val_fixed" or name not in gt_val:
                continue
            gts = gt_val[name]
            dets = row.get("detections") or []
            pairs = C.greedy_pairs([g["bbox_px"] for g in gts], [d.get("bbox_px") or [0, 0, 0, 0] for d in dets], 0.5)
            pair_by_gt = {gi: di for gi, di in pairs}
            for gi, g in enumerate(gts):
                c = g["code"]
                s = stats[c]
                s["gt"] += 1
                di = pair_by_gt.get(gi)
                if di is None:
                    s["missed"] += 1
                    continue
                d = dets[di]
                s["matched"] += 1
                if d.get("code") == c:
                    s["tp"] += 1
                    if is_verified(d):
                        s["verified_tp"] += 1
                else:
                    s["wrong"] += 1
                    if is_verified(d):
                        s["verified_wrong"] += 1
        return {k: dict(v) for k, v in sorted(stats.items())}
    bstats, astats = val_code_stats(base), val_code_stats(after)
    wanted_codes = [f"P.127-{v}" for v in (10, 40, 50, 60, 80, 100, 120)]
    out["val_speed_positive_controls"] = {
        code: {"before": bstats.get(code), "after": astats.get(code)} for code in wanted_codes
    }
    # grouped codepoint stats for all val GT codes (useful summary)
    def group_agg(stats, pred):
        agg = defaultdict(Counter)
        for code, s in stats.items():
            if not pred(code):
                continue
            # re-aggregate cannot from stats keys alone; handled below separately
        return agg
    # aggregate all P.127 codes and confusable codes at code level from val stats
    out["val_fixed_code_stats_before"] = {k: v for k, v in bstats.items() if k.startswith(("P.127", "R.306", "P.115", "P.118"))}
    out["val_fixed_code_stats_after"] = {k: v for k, v in astats.items() if k.startswith(("P.127", "R.306", "P.115", "P.118"))}
    # all other speed GT detections that got pushed to review with same code
    pushed = []
    for (set_name, name), brow in base.items():
        if set_name not in ("val_fixed", "real_eval_labelled"):
            continue
        arow = after.get((set_name, name))
        if arow is None:
            continue
        bdets = brow.get("detections") or []
        adets = arow.get("detections") or []
        used = set()
        for bd in bdets:
            if not is_verified(bd):
                continue
            bb = bd.get("bbox_px") or [0, 0, 0, 0]
            best = None
            for i, ad in enumerate(adets):
                if i in used:
                    continue
                s = C.iou([float(v) for v in bb], [float(v) for v in (ad.get("bbox_px") or [0, 0, 0, 0])])
                if s >= 0.5 and (best is None or s > best[0]):
                    best = (s, i, ad)
            if best is None:
                pushed.append({"set": set_name, "name": name, "before": bd.get("code"), "after": None, "change": "box_deleted"})
                continue
            _, idx, ad = best
            used.add(idx)
            if bd.get("code") == ad.get("code") and not is_verified(ad):
                pushed.append({
                    "set": set_name, "name": name, "code": ad.get("code"),
                    "change": "verified_to_review",
                    "review_reason": ad.get("review_reason"),
                    "value_text": ad.get("value_text"),
                })
            elif bd.get("code") != ad.get("code"):
                pushed.append({
                    "set": set_name, "name": name,
                    "before": bd.get("code"), "after": ad.get("code"),
                    "change": "code_changed_verified_to_review",
                    "review_reason": ad.get("review_reason"),
                })
    out["verified_true_box_changes"] = pushed

    # 4) fixture reports (before/after asset controls)
    out["fixture_report"] = {
        "before": base_sum.get("fixture_report", {}),
        "after": after_sum.get("fixture_report", {}),
    }
    # 5) all changed rows across sets (compact)
    changed = []
    for key, brow in base.items():
        arow = after.get(key)
        if arow is None:
            continue
        bsig = [det_sig(d) for d in (brow.get("detections") or [])]
        asig = [det_sig(d) for d in (arow.get("detections") or [])]
        if bsig != asig:
            changed.append({
                "set": key[0], "name": key[1],
                "before": [{"code": d[0], "verified": d[1], "review": d[2], "reason": d[3], "value_confirmed": d[4], "value_conflict": d[5], "value_text": d[6]} for d in bsig],
                "after": [{"code": d[0], "verified": d[1], "review": d[2], "reason": d[3], "value_confirmed": d[4], "value_conflict": d[5], "value_text": d[6]} for d in asig],
            })
    out["changed_rows"] = changed
    out["changed_rows_count"] = len(changed)

    out_path = C.STAGE / f"{args.tag}_analysis.json"
    C.write_json(out_path, out)
    print(f"[analysis] wrote {out_path}", flush=True)
    print("[sets]")
    for name, s in sets.items():
        b, a = s["before"], s["after"]
        print(f"  {name}: det {b['detections']}->{a['detections']} ver {b['verified']}->{a['verified']} review {b['review_rate']}->{a['review_rate']} ocr {b['ocr_calls_total']}->{a['ocr_calls_total']} ms {b['ms_per_image']}->{a['ms_per_image']}")
        bl, al = s["before_labelled"], s["after_labelled"]
        if bl and al:
            print(f"    labelled GT={bl['gt']} TP {bl['tp']}->{al['tp']} wrong {bl['wrong']}->{al['wrong']} missed {bl['missed']}->{al['missed']} spur {bl['spurious']}->{al['spurious']} vTP {bl['verified_tp']}->{al['verified_tp']} vWrong {bl['verified_wrong']}->{al['verified_wrong']} vPrec {bl['verified_precision']}->{al['verified_precision']} vRec {bl['verified_recall']}->{al['verified_recall']} recall {bl['end_to_end_recall']}->{al['end_to_end_recall']} prec {bl['precision']}->{al['precision']} review {bl['review_rate']}->{al['review_rate']}")
    print("[diag36]", out["diag36_totals"]["before_dets"], "->", out["diag36_totals"]["after_dets"],
          "verified", out["diag36_totals"]["before_verified"], "->", out["diag36_totals"]["after_verified"],
          "value_conflict", out["diag36_totals"]["after_value_conflict"])
    print("[val speed positives]")
    for code, rec in out["val_speed_positive_controls"].items():
        print(" ", code, "before", rec["before"], "after", rec["after"])
    print("[verified_true_box_changes]", len(pushed))
    for item in pushed[:30]:
        print("  ", item)
    print("[changed_rows]", len(changed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
