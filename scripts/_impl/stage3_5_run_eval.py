"""Stage 3.5: run predictions on fixed sets and summarize before/after.

Usage (GPU, same device for before/after):
    VISION_DEVICE=0 CUDA_VISIBLE_DEVICES=0 .venv\\Scripts\\python.exe ^
        scripts/_impl/stage3_5_run_eval.py --tag p0 --sets all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl import stage3_5_core as C  # noqa: E402


def board_cells(dets: list[dict], width: int, height: int) -> dict[str, str]:
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    out: dict[str, str] = {}
    for det in dets:
        box = det.get("bbox_px") or [0, 0, 0, 0]
        cx, cy = (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
        col = int((cx - mx) // max(1, cellw))
        row = int((cy - my) // max(1, cellh))
        if 0 <= row < 2 and 0 <= col < 4:
            out[f"{row}:{col}"] = str(det.get("code") or "")
    return out


def fixture_report(manifest: dict, rows_by_set: dict[str, list[dict]]) -> dict:
    report: dict = {}
    for set_name, items in (
        ("p0_controls", manifest["sets"]["p0_controls"]["items"]),
        ("p1_confusable_controls", manifest["sets"]["p1_confusable_controls"]["items"]),
        ("p1_fixtures", manifest["sets"]["p1_fixtures"]["items"]),
    ):
        rows = {r["name"]: r for r in rows_by_set.get(set_name, [])}
        out = {}
        for item in items:
            r = rows.get(item["name"])
            if r is None:
                continue
            dets = r.get("detections") or []
            rec: dict = {
                "detections": len(dets),
                "codes": [d.get("code") for d in dets],
                "verified": [bool(d.get("verified") and not d.get("needs_review")) for d in dets],
                "review_reasons": [d.get("review_reason") for d in dets],
                "values": [d.get("value_text") for d in dets],
                "board": r.get("board"),
            }
            if item.get("expected_code"):
                code = item["expected_code"]
                matches = [d for d in dets if d.get("code") == code]
                rec["expected_code"] = code
                rec["pass_code"] = bool(matches)
                rec["pass_single"] = bool(len(dets) == 1 and matches)
                rec["pass_verified"] = bool(any(d.get("verified") and not d.get("needs_review") for d in matches))
                if item.get("expected_value_text"):
                    rec["expected_value_text"] = item["expected_value_text"]
                    rec["pass_value"] = bool(any(d.get("value_text") == item["expected_value_text"] for d in matches))
            if item.get("expected_cells"):
                w, h = int(item["width"]), int(item["height"])
                cells = board_cells(dets, w, h)
                expected = item["expected_cells"]
                rec["cells"] = cells
                rec["correct_cells"] = sum(1 for k, v in expected.items() if cells.get(k) == v)
                rec["expected_cells_count"] = len(expected)
                rec["all_expected_cells_correct"] = all(cells.get(k) == v for k, v in expected.items())
                rec["all_cells_exact"] = bool(set(cells) == set(expected))
                board = r.get("board") or {}
                rec["board_ok"] = bool(
                    board.get("rows") == 2 and board.get("cols") == 4
                    and board.get("count") == len(dets)
                )
                rec["review_only_ok"] = bool(
                    dets and all(d.get("board") is True and d.get("needs_review") is True and d.get("verified") is False for d in dets)
                )
                if item.get("expected_missing_code"):
                    rec["missing_code_absent"] = bool(
                        all(d.get("code") != item["expected_missing_code"] for d in dets)
                    )
                rec["pass"] = bool(
                    rec["all_expected_cells_correct"] and rec["all_cells_exact"]
                    and rec["board_ok"] and rec["review_only_ok"]
                    and rec.get("missing_code_absent", True)
                )
            elif item.get("expected_code"):
                rec["pass"] = bool(rec.get("pass_code"))
            out[item["name"]] = rec
        report[set_name] = out
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sets", default="all")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    manifest_path = C.STAGE / "sets_manifest.json"
    manifest = C.load_json(manifest_path)
    wanted = None if args.sets == "all" else {s.strip() for s in args.sets.split(",") if s.strip()}
    all_items: list[dict] = []
    for set_name, sdata in manifest["sets"].items():
        if wanted is not None and set_name not in wanted:
            continue
        for item in sdata["items"]:
            it = dict(item)
            it["set"] = set_name
            all_items.append(it)
    engine = TrafficSignVisionEngine(C.BACKEND / "models", C.PROJECT)
    params = C.load_a4_params(args.debug)
    print(f"[eval:{args.tag}] sets={sorted({i['set'] for i in all_items})} images={len(all_items)} yolo={engine._yolo_device} cls={engine._cls_device}", flush=True)
    t0 = time.perf_counter()
    rows = C.run_set_predictions(engine, params, all_items, debug=args.debug, progress_every=50)
    elapsed_s = round(time.perf_counter() - t0, 2)

    pred_path = C.STAGE / f"{args.tag}_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_set: dict[str, list[dict]] = {}
    for row in rows:
        by_set.setdefault(row["set"], []).append(row)
    gt_maps: dict[str, dict[str, list[dict]]] = {}
    for set_name, sdata in manifest["sets"].items():
        gm = {}
        for item in sdata["items"]:
            if item.get("gt_labels") is not None:
                gm[item["name"]] = item["gt_labels"]
        if gm:
            gt_maps[set_name] = gm
    summary = {
        "schema": "stage3_5.eval-summary.v1",
        "tag": args.tag,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "device": {"yolo": engine._yolo_device, "classifier": engine._cls_device},
        "params": params,
        "elapsed_s": elapsed_s,
        "sets": {},
    }
    for set_name, srows in sorted(by_set.items()):
        summary["sets"][set_name] = C.summarize_rows(srows, gt_maps.get(set_name))[set_name]
    summary["fixture_report"] = fixture_report(manifest, by_set)
    C.write_json(C.STAGE / f"{args.tag}_summary.json", summary)
    print(f"[done:{args.tag}] elapsed={elapsed_s}s", flush=True)
    for set_name, s in summary["sets"].items():
        extra = ""
        if "labelled" in s:
            l = s["labelled"]
            extra = (
                f" | TP={l['tp']} wrong={l['wrong']} missed={l['missed']} spur={l['spurious']}"
                f" vTP={l['verified_tp']} vWrong={l['verified_wrong']} vPrec={l['verified_precision']}"
                f" recall={l['end_to_end_recall']} prec={l['precision']}"
            )
        print(
            f"  {set_name}: imgs={s['images']} det={s['detections']} ver={s['verified']} "
            f"review_rate={s['review_rate']} ms={s['ms_per_image']} ocr/img={s['ocr_calls_per_image']}{extra}",
            flush=True,
        )
    fr = summary["fixture_report"]
    for group, recs in fr.items():
        if group == "p1_fixtures":
            bad = [k for k, v in recs.items() if "pass" in v and not v["pass"]]
            print(f"  fixture {group}: {len(recs)-len(bad)}/{len(recs)} PASS; FAIL={bad}", flush=True)
        else:
            bad = [k for k, v in recs.items() if not v.get("pass_code")]
            print(f"  fixture {group}: {len(recs)-len(bad)}/{len(recs)} code matches; nonmatch={bad}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
