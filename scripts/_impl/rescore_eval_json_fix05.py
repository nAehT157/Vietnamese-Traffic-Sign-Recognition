"""Re-score a saved eval JSON (per-image detections) with current Fix 04/05 logic.

Used to derive a fresh baseline (best.pt + best_cls257.pt v7) val685 summary
from the existing Fix 03 run without re-running inference, and to verify
consistency of all-GT/sign-only/size-bin tables.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/rescore_eval_json_fix05.py ^
      --eval-json preprocessing_output/fix_03_small_rescue_p2/val685_final.json ^
      --out-json preprocessing_output/fix_05_clean_retrain_ab/val685_baseline_rescored.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.eval_clean_holdout_fix05 import (  # noqa: E402
    DIRECTIONAL_CODES,
    _aggregate_rows,
    _all_gt_bins,
    _directional,
    _empty_bins,
)
from scripts._impl.eval_upload_pipeline_ablation import (  # noqa: E402
    _evaluate_final,
    _evaluate_sign_only_row,
)
from scripts._impl.fix06_eval_context import (  # noqa: E402
    recompute_context_for_payload,
    validate_saved_payload,
)
from scripts._impl.real_eval_common import NON_SIGN_MODEL_CLASS_IDS  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--allow-param-diff", action="append", default=[])
    parser.add_argument("--allow-context-diff", action="append", default=[])
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    validation = validate_saved_payload(
        payload,
        allowed_param_diffs=args.allow_param_diff,
        allowed_context_diffs=args.allow_context_diff,
    )
    if not validation["ok"]:
        blocked = {
            "blocked": True,
            "mode": "rescored-blocked",
            "source_eval_json": str(Path(args.eval_json)),
            "compatibility": {
                "ok": False,
                "blockers": validation["blockers"],
                "warnings": validation["warnings"],
                "param_diffs": validation["param_diffs"],
                "context_diffs": validation["context_diffs"],
            },
            "note": (
                "Fix 06 guard: saved eval JSON lacks a matching evaluation_context "
                "(runtime flags/model/manifest/code version); re-score blocked. "
                "Old files are untouched."
            ),
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(blocked, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"blocked": True, "blockers": validation["blockers"]}, ensure_ascii=False))
        raise SystemExit(2)
    root = Path(payload["dataset"]["root"])
    split = payload.get("split") or "val"
    data = None
    try:
        import yaml
        data = yaml.safe_load(Path(payload["dataset"]["yaml"]).read_text(encoding="utf-8"))
    except Exception:
        data = {}
    names = [str(n) for n in (data.get("names") or [])]
    rows_out = []
    for row in payload.get("images") or []:
        image_name = row["image"]
        # Use saved GT codes/ids/sizes/boxes? Saved row lacks gt boxes_px; read labels.
        image_path = root / split / "images" / image_name
        label_path = root / split / "labels" / f"{Path(image_name).stem}.txt"
        if not label_path.is_file():
            continue
        # read labels using size_px saved or image
        from PIL import Image
        with Image.open(image_path) as im:
            w, h = im.size
        boxes, codes, ids, sizes = [], [], [], []
        ok = True
        for line in label_path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            parts = raw.split()
            if len(parts) != 5:
                ok = False
                break
            try:
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
            except ValueError:
                ok = False
                break
            meta = resolve_class(names[cid], cid)
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            boxes.append(box)
            codes.append(str(meta.get("code") or f"CLS-{cid:02d}"))
            ids.append(int(meta.get("model_class_id", cid)))
            sizes.append(float(min(box[2] - box[0], box[3] - box[1])))
        if not ok:
            continue
        gt = {"boxes": boxes, "codes": codes, "ids": ids, "sizes": sizes, "size_px": [w, h]}
        dets = row.get("detections") or []
        final = _evaluate_final(gt, dets)
        sign_only = _evaluate_sign_only_row(gt, dets, final)
        all_gt_bins = _all_gt_bins(gt, final.get("pairs") or [], dets)
        byclass_all: dict[str, dict[str, int]] = {}
        pair_by_gt = {gi: di for gi, di in (final.get("pairs") or [])}
        for gi, code in enumerate(codes):
            ent = byclass_all.setdefault(code, {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
            ent["gt"] += 1
            di = pair_by_gt.get(gi)
            if di is None:
                ent["missed"] += 1
            else:
                ent["matched"] += 1
                if str(dets[di].get("code") or "") == str(code):
                    ent["tp"] += 1
                else:
                    ent["wrong"] += 1
        all_gt = {
            "gt": final["gt"], "det": final["det"], "matched": final["matched"],
            "tp": final["tp"], "wrong": final["wrong"], "missed": final["missed"],
            "spurious": final["spurious"], "bins": all_gt_bins, "by_class": byclass_all,
        }
        keep_v = {i for i, d in enumerate(dets) if bool(d.get("verified")) and not bool(d.get("needs_review"))}
        pairs_v = [(gi, di) for gi, di in (final.get("pairs") or []) if di in keep_v]
        v_gt, v_det = len(boxes), len(keep_v)
        v_tp = sum(1 for gi, di in pairs_v if str(dets[di].get("code") or "") == str(codes[gi]))
        all_gt_verified = {
            "gt": v_gt, "det": v_det, "matched": len(pairs_v), "tp": v_tp,
            "wrong": len(pairs_v) - v_tp, "missed": v_gt - len(pairs_v),
            "spurious": v_det - len(pairs_v),
        }
        if sign_only.get("available"):
            so_ver = dict(sign_only["verified"])
            so_summary = sign_only["summary"]
            so_bins = sign_only["bins"]
            so_by_class = {item["code"]: {k: item[k] for k in ("gt", "matched", "tp", "wrong", "missed")} for item in sign_only["by_class"]}
            ignored_gt = {gi for gi, cid in enumerate(ids) if int(cid) in NON_SIGN_MODEL_CLASS_IDS}
            pairs_so = [(gi, di) for gi, di in (final.get("pairs") or []) if gi not in ignored_gt]
            directional = _directional(gt, pairs_so, dets)
        else:
            so_summary = {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0, "bins": _empty_bins(), "by_class": {}}
            so_ver = {"gt": 0, "det": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0}
            so_bins, so_by_class = _empty_bins(), {}
            directional = {c: {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0} for c in sorted(DIRECTIONAL_CODES)}
        rows_out.append({
            "image": image_name,
            "gt_boxes": len(boxes),
            "gt_codes": codes,
            "gt_ids": ids,
            "all_gt": all_gt,
            "sign_only": {**so_summary, "bins": so_bins, "by_class": so_by_class},
            "all_gt_verified": all_gt_verified,
            "sign_only_verified": so_ver,
            "directional": directional,
        })
    summary = _aggregate_rows(rows_out)
    out = {
        "generated_at": payload.get("generated_at"),
        "mode": "rescored-from-saved-eval-json",
        "source_eval_json": str(Path(args.eval_json)),
        "weights": payload.get("weights"),
        "split": split,
        "images": len(rows_out),
        "evaluation_context": recompute_context_for_payload(payload),
        "compatibility": {
            "ok": True,
            "warnings": validation["warnings"],
            "param_diffs": validation["param_diffs"],
            "context_diffs": validation["context_diffs"],
        },
        "summary": summary,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "images": len(rows_out),
        "all_gt": {k: summary["all_gt"][k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision")},
        "sign_only": {k: summary["sign_only"][k] for k in ("gt", "det", "matched", "tp", "wrong", "missed", "spurious", "precision")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
