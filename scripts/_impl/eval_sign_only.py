"""Re-score an upload eval JSON with non-sign GT IDs ignored after matching.

Convention ("ignore after valid GT matching"):
  1. Build all valid GT boxes from the label files, including IDs 54/55.
  2. Match GT boxes to detections one-to-one over the whole image (IoU >= 0.5).
  3. For sign-only scoring, drop GT rows whose ID is in the ignore set (54/55)
     from the denominator/classification counts, and drop detections matched to
     those ignored GT boxes from false-positive counts (they are ignored, not
     spurious). Unmatched detections elsewhere remain spurious.
  4. ID 22 (W.209, real warning sign) is NOT ignored.

The original all-GT JSON is not modified; a separate sign-only JSON is written.

Usage:
    python scripts/_impl/eval_sign_only.py --eval-json preprocessing_output/upload_ablation_val_gpu_final.json --out-json preprocessing_output/gpu_regression_2026-12-14/sign_only_val.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for  # noqa: E402
from scripts._impl.fix06_eval_context import (  # noqa: E402
    recompute_context_for_payload,
    validate_saved_payload,
)
from scripts._impl.real_eval_common import (  # noqa: E402
    NON_SIGN_MODEL_CLASS_IDS,
    greedy_match,
    missing_gt_ids_warning,
)

IGNORE_IDS = set(NON_SIGN_MODEL_CLASS_IDS)


def gt_for(image: Path, names: list[str]):
    size = _image_size(image)
    raw, _ = _valid_boxes(_label_for(image), size)
    boxes, codes, ids, sizes = [], [], [], []
    for cid, vals in raw:
        cx, cy, bw, bh = (float(v) for v in vals)
        box = [
            (cx - bw / 2) * size[0], (cy - bh / 2) * size[1],
            (cx + bw / 2) * size[0], (cy + bh / 2) * size[1],
        ]
        name = names[cid] if 0 <= cid < len(names) else f"class {cid}"
        meta = resolve_class(name, cid)
        boxes.append(box)
        codes.append(str(meta.get("code") or f"CLS-{cid:02d}"))
        ids.append(int(meta.get("model_class_id", cid)))
        sizes.append(float(min(box[2] - box[0], box[3] - box[1])))
    return boxes, codes, ids, sizes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--ignore-ids", default="54,55")
    parser.add_argument("--allow-param-diff", action="append", default=[])
    parser.add_argument("--allow-context-diff", action="append", default=[])
    args = parser.parse_args()
    ignore = {int(x) for x in args.ignore_ids.split(",") if x.strip()}
    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    validation = validate_saved_payload(
        payload,
        allowed_param_diffs=args.allow_param_diff,
        allowed_context_diffs=args.allow_context_diff,
    )
    if not validation["ok"]:
        blocked = {
            "blocked": True,
            "mode": "sign-only-rescore-blocked",
            "source_eval_json": str(args.eval_json),
            "compatibility": {
                "ok": False,
                "blockers": validation["blockers"],
                "warnings": validation["warnings"],
                "param_diffs": validation["param_diffs"],
                "context_diffs": validation["context_diffs"],
            },
            "note": (
                "Fix 06 guard: saved eval JSON lacks a matching evaluation_context "
                "(flags/model/manifest/code version). Comparison/re-score blocked; "
                "old files were not modified."
            ),
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(blocked, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"blocked": True, "blockers": validation["blockers"]}, ensure_ascii=False))
        raise SystemExit(2)
    data = yaml.safe_load(Path(payload["dataset"]["yaml"]).read_text(encoding="utf-8"))
    names = data["names"]
    root = Path(payload["dataset"]["root"])
    split = payload["split"]
    totals = dict(
        images=0, gt=0, ignored_gt=0, det=0, scored_det=0, ignored_det=0,
        matched=0, tp=0, wrong=0, missed=0, spurious=0,
    )
    all_gt_totals = dict(
        images=0, gt=0, det=0, matched=0, tp=0, wrong=0, missed=0, spurious=0,
    )
    verified = dict(
        images=0, gt=0, det=0, scored_det=0, ignored_det=0, matched=0,
        tp=0, wrong=0, missed=0, spurious=0,
    )
    review_det = 0
    by_class: dict[str, dict] = {}
    rows = []
    gt_ids_mismatch: list[str] = []
    for row in payload["images"]:
        image = root / split / "images" / row["image"]
        boxes, codes, ids, sizes = gt_for(image, names)
        if row.get("gt_ids"):
            try:
                stored_ids = [int(v) for v in row["gt_ids"]]
            except (TypeError, ValueError):
                stored_ids = []
            if stored_ids != ids:
                gt_ids_mismatch.append(str(row["image"]))
        dets = row.get("detections") or []
        det_boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in dets]
        # Match against EVERY valid GT first, then apply ignore bookkeeping.
        pairs_all = greedy_match(boxes, det_boxes, iou_thr=0.5)
        all_tp = sum(
            1 for gi, di in pairs_all
            if str(dets[di].get("code") or "") == codes[gi]
        )
        all_gt_totals["images"] += 1
        all_gt_totals["gt"] += len(codes)
        all_gt_totals["det"] += len(dets)
        all_gt_totals["matched"] += len(pairs_all)
        all_gt_totals["tp"] += all_tp
        all_gt_totals["wrong"] += len(pairs_all) - all_tp
        all_gt_totals["missed"] += len(codes) - len(pairs_all)
        all_gt_totals["spurious"] += len(dets) - len(pairs_all)
        ignored_gt_idx = {gi for gi, cid in enumerate(ids) if int(cid) in ignore}
        pairs = [(gi, di) for gi, di in pairs_all if gi not in ignored_gt_idx]
        ignored_matched_dets = {di for gi, di in pairs_all if gi in ignored_gt_idx}
        matched_dets = {di for _, di in pairs}
        assert not (ignored_matched_dets & matched_dets)
        matched_by_gt = {gi: di for gi, di in pairs}
        tp = wrong = 0
        gt_status = []
        for gi, code in enumerate(codes):
            if gi in ignored_gt_idx:
                continue
            di = matched_by_gt.get(gi)
            entry = by_class.setdefault(code, {"gt": 0, "matched": 0, "tp": 0, "wrong": 0, "missed": 0})
            entry["gt"] += 1
            if di is None:
                gt_status.append("missed")
                entry["missed"] += 1
                continue
            pred = str(dets[di].get("code") or "")
            if pred == code:
                tp += 1
                gt_status.append("tp")
                entry["tp"] += 1
            else:
                wrong += 1
                gt_status.append("wrong")
                entry["wrong"] += 1
            entry["matched"] += 1
        n_gt = len([i for i in range(len(codes)) if i not in ignored_gt_idx])
        spurious = len(dets) - len(matched_dets) - len(ignored_matched_dets)
        scored_det = len(dets) - len(ignored_matched_dets)
        totals["images"] += 1
        totals["gt"] += n_gt
        totals["ignored_gt"] += len(ignored_gt_idx)
        totals["det"] += len(dets)
        totals["scored_det"] += scored_det
        totals["ignored_det"] += len(ignored_matched_dets)
        totals["matched"] += len(pairs)
        totals["tp"] += tp
        totals["wrong"] += wrong
        totals["missed"] += n_gt - len(pairs)
        totals["spurious"] += spurious
        review_det += sum(1 for d in dets if d.get("needs_review") or d.get("board") or d.get("verified") is False)

        # Verified subset: first apply the same all-GT pairing, keep only
        # verified detections that are not matched to ignored GT.
        keep = {
            i for i, d in enumerate(dets)
            if bool(d.get("verified")) and not bool(d.get("needs_review")) and not bool(d.get("board"))
        }
        pairs_v_all = [(gi, di) for gi, di in pairs_all if di in keep]
        pairs_v = [(gi, di) for gi, di in pairs_v_all if gi not in ignored_gt_idx]
        ignored_v = [di for gi, di in pairs_v_all if gi in ignored_gt_idx]
        v_tp = sum(1 for gi, di in pairs_v if str(dets[di].get("code") or "") == codes[gi])
        verified["images"] += 1
        verified["gt"] += n_gt
        verified["det"] += len(keep)
        verified["scored_det"] += len(keep) - len(ignored_v)
        verified["ignored_det"] += len(ignored_v)
        verified["matched"] += len(pairs_v)
        verified["tp"] += v_tp
        verified["wrong"] += len(pairs_v) - v_tp
        verified["missed"] += n_gt - len(pairs_v)
        verified["spurious"] += len(keep) - len(ignored_v) - len(pairs_v)
        rows.append({
            "image": row["image"], "gt": n_gt, "ignored_gt": len(ignored_gt_idx),
            "det": len(dets), "ignored_det": len(ignored_matched_dets),
            "matched": len(pairs), "tp": tp, "wrong": wrong,
            "missed": n_gt - len(pairs), "spurious": spurious,
        })
    gt = totals["gt"]
    scored_det = totals["scored_det"]
    v_gt = verified["gt"]
    v_scored = verified["scored_det"]
    all_gt_summary = {
        "scope": "all_gt",
        **all_gt_totals,
        "detection_recall": round(all_gt_totals["matched"] / all_gt_totals["gt"], 4) if all_gt_totals["gt"] else None,
        "classification_acc": round(all_gt_totals["tp"] / all_gt_totals["matched"], 4) if all_gt_totals["matched"] else None,
        "end_to_end_recall": round(all_gt_totals["tp"] / all_gt_totals["gt"], 4) if all_gt_totals["gt"] else None,
        "precision": round(all_gt_totals["tp"] / all_gt_totals["det"], 4) if all_gt_totals["det"] else None,
    }
    verified_summary = {
        **verified,
        "detection_recall": round(verified["matched"] / v_gt, 4) if v_gt else None,
        "classification_acc": round(verified["tp"] / verified["matched"], 4) if verified["matched"] else None,
        "end_to_end_recall": round(verified["tp"] / v_gt, 4) if v_gt else None,
        "precision": round(verified["tp"] / v_scored, 4) if v_scored else None,
    }
    warnings = []
    missing_warning = missing_gt_ids_warning(payload.get("images") or [])
    if missing_warning:
        warnings.append(missing_warning)
    if gt_ids_mismatch:
        warnings.append(
            f"gt_ids lưu trong eval JSON khác nhãn hiện tại ở {len(gt_ids_mismatch)} ảnh; "
            "sign-only dùng model_class_id đọc lại từ file nhãn (không lọc theo W.209)."
        )
    out = {
        "source_eval_json": str(args.eval_json),
        "split": split,
        "ignored_gt_ids": sorted(ignore),
        "ignored_model_class_ids": sorted(ignore),
        "missing_gt_ids_images": [
            str(row.get("image")) for row in (payload.get("images") or [])
            if not row.get("gt_ids")
        ],
        "gt_ids_mismatch_images": gt_ids_mismatch,
        "warnings": warnings,
        "note": (
            "All valid GT boxes matched one-to-one first; then GT IDs 54/55 are ignored: "
            "their GT rows are excluded from denominators/classification and detections "
            "matched to them are excluded from spurious/precision denominators. ID 22 "
            "(W.209) is retained. Original all-GT JSON is unchanged."
        ),
        "ignored_id22_retained": 22 not in ignore,
        "evaluation_context": recompute_context_for_payload(payload),
        "compatibility": {
            "ok": True,
            "warnings": validation["warnings"],
            "param_diffs": validation["param_diffs"],
            "context_diffs": validation["context_diffs"],
        },
        "evaluation_tables": {
            "all_gt": all_gt_summary,
            "sign_only": {},  # filled below with the sign-only summary
        },
        "all_gt_summary": all_gt_summary,
        "summary": {
            **totals,
            "scope": "sign_only",
            "detection_recall": round(totals["matched"] / gt, 4) if gt else None,
            "classification_acc": round(totals["tp"] / totals["matched"], 4) if totals["matched"] else None,
            "end_to_end_recall": round(totals["tp"] / gt, 4) if gt else None,
            "precision": round(totals["tp"] / scored_det, 4) if scored_det else None,
            "review_rate": round(review_det / totals["det"], 4) if totals["det"] else None,
            "verified_rate": round((totals["det"] - review_det) / totals["det"], 4) if totals["det"] else None,
        },
        "verified_summary": verified_summary,
        "by_class": [
            {"code": code, **vals}
            for code, vals in sorted(by_class.items(), key=lambda kv: (-kv[1]["gt"], kv[0]))
        ],
        "images": rows,
    }
    out["evaluation_tables"]["sign_only"] = out["summary"]
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
