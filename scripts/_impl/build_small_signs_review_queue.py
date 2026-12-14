"""Build a human-review queue for label/data and residual verified errors.

Reads the baseline val150 JSON/trace and acceptance.json without running any
model.  Saves crops + annotated crops and a JSON queue in the dedicated
small_signs_2026-12-15 directory.  Never edits source images, labels or old
reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_yolo_label  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import gt_for  # noqa: E402
from scripts._impl.real_eval_common import box_iou, greedy_match  # noqa: E402

OUT_DIR = PROJECT / "preprocessing_output" / "small_signs_2026-12-15"
QUEUE_DIR = OUT_DIR / "review_queue"
VAL_IMAGES = PROJECT / "preprocessing_output" / "official82" / "val" / "images"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
ACCEPTANCE = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14" / "acceptance.json"


def _crop_save(image: np.ndarray, box: list[float], name: str, *, gt_box=None, title: str = "") -> tuple[str, str]:
    h, w = image.shape[:2]
    pad = max(6.0, 0.25 * max(box[2] - box[0], box[3] - box[1]))
    x1 = max(0, int(np.floor(min(box[0], (gt_box or box)[0]) - pad)))
    y1 = max(0, int(np.floor(min(box[1], (gt_box or box)[1]) - pad)))
    x2 = min(w, int(np.ceil(max(box[2], (gt_box or box)[2]) + pad)))
    y2 = min(h, int(np.ceil(max(box[3], (gt_box or box)[3]) + pad)))
    crop = image[y1:y2, x1:x2].copy()
    raw_path = QUEUE_DIR / f"{name}_crop.png"
    cv2.imwrite(str(raw_path), crop)
    scale = max(1, min(8, int(round(240.0 / max(1, min(crop.shape[:2]))))))
    enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if gt_box is not None:
        gx1, gy1 = int((gt_box[0] - x1) * scale), int((gt_box[1] - y1) * scale)
        gx2, gy2 = int((gt_box[2] - x1) * scale), int((gt_box[3] - y1) * scale)
        cv2.rectangle(enlarged, (gx1, gy1), (gx2, gy2), (0, 200, 0), 2)
    px1, py1 = int((box[0] - x1) * scale), int((box[1] - y1) * scale)
    px2, py2 = int((box[2] - x1) * scale), int((box[3] - y1) * scale)
    cv2.rectangle(enlarged, (px1, py1), (px2, py2), (0, 0, 255), 2)
    if title:
        cv2.putText(enlarged, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(enlarged, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    ann_path = QUEUE_DIR / f"{name}_annotated.png"
    cv2.imwrite(str(ann_path), enlarged)
    return str(raw_path.relative_to(PROJECT)), str(ann_path.relative_to(PROJECT))


def _code_meta(code: str | None) -> dict | None:
    if not code:
        return None
    meta = resolve_yolo_label(code)
    if meta is None:
        return None
    return {
        "code": meta.get("code"),
        "name_vi": meta.get("name_vi"),
        "category": meta.get("category"),
        "geometry": meta.get("geometry"),
        "visual_cue": meta.get("visual_cue"),
        "class_id": meta.get("class_id"),
    }


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    names = [
        str(v) for v in yaml.safe_load(
            (PROJECT / "preprocessing_output" / "data_official82.yaml").read_text(encoding="utf-8")
        )["names"]
    ]
    baseline = json.loads((OUT_DIR / "val150_baseline.json").read_text(encoding="utf-8"))
    trace = json.loads((OUT_DIR / "val150_baseline_trace.json").read_text(encoding="utf-8"))
    trace_candidates = {
        (c.get("image"), c.get("proposal_id")): c for c in trace.get("candidates") or []
    }
    items: list[dict] = []

    for row in baseline["images"]:
        image_name = row["image"]
        image_path = VAL_IMAGES / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        gt = gt_for(image_path, names)
        dets = row.get("detections") or []
        pairs = greedy_match(gt["boxes"], [d["bbox_px"] for d in dets], 0.5)
        pair_by_det = {di: gi for gi, di in pairs}
        matched_det = set(pair_by_det)
        for gi, di in pairs:
            det = dets[di]
            if det["code"] == gt["codes"][gi]:
                continue
            cand = trace_candidates.get((image_name, det.get("proposal_id"))) or {}
            raw_crop, ann_crop = _crop_save(
                image, det["bbox_px"], f"wrong_{image_path.stem}_{det.get('proposal_id')}",
                gt_box=gt["boxes"][gi],
                title=f"{image_name} GT {gt['codes'][gi]} pred {det['code']}",
            )
            items.append({
                "kind": "wrong_verified_code",
                "status": "unconfirmed",
                "image": str(image_path.relative_to(PROJECT)),
                "image_name": image_name,
                "crop_path": raw_crop,
                "annotated_crop_path": ann_crop,
                "gt_index": gi,
                "gt_id": gt["ids"][gi],
                "gt_code": gt["codes"][gi],
                "gt_box_px": [round(float(v), 1) for v in gt["boxes"][gi]],
                "gt_size_px": round(float(gt["sizes"][gi]), 2),
                "gt_class_meta": _code_meta(gt["codes"][gi]),
                "pred_code": det["code"],
                "pred_box_px": det["bbox_px"],
                "pred_class_meta": _code_meta(det["code"]),
                "confidence": det["confidence"],
                "verified": det["verified"],
                "needs_review": det["needs_review"],
                "review_reason": det["review_reason"],
                "source_engine": det["source_engine"],
                "code_source": det["code_source"],
                "classifier_score": det.get("classifier_score"),
                "classifier_gate": ((cand.get("classifier") or {}).get("gate")),
                "yolo_conf": cand.get("yolo_conf"),
                "evidence": {
                    "0241.jpg": (
                        "ROI is a blue square with white U-turn arrow (I.409 visual cue); "
                        "GT ID20 is P.124c (white circle, red ring, black U-turn arrow "
                        "with red slash). Likely label/class mismatch; classifier gate "
                        "reported above; old GT remains official, prediction not forced."
                    ),
                    "0602.jpg": (
                        "Small red-ring circular sign partly obscured by a diagonal bridge "
                        "railing; GT ID21 is P.124d, prediction is P.104. Detail is "
                        "limited by the railing; keep unconfirmed review item."
                    ),
                }.get(image_name, (
                    "GT label describes a different sign family/shape than the ROI; "
                    "prediction is verified under old GT. Kept as unconfirmed review item; "
                    "old label remains the official scoring label."
                )),
            })
        for di, det in enumerate(dets):
            if di in matched_det:
                continue
            near = sorted(
                (
                    {
                        "iou": round(float(box_iou(gt["boxes"][gi], det["bbox_px"])), 3),
                        "gt_index": gi,
                        "gt_id": gt["ids"][gi],
                        "gt_code": gt["codes"][gi],
                        "gt_box_px": [round(float(v), 1) for v in gt["boxes"][gi]],
                    }
                    for gi in range(len(gt["boxes"]))
                ),
                key=lambda x: x["iou"],
                reverse=True,
            )[:3]
            cand = trace_candidates.get((image_name, det.get("proposal_id"))) or {}
            raw_crop, ann_crop = _crop_save(
                image, det["bbox_px"], f"spurious_{image_path.stem}_{det.get('proposal_id')}",
                gt_box=near[0]["gt_box_px"] if near and near[0]["iou"] > 0 else None,
                title=f"{image_name} spurious {det['code']}",
            )
            items.append({
                "kind": "spurious_prediction",
                "status": "unconfirmed",
                "image": str(image_path.relative_to(PROJECT)),
                "image_name": image_name,
                "crop_path": raw_crop,
                "annotated_crop_path": ann_crop,
                "gt_id": None,
                "gt_code": None,
                "near_gt": near,
                "pred_code": det["code"],
                "pred_box_px": det["bbox_px"],
                "pred_class_meta": _code_meta(det["code"]),
                "confidence": det["confidence"],
                "verified": det["verified"],
                "needs_review": det["needs_review"],
                "review_reason": det["review_reason"],
                "source_engine": det["source_engine"],
                "code_source": det["code_source"],
                "classifier_score": det.get("classifier_score"),
                "classifier_gate": ((cand.get("classifier") or {}).get("gate")),
                "yolo_conf": cand.get("yolo_conf"),
                "evidence": {
                    "0510.jpg": (
                        "Unverified R.302a box [92,342,102,351] overlaps GT ID1 R.302a "
                        "[89.1,340.1,103.7,354.6] at IoU 0.423 (just below the fixed 0.5 "
                        "threshold). Official metric stays missed+spurious; do not lower IoU."
                    ),
                    "1953.jpg": (
                        "Verified R.415a box [435,208,503,239] covers a wide blue "
                        "rectangular lane/board panel, not a circular mandatory face; "
                        "R.415a class meta is listed above; no nearby GT."
                    ),
                    "0806.jpg": (
                        "Unverified P.125 box sits just below GT ID24 P.131a "
                        "(IoU 0.008); classifier disagrees; check whether it is an "
                        "adjacent object/duplicate below the sign."
                    ),
                    "0809.jpg": (
                        "Unverified P.106a box sits just below GT ID24 P.131a "
                        "(IoU 0.022); classifier disagrees; check crop manually."
                    ),
                    "2484.jpg": (
                        "Unverified tiny P.127-60 box [532,139,557,154] near the big "
                        "blue board region; classifier score 0.351; check crop manually."
                    ),
                    "2493.jpg": (
                        "Unverified tiny I.434a box [397,336,406,347] with high classifier "
                        "score but no nearby GT; likely unlabelled small blue object or FP."
                    ),
                    "2746.jpg": (
                        "Unverified P.131a box touching the right frame edge "
                        "[617,286,640,343]; classifier disagrees; check blue object/edge."
                    ),
                }.get(image_name, (
                    "Unmatched final detection against old GT labels. "
                    "Check box/class against the crop and nearby GT; not used to alter labels."
                )),
            })

    # Đà Lạt real_eval_6 residual errors (old labels kept; official metrics unchanged).
    dalat_path = REAL_IMAGES / "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG"
    dalat_img = cv2.imread(str(dalat_path))
    acceptance = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    dalat = next(
        im for im in acceptance["sets"]["real_eval_6"]["images"]
        if "Da_Lat" in str(im.get("image"))
    )
    dets = dalat.get("detections") or []
    r303 = next(d for d in dets if d["code"] == "R.303")
    i452 = next(d for d in dets if d["code"] == "I.452")
    gt_box = [92.0, 100.0, 132.0, 140.0]
    iou_r303 = round(float(box_iou(gt_box, r303["bbox_px"])), 3)
    raw_crop, ann_crop = _crop_save(
        dalat_img, r303["bbox_px"], f"dalat_r303",
        gt_box=gt_box, title="Da Lat R.303 pred vs old GT",
    )
    i452_raw, i452_ann = _crop_save(
        dalat_img, i452["bbox_px"], f"dalat_i452",
        title="Da Lat I.452 unconfirmed",
    )
    items.append({
        "kind": "real_eval_residual",
        "status": "unconfirmed",
        "image": str(dalat_path.relative_to(PROJECT)),
        "image_name": dalat_path.name,
        "crop_path": raw_crop,
        "annotated_crop_path": ann_crop,
        "extra_crop_paths": [i452_raw, i452_ann],
        "gt_code": "R.303",
        "gt_box_px": gt_box,
        "gt_class_meta": _code_meta("R.303"),
        "pred_code": "R.303",
        "pred_box_px": r303["bbox_px"],
        "pred_confidence": r303["confidence"],
        "pred_verified": r303["verified"],
        "pred_iou": iou_r303,
        "confidence": r303["confidence"],
        "verified": r303["verified"],
        "needs_review": r303["needs_review"],
        "source_engine": r303["source_engine"],
        "second_prediction": {
            "code": "I.452",
            "box_px": i452["bbox_px"],
            "confidence": i452["confidence"],
            "verified": i452["verified"],
            "needs_review": i452["needs_review"],
            "review_reason": i452["review_reason"],
            "code_source": i452["code_source"],
            "classifier_score": i452.get("classifier_score"),
            "class_meta": _code_meta("I.452"),
            "gt_confirmed": False,
        },
        "evidence": (
            "R.303 box [90,101,116,127] vs old GT [92,100,132,140] IoU "
            f"{iou_r303}; right-hand board predicted I.452 has no confirmed GT. "
            "Per docs/DA_LAT_REVIEW_V2.md keep old labels for official score and "
            "do not enlarge boxes or lower IoU."
        ),
        "reference": "docs/DA_LAT_REVIEW_V2.md",
    })

    # Class mapping provenance for every code involved in the queue.
    mapping = {}
    for code in ("P.124c", "P.104", "P.124d", "I.409", "R.415a", "R.303", "I.452",
                 "R.302a", "P.125", "P.106a", "P.127-60", "I.434a", "P.131a"):
        mapping[code] = _code_meta(code)

    payload = {
        "generated_for": "small_signs_2026-12-15",
        "status": "all_items_unconfirmed",
        "labels_policy": (
            "Review queue only. Source images/labels are unchanged; old GT labels "
            "remain the official scoring labels. Do not force predictions to match "
            "questionable labels."
        ),
        "class_mapping_check": mapping,
        "counts": {
            "wrong_verified_code": sum(1 for x in items if x["kind"] == "wrong_verified_code"),
            "spurious_prediction": sum(1 for x in items if x["kind"] == "spurious_prediction"),
            "spurious_verified": sum(
                1 for x in items if x["kind"] == "spurious_prediction" and x.get("verified")
            ),
            "real_eval_residual": sum(1 for x in items if x["kind"] == "real_eval_residual"),
        },
        "items": items,
    }
    out_path = OUT_DIR / "review_queue.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ({len(items)} items)")


if __name__ == "__main__":
    main()
