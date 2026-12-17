"""
Tiện ích dùng chung cho vòng lặp đánh giá ảnh thật (real-data evaluation loop).

Định dạng nhãn (JSON, toạ độ pixel trên ẢNH GỐC):

    {
      "image": "ten_anh.jpg",
      "width": 1600,
      "height": 1066,
      "seen": false,              # true nếu ảnh đã từng dùng để chỉnh code/mẫu
      "confirmed": true,          # người duyệt đã kiểm tra đủ mọi biển
      "labels": [
        {"code": "P.106a", "bbox": [x1, y1, x2, y2], "note": ""}
      ]
    }

Quy ước quan trọng:
  - `labels` phải liệt kê ĐỦ mọi biển nhìn thấy trong ảnh. Thiếu nhãn sẽ bị
    tính là false positive, làm sai precision.
  - `seen = true` cho các ảnh đã dùng để thiết kế verifier / chỉnh code.
    Chỉ số trên nhóm `seen = false` mới là bằng chứng tổng quát hoá.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT / "dataset" / "real_eval"
IMAGES_DIR = EVAL_DIR / "images"
LABELS_DIR = EVAL_DIR / "labels"
PROPOSALS_DIR = EVAL_DIR / "proposals"
BUNDLE_NAME = "labels_bundle.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Detector model_class_id values for real traffic-light heads ("Đèn xanh" /
# "Đèn đỏ").  They share the legacy label string W.209 with ID 22 in the old
# catalog, so evaluation must ignore them by model_class_id (after 1-1
# matching), never by filtering the string "W.209" (which would also drop the
# real warning sign ID 22).
NON_SIGN_MODEL_CLASS_IDS = frozenset({54, 55})


def missing_gt_ids_warning(rows: list[dict[str, Any]], field: str = "gt_ids") -> str:
    """Return an explicit warning when evaluation rows lack model class IDs."""
    missing = [str(row.get("image") or "?") for row in rows if not row.get(field)]
    if not missing:
        return ""
    preview = ", ".join(missing[:5]) + ("…" if len(missing) > 5 else "")
    return (
        f"Thiếu {field} cho {len(missing)} ảnh ({preview}); không thể tách "
        "sign-only đáng tin cậy theo model_class_id. Không lọc theo chuỗi W.209."
    )


def list_images(folder: Path | None = None) -> list[Path]:
    folder = folder or IMAGES_DIR
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_label(raw: dict[str, Any], image_name: str | None = None) -> dict[str, Any]:
    labels = []
    for item in raw.get("labels", []):
        code = str(item.get("code", "")).strip()
        bbox = item.get("bbox")
        if not code or not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        labels.append({
            "code": code,
            "bbox": [x1, y1, x2, y2],
            "note": str(item.get("note", "")),
            "ignore": bool(item.get("ignore", False)),
            "proposed": bool(item.get("proposed", False)),
        })
    ignore_regions = []
    for bbox in raw.get("ignore_regions", []) or []:
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        ignore_regions.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return {
        "image": raw.get("image") or image_name or "",
        "width": float(raw.get("width", 0) or 0),
        "height": float(raw.get("height", 0) or 0),
        "seen": bool(raw.get("seen", False)),
        "confirmed": bool(raw.get("confirmed", False)),
        "labels": labels,
        "ignore_regions": ignore_regions,
    }


def load_labels(labels_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Đọc nhãn từ thư mục (mỗi ảnh một JSON) hoặc file bundle."""
    labels_dir = labels_dir or LABELS_DIR
    out: dict[str, dict[str, Any]] = {}
    if not labels_dir.exists():
        return out
    bundle = labels_dir / BUNDLE_NAME
    if bundle.exists():
        data = load_json(bundle)
        entries = data.get("images", data) if isinstance(data, dict) else {}
        for name, raw in entries.items():
            if not isinstance(raw, dict):
                continue
            out[Path(name).name] = normalize_label(raw, Path(name).name)
    for path in sorted(labels_dir.glob("*.json")):
        if path.name == BUNDLE_NAME:
            continue
        raw = load_json(path)
        name = raw.get("image") or path.stem
        out[Path(name).name] = normalize_label(raw, path.stem)
    return out


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_match(
    gt_boxes: list[list[float]],
    det_boxes: list[list[float]],
    iou_thr: float = 0.5,
) -> list[tuple[int, int]]:
    """Ghép 1-1 theo IoU giảm dần."""
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_boxes):
        for di, d in enumerate(det_boxes):
            score = box_iou(g, d)
            if score >= iou_thr:
                candidates.append((score, gi, di))
    candidates.sort(key=lambda t: t[0], reverse=True)
    used_g: set[int] = set()
    used_d: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, gi, di in candidates:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        pairs.append((gi, di))
    return pairs


def _ignore_boxes(label: dict[str, Any]) -> list[list[float]]:
    boxes = [list(map(float, b)) for b in (label.get("ignore_regions") or []) if len(b) == 4]
    for item in label.get("labels", []):
        if item.get("ignore") and len(item.get("bbox", [])) == 4:
            boxes.append([float(v) for v in item["bbox"]])
    return boxes


def _is_ignored(box: list[float], ignore_boxes: list[list[float]]) -> bool:
    if not ignore_boxes:
        return False
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    for ib in ignore_boxes:
        if ib[0] <= cx <= ib[2] and ib[1] <= cy <= ib[3]:
            return True
        if box_iou(box, ib) >= 0.30:
            return True
    return False


def evaluate_image(
    label: dict[str, Any],
    detections: list[dict[str, Any]],
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """So khớp nhãn và dự đoán của một ảnh.

    detection_recall  = tỉ lệ biển có box (bất kể đúng lớp) / tổng biển
    classification_acc = tỉ lệ đúng lớp trong số biển đã có box
    end_to_end_recall  = tỉ lệ biển vừa có box vừa đúng lớp / tổng biển

    GT có ``ignore: true`` và ``ignore_regions`` không được tính vào mẫu số.
    Detection không ghép GT nhưng rơi vào vùng ignore cũng không bị tính FP.
    """
    gts = [g for g in label.get("labels", []) if not g.get("ignore")]
    ignore_boxes = _ignore_boxes(label)
    gt_boxes = [g["bbox"] for g in gts]
    det_boxes = [d["bbox"] for d in detections]
    pairs = greedy_match(gt_boxes, det_boxes, iou_thr)
    matched_gt = {gi for gi, _ in pairs}
    matched_det = {di for _, di in pairs}

    tp: list[dict] = []
    wrong: list[dict] = []
    for gi, di in pairs:
        gt, det = gts[gi], detections[di]
        row = {
            "gt_code": gt["code"],
            "det_code": det.get("code", ""),
            "iou": round(box_iou(gt["bbox"], det["bbox"]), 3),
            "gt_bbox": gt["bbox"],
            "det_bbox": det["bbox"],
            "confidence": det.get("confidence", 0.0),
            "verified": bool(det.get("verified", False)),
            "needs_review": bool(det.get("needs_review", False)),
            "source_engine": det.get("source_engine", ""),
        }
        if gt["code"] == det.get("code"):
            tp.append(row)
        else:
            wrong.append(row)

    missed = [
        {"gt_code": gts[gi]["code"], "gt_bbox": gts[gi]["bbox"]}
        for gi in range(len(gts)) if gi not in matched_gt
    ]
    spurious: list[dict] = []
    ignored: list[dict] = []
    for di in range(len(detections)):
        if di in matched_det:
            continue
        det = detections[di]
        row = {
            "det_code": det.get("code", ""),
            "det_bbox": det["bbox"],
            "confidence": det.get("confidence", 0.0),
            "verified": bool(det.get("verified", False)),
            "needs_review": bool(det.get("needs_review", False)),
            "source_engine": det.get("source_engine", ""),
        }
        if _is_ignored(det["bbox"], ignore_boxes):
            ignored.append(row)
        else:
            spurious.append(row)

    n_gt = len(gts)
    n_raw_det = len(detections)
    n_det = len(pairs) + len(spurious)
    n_located = len(tp) + len(wrong)
    return {
        "image": label.get("image", ""),
        "seen": bool(label.get("seen_effective", label.get("seen", False))),
        "seen_original": bool(label.get("seen", False)),
        "seen_effective": bool(label.get("seen_effective", label.get("seen", False))),
        "confirmed": bool(label.get("confirmed", False)),
        "width": label.get("width", 0),
        "height": label.get("height", 0),
        "n_gt": n_gt,
        "n_det": n_det,
        "n_raw_detections": n_raw_det,
        "n_tp": len(tp),
        "n_wrong": len(wrong),
        "n_missed": len(missed),
        "n_spurious": len(spurious),
        "n_ignored": len(ignored),
        "detection_recall": (n_located / n_gt) if n_gt else 0.0,
        "classification_acc": (len(tp) / n_located) if n_located else 0.0,
        "end_to_end_recall": (len(tp) / n_gt) if n_gt else 0.0,
        "precision": (len(tp) / n_det) if n_det else 0.0,
        "tp": tp,
        "wrong": wrong,
        "missed": missed,
        "spurious": spurious,
        "ignored": ignored,
    }


def evaluate_partition(
    label: dict[str, Any],
    detections: list[dict[str, Any]],
    iou_thr: float,
    gt_group_fn,
    det_group_fn,
) -> dict[str, dict[str, Any]]:
    """Match one-to-one on the whole image, then assign each item once.

    - Matched GT/det pairs belong to the GT group.
    - Missed GT belongs to its GT group.
    - Unmatched detection belongs to its detection-size group (never double
      counted), unless it falls in an ignore region.
    """
    gts = [g for g in label.get("labels", []) if not g.get("ignore")]
    ignore_boxes = _ignore_boxes(label)
    gt_boxes = [g["bbox"] for g in gts]
    det_boxes = [d["bbox"] for d in detections]
    pairs = greedy_match(gt_boxes, det_boxes, iou_thr)
    matched_gt = {gi for gi, _ in pairs}
    matched_det = {di for _, di in pairs}
    groups: dict[str, dict[str, Any]] = {}

    def bucket(group: str) -> dict[str, Any]:
        if group not in groups:
            groups[group] = {
                "n_gt": 0, "n_det": 0, "tp": 0, "wrong": 0, "missed": 0,
                "spurious": 0, "ignored": 0, "needs_review": 0,
            }
        return groups[group]

    for gi, di in pairs:
        gt, det = gts[gi], detections[di]
        group = str(gt_group_fn(gt, label))
        b = bucket(group)
        b["n_gt"] += 1
        b["n_det"] += 1
        b["needs_review"] += 1 if det.get("needs_review") else 0
        if gt["code"] == det.get("code"):
            b["tp"] += 1
        else:
            b["wrong"] += 1

    for gi, gt in enumerate(gts):
        if gi in matched_gt:
            continue
        b = bucket(str(gt_group_fn(gt, label)))
        b["n_gt"] += 1
        b["missed"] += 1

    for di, det in enumerate(detections):
        if di in matched_det:
            continue
        group = str(det_group_fn(det, label))
        b = bucket(group)
        if _is_ignored(det["bbox"], ignore_boxes):
            b["ignored"] += 1
            continue
        b["n_det"] += 1
        b["spurious"] += 1
        b["needs_review"] += 1 if det.get("needs_review") else 0
    return groups


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    n_gt = sum(i["n_gt"] for i in items)
    n_det = sum(i["n_det"] for i in items)
    n_tp = sum(i["n_tp"] for i in items)
    n_wrong = sum(i["n_wrong"] for i in items)
    n_missed = sum(i["n_missed"] for i in items)
    n_spurious = sum(i["n_spurious"] for i in items)
    n_ignored = sum(int(i.get("n_ignored", 0)) for i in items)
    n_located = n_tp + n_wrong

    per_class: dict[str, dict[str, float]] = {}

    def bucket(code: str) -> dict[str, float]:
        if code not in per_class:
            per_class[code] = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "support": 0.0}
        return per_class[code]

    for item in items:
        for row in item["tp"]:
            bucket(row["gt_code"])["tp"] += 1
            bucket(row["gt_code"])["support"] += 1
        for row in item["wrong"]:
            bucket(row["gt_code"])["fn"] += 1
            bucket(row["gt_code"])["support"] += 1
            bucket(row["det_code"])["fp"] += 1
        for row in item["missed"]:
            bucket(row["gt_code"])["fn"] += 1
            bucket(row["gt_code"])["support"] += 1
        for row in item["spurious"]:
            bucket(row["det_code"])["fp"] += 1

    rows = []
    for code, m in sorted(per_class.items()):
        tp, fp, fn, support = m["tp"], m["fp"], m["fn"], m["support"]
        precision = _div(tp, tp + fp)
        recall = _div(tp, tp + fn)
        f1 = _div(2 * precision * recall, precision + recall)
        rows.append({
            "code": code,
            "support": int(support),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

    supports = [r["support"] for r in rows]
    macro_p = sum(r["precision"] for r in rows) / len(rows) if rows else 0.0
    macro_r = sum(r["recall"] for r in rows) / len(rows) if rows else 0.0
    macro_f1 = sum(r["f1"] for r in rows) / len(rows) if rows else 0.0

    return {
        "images": len(items),
        "ground_truth_boxes": n_gt,
        "detections": n_det,
        "tp": n_tp,
        "wrong_class": n_wrong,
        "missed": n_missed,
        "spurious": n_spurious,
        "ignored": n_ignored,
        "detection_recall": round(_div(n_located, n_gt), 4),
        "classification_acc": round(_div(n_tp, n_located), 4),
        "end_to_end_recall": round(_div(n_tp, n_gt), 4),
        "precision": round(_div(n_tp, n_det), 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "classes": len(rows),
        "per_class": rows,
    }
