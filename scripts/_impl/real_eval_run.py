"""
Chạy đánh giá pipeline trên tập ảnh thật đã gán nhãn và xuất báo cáo.

Đầu vào : dataset/real_eval/images/  + dataset/real_eval/labels/
Đầu ra  : dataset/real_eval/report.json  +  docs/REAL_EVAL_REPORT.md

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\real_eval_run.py
    .venv\\Scripts\\python.exe scripts\\real_eval_run.py --conf 0.35 --include-unconfirmed
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.real_eval_common import (  # noqa: E402
    EVAL_DIR,
    IMAGES_DIR,
    LABELS_DIR,
    aggregate,
    evaluate_image,
    list_images,
    load_labels,
    save_json,
)


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def markdown_report(payload: dict) -> str:
    s = payload["summary"]
    acc = payload["accepted"]
    lines = [
        "# Báo cáo đánh giá trên ảnh thật",
        "",
        f"- Thời điểm: `{payload['generated_at']}`",
        f"- Model: `{payload['model']}`",
        f"- Tham số: `{json.dumps(payload['params'], ensure_ascii=False)}`",
        f"- Ảnh: **{s['images']}** · nhãn: **{s['ground_truth_boxes']}**"
        f" · dự đoán: **{s['detections']}**",
        f"- Ảnh đã dùng để chỉnh code (seen): **{payload['seen_images']}**"
        f" / {s['images']}",
        "",
        "## 1. Tổng quan",
        "",
        "| Chỉ số | Giá trị | Ý nghĩa |",
        "|---|---:|---|",
        f"| Detection recall | **{s['detection_recall']:.3f}** | Tỉ lệ biển được khoanh box (bất kể đúng lớp) |",
        f"| Classification acc | **{s['classification_acc']:.3f}** | Trong số biển đã khoanh, tỉ lệ đúng lớp |",
        f"| End-to-end recall | **{s['end_to_end_recall']:.3f}** | Tỉ lệ biển vừa khoanh vừa đúng lớp |",
        f"| Precision (mọi box) | **{s['precision']:.3f}** | Trong số box trả ra, tỉ lệ đúng |",
        f"| Macro F1 | **{s['macro_f1']:.3f}** | Trung bình đều theo lớp |",
        "",
        "**Phân rã lỗi:** "
        f"đúng {s['tp']} · sai lớp {s['wrong_class']} · bỏ sót {s['missed']} · "
        f"box rác {s['spurious']}.",
        "",
        "Cách đọc:",
        "- `detection_recall` thấp → lỗi **tìm biển** (xử lý ảnh / độ phân giải / box filter).",
        "- `classification_acc` thấp → lỗi **phân loại** (dữ liệu / lớp thiếu / domain shift).",
        "- `end_to_end_recall` là chỉ số quan trọng nhất với người dùng cuối.",
        "",
        "## 2. Chế độ chỉ nhận kết quả chắc chắn",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Số box được nhận (verified, không cần kiểm tra) | {acc['detections']} |",
        f"| Precision của box được nhận | **{acc['precision']:.3f}** |",
        f"| Coverage (biển đúng được nhận) | **{acc['end_to_end_recall']:.3f}** |",
        "",
        "Đây là cam kết \"không khẳng định bừa\": chỉ box vừa `verified=True` vừa",
        "không bị gắn cờ `needs_review` mới được coi là câu trả lời chắc chắn;",
        "coverage thấp nghĩa là hệ thống thà bỏ trống còn hơn đoán sai.",
        "",
        "## 3. Theo từng lớp",
        "",
        "| Mã | Hỗ trợ | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(s["per_class"], key=lambda r: (-r["support"], r["code"])):
        lines.append(
            f"| `{row['code']}` | {row['support']} | {row['tp']} | {row['fp']} | "
            f"{row['fn']} | {row['precision']:.2f} | {row['recall']:.2f} | {row['f1']:.2f} |"
        )

    lines += ["", "## 4. Chi tiết lỗi từng ảnh", ""]
    for item in payload["items"]:
        if item["n_wrong"] == 0 and item["n_missed"] == 0 and item["n_spurious"] == 0:
            continue
        tag = " (seen)" if item["seen"] else ""
        lines.append(f"### `{item['image']}`{tag}")
        lines.append("")
        lines.append(
            f"- Nhãn {item['n_gt']} · dự đoán {item['n_det']} · đúng {item['n_tp']}"
            f" · sai lớp {item['n_wrong']} · sót {item['n_missed']}"
            f" · rác {item['n_spurious']}"
        )
        for row in item["wrong"]:
            lines.append(
                f"- ❌ sai lớp: nhãn `{row['gt_code']}` → đoán `{row['det_code']}`"
                f" (conf {row['confidence']:.2f}, IoU {row['iou']})"
            )
        for row in item["missed"]:
            lines.append(f"- ⬜ bỏ sót: `{row['gt_code']}`")
        for row in item["spurious"]:
            lines.append(
                f"- ⚠️ box rác: `{row['det_code']}` (conf {row['confidence']:.2f},"
                f" verified={row['verified']})"
            )
        lines.append("")

    lines += [
        "## 5. Cách dùng vòng lặp",
        "",
        "1. Copy ảnh thật mới vào `dataset/real_eval/images/`.",
        "2. `.venv\\Scripts\\python.exe scripts\\real_eval_propose.py` — sinh đề xuất.",
        "3. `.venv\\Scripts\\python.exe scripts\\real_eval_review.py` — dựng `review.html`.",
        "4. Mở `review.html`, sửa đủ mọi biển, bấm **Xuất nhãn**, lưu",
        "   `labels_bundle.json` vào `dataset/real_eval/labels/`.",
        "5. `.venv\\Scripts\\python.exe scripts\\real_eval_run.py` — đo lại.",
        "",
        "Quy tắc: chỉ deploy thay đổi nếu `end_to_end_recall` trên nhóm **chưa từng thấy**",
        "(`seen=false`) tăng, và `precision` không giảm.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(IMAGES_DIR))
    parser.add_argument("--labels", default=str(LABELS_DIR))
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--include-unconfirmed", action="store_true")
    parser.add_argument("--out-json", default=str(EVAL_DIR / "report.json"))
    parser.add_argument("--out-md", default=str(PROJECT / "docs" / "REAL_EVAL_REPORT.md"))
    args = parser.parse_args()

    labels = load_labels(Path(args.labels))
    if not labels:
        print("[WARN] Chưa có nhãn trong", args.labels)
        print("       Dùng real_eval_propose.py + real_eval_review.py trước.")
        return
    if not args.include_unconfirmed:
        skipped = [n for n, l in labels.items() if not l.get("confirmed")]
        labels = {n: l for n, l in labels.items() if l.get("confirmed")}
        if skipped:
            print(f"[INFO] Bỏ qua {len(skipped)} ảnh chưa duyệt: {', '.join(skipped[:5])}"
                  + ("..." if len(skipped) > 5 else ""))
    if not labels:
        print("[WARN] Không có ảnh nào đã duyệt. Dùng --include-unconfirmed để xem tạm.")
        return

    image_map = {p.name: p for p in list_images(Path(args.images))}
    missing = [n for n in labels if n not in image_map]
    if missing:
        print(f"[WARN] Thiếu ảnh cho {len(missing)} nhãn: {missing[:5]}")

    engine = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = engine.load_yolo_weights(Path(args.model))
    print("[MODEL]", msg)
    if not ok:
        raise SystemExit("Không nạp được model")

    params = {
        "detector_mode": "hybrid",
        "yolo_conf": args.conf,
        "yolo_imgsz": args.imgsz,
        "enable_tiling": True,
        "max_side": args.max_side,
        "review_conf": 0.55,
    }

    items = []
    dets_by_image: dict[str, list[dict]] = {}
    seen_images = 0
    for name, label in labels.items():
        path = image_map.get(name)
        if path is None:
            continue
        bgr = load_bgr(path)
        h0, w0 = bgr.shape[:2]
        result = engine.process_frame(bgr, params)
        res = result.get("resolution", {}) or {}
        rw = float(res.get("width", w0)) or float(w0)
        rh = float(res.get("height", h0)) or float(h0)
        sx, sy = w0 / rw, h0 / rh

        dets = []
        for det in result.get("detections", []):
            if float(det.get("confidence", 0.0)) < args.conf:
                continue
            x1, y1, x2, y2 = det.get("bbox_px", [0, 0, 0, 0])
            dets.append({
                "code": det.get("code", ""),
                "bbox": [x1 * sx, y1 * sy, x2 * sx, y2 * sy],
                "confidence": float(det.get("confidence", 0.0)),
                "verified": bool(det.get("verified", False)),
                "needs_review": bool(det.get("needs_review", False)),
                "source_engine": det.get("source_engine", ""),
            })

        item = evaluate_image(label, dets, iou_thr=args.iou)
        item["n_model_detections"] = len(result.get("detections", []))
        items.append(item)
        dets_by_image[name] = dets
        seen_images += 1 if item["seen"] else 0
        print(
            f"  {name}: nhãn {item['n_gt']} · đúng {item['n_tp']}"
            f" · sai lớp {item['n_wrong']} · sót {item['n_missed']}"
            f" · rác {item['n_spurious']}"
        )

    summary = aggregate(items)

    # Chế độ "chỉ nhận kết quả chắc chắn": verified và KHÔNG bị gắn cờ cần kiểm tra.
    accepted_items = []
    for item in items:
        label = labels[item["image"]]
        accepted_dets = [
            d for d in dets_by_image.get(item["image"], [])
            if d["verified"] and not d["needs_review"]
        ]
        accepted_items.append(evaluate_image(label, accepted_dets, iou_thr=args.iou))
    accepted = aggregate(accepted_items)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(args.model),
        "params": params,
        "iou_threshold": args.iou,
        "seen_images": seen_images,
        "summary": summary,
        "accepted": {
            "detections": accepted["detections"],
            "tp": accepted["tp"],
            "precision": accepted["precision"],
            "end_to_end_recall": accepted["end_to_end_recall"],
            "wrong_class": accepted["wrong_class"],
        },
        "items": items,
    }
    save_json(Path(args.out_json), payload)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown_report(payload), encoding="utf-8")

    print("\n[SUMMARY]")
    print(json.dumps({k: summary[k] for k in (
        "images", "ground_truth_boxes", "detections", "tp", "wrong_class",
        "missed", "spurious", "detection_recall", "classification_acc",
        "end_to_end_recall", "precision", "macro_f1")}, ensure_ascii=False, indent=2))
    print("\n[ACCEPTED]", json.dumps(payload["accepted"], ensure_ascii=False, indent=2))
    print("\n[DONE]", args.out_json, "|", out_md)


if __name__ == "__main__":
    main()
