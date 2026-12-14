"""Evaluate the real upload pipeline (YOLO + classifier + fallback) on official82.

This is deliberately separate from the detector-only Ultralytics benchmark:
the upload preset uses NMS IoU 0.45, conf 0.45, tiling/multiscale and the
second-stage classifier.  It never changes thresholds or writes the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.core.config import MODELS_DIR  # noqa: E402
from app.domain.sign_registry import resolve_class  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for, _resolve_entries, choose_eval_target  # noqa: E402
from scripts._impl.real_eval_common import greedy_match  # noqa: E402

OUT_JSON = PROJECT / "preprocessing_output" / "upload_pipeline_eval_final_review_v2.json"
OUT_MD = PROJECT / "docs" / "UPLOAD_PIPELINE_EVAL_FINAL_REVIEW_V2.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else PROJECT / path


def fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def gt_for(image: Path, names: list[str]) -> tuple[list[list[float]], list[str], list[int]]:
    size = _image_size(image)
    if size is None:
        return [], [], []
    raw, _errors = _valid_boxes(_label_for(image), size)
    boxes: list[list[float]] = []
    codes: list[str] = []
    ids: list[int] = []
    for cid, vals in raw:
        try:
            cx, cy, bw, bh = (float(v) for v in vals)
        except ValueError:
            continue
        boxes.append(
            [
                (cx - bw / 2) * size[0],
                (cy - bh / 2) * size[1],
                (cx + bw / 2) * size[0],
                (cy + bh / 2) * size[1],
            ]
        )
        name = names[cid] if 0 <= cid < len(names) else f"class {cid}"
        codes.append(str(resolve_class(name, cid).get("code") or f"CLS-{cid:02d}"))
        ids.append(int(cid))
    return boxes, codes, ids


def evaluate_one(
    gt_boxes: list[list[float]],
    gt_codes: list[str],
    detections: list[dict],
    iou_thr: float = 0.5,
) -> dict:
    det_boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in detections]
    det_codes = [str(d.get("code") or "") for d in detections]
    pairs = greedy_match(gt_boxes, det_boxes, iou_thr=iou_thr)
    matched_gt = {gi for gi, _ in pairs}
    matched_det = {di for _, di in pairs}
    tp = sum(1 for gi, di in pairs if gt_codes[gi] == det_codes[di])
    wrong = len(pairs) - tp
    missed = len(gt_boxes) - len(pairs)
    spurious = len(detections) - len(pairs)
    n_gt = len(gt_boxes)
    n_det = len(detections)
    return {
        "gt_boxes": n_gt,
        "detections": n_det,
        "tp": tp,
        "wrong_class": wrong,
        "missed": missed,
        "spurious": spurious,
        "detection_recall": round(len(pairs) / n_gt, 4) if n_gt else None,
        "classification_acc": round(tp / len(pairs), 4) if pairs else None,
        "end_to_end_recall": round(tp / n_gt, 4) if n_gt else None,
        "precision": round(tp / n_det, 4) if n_det else None,
        "matched_gt": sorted(matched_gt),
        "matched_det": sorted(matched_det),
    }


def aggregate(rows: list[dict], key: str = "all") -> dict:
    gt = sum(r["gt_boxes"] for r in rows)
    det = sum(r["detections"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    wrong = sum(r["wrong_class"] for r in rows)
    missed = sum(r["missed"] for r in rows)
    spurious = sum(r["spurious"] for r in rows)
    return {
        "images": len(rows),
        "gt_boxes": gt,
        "detections": det,
        "tp": tp,
        "wrong_class": wrong,
        "missed": missed,
        "spurious": spurious,
        "detection_recall": round((gt - missed) / gt, 4) if gt else None,
        "classification_acc": round(tp / (gt - missed), 4) if gt - missed else None,
        "end_to_end_recall": round(tp / gt, 4) if gt else None,
        "precision": round(tp / det, 4) if det else None,
    }


def markdown(payload: dict) -> str:
    s = payload["summary"]
    v = payload["verified_summary"]
    lines = [
        "# Đánh giá pipeline upload thực tế — final review_v2",
        "",
        f"- Thời điểm: `{payload['generated_at']}`",
        f"- Model: `{payload['weights']['best']}`",
        f"- SHA256 best.pt: `{payload['weights']['best_sha256']}`",
        f"- SHA256 classifier: `{payload['weights']['classifier_sha256']}`",
        f"- Dataset: `{payload['config']['eval_yaml']}` · split `{payload['config']['split']}`",
        f"- Ảnh: **{s['images']}** · GT box: **{s['gt_boxes']}** · dự đoán: **{s['detections']}**",
        f"- Device: `{payload['inference']['detector_device']}` · fallback: "
        f"**{payload['inference']['fallback_used']}** · lỗi: `{payload['inference']['errors']}`",
        f"- Preset: `{json.dumps(payload['config']['params'], ensure_ascii=False)}`",
        "",
        "## 1. Kết quả end-to-end (tất cả box trả ra)",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Detection recall | **{fmt(s['detection_recall'])}** |",
        f"| Classification acc | **{fmt(s['classification_acc'])}** |",
        f"| End-to-end recall | **{fmt(s['end_to_end_recall'])}** |",
        f"| Precision (code-level) | **{fmt(s['precision'])}** |",
        f"| TP / sai mã / sót / dư | {s['tp']} / {s['wrong_class']} / {s['missed']} / {s['spurious']} |",
        "",
        "## 2. Nhóm verified (không needs_review)",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Detection recall | **{fmt(v['detection_recall'])}** |",
        f"| Classification acc | **{fmt(v['classification_acc'])}** |",
        f"| End-to-end recall | **{fmt(v['end_to_end_recall'])}** |",
        f"| Precision (code-level) | **{fmt(v['precision'])}** |",
        f"| TP / sai mã / sót / dư | {v['tp']} / {v['wrong_class']} / {v['missed']} / {v['spurious']} |",
        "",
        "## 3. Khác biệt với benchmark detector",
        "",
        "- Benchmark `compare_models_final_review_v2.json` dùng Ultralytics `val`: AP conf 0.001, NMS IoU 0.7, chỉ detector, không classifier/fallback/tiling.",
        "- Pipeline upload dùng conf 0.45, NMS IoU 0.45, tiling/multiscale, classifier 344 lớp và fallback QCVN; số liệu hai bên **không thay thế nhau**.",
        "- Không thay đổi ngưỡng sau khi xem kết quả; báo cáo chỉ đo cấu hình upload hiện tại.",
        "",
        "## 4. Lỗi/ghị chú",
        "",
        f"- Số ảnh có lỗi suy luận: **{payload['inference']['error_images']}**.",
        f"- Số ảnh fallback CPU: **{payload['inference']['fallback_images']}**.",
        f"- Chi tiết từng ảnh: `{payload['details_note']}`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate upload pipeline on official82")
    parser.add_argument("--data", default=str(PROJECT / "preprocessing_output" / "data_official82.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 = toàn bộ split; >0 = mẫu ngẫu nhiên")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-json", default=str(OUT_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    args = parser.parse_args()

    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    target = choose_eval_target(Path(args.data), PROJECT, model_names=getattr(engine.yolo_model, "names", None),
                                requested_split=args.split)
    if not target["class_order_ok"]:
        raise ValueError(f"Class order mismatch: {target['class_mismatch']}")
    eval_yaml = Path(target["eval_yaml"])
    data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))
    root = Path(str(data.get("path") or eval_yaml.parent))
    if not root.is_absolute():
        root = eval_yaml.parent / root
    images = _resolve_entries(root, data.get(target["split"]))
    if not images:
        raise RuntimeError(f"Không tìm thấy ảnh cho split {target['split']}")
    if args.limit > 0 and args.limit < len(images):
        images = sorted(random.Random(args.seed).sample(images, args.limit))
    names = target["class_names"]

    params = {
        "detector_mode": "yolo",
        "yolo_conf": args.conf,
        "yolo_iou": args.iou,
        "yolo_imgsz": args.imgsz,
        "agnostic_nms": True,
        "enable_bilateral": True,
        "bilateral_d": 5,
        "sigma_color": 40,
        "sigma_space": 40,
        "enable_clahe": True,
        "clahe_clip": 2.0,
        "clahe_grid": 8,
        "noise_sigma": 0,
        "blur_kernel": 1,
        "brightness_shift": 0,
        "rotate_deg": 0,
    }

    rows: list[dict] = []
    verified_rows: list[dict] = []
    errors: Counter[str] = Counter()
    fallback_images = 0
    error_images = 0
    detector_device = None
    start = time.perf_counter()
    for idx, image in enumerate(images, 1):
        bgr = load_bgr(image)
        result = engine.process_frame(bgr, params)
        inference = result.get("inference") or {}
        detector_device = inference.get("detector_device") or detector_device
        if inference.get("fallback_used"):
            fallback_images += 1
        for err in inference.get("errors") or []:
            errors[str(err)] += 1
        if inference.get("status") == "error":
            error_images += 1

        gt_boxes, gt_codes, gt_ids = gt_for(image, names)
        detections = result.get("detections") or []
        row = evaluate_one(gt_boxes, gt_codes, detections)
        row.update(
            {
                "image": image.name,
                "inference_status": inference.get("status"),
                "detector_device": inference.get("detector_device"),
                "gt_ids": gt_ids,
                "gt_codes": gt_codes,
                "detections_detail": [
                    {
                        "code": d.get("code"),
                        "bbox_px": d.get("bbox_px"),
                        "confidence": d.get("confidence"),
                        "verified": d.get("verified"),
                        "needs_review": d.get("needs_review"),
                        "source_engine": d.get("source_engine"),
                    }
                    for d in detections
                ],
            }
        )
        rows.append(row)

        accepted = [
            d for d in detections
            if bool(d.get("verified")) and not bool(d.get("needs_review"))
        ]
        accepted_row = evaluate_one(gt_boxes, gt_codes, accepted)
        accepted_row["image"] = image.name
        verified_rows.append(accepted_row)
        if idx % 25 == 0 or idx == len(images):
            print(f"[{idx}/{len(images)}] {image.name} · TP {row['tp']} · sót {row['missed']}", flush=True)

    elapsed = time.perf_counter() - start
    best_path = resolve_path(engine.yolo_model_path)
    cls_path = resolve_path(engine.cls_model_path)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "upload-pipeline",
        "weights": {
            "best": str(best_path) if best_path else None,
            "best_sha256": sha256(best_path) if best_path and best_path.is_file() else None,
            "classifier": str(cls_path) if cls_path else None,
            "classifier_sha256": sha256(cls_path) if cls_path and cls_path.is_file() else None,
        },
        "config": {
            "requested_yaml": str(Path(args.data)),
            "eval_yaml": str(eval_yaml),
            "split": target["split"],
            "manifest": target["manifest"],
            "params": params,
        },
        "inference": {
            "detector_device": detector_device,
            "fallback_used": fallback_images > 0,
            "fallback_images": fallback_images,
            "error_images": error_images,
            "errors": dict(errors),
        },
        "summary": aggregate(rows),
        "verified_summary": aggregate(verified_rows),
        "elapsed_ms": round(elapsed * 1000, 1),
        "ms_per_image": round(elapsed * 1000 / max(1, len(images)), 1),
        "images": rows,
        "details_note": "images[] trong JSON, gồm GT/detection/TP/sót/sai mã từng ảnh.",
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"], "verified": payload["verified_summary"], "ms_per_image": payload["ms_per_image"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
