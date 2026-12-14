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
import hashlib
import json
import subprocess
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
    evaluate_partition,
    list_images,
    load_labels,
    save_json,
)

# Preset "upload" mirrors frontend/src/core/appState.js DEFAULT_PARAMS exactly.
# Preset "legacy" preserves the old hybrid 0.40/1024 setup for before/after
# comparison; it is never used implicitly by the web UI.
PRESETS: dict[str, dict] = {
    "upload": {
        "detector_mode": "yolo",
        "yolo_conf": 0.45,
        "yolo_iou": 0.45,
        "yolo_imgsz": 640,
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
    },
    "legacy": {
        "detector_mode": "hybrid",
        "yolo_conf": 0.40,
        "yolo_imgsz": 1024,
        "enable_tiling": True,
        "max_side": 1600,
        "review_conf": 0.55,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_version() -> dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=PROJECT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return ""

    head = run("rev-parse", "HEAD")
    diff = run("diff", "--binary")
    return {
        "git_head": head or "unknown",
        "dirty_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16] if diff else "",
    }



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
        f"- Preset: **{payload.get('preset', 'legacy')}**",
        f"- Model: `{payload['model']}`",
        f"- SHA256 best.pt: `{payload.get('weights', {}).get('best_sha256', '')}`",
        f"- SHA256 best_cls257.pt: `{payload.get('weights', {}).get('classifier_sha256', '')}`",
        f"- Code: `{payload.get('code_version', {}).get('git_head', '')}`"
        f" · dirty diff `{payload.get('code_version', {}).get('dirty_diff_sha256', '')}`",
        f"- Tham số: `{json.dumps(payload['params'], ensure_ascii=False)}`",
        f"- Ảnh: **{s['images']}** · nhãn: **{s['ground_truth_boxes']}**"
        f" · dự đoán: **{s['detections']}**",
        f"- Ảnh đã dùng/đã xem (seen hiệu lực): **{payload.get('seen_images', 0)}**"
        f" / {s['images']} (gốc: {payload.get('seen_images_original', 0)})",
        f"- Label version: **{payload.get('label_version', 'original')}** · "
        f"source: `{payload.get('label_source', '')}`",
        f"- Usage manifest: `{payload.get('usage_manifest', {}).get('path', 'N/A')}`"
        f" · sha256 `{payload.get('usage_manifest', {}).get('sha256', '')}`",
        f"- Independent eval: **{payload.get('independent_eval_status', 'N/A')}**",
        f"- Device: `{payload.get('inference', {}).get('detector_device', 'N/A')}`"
        f" · fallback: **{payload.get('inference', {}).get('fallback_used', False)}**"
        f" · lỗi: `{payload.get('inference', {}).get('errors', [])}`",
        f"- Thời gian xử lý: **{payload.get('elapsed_ms', 0):.1f} ms**"
        f" (trung bình {payload.get('elapsed_ms', 0) / max(1, s['images']):.1f} ms/ảnh)",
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
        f"box rác {s['spurious']} · bỏ qua vùng ignore {s.get('ignored', 0)}.",
        f"Box cần duyệt tay: **{payload.get('needs_review_detections', 0)}** "
        f"· detection bị ignore: **{payload.get('ignored_detections', 0)}**.",
        "",
        "## 2. Tách nhóm seen / unseen / biển nhỏ",
        "",
        "| Nhóm | Ảnh | GT | Box đúng IoU≥.5 | Đúng mã | End-to-end | Precision | Review |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in (
        ("seen", "seen hiệu lực (gốc + manifest)"),
        ("unseen", "unseen hiệu lực"),
        ("regression", "regression (đã dùng chỉnh code/test)"),
        ("independent", "independent (N/A nếu chưa có)"),
        ("small_signs_lt48px", "biển nhỏ <48 px"),
        ("large_signs_ge48px", "biển lớn ≥48 px"),
    ):
        g = payload.get("groups", {}).get(key)
        if not g:
            continue
        if g.get("status") == "N/A":
            lines.append(f"| {title} | 0 | 0 | N/A | N/A | N/A | N/A | 0 |")
            continue
        lines.append(
            f"| {title} | {g.get('images', 0)} | {g.get('ground_truth_boxes', 0)} | "
            f"{g.get('detection_recall', 0):.3f} | {g.get('classification_acc', 0):.3f} | "
            f"{g.get('end_to_end_recall', 0):.3f} | {g.get('precision', 0):.3f} | "
            f"{g.get('needs_review', 0)} |"
        )
    lines += [
        "",
        "Mẫu số: detection recall = (TP + sai mã)/GT; classification = TP/(TP + sai mã); "
        "precision = TP/(box sau khi loại vùng ignore). Dự đoán dư được chia theo kích thước "
        "của chính dự đoán, không đếm hai lần.",
        "",
        "## 3. Chế độ chỉ nhận kết quả chắc chắn",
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
        "## 4. Theo từng lớp",
        "",
        "| Mã | Hỗ trợ | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(s["per_class"], key=lambda r: (-r["support"], r["code"])):
        lines.append(
            f"| `{row['code']}` | {row['support']} | {row['tp']} | {row['fp']} | "
            f"{row['fn']} | {row['precision']:.2f} | {row['recall']:.2f} | {row['f1']:.2f} |"
        )

    lines += ["", "## 5. Chi tiết lỗi từng ảnh", ""]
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
        "## 6. Cách dùng vòng lặp",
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


def _partition_summary(
    labels: dict[str, dict],
    dets_by_image: dict[str, list[dict]],
    iou_thr: float,
    gt_group_fn,
    det_group_fn,
    image_group_fn=None,
) -> dict[str, dict]:
    totals: dict[str, dict] = {}
    images_by_group: dict[str, int] = {}

    def bucket(group: str) -> dict:
        if group not in totals:
            totals[group] = {
                "images": 0, "n_gt": 0, "n_det": 0, "tp": 0, "wrong": 0,
                "missed": 0, "spurious": 0, "ignored": 0, "needs_review": 0,
            }
        return totals[group]

    for name, label in labels.items():
        image_group = str(image_group_fn(label)) if image_group_fn else None
        if image_group is not None:
            images_by_group[image_group] = images_by_group.get(image_group, 0) + 1
            bucket(image_group)["images"] += 1
        groups = evaluate_partition(
            label, dets_by_image.get(name, []), iou_thr, gt_group_fn, det_group_fn
        )
        for group, counts in groups.items():
            b = bucket(group)
            for key in ("n_gt", "n_det", "tp", "wrong", "missed", "spurious", "ignored", "needs_review"):
                b[key] += int(counts.get(key, 0))
            if image_group is None:
                b["images"] += 1

    out: dict[str, dict] = {}
    for group, b in totals.items():
        n_located = b["tp"] + b["wrong"]
        out[group] = {
            **b,
            "ground_truth_boxes": b["n_gt"],
            "detections": b["n_det"],
            "wrong_class": b["wrong"],
            "detection_recall": round((n_located / b["n_gt"]) if b["n_gt"] else 0.0, 4),
            "classification_acc": round((b["tp"] / n_located) if n_located else 0.0, 4),
            "end_to_end_recall": round((b["tp"] / b["n_gt"]) if b["n_gt"] else 0.0, 4),
            "precision": round((b["tp"] / b["n_det"]) if b["n_det"] else 0.0, 4),
            "macro_f1": None,
            "per_class": [],
        }
    return out


def _apply_usage_manifest(labels: dict[str, dict], manifest_path: Path | None) -> dict | None:
    if manifest_path is None or not manifest_path.exists():
        for label in labels.values():
            label["seen_original"] = bool(label.get("seen", False))
            label["seen_effective"] = bool(label.get("seen", False))
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("images", {}) if isinstance(manifest, dict) else {}
    for name, label in labels.items():
        original = bool(label.get("seen", False))
        entry = entries.get(name) or {}
        label["seen_original"] = original
        label["seen_effective"] = bool(original or entry.get("seen"))
        if entry:
            label["usage_manifest"] = entry
    return {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "version": manifest.get("version"),
        "independent_eval_available": bool(manifest.get("independent_eval_available", False)),
        "note": manifest.get("independent_note", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(IMAGES_DIR))
    parser.add_argument("--labels", default=str(LABELS_DIR))
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--preset", choices=sorted(PRESETS), default="upload")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--max-side", type=int, default=None)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--include-unconfirmed", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument(
        "--usage-manifest",
        default=str(EVAL_DIR / "usage_manifest_review_v2.json"),
        help="Manifest lịch sử sử dụng ảnh; chỉ dùng để hợp nhất seen khi báo cáo.",
    )
    parser.add_argument("--label-version", default="original", help="Nhãn nguồn để tách kết quả")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()

    params = dict(PRESETS[args.preset])
    if args.conf is not None:
        if "yolo_conf" in params:
            params["yolo_conf"] = args.conf
        else:
            params["yolo_conf"] = args.conf
    if args.imgsz is not None:
        params["yolo_imgsz"] = args.imgsz
    if args.max_side is not None:
        params["max_side"] = args.max_side
    if args.debug:
        params["debug"] = True

    out_json = Path(args.out_json) if args.out_json else EVAL_DIR / f"report_{args.preset}.json"
    out_md = (
        Path(args.out_md)
        if args.out_md
        else PROJECT / "docs" / f"REAL_EVAL_REPORT_{args.preset.upper()}.md"
    )
    debug_dir = Path(args.debug_dir) if args.debug_dir else (
        EVAL_DIR / "debug" / datetime.now().strftime("%Y%m%d_%H%M%S") if args.debug else None
    )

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

    usage_manifest = _apply_usage_manifest(
        labels,
        Path(args.usage_manifest) if args.usage_manifest else None,
    )

    image_map = {p.name: p for p in list_images(Path(args.images))}
    missing = [n for n in labels if n not in image_map]
    if missing:
        print(f"[WARN] Thiếu ảnh cho {len(missing)} nhãn: {missing[:5]}")

    engine = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = engine.load_yolo_weights(Path(args.model))
    print("[MODEL]", msg)
    if not ok:
        raise SystemExit("Không nạp được model")

    items = []
    dets_by_image: dict[str, list[dict]] = {}
    seen_images = 0
    elapsed_ms = 0.0
    for name, label in labels.items():
        path = image_map.get(name)
        if path is None:
            continue
        bgr = load_bgr(path)
        h0, w0 = bgr.shape[:2]
        result = engine.process_frame(bgr, params)
        elapsed_ms += float(result.get("timing", {}).get("total_ms", 0.0) or 0.0)
        res = result.get("resolution", {}) or {}
        rw = float(res.get("width", w0)) or float(w0)
        rh = float(res.get("height", h0)) or float(h0)
        sx, sy = w0 / rw, h0 / rh

        dets = []
        for det in result.get("detections", []):
            if float(det.get("confidence", 0.0)) < float(params.get("yolo_conf", 0.0)):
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
        item["timing_ms"] = round(float(result.get("timing", {}).get("total_ms", 0.0) or 0.0), 1)
        item["yolo_input_stage"] = result.get("metrics", {}).get("yolo_input_stage")
        item["inference"] = result.get("inference", {})
        item["needs_review"] = max(
            0,
            sum(1 for d in dets if d["needs_review"])
            - sum(1 for d in item.get("ignored", []) if d.get("needs_review")),
        )
        items.append(item)
        dets_by_image[name] = dets
        seen_images += 1 if item["seen"] else 0
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            save_json(debug_dir / f"{path.stem}.json", {
                "image": name,
                "label": label,
                "params": params,
                "result_metrics": result.get("metrics", {}),
                "result_timing": result.get("timing", {}),
                "detections": result.get("detections", []),
                "debug": result.get("debug", {}),
            })
        print(
            f"  {name}: nhãn {item['n_gt']} · đúng {item['n_tp']}"
            f" · sai lớp {item['n_wrong']} · sót {item['n_missed']}"
            f" · rác {item['n_spurious']} · review {item['needs_review']}"
            f" · {item['timing_ms']:.0f} ms"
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

    def seen_group(label):
        return "seen" if label.get("seen_effective") else "unseen"

    def gt_seen_group(_gt, label):
        return seen_group(label)

    def det_seen_group(_det, label):
        return seen_group(label)

    seen_groups = _partition_summary(
        labels, dets_by_image, args.iou, gt_seen_group, det_seen_group, image_group_fn=seen_group
    )
    regression_groups = _partition_summary(
        labels, dets_by_image, args.iou,
        lambda _g, label: "regression",
        lambda _d, label: "regression",
        image_group_fn=lambda label: (
            "regression"
            if (label.get("usage_manifest") or {}).get("set") == "regression"
            else "other"
        ),
    )
    independent_labels = {
        name: label for name, label in labels.items()
        if not label.get("seen_effective") and not (label.get("usage_manifest") or {}).get("set")
    }
    if independent_labels:
        independent_groups = _partition_summary(
            independent_labels, dets_by_image, args.iou,
            lambda _g, _l: "independent",
            lambda _d, _l: "independent",
            image_group_fn=lambda _l: "independent",
        )
        independent_summary = independent_groups.get("independent", {})
        independent_status = "available"
    else:
        independent_summary = {
            "status": "N/A",
            "images": 0,
            "ground_truth_boxes": 0,
            "detections": 0,
            "note": "No confirmed image outside the regression/reviewed usage manifest.",
        }
        independent_status = "N/A"

    def gt_size_group(gt, _label):
        side = min(float(gt["bbox"][2]) - float(gt["bbox"][0]),
                   float(gt["bbox"][3]) - float(gt["bbox"][1]))
        return "small_signs_lt48px" if side < 48.0 else "large_signs_ge48px"

    def det_size_group(det, _label):
        side = min(float(det["bbox"][2]) - float(det["bbox"][0]),
                   float(det["bbox"][3]) - float(det["bbox"][1]))
        return "small_signs_lt48px" if side < 48.0 else "large_signs_ge48px"

    size_groups = _partition_summary(
        labels, dets_by_image, args.iou, gt_size_group, det_size_group
    )
    needs_review_total = sum(int(i.get("needs_review", 0)) for i in items)
    ignored_total = sum(int(i.get("n_ignored", 0)) for i in items)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "preset": args.preset,
        "model": str(args.model),
        "params": params,
        "iou_threshold": args.iou,
        "seen_images": sum(1 for item in items if item.get("seen_effective")),
        "seen_images_original": sum(1 for item in items if item.get("seen_original")),
        "elapsed_ms": round(elapsed_ms, 1),
        "needs_review_detections": needs_review_total,
        "ignored_detections": ignored_total,
        "usage_manifest": usage_manifest,
        "label_version": args.label_version,
        "label_source": str(args.labels),
        "independent_eval_status": independent_status,
        "inference": items[0].get("inference", {}) if items else {},
        "groups": {
            "seen": seen_groups.get("seen") or {
                "status": "N/A", "images": 0, "ground_truth_boxes": 0, "detections": 0,
            },
            "unseen": seen_groups.get("unseen") or {
                "status": "N/A", "images": 0, "ground_truth_boxes": 0, "detections": 0,
                "note": "No confirmed image outside the merged seen manifest.",
            },
            "regression": regression_groups.get("regression") or {
                "status": "N/A", "images": 0, "ground_truth_boxes": 0, "detections": 0,
            },
            "independent": independent_summary,
            "small_signs_lt48px": size_groups.get("small_signs_lt48px") or {
                "status": "N/A", "images": 0, "ground_truth_boxes": 0, "detections": 0,
            },
            "large_signs_ge48px": size_groups.get("large_signs_ge48px") or {
                "status": "N/A", "images": 0, "ground_truth_boxes": 0, "detections": 0,
            },
        },
        "denominators": {
            "detection_recall": "(TP + wrong-class matched boxes) / GT boxes",
            "classification_acc": "TP / (TP + wrong-class matched boxes)",
            "end_to_end_recall": "TP / GT boxes",
            "precision": "TP / detections after ignore filtering",
            "small_signs": "GT grouped by GT size; unmatched detections grouped by detection size",
        },
        "code_version": git_version(),
        "weights": {
            "best_path": str(args.model),
            "best_sha256": sha256_file(Path(args.model)),
            "classifier_path": str(PROJECT / "backend" / "models" / "best_cls257.pt"),
            "classifier_sha256": sha256_file(PROJECT / "backend" / "models" / "best_cls257.pt"),
        },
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
    save_json(out_json, payload)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown_report(payload), encoding="utf-8")

    print("\n[SUMMARY]")
    print(json.dumps({k: summary[k] for k in (
        "images", "ground_truth_boxes", "detections", "tp", "wrong_class",
        "missed", "spurious", "ignored", "detection_recall", "classification_acc",
        "end_to_end_recall", "precision", "macro_f1")}, ensure_ascii=False, indent=2))
    print("\n[ACCEPTED]", json.dumps(payload["accepted"], ensure_ascii=False, indent=2))
    print("\n[DONE]", out_json, "|", out_md)


if __name__ == "__main__":
    main()
