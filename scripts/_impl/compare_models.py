"""Compare two YOLO checkpoints on exactly the same test split (CPU only).

Outputs a review_v2 report outside runs/ with hashes, manifest, AP per class,
confusion matrix, and misses at the upload confidence.  Never copies weights,
never writes under runs/, never deploys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.eval_target import (  # noqa: E402
    _label_for,
    _resolve_entries,
    choose_eval_target,
)

OUT_DIR = PROJECT / "preprocessing_output" / "model_compare_review_v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _prepare_staging(eval_target: dict, limit: int) -> tuple[Path, dict]:
    """Hard-link/copy the chosen split into a staging dir.

    Ultralytics writes labels.cache next to labels; staging keeps that write
    out of the official dataset and out of runs/.
    """
    data = yaml.safe_load(Path(eval_target["eval_yaml"]).read_text(encoding="utf-8"))
    split = str(eval_target["split"])
    root = Path(str(data.get("path") or Path(eval_target["eval_yaml"]).parent))
    if not root.is_absolute():
        root = Path(eval_target["eval_yaml"]).parent / root
    images = _resolve_entries(root, data.get(split))
    if limit > 0:
        images = images[:limit]
    staging = OUT_DIR / "staging"
    img_dir = staging / "images" / split
    lbl_dir = staging / "labels" / split
    for d in (img_dir, lbl_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    for cache in staging.rglob("*.cache"):
        cache.unlink(missing_ok=True)
    label_count = 0
    gt_boxes = 0
    for src in images:
        _link_or_copy(src, img_dir / src.name)
        label = _label_for(src)
        if label.is_file():
            _link_or_copy(label, lbl_dir / f"{src.stem}.txt")
            label_count += 1
            gt_boxes += sum(1 for line in label.read_text(encoding="utf-8").splitlines() if line.strip())
    yaml_path = OUT_DIR / "staging.yaml"
    rel = f"images/{split}"
    payload = {
        "path": str(staging),
        "train": rel,
        "val": rel,
        "test": rel,
        "names": data.get("names"),
        "nc": data.get("nc", len(data.get("names") or [])),
    }
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest = {
        "image_count": len(images),
        "label_count": label_count,
        "gt_boxes": gt_boxes,
        "manifest_sha256": hashlib.sha256(
            "\n".join(sorted(p.resolve().as_posix() for p in images)).encode("utf-8")
        ).hexdigest(),
        "staging": str(staging),
        "subset": bool(limit > 0),
    }
    return yaml_path, manifest


def _names(model) -> list[str]:
    names = model.names
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(v) for v in (names or [])]


def _run_val(
    weights: Path,
    data_yaml: Path,
    split: str,
    imgsz: int,
    batch: int,
    tag: str,
    expected_names: list[str],
    conf: float,
    iou: float,
    plots: bool,
    run_id: str,
) -> dict:
    model = YOLO(str(weights))
    model_names = _names(model)
    if model_names and model_names != expected_names:
        raise ValueError(f"Class order mismatch for {weights}: model vs YAML")
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        workers=0,
        device="cpu",
        agnostic_nms=True,
        conf=conf,
        iou=iou,
        cache=False,
        plots=plots,
        save=False,
        verbose=False,
        project=str(OUT_DIR),
        name=f"{run_id}_{tag}",
        exist_ok=False,
    )
    box = metrics.box
    ap50 = getattr(box, "ap50", np.array([]))
    ap_index = getattr(box, "ap_class_index", np.array([]))
    ap_by_class = {name: "N/A" for name in expected_names}
    for idx, ap in zip(ap_index, ap50):
        class_id = int(idx)
        if 0 <= class_id < len(expected_names):
            ap_by_class[expected_names[class_id]] = round(float(ap), 4)

    cm = np.asarray(metrics.confusion_matrix.matrix)
    nc = cm.shape[0] - 1
    # Ultralytics ConfusionMatrix uses rows=predicted, columns=GT.
    # Last row = background prediction (FN); last column = background GT (FP).
    gt_counts = cm[:, :nc].sum(axis=0)
    predictions = cm[:nc, :].sum()
    tp = np.diag(cm[:nc, :nc])
    fn_bg = cm[nc, :nc]
    fn_wrong = gt_counts - tp - fn_bg
    cm_json = OUT_DIR / f"{run_id}_{tag}_confusion_matrix.json"
    cm_json.parent.mkdir(parents=True, exist_ok=True)
    cm_json.write_text(json.dumps({
        "class_names": expected_names,
        "matrix": cm.astype(int).tolist(),
        "note": "Rows=predicted, cols=GT; last row=background prediction (FN), last column=background GT (FP).",
    }, ensure_ascii=False), encoding="utf-8")
    cm_png = OUT_DIR / f"{run_id}_{tag}" / "confusion_matrix.png"
    return {
        "weights": str(weights),
        "sha256": sha256(weights),
        "conf": conf,
        "iou": iou,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "ap50_by_class": ap_by_class,
        "gt_boxes": int(gt_counts.sum()),
        "predictions": int(predictions),
        "missed_total": int((gt_counts - tp).sum()),
        "missed_no_detection": int(fn_bg.sum()),
        "wrong_class": int(fn_wrong.sum()),
        "confusion_matrix_json": str(cm_json),
        "confusion_matrix_png": str(cm_png) if cm_png.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--new-model", required=True)
    parser.add_argument("--data", default=str(PROJECT / "preprocessing_output" / "data_official82.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--upload-conf", type=float, default=0.45)
    parser.add_argument("--limit", type=int, default=0, help="0 = full split; >0 = deterministic subset")
    parser.add_argument("--expect-images", type=int)
    parser.add_argument("--allow-same-model", action="store_true", help="Smoke test old=new only")
    parser.add_argument("--out-json", default=str(OUT_DIR / "compare_models_final_review_v2.json"))
    parser.add_argument("--out-md", default=str(PROJECT / "docs" / "COMPARE_MODELS_FINAL_REVIEW_V2.md"))
    args = parser.parse_args()

    old_path, new_path = Path(args.old_model), Path(args.new_model)
    for p in (old_path, new_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    target = choose_eval_target(Path(args.data), PROJECT, requested_split=args.split)
    if args.expect_images is None:
        args.expect_images = target["manifest"]["image_count"]
    eval_yaml, manifest = _prepare_staging(target, args.limit)
    split = str(target["split"])
    if args.limit == 0 and manifest["image_count"] != args.expect_images:
        raise RuntimeError(
            f"Expected {args.expect_images} {split} images, got {manifest['image_count']}"
        )
    class_names = target["class_names"]
    if not target["class_order_ok"]:
        raise RuntimeError(f"Class order mismatch: {target['class_mismatch']}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    old_ap = _run_val(old_path, eval_yaml, split, args.imgsz, args.batch, "old_ap",
                      class_names, args.ap_conf, args.iou, plots=False, run_id=run_id)
    new_ap = _run_val(new_path, eval_yaml, split, args.imgsz, args.batch, "new_ap",
                      class_names, args.ap_conf, args.iou, plots=False, run_id=run_id)
    old_up = _run_val(old_path, eval_yaml, split, args.imgsz, args.batch, "old_upload",
                      class_names, args.upload_conf, args.iou, plots=True, run_id=run_id)
    new_up = _run_val(new_path, eval_yaml, split, args.imgsz, args.batch, "new_upload",
                      class_names, args.upload_conf, args.iou, plots=True, run_id=run_id)

    old_hash, new_hash = old_ap["sha256"], new_ap["sha256"]
    validation = {
        "distinct_hashes": old_hash != new_hash,
        "image_count_ok": manifest["image_count"] == args.expect_images if args.limit == 0 else True,
        "image_count": manifest["image_count"],
        "gt_boxes": manifest["gt_boxes"],
        "class_order_ok": target["class_order_ok"],
    }
    if not validation["distinct_hashes"]:
        if not args.allow_same_model:
            raise RuntimeError("Old and new checkpoint hashes are identical; comparison is invalid")
        print("[WARN] allow-same-model: comparing identical checkpoints for smoke only")

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "yolo-val",
        "device": "cpu",
        "data": {
            "requested_yaml": target["requested_yaml"],
            "eval_yaml": str(eval_yaml),
            "split": split,
            "reason": target["reason"],
            "class_order_ok": target["class_order_ok"],
            "manifest": manifest,
        },
        "config": {
            "imgsz": args.imgsz, "batch": args.batch, "iou": args.iou,
            "ap_conf": args.ap_conf, "upload_conf": args.upload_conf,
            "agnostic_nms": True, "workers": 0, "device": "cpu",
        },
        "validation": validation,
        "old": {"path": str(old_path), "sha256": old_hash, "ap": old_ap, "upload": old_up},
        "new": {"path": str(new_path), "sha256": new_hash, "ap": new_ap, "upload": new_up},
        "delta": {
            "precision": round(new_ap["precision"] - old_ap["precision"], 4),
            "recall": round(new_ap["recall"] - old_ap["recall"], 4),
            "map50": round(new_ap["map50"] - old_ap["map50"], 4),
            "map50_95": round(new_ap["map50_95"] - old_ap["map50_95"], 4),
            "missed_at_upload": int(new_up["missed_total"] - old_up["missed_total"]),
        },
        "note": "CPU only; same YAML/split/config; no weights copied; no runs/ writes.",
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# So sánh model cũ/mới — final review_v2",
        "",
        f"- Thời điểm: `{payload['generated_at']}`",
        f"- YAML: `{payload['data']['eval_yaml']}` · split `{split}` · reason `{target['reason']}`",
        f"- Ảnh: **{manifest['image_count']}** · label: **{manifest['label_count']}** · "
        f"GT box: **{manifest['gt_boxes']}** · manifest `{manifest['manifest_sha256'][:16]}`",
        f"- CPU, imgsz {args.imgsz}, batch {args.batch}, IoU {args.iou}, agnostic NMS",
        f"- AP dùng conf {args.ap_conf}; bỏ sót dùng ngưỡng upload {args.upload_conf}",
        f"- Hash khác nhau: **{validation['distinct_hashes']}** · đủ ảnh: **{validation['image_count_ok']}**",
        "",
        "| Model | SHA256 | Precision | Recall | mAP50 | mAP50-95 | Sót @upload | Sai mã | Không box |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Old | `{old_hash[:16]}` | {old_ap['precision']:.4f} | {old_ap['recall']:.4f} | {old_ap['map50']:.4f} | {old_ap['map50_95']:.4f} | {old_up['missed_total']} | {old_up['wrong_class']} | {old_up['missed_no_detection']} |",
        f"| New | `{new_hash[:16]}` | {new_ap['precision']:.4f} | {new_ap['recall']:.4f} | {new_ap['map50']:.4f} | {new_ap['map50_95']:.4f} | {new_up['missed_total']} | {new_up['wrong_class']} | {new_up['missed_no_detection']} |",
        "",
        f"- Δ precision: **{payload['delta']['precision']:+.4f}**",
        f"- Δ recall: **{payload['delta']['recall']:+.4f}**",
        f"- Δ mAP50: **{payload['delta']['map50']:+.4f}**",
        f"- Δ mAP50-95: **{payload['delta']['map50_95']:+.4f}**",
        f"- Δ số sót @upload: **{payload['delta']['missed_at_upload']:+d}**",
        "",
        "## AP50 từng lớp",
        "",
        "| Lớp | Old AP50 | New AP50 |",
        "|---|---:|---:|",
    ]
    for name in class_names:
        old_v = old_ap["ap50_by_class"].get(name, "N/A")
        new_v = new_ap["ap50_by_class"].get(name, "N/A")
        lines.append(f"| {name} | {old_v} | {new_v} |")
    lines += [
        "",
        "## Confusion matrix",
        "",
        f"- Old: `{old_up['confusion_matrix_png']}` · JSON `{old_up['confusion_matrix_json']}`",
        f"- New: `{new_up['confusion_matrix_png']}` · JSON `{new_up['confusion_matrix_json']}`",
        "",
        "Không tự copy/sao lưu đè `backend/models/best.pt`; quyết định deploy do người dùng.",
    ]
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE]", out_json, "|", out_md)


if __name__ == "__main__":
    main()
