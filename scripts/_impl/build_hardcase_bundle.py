"""Tạo labels_bundle.json cho các ca hard-case để chạy real_eval_run.py."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "backend"))
from app.domain.sign_registry import resolve_class  # noqa: E402

HARD = PROJECT / "dataset" / "hard_cases_84"
NAMES = yaml.safe_load(
    (PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8")
)["names"]
LABELED_MAP = {13: "P.104", 82: "P.110a", 83: "P.111a", 84: "P.112"}


def image_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path))
    if img is None:
        return 0, 0
    return int(img.shape[1]), int(img.shape[0])


def read_boxes(label_path: Path, width: int, height: int) -> list[dict]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1 = max(0, int((cx - bw / 2) * width))
        y1 = max(0, int((cy - bh / 2) * height))
        x2 = min(width, int((cx + bw / 2) * width))
        y2 = min(height, int((cy + bh / 2) * height))
        out.append({"cid": cid, "bbox": [x1, y1, x2, y2]})
    return out


def build_auto_bundle() -> Path:
    images_dir = HARD / "auto_labels" / "images"
    labels_dir = HARD / "auto_labels" / "labels"
    payload = {"generated_at": datetime.now().isoformat(timespec="seconds"), "images": {}}
    kept = 0
    for img_path in sorted(images_dir.glob("*")):
        if not img_path.is_file():
            continue
        width, height = image_size(img_path)
        boxes = read_boxes(labels_dir / f"{img_path.stem}.txt", width, height)
        labels = []
        for box in boxes:
            cid = box["cid"]
            if not 0 <= cid < len(NAMES):
                continue
            meta = resolve_class(NAMES[cid], cid)
            code = str(meta["code"])
            if code.startswith("CLS") or code == "background":
                continue
            labels.append({"code": code, "bbox": box["bbox"]})
        if not labels:
            continue
        kept += 1
        payload["images"][img_path.name] = {
            "image": img_path.name,
            "width": width,
            "height": height,
            "seen": False,
            "confirmed": True,
            "labels": labels,
        }
    out = HARD / "auto_bundle.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[AUTO]", kept, "ảnh", sum(len(v["labels"]) for v in payload["images"].values()), "box", out)
    return out


def build_labeled_bundle() -> Path:
    img_path = HARD / "labeled" / "images" / "pole_4signs.jpg"
    lbl_path = HARD / "labeled" / "labels" / "pole_4signs.txt"
    width, height = image_size(img_path)
    labels = []
    for box in read_boxes(lbl_path, width, height):
        code = LABELED_MAP.get(box["cid"])
        if code is None:
            continue
        labels.append({"code": code, "bbox": box["bbox"]})
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "images": {
            img_path.name: {
                "image": img_path.name,
                "width": width,
                "height": height,
                "seen": False,
                "confirmed": True,
                "labels": labels,
            }
        },
    }
    out = HARD / "labeled_bundle.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[LABELED]", len(labels), "box", out)
    return out


def main() -> None:
    build_auto_bundle()
    build_labeled_bundle()


if __name__ == "__main__":
    main()
