"""
Đánh giá cuối kỳ cho model 82 lớp + tầng 2 icon.

Chạy sau khi train 82 xong:
    .venv\\Scripts\\python.exe scripts\\finalize_82.py

Việc làm:
  1. Đánh giá model 82 trên test 82 lớp (dataset/external_train/dataset/test).
  2. Đánh giá model 82 và model 52 trên ảnh cột 4 biển (hard-case).
  3. Đánh giá tầng 2 icon trên các crop biển đã biết.
  4. Ghi JSON + báo cáo Markdown.
  5. Copy model 82 sang backend/models/best_82.pt (chưa ghi đè best.pt).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
DATA_82 = PROJECT / "preprocessing_output" / "data_82.yaml"
BEST_82 = PROJECT / "runs" / "vn_traffic_yolov8s_82" / "weights" / "best.pt"
BEST_52 = PROJECT / "backend" / "models" / "best.pt"
RAW = PROJECT / "dataset" / "hard_cases_84" / "raw"
HARD = PROJECT / "dataset" / "hard_cases_84"
OUT_DIR = PROJECT / "runs" / "vn_traffic_yolov8s_82"
OUT_JSON = OUT_DIR / "final_metrics.json"
REPORT = PROJECT / "docs" / "HARD_CASE_TEST_REPORT.md"

POLE_EXPECTED = {"P.104", "P.111a", "P.110a", "P.112"}
POLE_FILES = [
    RAW / "img16758435478521675929745200-011675930881258-1675988445279-16759884454211627995559.webp",
    HARD / "pole_960.webp",
]

CROP_TRUTH = {
    "37_000": "P.110a", "37_002": "P.110a", "37_008": "P.110a",
    "37_009": "P.110a", "37_010": "P.110a", "37_012": "P.110a",
    "37_013": "P.110a", "37_020": "P.110a", "37_021": "P.110a",
    "37_003": "P.111a", "37_011": "P.111a", "37_014": "P.111a",
}


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def eval_test_82() -> dict:
    from ultralytics import YOLO

    model = YOLO(str(BEST_82))
    kwargs = dict(
        data=str(DATA_82), split="test", imgsz=640, batch=8,
        project=str(OUT_DIR), name="test_eval", exist_ok=True, verbose=False,
    )
    try:
        metrics = model.val(device=0, **kwargs)
    except Exception:
        metrics = model.val(device="cpu", **kwargs)
    n_images = len(list((PROJECT / "dataset" / "external_train" / "dataset" / "test" / "images").glob("*")))
    return {
        "split": "test",
        "images": n_images,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }


def eval_pole(model_path: Path) -> dict:
    sys.path.insert(0, str(PROJECT / "backend"))
    from app.services.vision_engine import TrafficSignVisionEngine

    engine = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = engine.load_yolo_weights(model_path)
    if not ok:
        return {"error": msg}
    cases = {}
    for path in POLE_FILES:
        if not path.exists():
            continue
        img = load_bgr(path)
        res = engine.process_frame(img, {
            "detector_mode": "yolo",
            "yolo_conf": 0.25,
            "yolo_imgsz": 1024,
            "enable_tiling": True,
            "max_side": 1600,
            "review_conf": 0.55,
        })
        found = {
            d["code"]: {
                "confidence": d["confidence"],
                "verified": d["verified"],
                "source": d["source_engine"],
            }
            for d in res["detections"] if d["code"] in POLE_EXPECTED
        }
        cases[path.name] = {
            "expected": sorted(POLE_EXPECTED),
            "found": sorted(found),
            "all_correct": set(found) == POLE_EXPECTED,
            "detections": found,
        }
    return cases


def eval_crops(model_path: Path) -> dict:
    sys.path.insert(0, str(PROJECT / "backend"))
    from app.services.icon_verifier import IconVerifier

    verifier = IconVerifier()
    cand = HARD / "candidates"
    correct = 0
    total = 0
    rows = []
    for stem, truth in CROP_TRUTH.items():
        matches = list(cand.glob(f"*{stem}*.jpg"))
        if not matches:
            continue
        img = cv2.imdecode(np.fromfile(str(matches[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        result = verifier.verify(img)
        pred = result["code"] if result else None
        total += 1
        correct += int(pred == truth)
        rows.append({"crop": matches[0].name, "truth": truth, "pred": pred,
                     "score": result["score"] if result else None,
                     "margin": result["margin"] if result else None})
    return {"correct": correct, "total": total, "rows": rows}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result: dict = {"model_82": str(BEST_82.relative_to(PROJECT))}

    print("[1/4] Đánh giá test 82 lớp...")
    try:
        result["test_82"] = eval_test_82()
    except Exception as exc:
        result["test_82"] = {"error": str(exc)}

    print("[2/4] Đánh giá cột 4 biển với model 82...")
    result["pole_82"] = eval_pole(BEST_82)

    print("[3/4] Đánh giá cột 4 biển với model 52...")
    result["pole_52"] = eval_pole(BEST_52)

    print("[4/4] Đánh giá tầng 2 icon trên crop đã biết...")
    result["crops_82"] = eval_crops(BEST_82)

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[JSON]", OUT_JSON)

    # Copy model 82 để dùng thử, chưa ghi đè best.pt.
    dest = PROJECT / "backend" / "models" / "best_82.pt"
    if BEST_82.exists():
        shutil.copy2(BEST_82, dest)
        print("[COPY]", dest)

    t = result.get("test_82", {})
    p82 = result.get("pole_82", {})
    p52 = result.get("pole_52", {})
    crops = result.get("crops_82", {})
    lines = [
        "# Hard-case test report — model 82 + tầng 2 icon",
        "",
        "## 1. Test 82 lớp",
        "",
        f"- Ảnh: {t.get('images', '?')}",
        f"- Precision: {t.get('precision', '?')}",
        f"- Recall: {t.get('recall', '?')}",
        f"- mAP@0.5: {t.get('map50', '?')}",
        f"- mAP@0.5:0.95: {t.get('map50_95', '?')}",
        "",
        "## 2. Cột 4 biển",
        "",
    ]
    for name, info in (p82 or {}).items():
        if isinstance(info, dict) and "found" in info:
            lines.append(f"- 82 lớp, {name}: found={info['found']} → {'ĐÚNG' if info['all_correct'] else 'SAI'}")
    for name, info in (p52 or {}).items():
        if isinstance(info, dict) and "found" in info:
            lines.append(f"- 52 lớp, {name}: found={info['found']} → {'ĐÚNG' if info['all_correct'] else 'SAI'}")
    lines += [
        "",
        "## 3. Tầng 2 icon trên crop đã biết",
        "",
        f"- Đúng: {crops.get('correct', '?')}/{crops.get('total', '?')}",
        "",
        "## 4. Ghi chú",
        "",
        "- `raw/` chỉ dùng làm test hard-case, không train.",
        "- Kết quả crop chỉ mang tính tham khảo vì ảnh nhỏ/không đồng nhất.",
        "- Chỉ deploy `best_82.pt` nếu test 82 lớp tốt và cột 4 biển vẫn đúng.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("[REPORT]", REPORT)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
