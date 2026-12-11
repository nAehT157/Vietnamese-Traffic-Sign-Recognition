"""
Sinh đề xuất nhãn (pre-label) cho ảnh thật bằng pipeline hiện tại.

Kết quả KHÔNG phải nhãn cuối — phải duyệt/sửa bằng `real_eval_review.py`.
Mỗi ảnh ghi một JSON vào dataset/real_eval/proposals/ theo đúng định dạng nhãn,
với `confirmed=false` và kèm confidence/source_engine để người duyệt tham khảo.

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\real_eval_propose.py
    .venv\\Scripts\\python.exe scripts\\real_eval_propose.py --images dataset\\real_eval\\images --conf 0.30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.real_eval_common import (  # noqa: E402
    IMAGES_DIR,
    PROPOSALS_DIR,
    list_images,
    save_json,
)


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(IMAGES_DIR))
    parser.add_argument("--out", default=str(PROPOSALS_DIR))
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--max-side", type=int, default=1600)
    args = parser.parse_args()

    images_dir = Path(args.images)
    out_dir = Path(args.out)
    images = list_images(images_dir)
    if not images:
        print(f"[WARN] Không có ảnh trong {images_dir}")
        print("       Hãy copy ảnh thật vào thư mục này rồi chạy lại.")
        return

    engine = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    ok, msg = engine.load_yolo_weights(Path(args.model))
    print(f"[MODEL] {msg}")
    if not ok:
        raise SystemExit("Không nạp được model YOLO")

    params = {
        "detector_mode": "hybrid",
        "yolo_conf": args.conf,
        "yolo_imgsz": args.imgsz,
        "enable_tiling": True,
        "max_side": args.max_side,
        "review_conf": 0.55,
    }

    print(f"[INFO] {len(images)} ảnh -> {out_dir}")
    for path in images:
        bgr = load_bgr(path)
        h0, w0 = bgr.shape[:2]
        result = engine.process_frame(bgr, params)
        res = result.get("resolution", {}) or {}
        rw = float(res.get("width", w0)) or float(w0)
        rh = float(res.get("height", h0)) or float(h0)
        sx, sy = w0 / rw, h0 / rh

        labels = []
        for det in result.get("detections", []):
            if float(det.get("confidence", 0.0)) < args.conf:
                continue
            x1, y1, x2, y2 = det.get("bbox_px", [0, 0, 0, 0])
            labels.append({
                "code": det.get("code", ""),
                "bbox": [
                    round(float(x1) * sx, 1),
                    round(float(y1) * sy, 1),
                    round(float(x2) * sx, 1),
                    round(float(y2) * sy, 1),
                ],
                "note": "",
                "confidence": round(float(det.get("confidence", 0.0)), 3),
                "source_engine": det.get("source_engine", ""),
                "verified": bool(det.get("verified", False)),
            })
        labels.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

        payload = {
            "image": path.name,
            "width": w0,
            "height": h0,
            "seen": False,
            "confirmed": False,
            "labels": labels,
            "proposal_source": "backend/app/services/vision_engine.py",
            "proposal_params": params,
        }
        save_json(out_dir / f"{path.stem}.json", payload)
        print(f"  {path.name}: {len(labels)} đề xuất")

    print("[DONE]", out_dir)


if __name__ == "__main__":
    main()
