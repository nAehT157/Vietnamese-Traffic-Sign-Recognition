"""
Pre-label ảnh hard cases bằng model YOLO hiện có.

- Đọc ảnh từ dataset/hard_cases_84/raw/
- Xuất ảnh + nhãn YOLO dự đoán vào dataset/hard_cases_84/auto_labels/
- Đây chỉ là PRE-LABEL; phải duyệt/sửa tay, đặc biệt P.110a/P.112.

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\autolabel_hard_cases.py
    .venv\\Scripts\\python.exe scripts\\autolabel_hard_cases.py --model runs\\vn_traffic_yolov8s_82\\weights\\best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "dataset" / "hard_cases_84" / "raw"
OUT = PROJECT_ROOT / "dataset" / "hard_cases_84" / "auto_labels"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(PROJECT_ROOT / "backend" / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.model)
    nc = len(model.names)
    print(f"[INFO] model={args.model} nc={nc}")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in SRC.glob("*") if p.suffix.lower() in IMG_EXTS])
    if not images:
        print(f"[WARN] Không có ảnh trong {SRC}")
        return

    total = 0
    for img in images:
        res = model.predict(source=str(img), imgsz=args.imgsz, conf=args.conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
        shutil.copy2(img, OUT / "images" / img.name)
        rows = []
        if res.boxes is not None:
            h, w = res.orig_shape
            for b in res.boxes:
                cid = int(b.cls[0].item())
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy().tolist()]
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                rows.append((cid, cx, cy, bw, bh))
        with open(OUT / "labels" / f"{img.stem}.txt", "w", encoding="utf-8") as f:
            for cid, cx, cy, bw, bh in rows:
                f.write(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        total += len(rows)
        print(f"  {img.name}: {len(rows)} box")

    report = {
        "model": args.model,
        "model_classes": nc,
        "images": len(images),
        "boxes": total,
        "warning": "Pre-label tự động; cần sửa tay P.110a=82, P.112=83 và các box sai. Nếu model 52 lớp, class ID là 0-51, không phải 82 lớp.",
        "output": str(OUT.relative_to(PROJECT_ROOT)),
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
