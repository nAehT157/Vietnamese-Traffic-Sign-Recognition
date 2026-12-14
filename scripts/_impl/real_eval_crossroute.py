"""
Đo khả năng tổng quát hoá sang tuyến đường khác.

Vì sao cần: bộ `dataset/external_train` là các khung hình dashcam **liên tiếp**
của cùng một tuyến. Split train/test được chia ngẫu nhiên theo khung hình, nên
~96% khung test nằm sát một khung train (±1–2 khung). Điểm 91,6% vì thế bị
"rò rỉ" bởi ảnh gần trùng.

Script này đo trên `yolo_kaggle_external` — tuyến khác, 960×540 — chỉ dùng các
lớp có **tên trùng khớp chính xác** giữa taxonomy 52 lớp và 82 lớp, để phép so
sánh là công bằng.

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\real_eval_crossroute.py
    .venv\\Scripts\\python.exe scripts\\real_eval_crossroute.py --imgsz 640 --batch 16
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
N82 = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_subset(src_root: Path, split: str, out_root: Path, keep_ids: set[int], remap: dict[int, int] | None) -> tuple[int, int]:
    """Gom ảnh + nhãn của split, chỉ giữ các lớp trong keep_ids (và remap nếu cần)."""
    if out_root.exists():
        shutil.rmtree(out_root)
    (out_root / "images" / "test").mkdir(parents=True)
    (out_root / "labels" / "test").mkdir(parents=True)
    img_dir = src_root / "images" / split if (src_root / "images" / split).exists() else src_root / split / "images"
    lbl_dir = src_root / "labels" / split if (src_root / "labels" / split).exists() else src_root / split / "labels"
    n_img = n_box = 0
    for lp in sorted(lbl_dir.glob("*.txt")):
        rows = []
        for line in lp.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if cid not in keep_ids:
                continue
            out_id = remap[cid] if remap else cid
            rows.append(f"{out_id} " + " ".join(parts[1:5]))
        if not rows:
            continue
        ip = None
        for ext in (".jpg", ".png", ".jpeg", ".webp", ".JPG"):
            cand = img_dir / (lp.stem + ext)
            if cand.exists():
                ip = cand
                break
        if ip is None:
            continue
        (out_root / "labels" / "test" / (lp.stem + ".txt")).write_text("\n".join(rows) + "\n", encoding="utf-8")
        shutil.copy2(ip, out_root / "images" / "test" / ip.name)
        n_img += 1
        n_box += len(rows)
    return n_img, n_box


def write_yaml(path: Path, root: Path) -> None:
    payload = {
        "path": str(root.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": len(N82),
        "names": N82,
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(PROJECT / "backend" / "models" / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", default=str(PROJECT / "preprocessing_output" / "crossroute_eval.json"))
    args = parser.parse_args()

    kag_root = PROJECT / "preprocessing_output" / "yolo_kaggle_external"
    config = kag_root.parent / "data_kaggle_external.yaml"
    if not config.is_file() or not all((kag_root / folder / "test").is_dir() for folder in ("images", "labels")):
        parser.error("Crossroute cần bộ Kaggle 52 lớp tùy chọn gồm yolo_kaggle_external và data_kaggle_external.yaml.")
    names52 = yaml.safe_load(config.read_text(encoding="utf-8"))["names"]
    n82_norm = {norm(x): j for j, x in enumerate(N82)}
    m52 = {i: n82_norm[norm(name)] for i, name in enumerate(names52) if norm(name) in n82_norm}
    keep52 = set(m52)
    keep82 = set(m52.values())
    print(f"[MAP] {len(m52)} lớp trùng tên chính xác: " + ", ".join(N82[i] for i in sorted(keep82)))

    ext_root = PROJECT / "dataset" / "external_train" / "dataset"
    out_kag = PROJECT / "preprocessing_output" / "yolo_kaggle_82eval"
    out_ext = PROJECT / "preprocessing_output" / "yolo_ext82_eval"

    ki, kb = build_subset(kag_root, "test", out_kag, keep52, m52)
    ei, eb = build_subset(ext_root, "test", out_ext, keep82, None)
    print(f"[DATA] cross-route: {ki} ảnh / {kb} box · in-domain subset: {ei} ảnh / {eb} box")

    yaml_kag = PROJECT / "preprocessing_output" / "data_kaggle_82eval.yaml"
    yaml_ext = PROJECT / "preprocessing_output" / "data_ext82_eval.yaml"
    write_yaml(yaml_kag, out_kag)
    write_yaml(yaml_ext, out_ext)

    model = YOLO(args.model)
    result = {}
    for tag, data in (("crossroute", yaml_kag), ("indomain_subset", yaml_ext)):
        metrics = model.val(data=str(data), split="test", imgsz=args.imgsz, batch=args.batch,
                            conf=0.001, verbose=False, plots=False)
        result[tag] = {
            "images": ki if tag == "crossroute" else ei,
            "boxes": kb if tag == "crossroute" else eb,
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
        }
        print(f"[RESULT] {tag}: {result[tag]}")

    result["note"] = (
        "Chỉ gồm các lớp có tên trùng khớp chính xác giữa taxonomy 52 lớp và 82 lớp. "
        "crossroute = yolo_kaggle_external (tuyến khác); indomain_subset = external_train test "
        "(cùng tuyến, lọc đúng các lớp đó)."
    )
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE]", args.out)


if __name__ == "__main__":
    main()
