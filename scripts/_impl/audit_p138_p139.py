"""Audit the P.138/P.139 crops without modifying any dataset file.

The current QCVN257 classifier was built with an older shared mapping in which
detector class 25 ("Cấm đi thẳng và rẽ phải") landed in the P.138 folder.  The
mapping is now P.139, but the shipped weights cannot be retrained here.  This
script:

  * inventories train/val P.138/P.139 files and duplicate hashes,
  * labels each crop by the visible horizontal branch when the crop is clear,
  * traces *_r* crops back to official82/external source images and boxes by
    the deterministic builder order (official first, then external),
  * maps *_d* degraded crops back to their *_r* sibling,
  * writes a review manifest, never edits/deletes the crops.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/audit_p138_p139.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.face_evidence import inspect_face  # noqa: E402

OFFICIAL = PROJECT / "preprocessing_output" / "official82"
EXTERNAL = PROJECT / "dataset" / "external_train" / "dataset"
CLS_ROOT = PROJECT / "preprocessing_output" / "qcvn257_cls"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch_of(path: Path) -> tuple[str, str]:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return "unreadable", ""
    face = inspect_face(img)
    if face.symbol in ("P.138", "P.139"):
        return face.symbol, "face_evidence"
    return "ambiguous", face.shape


def class25_sources(split: str, root: Path) -> list[dict]:
    """Class-25 boxes in exactly the order real_crops() visits them."""
    out: list[dict] = []
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return out
    for label_path in sorted(lbl_dir.glob("*.txt")):
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = img_dir / (label_path.stem + ext)
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                box = [float(v) for v in parts[1:5]]
            except ValueError:
                continue
            if cls_id != 25:
                continue
            out.append({
                "dataset": "official82" if root == OFFICIAL else "external_train",
                "split": split,
                "image": img_path.name,
                "class_id": cls_id,
                "box": box,
            })
    return out


def recommendation(folder: str, pattern: str, branch: str) -> str:
    if folder == "P.138" and pattern in ("real_r", "degraded_d"):
        return "relabel P.139 (source GT class 25 = Cấm đi thẳng và rẽ phải)"
    if folder == "P.138" and pattern == "synthetic_s":
        return "keep P.138 (template P.138 = left branch)"
    if folder == "P.139" and pattern == "synthetic_s":
        return "keep P.139 (template P.139 = right branch)"
    if branch == "P.139":
        return "relabel P.139 (visible right branch)"
    if branch == "P.138":
        return "keep P.138 (visible left branch)"
    return "review"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PROJECT / "preprocessing_output" / "qcvn257_p138_p139_manifest.json"))
    args = parser.parse_args()

    data = yaml.safe_load((PROJECT / "preprocessing_output" / "data_official82.yaml").read_text(encoding="utf-8"))
    names = data.get("names") or []
    official = {split: class25_sources(split, OFFICIAL) for split in ("train", "val")}
    external = {split: class25_sources(split, EXTERNAL) for split in ("train", "val")}
    ordered = {
        "train": official["train"] + external["train"],
        "val": official["val"] + external["val"],
    }

    entries: list[dict] = []
    hash_groups: dict[str, list[str]] = {}
    for split in ("train", "val"):
        for folder in ("P.138", "P.139"):
            folder_path = CLS_ROOT / split / folder
            if not folder_path.exists():
                continue
            for path in sorted(folder_path.glob("*.jpg")):
                digest = sha256(path)
                hash_groups.setdefault(digest, []).append(f"{split}/{folder}/{path.name}")
                pattern = "other"
                if "_r" in path.stem:
                    pattern = "real_r"
                elif "_d" in path.stem:
                    pattern = "degraded_d"
                elif "_s" in path.stem:
                    pattern = "synthetic_s"
                branch, evidence = branch_of(path)
                tail = path.stem.split("_")[-1]
                index = int(tail[1:]) if len(tail) > 1 and tail[0] in ("r", "d") and tail[1:].isdigit() else -1
                source = None
                if pattern in ("real_r", "degraded_d") and 0 <= index < len(ordered.get(split, [])):
                    source = dict(ordered[split][index])
                    if pattern == "degraded_d":
                        source["degraded_from"] = f"{split}/{folder}/{folder}_r{index:03d}.jpg"
                entries.append({
                    "file": f"{split}/{folder}/{path.name}",
                    "split": split,
                    "folder": folder,
                    "pattern": pattern,
                    "index": index,
                    "sha256": digest,
                    "branch_visual": branch,
                    "branch_evidence": evidence,
                    "source": source,
                    "recommendation": recommendation(folder, pattern, branch),
                })

    duplicates = {digest: files for digest, files in hash_groups.items() if len(files) > 1}
    summary = {
        "files": len(entries),
        "by_split_folder_pattern": dict(Counter(
            f"{e['split']}/{e['folder']}/{e['pattern']}" for e in entries
        )),
        "by_branch_visual": dict(Counter(f"{e['folder']}:{e['branch_visual']}" for e in entries)),
        "by_recommendation": dict(Counter(e["recommendation"] for e in entries)),
        "duplicate_hash_groups": len(duplicates),
        "duplicate_files": sum(len(v) for v in duplicates.values()),
        "official_class25_train": len(official["train"]),
        "official_class25_val": len(official["val"]),
        "external_class25_train": len(external["train"]),
        "traced_real_or_degraded": sum(1 for e in entries if e["pattern"] in ("real_r", "degraded_d") and e.get("source")),
        "note": "No source image or crop was modified. The shipped classifier weights predate the P.139 mapping fix; the mapping is corrected for inference/evaluation/builders, not in the old weights.",
    }
    payload = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "class_names": {"25": names[25] if len(names) > 25 else "", "26": names[26] if len(names) > 26 else ""},
        "summary": summary,
        "duplicates": duplicates,
        "entries": entries,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
