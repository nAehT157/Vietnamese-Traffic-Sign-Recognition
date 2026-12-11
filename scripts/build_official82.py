"""
Dựng dataset 82 lớp theo SPLIT CHÍNH THỨC (theo cụm hành trình).

Nguồn split: preprocessing_output/split_dataset/{train,val,test}_files.txt
Nguồn ảnh/nhãn: dataset/external_train/dataset/{train,val,test}

Vì ảnh gốc đã bị chia ngẫu nhiên trước đây, mỗi stem có thể nằm ở bất kỳ
split nào; script này tìm đúng file theo stem rồi gom lại theo split chính thức.

Kết quả: preprocessing_output/official82/{train,val,test} + data_official82.yaml
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT / "preprocessing_output" / "split_dataset"
SOURCE = PROJECT / "dataset" / "external_train" / "dataset"
OUT = PROJECT / "preprocessing_output" / "official82"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".JPG")


def build_index() -> dict[str, tuple[Path, Path]]:
    index: dict[str, tuple[Path, Path]] = {}
    for split in ("train", "val", "test"):
        for img in (SOURCE / split / "images").glob("*"):
            label = SOURCE / split / "labels" / (img.stem + ".txt")
            index[img.stem] = (img, label)
    return index


def read_stems(name: str) -> list[str]:
    path = SPLIT_DIR / name
    return [Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)

    index = build_index()
    print(f"[INFO] ảnh nguồn: {len(index)}")

    if out.exists():
        shutil.rmtree(out)

    sizes = {}
    for split, filename in (("train", "train_files.txt"), ("val", "val_files.txt"), ("test", "test_files.txt")):
        stems = read_stems(filename)
        img_dir = out / split / "images"
        lbl_dir = out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        kept = 0
        missing = []
        for stem in stems:
            if stem not in index:
                missing.append(stem)
                continue
            img, label = index[stem]
            if not label.exists():
                missing.append(stem)
                continue
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(label, lbl_dir / label.name)
            kept += 1
        sizes[split] = kept
        print(f"[{split}] {kept}/{len(stems)} ảnh" + (f" · thiếu {len(missing)}" if missing else ""))

    names = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]
    payload = {
        "path": str(out.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    yaml_path = PROJECT / "preprocessing_output" / "data_official82.yaml"
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    counts: Counter[int] = Counter()
    test_counts: Counter[int] = Counter()
    for label in (out / "train" / "labels").glob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    for label in (out / "test" / "labels").glob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                test_counts[int(line.split()[0])] += 1

    print(f"[DONE] {out}")
    print(f"[YAML] {yaml_path}")
    print(f"[TRAIN] {sum(counts.values())} box · {len(counts)} lớp · lớp hiếm nhất: "
          + ", ".join(f"{names[k]}={v}" for k, v in counts.most_common()[-5:]))
    print(f"[TEST]  {sum(test_counts.values())} box · {len(test_counts)} lớp · lớp hiếm nhất: "
          + ", ".join(f"{names[k]}={v}" for k, v in test_counts.most_common()[-5:]))


if __name__ == "__main__":
    main()
