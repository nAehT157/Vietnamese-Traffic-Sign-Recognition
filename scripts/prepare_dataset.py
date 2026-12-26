"""Prepare the VN-TSR dataset using Python 3.10+, NumPy, and Pillow."""
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image

from analyze_dataset import ROOT, parse_box, write_csv

RAW = ROOT / "dataset/raw"
DEST = ROOT / "dataset/processed"
REPORT = ROOT / "outputs/eda/split"
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42
# Visual review confirmed that the frames in each range show the same scene.
SCENES = [(530, 534), (670, 672), (730, 740), (1319, 1357), (3175, 3190)]
DCT = np.cos(np.pi / 32 * np.outer(np.arange(8), np.arange(32) + 0.5))


def clean(row, n):
    try:
        _, rounded = parse_box(row, n)
        if not rounded:
            return row
    except ValueError as exc:
        if str(exc) != "out_of_bounds":
            raise
    cls, *coords = row.split()
    x, y, w, h = map(Decimal, coords)
    left, right = max(0, x - w / 2), min(1, x + w / 2)
    top, bottom = max(0, y - h / 2), min(1, y + h / 2)
    values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
    result = cls + " " + " ".join(format(v, "f") for v in values)
    parse_box(result, n)
    return result


def rotate_box(row, n):
    # Rotate the box 90 degrees counterclockwise and keep the class ID.
    cls, x, y, w, h = row.split()
    result = f"{cls} {y} {1 - Decimal(x):f} {h} {w}"
    parse_box(result, n)
    return result


def orient_image(path):
    # Check the stored image dimensions to avoid rotating an already corrected frame.
    if not path.stem.isdecimal() or not 1319 <= int(path.stem) <= 1357:
        return None
    with Image.open(path) as im:
        if im.height <= im.width:
            return None
        output = BytesIO()
        im.transpose(Image.Transpose.ROTATE_90).save(output, "JPEG", quality=98, subsampling=0)
        return output.getvalue()


def phash(source):
    with Image.open(source) as im:
        gray = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        coeff = DCT @ np.asarray(gray, dtype=float) @ DCT.T
    return int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")


def group_images(names, rotated):
    # Compute pHash from the exact image bytes that will be saved in processed/.
    sources = [BytesIO(rotated[i]) if i in rotated else RAW / "images" / i for i in names]
    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = dict(zip(names, pool.map(phash, sources)))
    parent = {i: i for i in names}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    for a, b in combinations(names, 2):
        if (hashes[a] ^ hashes[b]).bit_count() <= 4:
            join(a, b)
    original = {i: root(i) for i in names}
    for start, end in SCENES:
        for i in range(start + 1, end + 1):
            join(f"{start:04}.jpg", f"{i:04}.jpg")
    return original, {i: root(i) for i in names}


def assign(groups, labels):
    # Count each class once per image. Key -1 tracks the total image count.
    counts = defaultdict(Counter)
    for name, group in groups.items():
        counts[group].update({int(row.split()[0]) for row in labels[name]})
        counts[group][-1] += 1
    totals, support = Counter(), Counter()
    for c in counts.values():
        totals.update(c)
        support.update(c.keys())

    order = sorted(counts)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda g: (min(support[k] for k in counts[g]), -counts[g][-1]))
    used = {s: Counter() for s in RATIOS}
    result = {}
    for group in order:
        c = counts[group]

        def cost(s):
            # Measure the change in squared error relative to the target distribution.
            score = 0
            for k, number in c.items():
                target = totals[k] * RATIOS[s]
                delta = used[s][k] - target
                weight = 10 if k == -1 else 1
                score += weight * ((delta + number)**2 - delta**2) / max(target, 1)
            return score

        split = "train" if any(support[k] == 1 for k in c) else min(RATIOS, key=cost)
        result[group] = split
        used[split].update(c)
    if set(used["train"]) != set(totals):
        raise ValueError("Missing training classes")
    return {i: result[g] for i, g in groups.items()}


def overlaps(groups, split):
    owners = defaultdict(set)
    for i, group in groups.items():
        owners[group].add(split[i])
    return sum(len(v) > 1 for v in owners.values())


def main():
    codes = (RAW / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    labels, changes, empty = {}, [], []
    rotated = {}
    images = sorted((RAW / "images").glob("*.jpg"))
    if not images or {p.stem for p in images} != {p.stem for p in (RAW / "labels").glob("*.txt")}:
        raise ValueError("Check raw image and label pairs")
    for image in images:
        path = RAW / "labels" / image.with_suffix(".txt").name
        rows = []
        for index, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if row.strip():
                new = clean(row, len(codes))
                if new != row:
                    changes.append((path.name, index, row, new))
                rows.append(new)
        if rows:
            corrected = orient_image(image)
            if corrected is not None:
                rotated[image.name] = corrected
                rows = [rotate_box(row, len(codes)) for row in rows]
            labels[image.name] = rows
        else:
            empty.append(image.name)

    old = {}
    for s in ("train", "test"):
        for name in (RAW / "split_dataset" / f"{s}_files.txt").read_text(encoding="utf-8-sig").splitlines():
            if name in old:
                raise ValueError(f"Repeated file in original split: {name}")
            old[name] = s
    if old.keys() != labels.keys():
        raise ValueError("Original split differs from retained images")
    ph, groups = group_images(list(labels), rotated)
    split = assign(groups, labels)
    if overlaps(groups, split) or overlaps(ph, split):
        raise ValueError("Overlapping groups")

    summary = dict(seed=SEED, images=len(labels), excluded=empty, clipped=len(changes),
                   rotated_ccw_90=list(rotated),
                   phash_groups=len(set(ph.values())), groups=len(set(groups.values())),
                   reviewed_sequences=SCENES, original_images=Counter(old.values()),
                   original_phash_overlap=overlaps(ph, old), new_phash_overlap=overlaps(ph, split),
                   original_group_overlap=overlaps(groups, old), new_group_overlap=overlaps(groups, split),
                   splits={})
    stats = [[k, code] for k, code in enumerate(codes)]
    for s in RATIOS:
        names = [i for i in labels if split[i] == s]
        present, boxes = Counter(), Counter()
        for i in names:
            classes = [int(r.split()[0]) for r in labels[i]]
            present.update(set(classes))
            boxes.update(classes)
        for k, row in enumerate(stats):
            row.extend((present[k], boxes[k]))
        summary["splits"][s] = dict(images=len(names), boxes=sum(boxes.values()),
                                    groups=len({groups[i] for i in names}),
                                    missing=sorted(set(range(len(codes))) - set(present)))
    print(json.dumps(summary, indent=2))
    if any(p.is_file() for p in DEST.rglob("*")) or REPORT.exists():
        raise FileExistsError("Existing processed dataset or split report. Refusing to overwrite.")
    for s in RATIOS:
        for kind in ("images", "labels"):
            (DEST / kind / s).mkdir(parents=True, exist_ok=True)
    for name, rows in labels.items():
        s = split[name]
        target = DEST / "images" / s / name
        if name in rotated:
            target.write_bytes(rotated[name])
        else:
            shutil.copyfile(RAW / "images" / name, target)
        path = (DEST / "labels" / s / name).with_suffix(".txt")
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    REPORT.mkdir(parents=True)
    write_csv(REPORT / "manifest.csv", "image original split phash_group group",
              ((i, old[i], split[i], ph[i], groups[i]) for i in labels))
    write_csv(REPORT / "classes.csv", "id code train_images train_boxes val_images val_boxes test_images test_boxes", stats)
    write_csv(REPORT / "clipped.csv", "file line before after", changes)
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
