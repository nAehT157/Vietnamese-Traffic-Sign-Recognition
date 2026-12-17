"""Build a clean train/val/test split proposal without touching source data.

The script reads existing YOLO datasets (images + labels) and writes only
lists/manifests into a new output directory.  It clusters images by:
  * identical SHA256 bytes,
  * near-duplicate dHash <= 6 at original resolution and at 8x reduced
    resolution,
  * consecutive frame sequences sharing the same name prefix/scene,
and assigns whole clusters to train / val / test.

Default pending policy (no review decisions file):
  * exact-duplicate groups whose labels conflict are excluded,
  * files with structurally invalid labels (e.g. 6 fields) are excluded.
Approved decisions can be supplied with ``--review-decisions <path.json>``.

Usage:
    python scripts/_impl/build_clean_holdout_split.py \
        --out-dir preprocessing_output/fix_04_mapping_and_clean_split/proposal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.eval_target import _label_for  # noqa: E402
from scripts._impl.data_cleaning_common import (  # noqa: E402
    analyze_image_hashes_v3,
    detect_letterbox_content,
    dhash_from_gray,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DHASH_THRESHOLD = 6
# In small folders, bare numeric names (0001.jpg, 0002.jpg, ...) are treated as
# consecutive frame sequences.  Large source folders use a dense global image
# ID index (the real external/official data is 1..10157), where linking every
# consecutive integer would collapse most of the dataset; for those, pure
# numeric frames are linked only by the dHash <= 6 near-duplicate clusters.
DEFAULT_PURE_NUMERIC_SEQUENCE_MAX_FILES = 500
DATA_NAMES_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
NON_SIGN_MODEL_IDS = frozenset({54, 55})

DEFAULT_SOURCE_SPECS: list[tuple[str, Path, Path]] = [
    (
        "external_train/train",
        PROJECT / "dataset" / "external_train" / "dataset" / "train" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "train" / "labels",
    ),
    (
        "external_train/val",
        PROJECT / "dataset" / "external_train" / "dataset" / "val" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "val" / "labels",
    ),
    (
        "external_train/test",
        PROJECT / "dataset" / "external_train" / "dataset" / "test" / "images",
        PROJECT / "dataset" / "external_train" / "dataset" / "test" / "labels",
    ),
    (
        "official82/train",
        PROJECT / "preprocessing_output" / "official82" / "train" / "images",
        PROJECT / "preprocessing_output" / "official82" / "train" / "labels",
    ),
    (
        "official82/val",
        PROJECT / "preprocessing_output" / "official82" / "val" / "images",
        PROJECT / "preprocessing_output" / "official82" / "val" / "labels",
    ),
    (
        "official82/test",
        PROJECT / "preprocessing_output" / "official82" / "test" / "images",
        PROJECT / "preprocessing_output" / "official82" / "test" / "labels",
    ),
]


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash_from_gray(img: np.ndarray | None) -> int | None:
    return dhash_from_gray(img)


def analyze_image_hashes(path: Path) -> dict[str, Any] | None:
    """Return size and dHash variants (full + letterbox-free content).

    Keys ``dhash_original`` / ``dhash_reduced8`` stay byte-for-byte compatible
    with Fix 04.  Additional ``content_dhash_original`` /
    ``content_dhash_reduced8`` are computed on the detected content_bbox after
    removing solid black letterbox bars.
    """
    return analyze_image_hashes_v3(path)


def parse_yolo_label(label_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strictly parse 5-field YOLO detect labels.  Never guesses/truncates."""
    boxes: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not label_path.exists():
        return [], [{"reason": "missing_label_file"}]
    try:
        text = label_path.read_text(encoding="utf-8")
    except Exception as exc:
        return [], [{"reason": f"unreadable_label: {exc}"}]
    for lineno, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            errors.append({
                "line": lineno, "reason": "expected_5_fields",
                "fields": len(parts), "text": raw,
            })
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append({"line": lineno, "reason": "non_numeric", "text": raw})
            continue
        if not (0 <= cid <= 81):
            errors.append({"line": lineno, "reason": "class_out_of_range", "class_id": cid})
            continue
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            errors.append({"line": lineno, "reason": "non_finite"})
            continue
        if bw <= 0 or bh <= 0:
            errors.append({"line": lineno, "reason": "non_positive_size"})
            continue
        x1, y1 = cx - bw / 2.0, cy - bh / 2.0
        x2, y2 = cx + bw / 2.0, cy + bh / 2.0
        if x1 < -0.01 or y1 < -0.01 or x2 > 1.01 or y2 > 1.01:
            errors.append({"line": lineno, "reason": "box_outside_image"})
            continue
        boxes.append({
            "class_id": int(cid), "cx": float(cx), "cy": float(cy),
            "w": float(bw), "h": float(bh),
        })
    return boxes, errors


def annotation_signature(boxes: Iterable[dict[str, Any]]) -> tuple:
    return tuple(sorted(
        (
            int(b["class_id"]),
            round(float(b["cx"]), 6),
            round(float(b["cy"]), 6),
            round(float(b["w"]), 6),
            round(float(b["h"]), 6),
        )
        for b in boxes
    ))


def normalize_label_lines(value: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse review-decision override_labels (list of 5-field strings or text)."""
    if isinstance(value, list):
        text = "\n".join(str(v) for v in value)
    else:
        text = str(value or "")
    # Reuse strict parser via a temporary in-memory check.
    boxes, errors = [], []
    for lineno, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            errors.append({"line": lineno, "reason": "expected_5_fields"})
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append({"line": lineno, "reason": "non_numeric"})
            continue
        if not (0 <= cid <= 81) or not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            errors.append({"line": lineno, "reason": "invalid_values"})
            continue
        if bw <= 0 or bh <= 0 or cx - bw / 2 < -0.01 or cy - bh / 2 < -0.01 or cx + bw / 2 > 1.01 or cy + bh / 2 > 1.01:
            errors.append({"line": lineno, "reason": "invalid_geometry"})
            continue
        boxes.append({"class_id": cid, "cx": cx, "cy": cy, "w": bw, "h": bh})
    return boxes, errors


def resolve_sources(
    source_pairs: list[str] | None,
    source_roots: list[str] | None,
) -> list[tuple[str, Path, Path]]:
    if source_pairs:
        specs = []
        for idx, raw in enumerate(source_pairs):
            if "::" not in raw:
                raise SystemExit(f"--source expects images_dir::labels_dir, got: {raw}")
            img_s, lbl_s = raw.split("::", 1)
            img_dir, lbl_dir = Path(img_s), Path(lbl_s)
            specs.append((f"source_{idx}", img_dir, lbl_dir))
        return specs
    if source_roots:
        specs = []
        for raw in source_roots:
            root = Path(raw)
            if (root / "images").is_dir() and (root / "labels").is_dir():
                specs.append((root.name, root / "images", root / "labels"))
                continue
            found = False
            for split in ("train", "val", "test"):
                if (root / split / "images").is_dir() and (root / split / "labels").is_dir():
                    specs.append((f"{root.name}/{split}", root / split / "images", root / split / "labels"))
                    found = True
            if not found:
                raise SystemExit(f"--source-root has no images/labels or split dirs: {root}")
        return specs
    return list(DEFAULT_SOURCE_SPECS)


def load_decisions(path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load review decisions keyed by id; pending/null decisions are ignored."""
    if path is None:
        return {}, {"path": "", "items_loaded": 0, "applied": []}
    if not path.is_file():
        raise SystemExit(f"review decisions file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        items = [it for it in raw["items"] if isinstance(it, dict)]
    elif isinstance(raw, list):
        items = [it for it in raw if isinstance(it, dict)]
    elif isinstance(raw, dict):
        # Also accept a simple id -> decision mapping.
        for key, value in raw.items():
            if isinstance(value, dict):
                items.append({"id": key, **value})
            else:
                items.append({"id": key, "decision": value})
    decisions: dict[str, Any] = {}
    for item in items:
        key = str(item.get("id") or "")
        if not key:
            continue
        decision = item.get("decision")
        if decision is None or str(decision).strip().lower() in ("", "pending", "null", "none"):
            continue
        decisions[key] = item
    return decisions, {"path": str(path), "items_loaded": len(items), "applied": []}


def _decision_choice(decisions: dict[str, Any], *ids: str) -> tuple[str, dict[str, Any] | None]:
    for key in ids:
        if not key:
            continue
        item = decisions.get(key)
        if item is None:
            continue
        if isinstance(item, str):
            return item.strip().lower(), {"id": key, "decision": item}
        dec = str(item.get("decision") or "").strip().lower()
        if dec:
            return dec, item
    return "", None


def _record_key(rec: dict[str, Any]) -> str:
    return str(rec["path"])


def _label_signature_for_template(boxes: list[dict[str, Any]]) -> tuple:
    return annotation_signature(boxes)


def _find_near_hash_pairs(unique_hashes: list[int], threshold: int) -> list[tuple[int, int]]:
    """Exact Hamming <= threshold pairs via 7-chunk pigeonhole LSH."""
    n = len(unique_hashes)
    if n < 2:
        return []
    # 7 chunks cover all 64 bits: 10 + 6*9 = 64.  If <=6 bits differ, at least
    # one of the 7 chunks is identical.
    sizes = [10, 9, 9, 9, 9, 9, 9]
    bounds = []
    pos = 0
    for size in sizes:
        bounds.append((pos, pos + size))
        pos += size
    buckets = [defaultdict(list) for _ in bounds]
    for idx, h in enumerate(unique_hashes):
        for b, (lo, hi) in enumerate(bounds):
            buckets[b][(h >> lo) & ((1 << (hi - lo)) - 1)].append(idx)
    candidates: set[tuple[int, int]] = set()
    for bucket_map in buckets:
        for ids in bucket_map.values():
            if len(ids) < 2:
                continue
            for i in range(len(ids)):
                a = ids[i]
                for j in range(i + 1, len(ids)):
                    b = ids[j]
                    if a < b:
                        candidates.add((a, b))
                    else:
                        candidates.add((b, a))
    out = []
    for a, b in candidates:
        if (unique_hashes[a] ^ unique_hashes[b]).bit_count() <= threshold:
            out.append((a, b))
    return out


def _count_cross_near_pairs(
    hashes_a: list[int], hashes_b: list[int], threshold: int
) -> int:
    """Count unique cross hash pairs with Hamming distance <= threshold."""
    if not hashes_a or not hashes_b:
        return 0
    set_a = list(set(hashes_a))
    set_b = list(set(hashes_b))
    sizes = [10, 9, 9, 9, 9, 9, 9]
    bounds = []
    pos = 0
    for size in sizes:
        bounds.append((pos, pos + size))
        pos += size
    buckets_b: list[dict[int, list[int]]] = [defaultdict(list) for _ in bounds]
    for h in set_b:
        for b, (lo, hi) in enumerate(bounds):
            buckets_b[b][(h >> lo) & ((1 << (hi - lo)) - 1)].append(h)
    candidates: set[tuple[int, int]] = set()
    for h in set_a:
        for b, (lo, hi) in enumerate(bounds):
            key = (h >> lo) & ((1 << (hi - lo)) - 1)
            for hb in buckets_b[b].get(key, ()):
                if (h ^ hb).bit_count() <= threshold:
                    candidates.add((h, hb))
    return len(candidates)


def _parse_sequence(stem: str) -> tuple[str, int] | None:
    match = re.match(r"^(.*?)(\d+)$", str(stem))
    if not match:
        return None
    prefix = match.group(1)
    num = int(match.group(2))
    return prefix, num


def _cluster_records(
    records: list[dict[str, Any]],
    dhash_threshold: int,
    pure_numeric_sequence_max_files: int,
    *,
    hash_keys: tuple[str, str] = ("dhash_original", "dhash_reduced8"),
) -> list[list[int]]:
    n = len(records)
    uf = UnionFind(n)

    # 1. Exact SHA256 duplicates.
    by_sha: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_sha[str(rec["sha256"])].append(idx)
    for indices in by_sha.values():
        for other in indices[1:]:
            uf.union(indices[0], other)

    # 2. dHash <= threshold (both original-resolution and 8x-reduced).
    #    In --content-dhash mode these keys are content_dhash_original /
    #    content_dhash_reduced8 computed after stripping letterbox bars.
    for key in hash_keys:
        by_hash: dict[int, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            h = rec.get(key)
            if h is not None:
                by_hash[int(h)].append(idx)
        hash_values = sorted(by_hash)
        hash_index = {h: i for i, h in enumerate(hash_values)}
        for i, indices in enumerate(by_hash.values()):
            for other in indices[1:]:
                uf.union(indices[0], other)
        for a, b in _find_near_hash_pairs(hash_values, dhash_threshold):
            uf.union(by_hash[hash_values[a]][0], by_hash[hash_values[b]][0])
        # `hash_index` intentionally kept local; no O(N^2) fallback needed.

    # 3. Consecutive frame chains with the same name/scene.
    # Non-empty prefix (e.g. frame_0001.jpg -> frame_0002.jpg / scene_0001.jpg
    # -> scene_0002.jpg): exact consecutive suffix numbers are grouped globally,
    # even across split dirs, regardless of pixel similarity.
    # Bare numeric names are treated as a frame sequence only in small folders
    # (<= pure_numeric_sequence_max_files per source images dir).  The large
    # real folders use a dense global numeric index (1..10157); there, pixel
    # near-duplicates (dHash <= 6 / SHA256 above) are the scene evidence, which
    # avoids collapsing unrelated consecutive IDs into one giant component.
    named_sequences: dict[str, list[tuple[int, int]]] = defaultdict(list)
    pure_numeric_by_dir: dict[str, list[tuple[int, int]]] = defaultdict(list)
    dir_counts: Counter[str] = Counter()
    for idx, rec in enumerate(records):
        dir_counts[str(Path(rec["path"]).parent)] += 1
        seq = _parse_sequence(rec["stem"])
        if seq is None:
            continue
        prefix, num = seq
        if prefix:
            named_sequences[prefix].append((num, idx))
        else:
            pure_numeric_by_dir[str(Path(rec["path"]).parent)].append((num, idx))
    for items in named_sequences.values():
        items.sort()
        for (n1, i1), (n2, i2) in zip(items, items[1:]):
            if n2 - n1 == 1 or n2 == n1:
                uf.union(i1, i2)
    for parent, items in pure_numeric_by_dir.items():
        if dir_counts[parent] > pure_numeric_sequence_max_files:
            continue
        items.sort()
        for (n1, i1), (n2, i2) in zip(items, items[1:]):
            if n2 - n1 == 1:
                uf.union(i1, i2)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[uf.find(idx)].append(idx)
    clusters = list(groups.values())
    clusters.sort(key=lambda ids: min(_record_key(records[i]) for i in ids))
    return clusters


def _assign_clusters(
    clusters: list[list[int]],
    records: list[dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[int]]:
    """Per-class deficit stratified cluster assignment (v3.1).

    Whole clusters are never split across splits.  Instead of the old binary
    ``0 -> 1`` class presence reward, each class tracks its dynamic box and
    cluster counts in every split against per-class targets
    ``ratios[split] * total``.  Greedy scoring combines:

    * a strong coverage bonus when a class with >=3 clusters is still absent,
    * relative box/cluster deficit weighted by rarity ``1/sqrt(class_freq)``,
    * overflow penalties when a split exceeds a class box target by >30%,
    * global split-weight balance and an over-cap penalty (>115% of target).

    A deterministic repair pass moves whole clusters afterwards until every
    class has at least 2 clusters in val/test when it has >=10 clusters total
    (>=4 when it has >=30), while preserving donor coverage, split-size ratios,
    and preventing ``val_boxes > train_boxes`` / ``test_boxes > train_boxes``.
    """
    n_clusters = len(clusters)
    if n_clusters == 0:
        return {"train": [], "val": [], "test": []}
    ratios = {
        "train": max(0.0, 1.0 - val_ratio - test_ratio),
        "val": max(0.0, val_ratio),
        "test": max(0.0, test_ratio),
    }
    if sum(ratios.values()) <= 0:
        ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

    cluster_classes: list[set[int]] = []
    cluster_boxes: list[Counter[int]] = []
    cluster_weight: list[int] = []
    cluster_min_path: list[str] = []
    for ids in clusters:
        boxes: Counter[int] = Counter()
        for i in ids:
            for b in records[i]["boxes"]:
                boxes[int(b["class_id"])] += 1
        cluster_classes.append(set(boxes.keys()))
        cluster_boxes.append(boxes)
        cluster_weight.append(len(ids))
        cluster_min_path.append(min(_record_key(records[i]) for i in ids))

    class_freq: Counter[int] = Counter()
    total_class_boxes: Counter[int] = Counter()
    for boxes in cluster_boxes:
        for cid, nbox in boxes.items():
            class_freq[cid] += 1
            total_class_boxes[cid] += nbox

    total_weight = max(1, sum(cluster_weight))
    target_weight = {name: ratios[name] * total_weight for name in ("train", "val", "test")}
    target_cls_boxes = {
        s: {cid: ratios[s] * total_class_boxes[cid] for cid in total_class_boxes}
        for s in ("train", "val", "test")
    }
    target_cls_clusters = {
        s: {cid: ratios[s] * class_freq[cid] for cid in class_freq}
        for s in ("train", "val", "test")
    }

    def _min_class_clusters(cid: int, split_name: str) -> int:
        freq = class_freq[cid]
        if split_name == "train":
            return 1 if freq >= 1 else 0
        if freq >= 30:
            return 4
        if freq >= 10:
            return 2
        if freq >= 3:
            return 1
        return 0

    def _rarity(classes: set[int]) -> float:
        return sum(1.0 / math.sqrt(max(1, class_freq[cid])) for cid in classes)

    order = sorted(
        range(n_clusters),
        key=lambda i: (-_rarity(cluster_classes[i]), -cluster_weight[i], cluster_min_path[i]),
    )
    assigned: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    assigned_weight = {"train": 0, "val": 0, "test": 0}
    split_cls_boxes: dict[str, Counter[int]] = {s: Counter() for s in ("train", "val", "test")}
    split_cls_clusters: dict[str, Counter[int]] = {s: Counter() for s in ("train", "val", "test")}

    # ---- Per-class deficit greedy pass ----------------------------------
    for ci in order:
        classes = cluster_classes[ci]
        boxes = cluster_boxes[ci]
        weight = cluster_weight[ci]
        best_split = "train"
        best_score = -1e30
        for split_name in ("train", "val", "test"):
            if ratios[split_name] <= 0:
                continue
            score = 0.0
            for cid in classes:
                freq = class_freq[cid]
                rarity_w = 1.0 / math.sqrt(max(1, freq))
                add_boxes = boxes[cid]
                target_b = target_cls_boxes[split_name][cid]
                target_c = target_cls_clusters[split_name][cid]
                if split_cls_clusters[split_name][cid] == 0 and freq >= 3:
                    score += 12.0 * rarity_w
                deficit_b = (target_b - split_cls_boxes[split_name][cid]) / max(1.0, target_b)
                deficit_c = (target_c - split_cls_clusters[split_name][cid]) / max(1.0, target_c)
                score += rarity_w * 10.0 * (max(-2.0, deficit_b) + 3.0 * max(-2.0, deficit_c))
                if split_cls_boxes[split_name][cid] + add_boxes > target_b * 1.30:
                    score -= (18.0 * rarity_w + 3.0) * (1.2 if split_name != "train" else 1.0)
                if split_cls_clusters[split_name][cid] + 1 > target_c * 1.35:
                    score -= 6.0 * rarity_w
            balance = (target_weight[split_name] - assigned_weight[split_name]) / total_weight
            score += balance * 6.0
            if assigned_weight[split_name] + weight > target_weight[split_name] * 1.15:
                score -= 10.0
            if split_name == "train":
                score += 1e-6  # stable tie-break only
            if score > best_score + 1e-12:
                best_score = score
                best_split = split_name
        assigned[best_split].append(ci)
        assigned_weight[best_split] += weight
        for cid, nbox in boxes.items():
            split_cls_boxes[best_split][cid] += nbox
            split_cls_clusters[best_split][cid] += 1

    # ---- Repair pass (whole-cluster moves only) --------------------------
    assign_sets: dict[str, set[int]] = {s: set(assigned[s]) for s in assigned}
    lower_ratio = {"train": 0.67, "val": 0.135, "test": 0.135}
    upper_ratio = {"train": 0.73, "val": 0.165, "test": 0.165}

    def _weight_stats() -> dict[str, int]:
        return {s: sum(cluster_weight[ci] for ci in assign_sets[s]) for s in ("train", "val", "test")}

    def _class_stats() -> tuple[dict[str, Counter[int]], dict[str, Counter[int]]]:
        sb = {s: Counter() for s in ("train", "val", "test")}
        sc = {s: Counter() for s in ("train", "val", "test")}
        for s in ("train", "val", "test"):
            for ci in assign_sets[s]:
                for cid, nbox in cluster_boxes[ci].items():
                    sb[s][cid] += nbox
                    sc[s][cid] += 1
        return sb, sc

    def _ratios_after(move: tuple[str, str, int], weights: dict[str, int]) -> dict[str, float]:
        donor, target, ci = move
        new_w = dict(weights)
        new_w[donor] -= cluster_weight[ci]
        new_w[target] += cluster_weight[ci]
        return {s: new_w[s] / total_weight for s in ("train", "val", "test")}

    def _ratios_in_bounds(r: dict[str, float], slack: float = 0.0) -> bool:
        return all(
            lower_ratio[s] - slack <= r[s] <= upper_ratio[s] + slack
            for s in ("train", "val", "test")
        )

    def _donor_keeps_requirements(donor: str, ci: int, sc: dict[str, Counter[int]]) -> bool:
        for cid in cluster_boxes[ci]:
            if sc[donor][cid] - 1 < 1:
                return False
            if donor != "train" and sc[donor][cid] - 1 < _min_class_clusters(cid, donor):
                return False
        return True

    def _hypothetical_box_reversals(
        donor: str, target: str, ci: int,
        sb: dict[str, Counter[int]],
    ) -> bool:
        """Return True if move would create a NEW reversal val/test > train."""
        hs = {"train": Counter(sb["train"]), "val": Counter(sb["val"]), "test": Counter(sb["test"])}
        hs[donor] = Counter(sb[donor])
        hs[target] = Counter(sb[target])
        for cid, nbox in cluster_boxes[ci].items():
            hs[donor][cid] -= nbox
            hs[target][cid] += nbox
        for split_name in ("val", "test"):
            for cid in class_freq:
                if hs[split_name][cid] > hs["train"][cid]:
                    if not (sb[split_name][cid] > sb["train"][cid]):
                        return True
        return False

    for _step in range(max(200, n_clusters * 2)):
        weights = _weight_stats()
        sb, sc = _class_stats()
        # Deficit violations first.
        deficits = []
        for split_name in ("val", "test"):
            for cid in class_freq:
                need = _min_class_clusters(cid, split_name)
                if sc[split_name][cid] < need:
                    deficits.append((split_name, cid, need - sc[split_name][cid], need))
        reversal = []
        for split_name in ("val", "test"):
            for cid in class_freq:
                if sb[split_name][cid] > sb["train"][cid]:
                    reversal.append((split_name, cid, sb[split_name][cid] - sb["train"][cid]))
        if not deficits and not reversal:
            break
        moved = False
        if deficits:
            split_name, cid, _def, _need = sorted(deficits, key=lambda x: (-x[2], x[0], x[1]))[0]
            strict_best = None
            relaxed_best = None
            for donor in ("train", "val", "test"):
                if donor == split_name:
                    continue
                for ci in assign_sets[donor]:
                    if cluster_boxes[ci].get(cid, 0) <= 0:
                        continue
                    if not _donor_keeps_requirements(donor, ci, sc):
                        continue
                    if _hypothetical_box_reversals(donor, split_name, ci, sb):
                        continue
                    ratios_after = _ratios_after((donor, split_name, ci), weights)
                    if not _ratios_in_bounds(ratios_after):
                        # allow non-strict fallback only if no strict candidate exists;
                        # keep deviation small
                        dev = max(
                            max(lower_ratio[s] - ratios_after[s], ratios_after[s] - upper_ratio[s], 0.0)
                            for s in ("train", "val", "test")
                        )
                        if dev > 0.03:
                            continue
                        score = (round(dev, 6), 0 if donor == "train" else 1, cluster_weight[ci],
                                 len(cluster_boxes[ci]), cluster_min_path[ci])
                        if relaxed_best is None or score < relaxed_best[0]:
                            relaxed_best = (score, donor, ci)
                        continue
                    score = (0 if donor == "train" else 1, cluster_weight[ci],
                             len(cluster_boxes[ci]), cluster_min_path[ci])
                    if strict_best is None or score < strict_best[0]:
                        strict_best = (score, donor, ci)
            chosen = strict_best or relaxed_best
            if chosen is not None:
                _, donor, ci = chosen
                assign_sets[donor].remove(ci)
                assign_sets[split_name].add(ci)
                moved = True
        if not moved and reversal:
            # Move a cluster containing the over-represented class back to train.
            split_name, cid, _diff = sorted(reversal, key=lambda x: (-x[2], x[0], x[1]))[0]
            strict_best = None
            relaxed_best = None
            for ci in assign_sets[split_name]:
                if cluster_boxes[ci].get(cid, 0) <= 0:
                    continue
                if not _donor_keeps_requirements(split_name, ci, sc):
                    continue
                # target train: donor keeps own min counts; train has no max class cap
                ratios_after = _ratios_after((split_name, "train", ci), weights)
                if not _ratios_in_bounds(ratios_after):
                    dev = max(
                        max(lower_ratio[s] - ratios_after[s], ratios_after[s] - upper_ratio[s], 0.0)
                        for s in ("train", "val", "test")
                    )
                    if dev > 0.03:
                        continue
                    score = (round(dev, 6), cluster_weight[ci], -cluster_boxes[ci].get(cid, 0), cluster_min_path[ci])
                    if relaxed_best is None or score < relaxed_best[0]:
                        relaxed_best = (score, ci)
                    continue
                score = (cluster_weight[ci], -cluster_boxes[ci].get(cid, 0), cluster_min_path[ci])
                if strict_best is None or score < strict_best[0]:
                    strict_best = (score, ci)
            chosen = strict_best or relaxed_best
            if chosen is not None:
                ci = chosen[1] if len(chosen) == 2 else chosen[-1]
                # strict tuple=(score_tuple, ci) -> chosen[1] is ci; relaxed same
                assign_sets[split_name].remove(ci)
                assign_sets["train"].add(ci)
                moved = True
        if not moved:
            break

    return {
        split_name: [clusters[ci] for ci in sorted(assign_sets[split_name])]
        for split_name in ("train", "val", "test")
    }


def _verify_overlap(
    split_records: dict[str, list[dict[str, Any]]],
    clusters_by_split: dict[str, list[list[int]]],
    dhash_threshold: int,
    *,
    content_dhash: bool = False,
) -> dict[str, Any]:
    names = ("train", "val", "test")
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    sha_overlap = {}
    full_orig_overlap = {}
    full_red8_overlap = {}
    content_orig_overlap = {}
    content_red8_overlap = {}
    for a, b in pairs:
        hashes_a = {str(r["sha256"]) for r in split_records[a]}
        hashes_b = {str(r["sha256"]) for r in split_records[b]}
        sha_overlap[f"{a}-{b}"] = len(hashes_a & hashes_b)
        full_orig_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            [int(r["dhash_original"]) for r in split_records[a]],
            [int(r["dhash_original"]) for r in split_records[b]],
            dhash_threshold,
        )
        full_red8_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
            [int(r["dhash_reduced8"]) for r in split_records[a]],
            [int(r["dhash_reduced8"]) for r in split_records[b]],
            dhash_threshold,
        )
        if all("content_dhash_original" in r for r in split_records[a]) and all(
            "content_dhash_original" in r for r in split_records[b]
        ):
            content_orig_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
                [int(r["content_dhash_original"]) for r in split_records[a]],
                [int(r["content_dhash_original"]) for r in split_records[b]],
                dhash_threshold,
            )
            content_red8_overlap[f"{a}-{b}"] = _count_cross_near_pairs(
                [int(r["content_dhash_reduced8"]) for r in split_records[a]],
                [int(r["content_dhash_reduced8"]) for r in split_records[b]],
                dhash_threshold,
            )
    # Cluster identity is verified by the generated cluster ids after assignment.
    spanning = 0
    seen_cluster_splits: dict[str, set[str]] = defaultdict(set)
    for split in names:
        for rec in split_records[split]:
            seen_cluster_splits[str(rec["cluster_id"])].add(split)
    spanning = sum(1 for splits in seen_cluster_splits.values() if len(splits) > 1)

    active_orig = content_orig_overlap if content_dhash else full_orig_overlap
    active_red8 = content_red8_overlap if content_dhash else full_red8_overlap
    active_nonzero = not active_orig and not active_red8
    if not active_nonzero:
        active_orig = active_orig or full_orig_overlap
        active_red8 = active_red8 or full_red8_overlap
    all_zero = bool(
        all(v == 0 for v in sha_overlap.values())
        and all(v == 0 for v in active_orig.values())
        and all(v == 0 for v in active_red8.values())
        and spanning == 0
    )
    dh_combined = {
        k: max(active_orig[k], active_red8[k]) for k in active_orig
    }
    out: dict[str, Any] = {
        "sha256_overlap": sha_overlap,
        "dhash_le_threshold_overlap": dh_combined,
        "dhash_original_le_threshold_overlap": active_orig,
        "dhash_reduced8_le_threshold_overlap": active_red8,
        "dhash_threshold": int(dhash_threshold),
        "clusters_spanning_splits": int(spanning),
        "overlap_zero": all_zero,
        "all_checks_zero": all_zero,
        "active_hash_mode": "content_dhash" if content_dhash else "full_dhash",
        "full_image_dhash_original_le_threshold_overlap": full_orig_overlap,
        "full_image_dhash_reduced8_le_threshold_overlap": full_red8_overlap,
        "dev": {
            "sha256": "|".join(f"{k}:{v}" for k, v in sha_overlap.items()),
            "dhash_original": "|".join(f"{k}:{v}" for k, v in active_orig.items()),
            "dhash_reduced8": "|".join(f"{k}:{v}" for k, v in active_red8.items()),
        },
    }
    if content_orig_overlap:
        out["content_dhash_original_le_threshold_overlap"] = content_orig_overlap
        out["content_dhash_reduced8_le_threshold_overlap"] = content_red8_overlap
    return out


def _load_class_names() -> dict[int, str]:
    if DATA_NAMES_YAML.is_file():
        try:
            names = yaml.safe_load(DATA_NAMES_YAML.read_text(encoding="utf-8")).get("names") or []
            return {i: str(n) for i, n in enumerate(names)}
        except Exception:
            pass
    return {}


def _split_distribution(
    records: list[dict[str, Any]], class_names: dict[int, str]
) -> dict[str, Any]:
    per_class: dict[int, dict[str, int]] = defaultdict(lambda: {"boxes": 0, "images": 0})
    for rec in records:
        counts = Counter(int(b["class_id"]) for b in rec["boxes"])
        for cid, count in counts.items():
            per_class[cid]["boxes"] += count
            per_class[cid]["images"] += 1
    return {
        "images": len(records),
        "unique_sha256": len({str(r["sha256"]) for r in records}),
        "unique_clusters": len({str(r["cluster_id"]) for r in records}),
        "boxes": sum(len(r["boxes"]) for r in records),
        "classes_with_boxes": len(per_class),
        "per_class": [
            {
                "class_id": cid,
                "name": class_names.get(cid, f"class_{cid}"),
                "boxes": vals["boxes"],
                "images": vals["images"],
            }
            for cid, vals in sorted(per_class.items(), key=lambda kv: (-kv[1]["boxes"], kv[0]))
        ],
    }


def _safe_out_dir(
    out_dir: Path,
    source_specs: list[tuple[str, Path, Path]],
    allow_overwrite: bool,
) -> Path:
    out = out_dir.resolve()
    source_roots = []
    for _, img_dir, lbl_dir in source_specs:
        source_roots.extend([img_dir.resolve(), lbl_dir.resolve(), img_dir.resolve().parent, lbl_dir.resolve().parent])
    for root in source_roots:
        if out == root or out.is_relative_to(root) or root.is_relative_to(out):
            # Refuse out_dir that is inside / equal / ancestor of a source dir.
            # (Ancestor refusal prevents accidental source-tree deletion or
            # output colliding with read-only data.)
            raise SystemExit(
                f"Refusing unsafe --out-dir inside/equal/ancestor of data source: {out} vs {root}"
            )
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f"--out-dir exists and is not a directory: {out}")
        if any(out.iterdir()) and not allow_overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing non-empty --out-dir without --allow-overwrite: {out}"
            )
    return out


def build_clean_split(
    *,
    out_dir: Path | str,
    source_specs: list[tuple[str, Path, Path]] | None = None,
    review_decisions_path: Path | str | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    pure_numeric_sequence_max_files: int = DEFAULT_PURE_NUMERIC_SEQUENCE_MAX_FILES,
    allow_overwrite: bool = False,
    content_dhash: bool = False,
) -> dict[str, Any]:
    started = time.time()
    specs = list(source_specs) if source_specs is not None else list(DEFAULT_SOURCE_SPECS)
    for name, img_dir, lbl_dir in specs:
        if not img_dir.is_dir():
            raise SystemExit(f"Source image dir missing for {name}: {img_dir}")
        if not lbl_dir.is_dir():
            raise SystemExit(f"Source label dir missing for {name}: {lbl_dir}")
    out_path = _safe_out_dir(Path(out_dir), specs, allow_overwrite)

    decisions, decision_meta = load_decisions(
        Path(review_decisions_path) if review_decisions_path else None
    )

    # ---- Discover files -------------------------------------------------
    file_entries: list[dict[str, Any]] = []
    for source_name, img_dir, lbl_dir in specs:
        for path in sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
            label_path = lbl_dir / f"{path.stem}.txt"
            if not label_path.exists():
                label_path = _label_for(path)
            boxes, errors = parse_yolo_label(label_path)
            file_entries.append({
                "name": path.name,
                "stem": path.stem,
                "path": path.resolve(),
                "label_path": label_path.resolve() if label_path.exists() else label_path,
                "source": source_name,
                "boxes": boxes,
                "label_error": errors[0] if errors else None,
                "label_errors": errors,
                "label_text": label_path.read_text(encoding="utf-8", errors="replace").strip() if label_path.exists() else "",
            })
    print(f"[DISCOVER] {len(file_entries)} source files from {len(specs)} source dirs", flush=True)

    # ---- SHA256 + image hashes (reuse identical bytes) ------------------
    def _hash_entry(entry: dict[str, Any]) -> tuple[Path, str]:
        return entry["path"], sha256_file(entry["path"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        sha_results = list(pool.map(lambda e: sha256_file(e["path"]), file_entries))
    for entry, digest in zip(file_entries, sha_results):
        entry["sha256"] = digest
    unique_first: dict[str, Path] = {}
    for entry in file_entries:
        unique_first.setdefault(entry["sha256"], entry["path"])
    unique_hashes = list(unique_first.items())

    def _analyze_item(item: tuple[str, Path]):
        sha, path = item
        return sha, analyze_image_hashes(path)

    with ThreadPoolExecutor(max_workers=12) as pool:
        hash_results = list(pool.map(_analyze_item, unique_hashes))
    image_info = {sha: info for sha, info in hash_results}
    for entry in file_entries:
        info = image_info.get(entry["sha256"])
        entry["image_info"] = info
        entry["dhash_original"] = info["dhash_original"] if info else None
        entry["dhash_reduced8"] = info["dhash_reduced8"] if info else None
        entry["content_dhash_original"] = info.get("content_dhash_original") if info else None
        entry["content_dhash_reduced8"] = info.get("content_dhash_reduced8") if info else None
        entry["content_bbox"] = info.get("content_bbox") if info else None
        entry["letterbox"] = info.get("letterbox") if info else None
        entry["image_size"] = [info["width"], info["height"]] if info else None

    # ---- Review decisions: invalid labels first -------------------------
    excluded: list[dict[str, Any]] = []
    applied_decisions: list[dict[str, Any]] = []

    for entry in file_entries:
        if entry["label_error"] is None:
            continue
        case_id = f"label_{entry['stem']}"
        dec, item = _decision_choice(
            decisions,
            case_id,
            f"label_{entry['stem']}.txt",
            f"{entry['stem']}.txt",
            entry["name"],
            entry["stem"],
        )
        if dec in ("include_as_background", "include", "exclude_boxes"):
            entry["boxes"] = []
            entry["label_error"] = None
            entry["label_errors"] = []
            entry["label_override"] = {"decision": dec, "id": case_id}
            applied_decisions.append({"id": case_id, "type": "invalid_label_review", "decision": dec, "path": str(entry["path"])})
        elif dec in ("include_with_corrected_label", "include_corrected", "relabel") and item is not None:
            boxes, errors = normalize_label_lines(
                item.get("corrected_label") or item.get("override_labels") or item.get("suggested_corrected_label")
            )
            if not errors:
                entry["boxes"] = boxes
                entry["label_error"] = None
                entry["label_errors"] = []
                entry["label_override"] = {"decision": dec, "id": case_id}
                applied_decisions.append({"id": case_id, "type": "invalid_label_review", "decision": dec, "path": str(entry["path"])})
            else:
                excluded.append({"path": str(entry["path"]), "label_path": str(entry["label_path"]), "reason": "invalid_label_correction_rejected", "errors": errors})
        elif dec == "exclude":
            excluded.append({"path": str(entry["path"]), "label_path": str(entry["label_path"]), "reason": "invalid_label_excluded_by_review", "errors": entry["label_errors"]})
            applied_decisions.append({"id": case_id, "type": "invalid_label_review", "decision": dec, "path": str(entry["path"])})
        else:
            excluded.append({"path": str(entry["path"]), "label_path": str(entry["label_path"]), "reason": "invalid_label_pending_review", "errors": entry["label_errors"]})

    # ---- Exact-SHA duplicate label conflicts ----------------------------
    by_sha_valid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in file_entries:
        if entry["label_error"] is None and entry["image_info"] is not None:
            by_sha_valid[entry["sha256"]].append(entry)
    conflict_groups: list[dict[str, Any]] = []
    for sha, entries in sorted(by_sha_valid.items()):
        if len(entries) < 2:
            continue
        signatures = {annotation_signature(e["boxes"]) for e in entries}
        if len(signatures) <= 1:
            continue
        gid = f"dup_{sha[:16]}"
        dec, item = _decision_choice(
            decisions,
            gid,
            f"dup_{sha[:12]}",
            f"dup_{sha[:8]}",
            sha,
            f"dup_{sha}",
        )
        chosen_path = ""
        if item is not None:
            chosen_path = str(item.get("keep_path") or item.get("representative") or "")
        group_info = {
            "id": gid,
            "sha256": sha,
            "images": [str(e["path"]) for e in entries],
            "labels": {
                str(e["path"]): "\n".join(
                    f"{b['class_id']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                    for b in e["boxes"]
                )
                for e in entries
            },
            "decision": dec or "pending",
        }
        conflict_groups.append(group_info)
        if dec == "keep_all":
            applied_decisions.append({"id": gid, "type": "duplicate_label_conflict", "decision": dec, "sha256": sha})
            continue
        if dec in ("keep_representative", "keep_first", "keep_single", "choose"):
            ordered = sorted(entries, key=lambda e: str(e["path"]))
            keep = next((e for e in ordered if str(e["path"]) == chosen_path or e["name"] == chosen_path), ordered[0])
            for e in entries:
                if e is not keep:
                    e["excluded_reason"] = "duplicate_label_conflict_not_selected"
                    excluded.append({"path": str(e["path"]), "label_path": str(e["label_path"]), "reason": e["excluded_reason"], "sha256": sha, "group_id": gid})
            applied_decisions.append({"id": gid, "type": "duplicate_label_conflict", "decision": dec, "sha256": sha, "kept": str(keep["path"])})
            continue
        # pending / exclude / unknown: safe default excludes the whole group
        reason = "duplicate_label_conflict_excluded_by_review" if dec == "exclude" else "duplicate_label_conflict_pending_review"
        for e in entries:
            e["excluded_reason"] = reason
            excluded.append({"path": str(e["path"]), "label_path": str(e["label_path"]), "reason": reason, "sha256": sha, "group_id": gid})
        if dec:
            applied_decisions.append({"id": gid, "type": "duplicate_label_conflict", "decision": dec, "sha256": sha})

    # ---- Single-image review decisions ----------------------------------
    single_cases = {
        "single_0241": "0241.jpg",
        "single_0602": "0602.jpg",
        "single_da_lat": "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG",
    }
    for entry in file_entries:
        if entry.get("excluded_reason") or entry["label_error"] is not None:
            continue
        if entry["image_info"] is None:
            entry["excluded_reason"] = "unreadable_image"
            excluded.append({"path": str(entry["path"]), "reason": "unreadable_image"})
            continue
        for case_id, name in single_cases.items():
            if entry["name"] != name:
                continue
            dec, item = _decision_choice(decisions, case_id, name)
            if dec == "exclude":
                entry["excluded_reason"] = "single_review_excluded"
                excluded.append({"path": str(entry["path"]), "reason": entry["excluded_reason"], "case_id": case_id})
                applied_decisions.append({"id": case_id, "type": "single_image_review", "decision": dec, "path": str(entry["path"])})
            elif dec == "relabel" and item is not None and (item.get("override_labels") or item.get("corrected_label")):
                boxes, errors = normalize_label_lines(item.get("override_labels") or item.get("corrected_label"))
                if not errors:
                    entry["boxes"] = boxes
                    entry["label_override"] = {"decision": dec, "id": case_id}
                    applied_decisions.append({"id": case_id, "type": "single_image_review", "decision": dec, "path": str(entry["path"])})
            elif dec in ("keep", "accept", "accept_original_label"):
                entry.pop("review_pending", None)
                applied_decisions.append({"id": case_id, "type": "single_image_review", "decision": dec, "path": str(entry["path"])})
            else:
                entry["review_pending"] = True

    # ---- Mapping decisions (applied as requested; source files never edited)
    mapping_decisions: dict[str, Any] = {}
    for cid in (11, 18, 31, 13, 37):
        dec, item = _decision_choice(decisions, f"mapping_ID{cid}", f"ID{cid}")
        if item is None:
            continue
        entry_info: dict[str, Any] = {
            "decision": dec,
            "applied": False,
            "affected_images": 0,
            "affected_boxes": 0,
        }
        if isinstance(item, dict):
            for key in ("recommended_decision", "target_class_id", "target_name", "notes"):
                if key in item:
                    entry_info[key] = item[key]
        if dec in ("keep_separate", "keep_separate_cls11", "keep", "accept"):
            entry_info["applied"] = True
            entry_info["effect"] = "kept separate / no label change"
        elif dec in ("drop_class", "exclude_boxes", "exclude_class", "exclude"):
            for record in file_entries:
                kept = []
                removed = 0
                for box in record["boxes"]:
                    if int(box["class_id"]) == cid:
                        removed += 1
                    else:
                        kept.append(box)
                if removed:
                    record["boxes"] = kept
                    record["label_override"] = {"decision": f"mapping_ID{cid}:{dec}", "id": f"mapping_ID{cid}"}
                    entry_info["affected_images"] += 1
                    entry_info["affected_boxes"] += removed
            entry_info["applied"] = True
            entry_info["effect"] = f"dropped all class_id {cid} boxes"
        elif dec in ("remap", "remap_class", "merge_into", "merge"):
            target = item.get("target_class_id") if isinstance(item, dict) else None
            try:
                target_cid = int(target)
            except (TypeError, ValueError):
                target_cid = -1
            if 0 <= target_cid <= 81 and target_cid != cid:
                for record in file_entries:
                    changed = 0
                    for box in record["boxes"]:
                        if int(box["class_id"]) == cid:
                            box["class_id"] = target_cid
                            changed += 1
                    if changed:
                        record["label_override"] = {"decision": f"mapping_ID{cid}:{dec}", "id": f"mapping_ID{cid}"}
                        entry_info["affected_images"] += 1
                        entry_info["affected_boxes"] += changed
                entry_info["applied"] = True
                entry_info["effect"] = f"remapped class_id {cid} -> {target_cid}"
            else:
                entry_info["error"] = "invalid or missing target_class_id"
        else:
            entry_info["error"] = f"unknown mapping decision: {dec}"
        mapping_decisions[str(cid)] = entry_info
        applied_decisions.append({"id": f"mapping_ID{cid}", "type": "mapping_decision", **entry_info})

    # ---- Active records & clustering ------------------------------------
    active = [e for e in file_entries if not e.get("excluded_reason") and e["label_error"] is None and e["image_info"] is not None]
    active.sort(key=lambda e: str(e["path"]))
    print(f"[ACTIVE] {len(active)} images; excluded={len(excluded)}; conflict_groups={len(conflict_groups)}", flush=True)
    if content_dhash:
        hash_keys = ("content_dhash_original", "content_dhash_reduced8")
        active = [e for e in active if e.get("content_dhash_original") is not None and e.get("content_dhash_reduced8") is not None]
    else:
        hash_keys = ("dhash_original", "dhash_reduced8")
    clusters = _cluster_records(
        active,
        dhash_threshold,
        pure_numeric_sequence_max_files,
        hash_keys=hash_keys,
    )
    for ci, indices in enumerate(clusters):
        cid = f"c{ci:05d}"
        for i in indices:
            active[i]["cluster_id"] = cid
    cluster_sizes_unique_sha = []
    for ids in clusters:
        cluster_sizes_unique_sha.append(len({str(active[i]["sha256"]) for i in ids}))
    print(
        f"[CLUSTERS] {len(clusters)} clusters; max_rows={max((len(c) for c in clusters), default=0)}; "
        f"max_unique_sha={max(cluster_sizes_unique_sha, default=0)}; mode={'content_dhash' if content_dhash else 'full_dhash'}",
        flush=True,
    )

    split_clusters = _assign_clusters(clusters, active, val_ratio, test_ratio)
    split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in ("train", "val", "test")}
    for split, groups in split_clusters.items():
        for ids in groups:
            split_records[split].extend(active[i] for i in ids)
        split_records[split].sort(key=lambda e: str(e["path"]))

    overlap = _verify_overlap(
        split_records,
        split_clusters,
        dhash_threshold,
        content_dhash=content_dhash,
    )
    if not overlap["overlap_zero"]:
        raise RuntimeError(f"Overlap verification failed, refusing to write manifest: {overlap}")

    class_names = _load_class_names()
    splits_payload = {}
    for split in ("train", "val", "test"):
        recs = split_records[split]
        distributions = _split_distribution(recs, class_names)
        splits_payload[split] = {
            **distributions,
            "images_list": [
                {
                    "image": r["name"],
                    "path": str(r["path"]),
                    "label_path": str(r["label_path"]),
                    "source": r["source"],
                    "sha256": r["sha256"],
                    "dhash_original": int(r["dhash_original"]),
                    "dhash_reduced8": int(r["dhash_reduced8"]),
                    "dhash_original_hex": f"{int(r['dhash_original']):016x}",
                    "dhash_reduced8_hex": f"{int(r['dhash_reduced8']):016x}",
                    "content_dhash_original": (
                        int(r["content_dhash_original"])
                        if r.get("content_dhash_original") is not None else None
                    ),
                    "content_dhash_reduced8": (
                        int(r["content_dhash_reduced8"])
                        if r.get("content_dhash_reduced8") is not None else None
                    ),
                    "content_dhash_original_hex": (
                        f"{int(r['content_dhash_original']):016x}"
                        if r.get("content_dhash_original") is not None else None
                    ),
                    "content_dhash_reduced8_hex": (
                        f"{int(r['content_dhash_reduced8']):016x}"
                        if r.get("content_dhash_reduced8") is not None else None
                    ),
                    "content_bbox": r.get("content_bbox"),
                    "has_letterbox": bool((r.get("letterbox") or {}).get("has_letterbox")),
                    "letterbox_bars": (r.get("letterbox") or {}).get("bars"),
                    "image_size": r["image_size"],
                    "cluster_id": r["cluster_id"],
                    "box_count": len(r["boxes"]),
                    "classes": sorted({int(b["class_id"]) for b in r["boxes"]}),
                    "boxes": [
                        [int(b["class_id"]), round(b["cx"], 6), round(b["cy"], 6), round(b["w"], 6), round(b["h"], 6)]
                        for b in r["boxes"]
                    ],
                    **({"review_pending": True} if r.get("review_pending") else {}),
                    **({"label_override": r["label_override"]} if r.get("label_override") else {}),
                }
                for r in recs
            ],
        }

    excluded_summary = Counter(str(x["reason"]) for x in excluded)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/build_clean_holdout_split.py",
        "note": "Chỉ đọc dữ liệu nguồn và xuất danh sách/manifest; không copy/sửa/xóa ảnh hay nhãn gốc.",
        "config": {
            "sources": [{"name": n, "images": str(i), "labels": str(l)} for n, i, l in specs],
            "dhash_threshold": int(dhash_threshold),
            "dhash_resolutions": ["original", "reduced_8x"],
            "content_dhash_enabled": bool(content_dhash),
            "active_hash_keys": list(hash_keys),
            "pure_numeric_sequence_max_files": int(pure_numeric_sequence_max_files),
            "frame_sequence_rule": (
                "non-empty prefix + consecutive trailing number always grouped; "
                "bare numeric names grouped inside small folders "
                f"(<= {int(pure_numeric_sequence_max_files)} images), while large dense ID pools rely on dHash<=threshold"
            ),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "train_ratio": round(1.0 - val_ratio - test_ratio, 6),
            "default_pending_policy": "exclude invalid labels and conflicting-label duplicate groups until approved review decision",
        },
        "review_decisions": {
            **decision_meta,
            "applied": applied_decisions,
            "mapping_decisions": mapping_decisions,
        },
        "summary": {
            "source_files": len(file_entries),
            "active_files": len(active),
            "excluded_files": len(excluded),
            "excluded_by_reason": dict(excluded_summary),
            "cluster_count": len(clusters),
            "max_cluster_rows": max((len(c) for c in clusters), default=0),
            "max_cluster_unique_sha": max(cluster_sizes_unique_sha, default=0),
            "conflict_duplicate_groups": len(conflict_groups),
            "splits": {
                s: {
                    "images": splits_payload[s]["images"],
                    "unique_sha256": splits_payload[s]["unique_sha256"],
                    "unique_clusters": splits_payload[s]["unique_clusters"],
                    "boxes": splits_payload[s]["boxes"],
                    "classes_with_boxes": splits_payload[s]["classes_with_boxes"],
                }
                for s in ("train", "val", "test")
            },
        },
        "overlap_verification": overlap,
        # Explicit alias so downstream audit tooling can find the mandatory
        # checks without knowing the historical key name.
        "leakage_checks": overlap,
        "leakage_checks_zero": bool(overlap["overlap_zero"]),
        "conflict_groups": conflict_groups,
        "excluded_cases": excluded,
        "mapping_decisions": mapping_decisions,
        "splits": splits_payload,
    }
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "clean_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for split in ("train", "val", "test"):
        list_path = out_path / f"{split}_files.txt"
        list_path.write_text(
            "\n".join(str(r["path"]) for r in split_records[split]) + ("\n" if split_records[split] else ""),
            encoding="utf-8",
        )
    (out_path / "excluded_cases.json").write_text(
        json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_path / "review_decisions_applied.json").write_text(
        json.dumps(manifest["review_decisions"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Human-readable mandatory check table (also kept structured in manifest).
    overlap_lines = [
        "Fix 04 clean split overlap verification (required: all zeros)",
        "pair        sha256_overlap  dhash_orig<=6  dhash_reduced8<=6  dhash_combined<=6",
    ]
    for pair in ("train-val", "train-test", "val-test"):
        overlap_lines.append(
            f"{pair:<11} {overlap['sha256_overlap'][pair]:>14} "
            f"{overlap['dhash_original_le_threshold_overlap'][pair]:>14} "
            f"{overlap['dhash_reduced8_le_threshold_overlap'][pair]:>18} "
            f"{overlap['dhash_le_threshold_overlap'][pair]:>17}"
        )
    overlap_lines.append(
        f"clusters_spanning_splits={overlap['clusters_spanning_splits']} "
        f"overlap_zero={overlap['overlap_zero']}"
    )
    (out_path / "overlap_checks.txt").write_text("\n".join(overlap_lines) + "\n", encoding="utf-8")
    manifest["_elapsed_s"] = round(time.time() - started, 2)
    print(json.dumps({
        "out_dir": str(out_path),
        "manifest": str(manifest_path),
        "summary": manifest["summary"],
        "overlap_verification": overlap,
        "elapsed_s": manifest["_elapsed_s"],
    }, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build leak-free clean split proposal manifest")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--review-decisions", default="")
    parser.add_argument("--source", action="append", default=[], help="images_dir::labels_dir")
    parser.add_argument("--source-root", action="append", default=[], help="Root with images/labels or train,val,test")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    parser.add_argument(
        "--pure-numeric-sequence-max-files", type=int,
        default=DEFAULT_PURE_NUMERIC_SEQUENCE_MAX_FILES,
    )
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument(
        "--content-dhash",
        action="store_true",
        help="Cluster near duplicates by dHash computed on letterbox-free content_bbox (keeps full dHash for reference).",
    )
    args = parser.parse_args(argv)
    specs = resolve_sources(args.source or None, args.source_root or None)
    build_clean_split(
        out_dir=args.out_dir,
        source_specs=specs,
        review_decisions_path=(Path(args.review_decisions) if args.review_decisions else None),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        dhash_threshold=args.dhash_threshold,
        pure_numeric_sequence_max_files=args.pure_numeric_sequence_max_files,
        allow_overwrite=args.allow_overwrite,
        content_dhash=args.content_dhash,
    )


if __name__ == "__main__":
    main()
