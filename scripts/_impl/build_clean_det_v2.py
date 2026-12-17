"""Build the Fix 05 clean detector dataset from the Fix 04 split manifest.

Reads ``preprocessing_output/fix_04_mapping_and_clean_split/proposal/
clean_split_manifest.json`` (read-only) and writes an independent YOLO
dataset under ``preprocessing_output/clean_det_v2/``.

The manifest contains every source row, including official82 byte-copies of
external_train images.  Per the user's Fix 05 instruction, SHA256 duplicates
are removed *inside each split* before copying images/labels so each physical
image is trained/evaluated once per split.  No source image/label is modified
and no existing directory is overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.build_clean_holdout_split import _count_cross_near_pairs  # noqa: E402

DEFAULT_MANIFEST = (
    PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split"
    / "proposal" / "clean_split_manifest.json"
)
DEFAULT_OUT = PROJECT / "preprocessing_output" / "clean_det_v2"
DATA_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("train", "val", "test")
SOURCE_PRIORITY = {
    "external_train/train": 0,
    "external_train/val": 1,
    "external_train/test": 2,
    "official82/train": 3,
    "official82/val": 4,
    "official82/test": 5,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_signature(text: str) -> tuple:
    rows = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"invalid label line: {raw!r}")
        cid = int(parts[0])
        vals = tuple(round(float(v), 6) for v in parts[1:])
        rows.append((cid, *vals))
    return tuple(sorted(rows))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated clean_det_v2 dataset")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest).resolve()
    out = Path(args.out_dir).resolve()
    if out.exists():
        if not args.allow_overwrite:
            raise SystemExit(f"Refusing to overwrite existing clean detector dataset: {out}")
    source_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = [str(n) for n in yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))["names"]]
    assert len(names) == 82, len(names)

    if out.exists() and args.allow_overwrite:
        # Only ever remove the freshly-created clean_det_v2 target, never a
        # source directory; refuse if it is not clearly a previous clean_det_v2.
        if out.name != "clean_det_v2":
            raise SystemExit(f"Refusing to clear unexpected directory: {out}")
        shutil.rmtree(out)

    out.mkdir(parents=True, exist_ok=False)
    split_rows_out: dict[str, list[dict]] = {}
    split_stats: dict[str, dict] = {}
    duplicate_log: list[dict] = []
    cross_label_conflicts: list[dict] = []

    for split in SPLITS:
        rows = list((source_payload.get("splits") or {}).get(split, {}).get("images_list") or [])
        by_sha: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_sha[str(row["sha256"])].append(row)
        chosen: list[dict] = []
        for sha, group in by_sha.items():
            group_sorted = sorted(
                group,
                key=lambda r: (
                    SOURCE_PRIORITY.get(str(r.get("source")), 99),
                    str(r.get("path", "")),
                ),
            )
            canon = group_sorted[0]
            # Verify all duplicate copies carry identical annotation and exist.
            sigs = {}
            for item in group_sorted:
                lp = Path(item["label_path"])
                if not lp.is_file():
                    raise FileNotFoundError(f"Missing label for {item['path']}: {lp}")
                sig = _label_signature(lp.read_text(encoding="utf-8"))
                sigs[str(item["path"])] = sig
            if len(set(sigs.values())) > 1:
                cross_label_conflicts.append({
                    "split": split,
                    "sha256": sha,
                    "paths": [str(item["path"]) for item in group_sorted],
                })
                continue
            img_path = Path(canon["path"])
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image: {img_path}")
            if sha256_file(img_path) != sha:
                raise RuntimeError(f"SHA256 mismatch for manifest row {img_path}")
            chosen.append({
                "row": canon,
                "sig": next(iter(sigs.values())),
                "removed": [str(item["path"]) for item in group_sorted[1:]],
            })
            if len(group_sorted) > 1:
                duplicate_log.append({
                    "split": split,
                    "sha256": sha,
                    "kept": str(img_path),
                    "removed": [str(item["path"]) for item in group_sorted[1:]],
                })
        chosen.sort(key=lambda item: (SOURCE_PRIORITY.get(str(item["row"].get("source")), 99), str(item["row"]["path"])))
        img_dir = out / split / "images"
        lbl_dir = out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        out_rows: list[dict] = []
        cls_boxes = Counter()
        cls_images = Counter()
        for item in chosen:
            row = item["row"]
            src_img = Path(row["path"])
            src_lbl = Path(row["label_path"])
            stem = src_img.stem
            if stem in used_names:
                source_tag = str(row.get("source") or "src").replace("/", "_")
                stem = f"{stem}__{source_tag}"
                suffix = 0
                while stem in used_names:
                    suffix += 1
                    stem = f"{src_img.stem}__{source_tag}_{suffix}"
            used_names.add(stem)
            ext = src_img.suffix.lower() or ".jpg"
            dst_img = img_dir / f"{stem}{ext}"
            dst_lbl = lbl_dir / f"{stem}.txt"
            shutil.copyfile(src_img, dst_img)
            shutil.copyfile(src_lbl, dst_lbl)
            classes = sorted({cid for cid, *_ in item["sig"]})
            for cid, *_ in item["sig"]:
                cls_boxes[cid] += 1
            for cid in classes:
                cls_images[cid] += 1
            out_rows.append({
                "image": dst_img.name,
                "label": dst_lbl.name,
                "source_image": str(src_img),
                "source_label": str(src_lbl),
                "source": row.get("source"),
                "stem_original": src_img.stem,
                "sha256": row["sha256"],
                "dhash_original": int(row["dhash_original"]),
                "dhash_reduced8": int(row["dhash_reduced8"]),
                "cluster_id": row.get("cluster_id"),
                "box_count": len(item["sig"]),
                "classes": classes,
                "removed_sha_copies": item["removed"],
            })
        split_rows_out[split] = out_rows
        (out / split / "images.txt").write_text(
            "\n".join(str(out / split / "images" / r["image"]) for r in out_rows) + "\n",
            encoding="utf-8",
        )
        split_stats[split] = {
            "source_rows": len(rows),
            "unique_images": len(out_rows),
            "unique_sha256": len({r["sha256"] for r in out_rows}),
            "sha_duplicates_removed": len(rows) - len(out_rows),
            "boxes": sum(r["box_count"] for r in out_rows),
            "classes_with_boxes": len(cls_boxes),
            "per_class": [
                {"class_id": cid, "name": names[cid], "boxes": cls_boxes[cid], "images": cls_images[cid]}
                for cid in sorted(cls_boxes)
            ],
        }
        print(f"[{split}] rows={len(rows)} unique={len(out_rows)} boxes={split_stats[split]['boxes']} classes={len(cls_boxes)}", flush=True)

    # Verify SHA256 and dHash<=6 leakage is still zero after dedupe.
    sha_overlap = {}
    dh_orig = {}
    dh_red8 = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        sa = {r["sha256"] for r in split_rows_out[a]}
        sb = {r["sha256"] for r in split_rows_out[b]}
        sha_overlap[f"{a}-{b}"] = len(sa & sb)
        dh_orig[f"{a}-{b}"] = _count_cross_near_pairs(
            [int(r["dhash_original"]) for r in split_rows_out[a]],
            [int(r["dhash_original"]) for r in split_rows_out[b]],
            6,
        )
        dh_red8[f"{a}-{b}"] = _count_cross_near_pairs(
            [int(r["dhash_reduced8"]) for r in split_rows_out[a]],
            [int(r["dhash_reduced8"]) for r in split_rows_out[b]],
            6,
        )
    overlap_zero = bool(
        all(v == 0 for v in sha_overlap.values())
        and all(v == 0 for v in dh_orig.values())
        and all(v == 0 for v in dh_red8.values())
    )
    if not overlap_zero:
        raise RuntimeError(f"Leakage after dedupe: sha={sha_overlap} dorig={dh_orig} dred8={dh_red8}")

    yaml_payload = {
        "path": out.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 82,
        "names": names,
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/build_clean_det_v2.py",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "data_yaml": str(yaml_path),
        "data_yaml_sha256": sha256_file(yaml_path),
        "policy": "SHA256 dedupe within each split; one canonical copy per unique image; source files untouched",
        "splits": split_stats,
        "sha_duplicates_removed_total": sum(stats["sha_duplicates_removed"] for stats in split_stats.values()),
        "duplicates": duplicate_log,
        "cross_label_conflicts": cross_label_conflicts,
        "leakage_checks": {
            "sha256_overlap": sha_overlap,
            "dhash_original_le_threshold_overlap": dh_orig,
            "dhash_reduced8_le_threshold_overlap": dh_red8,
            "dhash_threshold": 6,
            "overlap_zero": overlap_zero,
        },
        "image_sets_sha256": {
            split: hashlib.sha256(
                "\n".join(sorted(r["sha256"] for r in split_rows_out[split])).encode("utf-8")
            ).hexdigest()
            for split in SPLITS
        },
    }
    manifest_path_out = out / "_build_manifest.json"
    manifest_path_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_dir": str(out),
        "yaml": str(yaml_path),
        "manifest": str(manifest_path_out),
        "splits": {s: {k: split_stats[s][k] for k in ("source_rows", "unique_images", "sha_duplicates_removed", "boxes", "classes_with_boxes")} for s in SPLITS},
        "leakage_checks": manifest["leakage_checks"],
        "cross_label_conflicts": len(cross_label_conflicts),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
