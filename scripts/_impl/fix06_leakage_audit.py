"""Fix 06 data-provenance / leakage audit (actual file SHA256 + Fix04 clusters).

Computes, from actual bytes on disk:
  * SHA256 of every clean_det_v2 image vs Fix04 manifest and data_82 sources;
  * cluster-level and SHA256 overlap between clean val/test and:
      - old detector train source (data_82.yaml train = external_train/train),
      - old classifier v7 real-crop source (external_train/train + official82/train),
      - new clean detector / classifier v8 real source (clean_det_v2/train);
  * non-overlapping subset sizes (images, clusters, GT boxes, classes present,
    missing class IDs) for both-model source filtering;
  * official82 legacy overlap with old detector train.

Writes JSON + CSV under --out-dir. Read-only over dataset files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_paths(paths: list[Path], workers: int = 4) -> dict[Path, str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(pool.map(sha256_file, paths))
    return dict(zip(paths, hashes))


def img_files(dir_path: Path) -> list[Path]:
    return sorted(
        p for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data82 = yaml.safe_load((PROJECT / "preprocessing_output/data_82.yaml").read_text(encoding="utf-8"))
    data_off = yaml.safe_load((PROJECT / "preprocessing_output/data_official82.yaml").read_text(encoding="utf-8"))
    names82 = [str(x) for x in data82["names"]]
    clean_root = PROJECT / "preprocessing_output/clean_det_v2"
    clean_manifest = json.loads((clean_root / "_build_manifest.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((PROJECT / "preprocessing_output/fix_04_mapping_and_clean_split/proposal/clean_split_manifest.json").read_text(encoding="utf-8"))

    # Map SHA256 -> manifest row (with cluster_id/source/boxes) across all Fix04 rows.
    sha_to_rows: dict[str, list[dict]] = {}
    for split_name, split_data in split_manifest["splits"].items():
        for row in split_data["images_list"]:
            sha_to_rows.setdefault(row["sha256"], []).append({**row, "_split": split_name})
    # Cluster IDs from all splits (clusters are split-disjoint in Fix04).
    cluster_by_sha = {h: rows[0]["cluster_id"] for h, rows in sha_to_rows.items()}
    boxes_by_sha = {h: rows[0] for h, rows in sha_to_rows.items()}

    # Actual clean_det_v2 hashes.
    clean_hashes: dict[str, dict[str, str]] = {}
    clean_paths_by_split: dict[str, list[Path]] = {}
    for split_name in ("train", "val", "test"):
        paths = img_files(clean_root / split_name / "images")
        clean_paths_by_split[split_name] = paths
        hp = hash_paths(paths, args.workers)
        clean_hashes[split_name] = {p.name: h for p, h in hp.items()}

    # Old detector train source (data_82.yaml).
    old_det_dir = Path(data82["path"]) / data82["train"]
    old_det_paths = img_files(old_det_dir)
    old_det_hashes = set(hash_paths(old_det_paths, args.workers).values())
    # Old classifier v7 source images: external_train/train + official82/train.
    off_root = Path(data_off["path"])
    off_train_paths = []
    for rel in ((data_off.get("train") or ""),):
        if rel:
            p = off_root / rel
            if p.is_dir():
                off_train_paths.extend(img_files(p))
    off_train_hashes = set(hash_paths(off_train_paths, args.workers).values())
    v7_source_hashes = old_det_hashes | off_train_hashes
    # New clean detector/classifier v8 real-crop source = clean_det_v2/train actual hashes.
    new_source_hashes = set(clean_hashes["train"].values())

    # Official82 legacy val/test actual hashes for overlap reporting.
    off_legacy = {}
    for split_name in ("val", "test"):
        rel = data_off.get(split_name)
        paths = img_files(off_root / rel) if rel else []
        hs = set(hash_paths(paths, args.workers).values())
        off_legacy[split_name] = {
            "images": len(paths),
            "unique_sha256": len(hs),
            "old_detector_train_sha_overlap": len(hs & old_det_hashes),
            "old_classifier_v7_source_sha_overlap": len(hs & v7_source_hashes),
        }

    # Clean split accounting with manifest join.
    report_splits = {}
    for split_name in ("train", "val", "test"):
        name_to_sha = clean_hashes[split_name]
        unique_hashes = set(name_to_sha.values())
        manifest_rows_for_split = [r for r in split_manifest["splits"][split_name]["images_list"]]
        manifest_split_hashes = {r["sha256"] for r in manifest_rows_for_split}
        # Verify actual files are a subset of Fix04 manifest SHA set and count unique clusters.
        unmatched_actual = sorted(h for h in unique_hashes if h not in sha_to_rows)
        manifest_hash_diff = sorted(unique_hashes ^ manifest_split_hashes)
        # cluster ids for actual unique hashes
        clusters = {cluster_by_sha.get(h) for h in unique_hashes if cluster_by_sha.get(h)}
        # GT boxes/classes from clean_det_v2 labels (authoritative for deduped set)
        label_dir = clean_root / split_name / "labels"
        box_counts: Counter[int] = Counter()
        total_boxes = 0
        missing_label_files = 0
        for name in name_to_sha:
            lp = label_dir / f"{Path(name).stem}.txt"
            if not lp.is_file():
                missing_label_files += 1
                continue
            for line in lp.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                box_counts[cid] += 1
                total_boxes += 1
        # source tags from Fix04 manifest for those hashes (all rows sharing hash)
        source_counts: Counter[str] = Counter()
        for h in unique_hashes:
            rows = sha_to_rows.get(h, [])
            srcs = sorted({r.get("source", "") for r in rows})
            if not srcs:
                source_counts["unmapped"] += 1
            else:
                source_counts[srcs[0]] += 1
        all_classes = set(range(82))
        present = set(box_counts)
        report_splits[split_name] = {
            "images": len(name_to_sha),
            "unique_sha256": len(unique_hashes),
            "clusters": len(clusters),
            "boxes": total_boxes,
            "boxes_per_class": {str(i): int(box_counts.get(i, 0)) for i in range(82)},
            "classes_present_count": len(present),
            "classes_missing_ids": sorted(all_classes - present),
            "classes_missing_names": [names82[i] for i in sorted(all_classes - present)],
            "manifest_unique_sha_match": len(manifest_hash_diff) == 0,
            "manifest_hash_diff_count": len(manifest_hash_diff),
            "actual_unmapped_in_fix04_manifest": len(unmatched_actual),
            "missing_label_files": missing_label_files,
            "source_tags": dict(sorted(source_counts.items())),
            "sha_overlap_old_detector_train": len(unique_hashes & old_det_hashes),
            "sha_overlap_v7_classifier_source": len(unique_hashes & v7_source_hashes),
            "sha_overlap_v8_clean_train": len(unique_hashes & new_source_hashes),
            "old_detector_overlap_names": sorted(n for n, h in name_to_sha.items() if h in old_det_hashes)[:20],
        }
        # cluster-level sets by overlap category
        clusters_all = clusters
        clusters_old_det = {cluster_by_sha[h] for h in unique_hashes & old_det_hashes if h in cluster_by_sha}
        clusters_v7 = {cluster_by_sha[h] for h in unique_hashes & v7_source_hashes if h in cluster_by_sha}
        clusters_v8 = {cluster_by_sha[h] for h in unique_hashes & new_source_hashes if h in cluster_by_sha}
        clusters_both_old = clusters_old_det | clusters_v7
        clusters_both_models = clusters_old_det | clusters_v7 | clusters_v8
        report_splits[split_name]["cluster_overlap"] = {
            "old_detector_train": len(clusters_old_det),
            "v7_classifier_source": len(clusters_v7),
            "v8_clean_train": len(clusters_v8),
            "both_old_model_sources": len(clusters_both_old),
            "both_old_and_new_model_sources": len(clusters_both_models),
        }

        def subset_stats(cluster_set: set[str]) -> dict:
            # Include every clean_det_v2 image whose cluster is not in excluded cluster_set.
            chosen_names = [
                n for n, h in name_to_sha.items()
                if cluster_by_sha.get(h) not in cluster_set
            ]
            chosen_hashes = {name_to_sha[n] for n in chosen_names}
            box_c: Counter[int] = Counter()
            boxes = 0
            for n in chosen_names:
                lp = label_dir / f"{Path(n).stem}.txt"
                if not lp.is_file():
                    continue
                for line in lp.read_text(encoding="utf-8-sig").splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        box_c[cid] += 1
                        boxes += 1
            present_s = set(box_c)
            return {
                "images": len(chosen_names),
                "clusters": len({cluster_by_sha[h] for h in chosen_hashes if cluster_by_sha.get(h)}),
                "boxes": boxes,
                "classes_present_count": len(present_s),
                "classes_missing_ids": sorted(all_classes - present_s),
                "classes_missing_names": [names82[i] for i in sorted(all_classes - present_s)],
            }

        report_splits[split_name]["non_overlap_subsets"] = {
            "exclude_old_detector_train_clusters": subset_stats(clusters_old_det),
            "exclude_v7_classifier_source_clusters": subset_stats(clusters_v7),
            "exclude_both_old_model_source_clusters": subset_stats(clusters_both_old),
            "exclude_all_old_and_new_model_source_clusters": subset_stats(clusters_both_models),
            "note": (
                "v8/clean_det_v2 train clusters are split-disjoint by Fix04; the all-models subset "
                "therefore equals the both-old-sources subset when v8 overlap is zero."
            ),
        }

    report = {
        "schema": "fix06-leakage-audit-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": (
            "SHA256 of actual image bytes on disk; join to Fix04 clean_split_manifest by sha256 "
            "for cluster_id/source; GT counts from clean_det_v2 label files."
        ),
        "sources": {
            "old_detector_train_dir": str(old_det_dir),
            "old_detector_train_images": len(old_det_paths),
            "old_detector_train_unique_sha256": len(old_det_hashes),
            "official82_train_dir_images": len(off_train_paths),
            "v7_classifier_source_note": "external_train/train + official82/train actual images (conservative; synthetic templates excluded)",
            "v7_classifier_source_unique_sha256": len(v7_source_hashes),
            "new_clean_train_images": len(clean_hashes["train"]),
            "new_clean_train_unique_sha256": len(new_source_hashes),
            "unverified_source_warning": (
                "Old detector/classifier v7 historical file lists are inferred from today's "
                "on-disk sources and manifests; exact files seen during original training "
                "were not frozen. Treat overlaps as evidence of leakage risk, not a proof "
                "of complete training-set reconstruction."
            ),
        },
        "clean_det_v2": report_splits,
        "official82_legacy": off_legacy,
    }
    (out_dir / "leakage_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # CSV summary for report/table consumption
    rows = []
    for s in ("train", "val", "test"):
        r = report_splits[s]
        rows.append({
            "dataset": "clean_det_v2",
            "split": s,
            "images": r["images"],
            "clusters": r["clusters"],
            "boxes": r["boxes"],
            "classes_present": r["classes_present_count"],
            "classes_missing_ids": ",".join(map(str, r["classes_missing_ids"])),
            "old_det_overlap_images": r["sha_overlap_old_detector_train"],
            "v7_source_overlap_images": r["sha_overlap_v7_classifier_source"],
            "v8_train_overlap_images": r["sha_overlap_v8_clean_train"],
            "subset_both_old_images": r["non_overlap_subsets"]["exclude_both_old_model_source_clusters"]["images"],
            "subset_both_old_clusters": r["non_overlap_subsets"]["exclude_both_old_model_source_clusters"]["clusters"],
            "subset_both_old_boxes": r["non_overlap_subsets"]["exclude_both_old_model_source_clusters"]["boxes"],
            "subset_both_old_classes_present": r["non_overlap_subsets"]["exclude_both_old_model_source_clusters"]["classes_present_count"],
            "subset_both_old_classes_missing_ids": ",".join(map(str, r["non_overlap_subsets"]["exclude_both_old_model_source_clusters"]["classes_missing_ids"])),
        })
    for s, v in off_legacy.items():
        rows.append({
            "dataset": "official82_legacy",
            "split": s,
            "images": v["images"],
            "clusters": "",
            "boxes": "",
            "classes_present": "",
            "classes_missing_ids": "",
            "old_det_overlap_images": v["old_detector_train_sha_overlap"],
            "v7_source_overlap_images": v["old_classifier_v7_source_sha_overlap"],
            "v8_train_overlap_images": "",
            "subset_both_old_images": "",
        })
    with (out_dir / "leakage_audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "clean": {
            s: {
                "images": report_splits[s]["images"],
                "clusters": report_splits[s]["clusters"],
                "boxes": report_splits[s]["boxes"],
                "classes": report_splits[s]["classes_present_count"],
                "missing_ids": report_splits[s]["classes_missing_ids"],
                "old_det_overlap": report_splits[s]["sha_overlap_old_detector_train"],
                "v7_overlap": report_splits[s]["sha_overlap_v7_classifier_source"],
                "v8_overlap": report_splits[s]["sha_overlap_v8_clean_train"],
                "non_overlap_both_old": report_splits[s]["non_overlap_subsets"]["exclude_both_old_model_source_clusters"],
                "non_overlap_all_models": report_splits[s]["non_overlap_subsets"]["exclude_all_old_and_new_model_source_clusters"],
            } for s in ("train", "val", "test")
        },
        "official82_legacy": off_legacy,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
