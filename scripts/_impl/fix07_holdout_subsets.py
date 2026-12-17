"""Build the clean-val subset image lists for Fix 07 detector A/B.

Uses the Fix 04 manifest source tags + cluster ids (which reproduce the Fix 06
actual-byte leakage audit counts 103 / 85) and cross-checks those counts.
Writes only under preprocessing_output/fix_07_post_train_ab/.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default=str(PROJECT / "preprocessing_output/fix_07_post_train_ab/holdout_subsets.json"))
    args = parser.parse_args(argv)
    manifest_path = PROJECT / "preprocessing_output/fix_04_mapping_and_clean_split/proposal/clean_split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    leakage = json.loads((PROJECT / "preprocessing_output/fix_06/20261216_current_audit/leakage_audit.json").read_text(encoding="utf-8"))
    rows = manifest["splits"]["val"]["images_list"]
    val_dir = PROJECT / "preprocessing_output/clean_det_v2/val/images"
    label_dir = PROJECT / "preprocessing_output/clean_det_v2/val/labels"
    clean_names = sorted(p.name for p in val_dir.iterdir() if p.is_file())
    by_sha = defaultdict(list)
    for row in rows:
        by_sha[row["sha256"]].append(row)
    old_det_sources = {"external_train/train"}
    v7_sources = {"external_train/train", "official82/train"}
    cluster_by_sha = {row["sha256"]: row["cluster_id"] for row in rows}
    old_names, v7_names = set(), set()
    for sha, rs in by_sha.items():
        srcs = {r.get("source") for r in rs}
        name = rs[0]["image"]
        if srcs & old_det_sources:
            old_names.add(name)
        if srcs & v7_sources:
            v7_names.add(name)
    old_clusters = {cluster_by_sha[h] for h, rs in by_sha.items() if rs[0]["image"] in old_names}
    v7_clusters = {cluster_by_sha[h] for h, rs in by_sha.items() if rs[0]["image"] in v7_names}
    both_old_clusters = old_clusters | v7_clusters
    row_by_name = {row["image"]: row for row in rows}

    def subset_info(cluster_set: set[str]) -> dict:
        names = [n for n in clean_names if row_by_name.get(n, {}).get("cluster_id") not in cluster_set]
        classes = Counter()
        boxes = 0
        for n in names:
            lp = label_dir / f"{Path(n).stem}.txt"
            if not lp.is_file():
                continue
            for line in lp.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    classes[int(parts[0])] += 1
                    boxes += 1
        return {
            "images": names,
            "image_count": len(names),
            "boxes": boxes,
            "classes_present_count": len(classes),
            "classes_present_ids": sorted(classes),
            "classes_missing_ids": [i for i in range(82) if i not in classes],
        }

    old_subset = subset_info(old_clusters)
    both_subset = subset_info(both_old_clusters)
    leak_val = leakage["clean_det_v2"]["val"]["non_overlap_subsets"]
    checks = {
        "leakage_val_images": leak_val["exclude_old_detector_train_clusters"]["images"],
        "manifest_old_images_match": old_subset["image_count"] == leak_val["exclude_old_detector_train_clusters"]["images"],
        "manifest_both_images_match": both_subset["image_count"] == leak_val["exclude_both_old_model_source_clusters"]["images"],
        "manifest_old_boxes_match": old_subset["boxes"] == leak_val["exclude_old_detector_train_clusters"]["boxes"],
        "manifest_both_boxes_match": both_subset["boxes"] == leak_val["exclude_both_old_model_source_clusters"]["boxes"],
        "manifest_old_classes_match": old_subset["classes_present_count"] == leak_val["exclude_old_detector_train_clusters"]["classes_present_count"],
        "manifest_both_classes_match": both_subset["classes_present_count"] == leak_val["exclude_both_old_model_source_clusters"]["classes_present_count"],
    }
    if not all(checks[k] for k in checks if k.endswith("_match")):
        raise RuntimeError(f"subset mismatch vs leakage audit: {checks}")
    payload = {
        "schema": "fix07-holdout-subsets-v1",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest(),
        "leakage_audit": str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit/leakage_audit.json"),
        "clean_val_images": len(clean_names),
        "old_detector_overlap_images": len(old_names),
        "v7_source_overlap_images": len(v7_names),
        "old_detector_overlap_clusters": len(old_clusters),
        "v7_source_overlap_clusters": len(v7_clusters),
        "old_detector_overlap_names_sample": sorted(old_names)[:20],
        "subset_no_old_detector_clusters": old_subset,
        "subset_no_both_old_model_source_clusters": both_subset,
        "checks": checks,
        "note": (
            "Manifest source tags reproduce Fix06 leakage_audit counts exactly: "
            "best.pt saw 1223/1526 clean val images; clean_v2 saw 0; subsets cover 32/26 classes only."
        ),
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_json": str(out),
        "clean_val_images": payload["clean_val_images"],
        "old_subset": {k: old_subset[k] for k in ("image_count", "boxes", "classes_present_count")},
        "both_subset": {k: both_subset[k] for k in ("image_count", "boxes", "classes_present_count")},
        "checks": checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
