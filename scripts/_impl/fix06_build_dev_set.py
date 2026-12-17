"""Freeze a small Fix 06 development set (val-only, stratified) and extra negatives.

Selection is deterministic and uses clean_det_v2/val ONLY.  No clean test or
user images are used to tune rules.  Does not copy images; writes manifests
with actual SHA256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))
from app.domain.sign_registry import resolve_class  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def size_bin(short: float) -> str:
    if short < 12:
        return "<12"
    if short < 20:
        return "12-<20"
    if short < 30:
        return "20-<30"
    return ">=30"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(PROJECT / "preprocessing_output/fix_06/20261216_current_audit"))
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--scene-count", type=int, default=12)
    parser.add_argument("--extra-negatives", type=int, default=50)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rng = random.Random(args.seed)
    names = [str(x) for x in yaml.safe_load((PROJECT / "preprocessing_output/data_82.yaml").read_text(encoding="utf-8"))["names"]]
    clean_root = PROJECT / "preprocessing_output/clean_det_v2/val"
    manifest = json.loads((PROJECT / "preprocessing_output/fix_04_mapping_and_clean_split/proposal/clean_split_manifest.json").read_text(encoding="utf-8"))
    manifest_by_sha = {r["sha256"]: r for r in manifest["splits"]["val"]["images_list"]}

    records = []
    for img_path in sorted(p for p in (clean_root / "images").iterdir() if p.is_file()):
        lp = clean_root / "labels" / f"{img_path.stem}.txt"
        if not lp.is_file():
            continue
        boxes = []
        cats = []
        for line in lp.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            meta = resolve_class(names[cid], cid)
            boxes.append({"cid": cid, "code": meta.get("code"), "category": meta.get("category"), "cx": cx, "cy": cy, "bw": bw, "bh": bh})
            cats.append(str(meta.get("category") or "informatory"))
        gray = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if gray is None:
            continue
        h, w = gray.shape[:2]
        bright = float(gray.mean())
        if bright < 85:
            bstr = "dark"
        elif bright > 205:
            bstr = "bright"
        else:
            bstr = "normal"
        short = min((min(b["bw"] * 2000, b["bh"] * 2000) for b in boxes), default=None)
        # compute precise short side from original image header / manifest image_size if available
        sha = sha256_file(img_path)
        row = manifest_by_sha.get(sha, {})
        iw, ih = row.get("image_size") or [w * 8, h * 8]
        shorts = [min(b["bw"] * iw, b["bh"] * ih) for b in boxes]
        bin4 = size_bin(min(shorts)) if shorts else "empty"
        dens = "0" if len(boxes) == 0 else ("1" if len(boxes) == 1 else ("2" if len(boxes) == 2 else "3+"))
        cat_group = "empty" if not cats else (max(set(cats), key=cats.count) if len(set(cats)) > 1 else cats[0])
        mixed = len(set(cats)) > 1
        aspect = iw / float(max(1, ih))
        orient = "wide" if aspect > 1.35 else ("tall" if aspect < 0.75 else "square")
        records.append({
            "image": img_path.name,
            "image_path": str(img_path),
            "label_path": str(lp),
            "sha256": sha,
            "size_px": [iw, ih],
            "boxes": len(boxes),
            "min_box_short_side_px": round(min(shorts), 2) if shorts else None,
            "size_bin": bin4,
            "density": dens,
            "category_group": "mixed" if mixed else cat_group,
            "brightness_bucket": bstr,
            "mean_luminance": round(bright, 1),
            "orientation_bucket": orient,
            "background_scene": len(boxes) == 0,
            "source": row.get("source"),
            "cluster_id": row.get("cluster_id"),
        })

    # Greedy max-coverage over strata to get a small but diverse val set.
    rng.shuffle(records)
    strata_keys = ("size_bin", "density", "category_group", "brightness_bucket", "orientation_bucket")
    chosen: list[dict] = []
    covered: set[tuple[str, str]] = set()
    # ensure empty/background scene if exists
    for rec in records:
        if rec["background_scene"] and not any(c["background_scene"] for c in chosen):
            chosen.append(rec)
            for k in strata_keys:
                covered.add((k, str(rec[k])))
            break
    remaining = [r for r in records if r not in chosen]
    while len(chosen) < args.scene_count and remaining:
        def gain(rec: dict) -> int:
            g = sum(1 for k in strata_keys if (k, str(rec[k])) not in covered)
            # bonus for underrepresented size bins / backgrounds
            g += 2 if rec["background_scene"] and not any(c["background_scene"] for c in chosen) else 0
            return g
        best = max(remaining, key=lambda r: (gain(r), -records.index(r)))
        chosen.append(best)
        for k in strata_keys:
            covered.add((k, str(best[k])))
        remaining.remove(best)

    # Extra negative set: background folder excluding negatives100 and hard names.
    neg_dir = PROJECT / "preprocessing_output/qcvn257_cls/val/background"
    acceptance = json.loads((PROJECT / "preprocessing_output/fix_05_clean_retrain_ab/acceptance_baseline.json").read_text(encoding="utf-8"))
    neg100_names = {it["image"] for it in acceptance["sets"]["negatives100"]["items"]}
    hard = {"bg_00044.jpg", "bg_00136.jpg", "bg_00311.jpg", "bg_00214.jpg"}
    used = neg100_names | hard
    pool = []
    for p in sorted(neg_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and p.name not in used:
            pool.append({"image": p.name, "path": str(p), "sha256": sha256_file(p)})
    pool.sort(key=lambda r: r["sha256"])
    # Avoid any SHA collision with negatives100/hard files.
    used_hashes = {sha256_file(neg_dir / n) for n in used if (neg_dir / n).is_file()}
    extra = [r for r in pool if r["sha256"] not in used_hashes][: args.extra_negatives]
    for r in extra:
        r["role"] = "extra_negative_not_used_for_rule_tuning"

    # Existing critical CPU cases already captured before any Fix06 runtime edit.
    cpu_cases = json.loads((PROJECT / "preprocessing_output/codex_fix05_audit/cpu_cases.json").read_text(encoding="utf-8"))
    critical = []
    for name, info in cpu_cases.items():
        critical.append({
            "image": name,
            "sha256": info.get("sha256"),
            "role": "existing_cpu_case_baseline_frozen",
            "baseline_det_codes": [d.get("code") for d in info.get("dets") or []],
        })

    # Flatten chosen scene records sorted by image.
    scene_items = sorted(chosen, key=lambda r: r["image"])
    dev_payload = {
        "schema": "fix06-dev-set-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "policy": (
            "Development selection frozen from clean_det_v2/val only (no clean test, no user image tuning). "
            "Critical CPU cases are the 14 pre-Fix06 cpu_probe cases; extra negatives are never used to tune rules."
        ),
        "scene_count": len(scene_items),
        "strata_coverage": {
            k: dict(sorted(Counter(str(r[k]) for r in scene_items).items()))
            for k in strata_keys
        },
        "scene_items": scene_items,
        "critical_cpu_cases": critical,
        "extra_negative_smoke": extra[:8],
        "extra_negative_set": {
            "count": len(extra),
            "excluded_negatives100_and_hard_count": len(used),
            "role": "independent negative check not used for rule tuning",
        },
        "limitation": (
            "No fully independent objective confirmation set exists for all classes/models: "
            "old detector train source overlaps 1223/1526 clean val and 1200/1515 clean test; "
            "clean test remains read-only and was not used for new Fix06 rule selection."
        ),
    }
    (out_dir / "dev_set_manifest.json").write_text(json.dumps(dev_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "negatives_extra_50.json").write_text(json.dumps({
        "schema": "fix06-extra-negatives-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "excluded_from_rule_tuning": True,
        "excluded_names": sorted(used),
        "items": extra,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "scene_count": len(scene_items),
        "scene_images": [r["image"] for r in scene_items],
        "strata_coverage": dev_payload["strata_coverage"],
        "extra_negatives": len(extra),
        "critical_cases": len(critical),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
