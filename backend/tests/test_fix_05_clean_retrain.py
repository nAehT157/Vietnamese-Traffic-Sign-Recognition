"""Fix 05 safety/config tests (no training, no checkpoint overwrite)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from scripts._impl import build_qcvn257_cls as builder  # noqa: E402
from scripts._impl import train_official82 as train_det  # noqa: E402
from scripts._impl import train_qcvn257_cls as train_cls  # noqa: E402

OLD_DET_SHA = "a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec"
OLD_CLS_SHA = "09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6"
OLD_METRICS_SHA = "3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728"
OLD_PREV_SHA = "89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6"
C2_DET_SHA = "0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618"
C2_CLS_SHA = "cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_classifier_auto_augment_cli_and_defaults() -> None:
    parser = train_cls.build_parser()
    assert parser.parse_args([]).epochs == 16
    assert parser.parse_args([]).fraction == 1.0
    assert parser.parse_args([]).scale == 0.1
    assert parser.parse_args([]).auto_augment is None
    for raw in ("none", "None", "null", ""):
        args = parser.parse_args(["--auto-augment", raw])
        assert args.auto_augment is None, (raw, args.auto_augment)
    assert parser.parse_args(["--auto-augment", "randaugment"]).auto_augment == "randaugment"
    src = Path(train_cls.__file__).read_text(encoding="utf-8")
    assert "auto_augment=_normalize_auto_augment" in src
    assert "init_weights_sha256" in src and '"deployed": False' in src
    assert "copy2(" not in src and "copyfile(" not in src
    print("  [OK] --auto-augment none/''/null -> None; defaults 16/1.0/0.1; no deploy")


def test_builder_346_compat_and_i452_i463a_disjoint() -> None:
    plan = builder.build_class_plan(keep_alias_classes=True)
    assert len(plan["active_codes"]) == 345, len(plan["active_codes"])
    assert plan["aliases"] == {}
    assert plan["planned_variant_counts"]["I.452"] == 4
    assert plan["planned_variant_counts"]["I.463a"] == 4
    for code in ("P.122", "R.122", "P.123c", "P.137"):
        assert plan["planned_variant_counts"][code] >= 1, (code, plan["planned_variant_counts"])
    # Hash-disjoint I.452 vs I.463a variants
    ha = {builder._variant_hash(x) for x in plan["variants"]["I.452"]}
    hb = {builder._variant_hash(x) for x in plan["variants"]["I.463a"]}
    assert ha and hb and not (ha & hb)
    assert len(builder.CLASS_CODES) + 1 == 346
    print("  [OK] 346-class compatibility; I.452/I.463a 8 shared hashes split disjointly")


def test_clean_datasets_and_checkpoints_untouched() -> None:
    manifest = PROJECT / "preprocessing_output" / "clean_det_v2" / "_build_manifest.json"
    assert manifest.is_file(), manifest
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["leakage_checks"]["overlap_zero"] is True
    assert data["sha_duplicates_removed_total"] == 3191
    assert data["splits"]["train"]["unique_images"] == 6937
    assert data["splits"]["val"]["unique_images"] == 1526
    assert data["splits"]["test"]["unique_images"] == 1515
    yaml_path = PROJECT / "preprocessing_output" / "clean_det_v2" / "data.yaml"
    assert yaml_path.is_file()
    for split in ("train", "val", "test"):
        img_dir = PROJECT / "preprocessing_output" / "clean_det_v2" / split / "images"
        assert img_dir.is_dir()
        assert len([p for p in img_dir.iterdir() if p.is_file()]) == data["splits"][split]["unique_images"]
    # Stage 3.1 Model Freeze V3: C0 is archived byte-identically, C2 is deployed.
    models = PROJECT / "backend" / "models"
    archive = models / "archive_c0_serving"
    assert archive.is_dir(), archive
    assert (archive / "archive_manifest.json").is_file()
    assert _sha(archive / "best.pt") == OLD_DET_SHA
    assert _sha(archive / "best_cls257.pt") == OLD_CLS_SHA
    assert _sha(archive / "metrics.json") == OLD_METRICS_SHA
    assert _sha(models / "best.pt") == C2_DET_SHA
    assert _sha(models / "best_cls257.pt") == C2_CLS_SHA
    assert _sha(models / "best_cls257_prev.pt") == OLD_PREV_SHA
    parser = train_det.build_parser()
    args = parser.parse_args([])
    assert args.init_weights == "yolov8s.pt"
    assert args.data
    print("  [OK] clean_det_v2 deduped + zero leakage; C0 archived, C2 (det_v3+cls_v9) deployed, prev unchanged")


def run_all() -> int:
    print("[FIX 05 CLEAN RETRAIN TESTS]")
    tests = [
        test_classifier_auto_augment_cli_and_defaults,
        test_builder_346_compat_and_i452_i463a_disjoint,
        test_clean_datasets_and_checkpoints_untouched,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            import traceback
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 05 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 05 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
