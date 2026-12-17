"""P3 metadata, label-mapping, training-script and build-config tests (no training)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl import build_qcvn257_cls as builder  # noqa: E402
from scripts._impl import train_official82 as train_det  # noqa: E402
from scripts._impl import train_qcvn257_cls as train_cls  # noqa: E402

DATA_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
METRICS = BACKEND / "models" / "metrics.json"


def test_all_82_mapping_and_conflicts() -> None:
    names = [str(n) for n in yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))["names"]]
    assert len(names) == 82
    for idx, name in enumerate(names):
        by_name = resolve_class(name, idx)
        by_yolo = resolve_yolo_label(name)
        assert by_yolo is not None, (idx, name)
        assert by_name.get("code"), (idx, name, by_name)
        assert by_name["code"] == by_yolo["code"], (idx, name, by_name, by_yolo)

    # ID 54/55 (traffic lights) are non-sign classes with their own CLS codes
    # and IDs, fully distinct from warning sign ID 22 (W.209).
    assert resolve_class(names[22], 22)["code"] == "W.209"
    assert resolve_class(names[22], 22).get("non_sign") is not True
    for light_id, label, expected_code in (
        (54, "Đèn xanh", "CLS-54"),
        (55, "Đèn đỏ", "CLS-55"),
    ):
        assert names[light_id] == label
        light = resolve_class(names[light_id], light_id)
        assert light["code"] == expected_code and light.get("non_sign") is True, light
        assert light["code"] != resolve_class(names[22], 22)["code"], light
        assert light.get("template_code") == "", light
        assert light["verified"] is False and light["mapped"] is False, light
        assert light["model_class_id"] == light_id, light
        assert resolve_yolo_label(label).get("non_sign") is True
        assert resolve_yolo_label(label)["code"] == expected_code

    # Fix 04/06: ID 18/13 keep P.123b/P.104; the semantically different
    # ID 31/37 must not share those codes/templates/verified state until an
    # approved QCVN mapping exists.  They keep their own unresolved CLS codes.
    assert resolve_class(names[18], 18)["code"] == "P.123b"
    assert resolve_class(names[18], 18)["verified"] is True
    assert resolve_class(names[13], 13)["code"] == "P.104"
    assert resolve_class(names[13], 13)["verified"] is True
    assert names[18] != names[31]
    assert names[13] != names[37]
    id31 = resolve_class(names[31], 31)
    id37 = resolve_class(names[37], 37)
    assert id31["code"] == "CLS-31" and id31["code"] != "P.123b", id31
    assert id37["code"] == "CLS-37" and id37["code"] != "P.104", id37
    for rec, expected_id in ((id31, 31), (id37, 37)):
        assert rec["model_class_id"] == expected_id, rec
        assert rec.get("unconfirmed_mapping") is True, rec
        assert rec.get("template_code") == "", rec
        assert rec["verified"] is False and rec["mapped"] is False, rec
    # Distinct detector IDs (except non-sign lights) no longer share a code/template.
    codes = [resolve_class(name, idx)["code"] for idx, name in enumerate(names)]
    assert len(codes) == len(set(codes)), "duplicate canonical codes across 82 IDs"
    assert resolve_class(names[22], 22)["model_class_id"] == 22
    assert resolve_class(names[54], 54)["code"] == "CLS-54"
    assert resolve_class(names[55], 55)["code"] == "CLS-55"
    camera = resolve_class(names[11], 11)
    assert camera["code"] == "CLS-11"
    assert camera.get("unconfirmed_mapping") is True
    assert camera["verified"] is False and camera["mapped"] is False
    assert camera.get("template_code") == ""

    # Runtime data_82.yaml class order is unchanged.
    assert names[0] == "Cấm đi ngược chiều"
    assert names[11] == "Đường có camera giám sát"
    assert names[13] == "Cấm mô tô xe máy"
    assert names[18] == "Cấm rẽ phải"
    assert names[22] == "Giao nhau với đèn giao thông"
    assert names[31] == "Cấm xe máy rẻ phải"
    assert names[37] == "Cấm xe hai và ba bánh"
    assert names[54] == "Đèn xanh" and names[55] == "Đèn đỏ"
    print("  [OK] all 82 names -> catalog; ID 31/37 isolated (CLS-31/CLS-37), ID 18/13 kept, ID 22 vs 54/55, CLS-11 unconfirmed")


def test_metrics_metadata_and_leakage_warning() -> None:
    import hashlib

    def _sha(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    data = json.loads(METRICS.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    model = data["model"]
    assert model["checkpoint"] == "backend/models/best.pt"
    assert model["sha256"].lower() == _sha(BACKEND / "models" / "best.pt")
    assert model["sha256"].lower() == "0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618"
    assert model["classes"] == 82
    cls = model["classifier"]
    assert cls["checkpoint"] == "backend/models/best_cls257.pt"
    assert cls["sha256"].lower() == _sha(BACKEND / "models" / "best_cls257.pt")
    assert cls["sha256"].lower() == "cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a"
    assert cls["classes"] == 346

    t = data["training"]
    assert t["metadata_verified_against_checkpoint"] is True, t
    assert t["independent_clean_holdout"] is True, t
    assert t["model_name"] == "yolov8s.pt"
    assert t["init_weights"] == "yolov8s.pt"
    assert t["epochs"] == 80 and t["best_epoch"] == 75
    assert t["imgsz"] == 640 and t["batch"] == 8
    assert t["fliplr"] == 0.0 and t["flipud"] == 0.0 and t["erasing"] == 0.0
    assert t["mosaic"] == 0.85 and t["close_mosaic"] == 12
    assert t["data"] == "preprocessing_output/clean_det_v3/data.yaml"
    assert "args.yaml" in t["source"]
    ct = data["classifier_training"]
    assert ct["data"] == "preprocessing_output/qcvn257_cls_v9"
    assert ct["epochs"] == 18 and ct["imgsz"] == 224 and ct["batch"] == 32
    assert ct["scale"] == 0.1 and ct["auto_augment"] is None
    assert ct["fliplr"] == 0.0
    assert ct["val_top1"] == 0.9678 and ct["val_real_top1"] == 0.9722

    ev = data["evaluation"]
    assert ev["dataset"] == "clean_det_v3/test" and ev["split"] == "test"
    assert ev["images"] == 1560 and ev["labels"] == 1560
    assert ev["gt_boxes"] == 2871 and ev["sign_only_gt_boxes"] == 2753
    assert ev["classes_with_gt"] == 82 and ev["total_classes"] == 82
    assert ev["imgsz"] == 640
    assert ev["precision"] == 0.9560 and ev["recall"] == 0.9261
    assert ev["map50"] == 0.9587 and ev["map50_95"] == 0.8157
    raw = ev["raw_82_class"]
    assert raw["precision"] == 0.9327 and raw["recall"] == 0.9035
    assert raw["map50"] == 0.9353 and raw["map50_95"] == 0.7958
    e2e = ev["end_to_end_pipeline"]
    assert e2e["tp"] == 2434 and e2e["gt"] == 2753 and e2e["wrong"] == 63
    assert e2e["missed"] == 256 and e2e["spurious"] == 99
    assert e2e["precision"] == 0.9376 and e2e["e2e_recall"] == 0.8841
    assert e2e["verified_tp"] == 1723 and e2e["verified_det"] == 1777
    assert e2e["verified_precision"] == 0.9696 and e2e["mean_ms_per_image"] == 344.7
    assert e2e["strictly_unseen_e2e_recall"] == 0.8690
    warn = ev["independence_warning"]
    assert warn["independent_clean_holdout"] is True
    assert warn["sha256_overlap_train_test"] == 0
    assert warn["content_dhash_le6_overlap_train_test"] == 0
    assert "clean_det_v3/test" in warn["message"]
    arch = data["archive_c0_serving"]
    assert arch["best_pt"]["sha256"] == "a57ea692a4530a3047d85413e9339b30dc826e19e5becbdefcb9d7d9fcae94ec"
    assert arch["best_cls257_pt"]["sha256"] == "09b5bd8dd87353a602eb0f272f61440257e3f418a687e8b8e2993544343c90e6"
    assert arch["metrics_json"]["sha256"] == "3ea4b03b7596ff4549498958b8632f5966f2c184123356538b8bbdfb0b443728"
    print("  [OK] metrics C2 SHA256 + training/classifier metadata + clean_det_v3/test + archive C0 metadata")


def test_classifier_train_script_defaults_and_stats() -> None:
    args = train_cls.build_parser().parse_args([])
    assert args.epochs == 16, args
    assert args.fraction == 1.0, args
    assert args.scale == 0.1, args
    assert args.auto_augment is None, args
    src = Path(train_cls.__file__).read_text(encoding="utf-8")
    assert "fliplr=0.0" in src and "flipud=0.0" in src and "erasing=0.0" in src
    assert "qcvn257_cls_metrics_v6_repro.json" not in src
    assert "_metrics.json" in src and "init_weights_sha256" in src
    assert "ultralytics_version" in src and "torch_version" in src
    assert "dataset_stats" in src

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tr = root / "train"
        va = root / "val"
        for rel in (
            "P.102/P.102_r000.jpg", "P.102/P.102_d000.jpg", "P.102/P.102_s000.jpg",
            "background/bg_00000.jpg",
        ):
            p = tr / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        (va / "P.102").mkdir(parents=True)
        (va / "P.102" / "P.102_s000.jpg").write_bytes(b"x")
        stats = train_cls.dataset_stats(root)
        assert stats["train"]["real"] == 1
        assert stats["train"]["degraded"] == 1
        assert stats["train"]["real_total"] == 2
        assert stats["train"]["synthetic"] == 1
        assert stats["train"]["background"] == 1
        assert stats["train"]["total"] == 4
        assert stats["val"]["synthetic"] == 1
    print("  [OK] train_qcvn257 defaults auto_augment=None/scale=0.1/fraction=1.0/epochs=16; per-run metrics + stats")


def test_detector_train_script_init_weights_safety() -> None:
    args = train_det.build_parser().parse_args([])
    assert args.init_weights == "yolov8s.pt", args
    raw, path, inherits, warning = train_det._resolve_init_weights("yolov8s.pt")
    assert raw == "yolov8s.pt" and path is None and inherits is False and warning == ""
    raw2, path2, inherits2, warning2 = train_det._resolve_init_weights("best.pt")
    assert inherits2 is True and warning2 and "overlap" in warning2.lower(), (raw2, path2, warning2)
    src = Path(train_det.__file__).read_text(encoding="utf-8")
    assert "--init-weights" in src
    assert "fliplr=0.0" in src and "flipud=0.0" in src and "erasing=0.0" in src
    assert "copy2(" not in src and "copyfile(" not in src
    assert "backend/models/best.pt" in src  # only referenced as warning target, never deployed
    print("  [OK] train_official82 defaults to yolov8s.pt, warns on best.pt overlap, no backend overwrite")


def test_build_script_safety_min_side_and_duplicate_convention() -> None:
    args = builder.build_parser().parse_args([])
    assert args.min_crop_side == 8
    assert args.allow_overwrite is False
    assert args.out_dir is None
    default_out = builder.resolve_output_dir(None, False)
    assert "_next" in default_out.name, default_out
    # Existing real data dir must be refused unless --allow-overwrite is explicit.
    with tempfile.TemporaryDirectory() as tmp:
        existing = Path(tmp) / "existing"
        existing.mkdir()
        try:
            builder.resolve_output_dir(str(existing), False)
        except SystemExit:
            pass
        else:
            raise AssertionError("existing output dir must be refused without --allow-overwrite")
        assert existing.exists()
        removed = builder.resolve_output_dir(str(existing), True)
        assert removed == existing and not existing.exists()
    src = Path(builder.__file__).read_text(encoding="utf-8")
    assert "shutil.rmtree(out)" in src
    assert "--allow-overwrite" in src and "--min-crop-side" in src

    # I.452*/I.463a* duplicate templates are split disjointly in next build plan.
    plan = builder.build_class_plan(
        codes=("P.122", "R.122", "P.123c", "P.137", "I.452", "I.463a"),
    )
    assert plan["aliases"] == {"R.122": "P.122", "P.123c": "P.137"}, plan["aliases"]
    assert "R.122" not in plan["active_codes"] and "P.123c" not in plan["active_codes"]
    assert plan["duplicate_hash_count"] == 8, plan["duplicate_hash_count"]
    seen: dict[str, str] = {}
    for code, variants in plan["variants"].items():
        for variant in variants:
            h = builder._variant_hash(variant)
            assert h not in seen, (code, seen.get(h))
            seen[h] = code
    assert plan["variants"]["I.452"] and plan["variants"]["I.463a"]
    assert plan["planned_variant_counts"]["I.452"] == 4
    assert plan["planned_variant_counts"]["I.463a"] == 4

    # --min-crop-side default 8 keeps 8 px boxes previously rejected by <12 px.
    img = np.full((32, 32, 3), 200, np.uint8)
    kept = builder._crop_from_box(img, [0.5, 0.5, 0.25, 0.25], pad_ratio=0.0)
    assert kept is not None, "8x8 crop should be kept with default min_side=8"
    too_small = builder._crop_from_box(
        img, [0.5, 0.5, 0.15, 0.15], pad_ratio=0.0
    )
    assert too_small is None, "sub-8 px crop should be rejected"
    print("  [OK] build script refuses overwrite by default, min_crop_side=8, duplicate templates deduped")


def run_all() -> int:
    print("[ROOT CAUSE METADATA/CONFIG TESTS]")
    tests = [
        test_all_82_mapping_and_conflicts,
        test_metrics_metadata_and_leakage_warning,
        test_classifier_train_script_defaults_and_stats,
        test_detector_train_script_init_weights_safety,
        test_build_script_safety_min_side_and_duplicate_convention,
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
        print(f"[SUMMARY] {failed}/{len(tests)} metadata/config checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} metadata/config checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
