"""Fix 04 tests: ID 54/55 vs ID 22 separation + leak-free clean split builder.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_fix_04_mapping_and_clean_split.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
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
from scripts._impl import build_clean_holdout_split as splitter  # noqa: E402
from scripts._impl import eval_upload_pipeline_ablation as ablation  # noqa: E402
from scripts._impl.eval_sign_only import gt_for as sign_only_gt_for  # noqa: E402

DATA_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
NAMES = [str(n) for n in yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))["names"]]


def _make_pattern(seed: int, size: int = 72) -> np.ndarray:
    """Create a high-contrast block pattern with a stable, varied dHash."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(8, 9), dtype=np.uint8)
    cells = np.kron(bits * 255, np.ones((size // 8, size // 8), dtype=np.uint8))
    cells = cells[:size, :size]
    # Add a slight colour tint per seed while preserving the grayscale blocks.
    tint = rng.integers(0, 120, size=(size, size, 3), dtype=np.uint8)
    gray = cells[:, :, None]
    return np.clip(0.75 * gray + 0.25 * tint, 0, 255).astype(np.uint8)


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    assert ok, path
    path.write_bytes(buf.tobytes())


def _write_label(path: Path, boxes: list[tuple[int, float, float, float, float]] | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(boxes, str):
        path.write_text(boxes, encoding="utf-8")
        return
    path.write_text(
        "\n".join(
            f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            for cid, cx, cy, w, h in boxes
        ) + "\n",
        encoding="utf-8",
    )


def test_runtime_id54_55_separate_from_id22() -> None:
    m22 = resolve_class(NAMES[22], 22)
    assert m22["code"] == "W.209", m22
    assert not m22.get("non_sign"), m22
    assert m22["model_class_id"] == 22 and m22["verified"] is True, m22
    assert resolve_yolo_label(NAMES[22])["code"] == "W.209"

    for cid, code, label in ((54, "CLS-54", "Đèn xanh"), (55, "CLS-55", "Đèn đỏ")):
        meta = resolve_class(NAMES[cid], cid)
        assert NAMES[cid] == label
        assert meta["non_sign"] is True and meta.get("non_sign") is True, meta
        assert meta["model_class_id"] == cid, meta
        assert meta["code"] == code and meta["code"] != m22["code"], meta
        assert meta.get("template_code") == "", meta
        assert meta["verified"] is False and meta["mapped"] is False, meta
        direct = resolve_yolo_label(label)
        assert direct is not None and direct.get("non_sign") is True, direct
        assert direct["code"] == code and direct.get("template_code") == "", direct
        by_code = resolve_yolo_label(code)
        assert by_code is not None and by_code.get("non_sign") is True, by_code
    print("  [OK] runtime ID 54/55 non_sign + model_class_id separated from ID 22 W.209")


def test_sign_only_tables_use_model_class_id_not_w209_string() -> None:
    # Deliberately give BOTH the light GT (ID 54/55) and the real W.209
    # warning-sign GT (ID 22) the legacy code string "W.209".  The sign-only
    # table must drop only IDs 54/55 by model_class_id, retaining ID 22.
    gt = {
        "boxes": [
            [10.0, 10.0, 50.0, 50.0],   # ID 22 real W.209 sign
            [60.0, 10.0, 100.0, 50.0],  # ID 54 green light (ignored)
            [110.0, 10.0, 150.0, 50.0], # ID 55 red light (ignored)
        ],
        "codes": ["W.209", "W.209", "W.209"],
        "ids": [22, 54, 55],
        "sizes": [40.0, 40.0, 40.0],
        "size_px": [200, 100],
    }
    detections = [
        {"code": "W.209", "bbox_px": [10.0, 10.0, 50.0, 50.0], "verified": True, "needs_review": False},
        {"code": "W.209", "bbox_px": [60.0, 10.0, 100.0, 50.0], "verified": True, "needs_review": False},
        {"code": "W.209", "bbox_px": [110.0, 10.0, 150.0, 50.0], "verified": True, "needs_review": False},
        {"code": "P.102", "bbox_px": [160.0, 10.0, 195.0, 50.0], "verified": True, "needs_review": False},
    ]
    final = ablation._evaluate_final(gt, detections)
    assert final["gt"] == 3 and final["tp"] == 3 and final["spurious"] == 1, final
    sign_row = ablation._evaluate_sign_only_row(gt, detections, final)
    assert sign_row["available"] is True, sign_row
    summary = sign_row["summary"]
    assert summary["gt"] == 1 and summary["tp"] == 1, summary
    assert summary["ignored_gt_boxes"] == 2 and summary["ignored_detections"] == 2, summary
    assert summary["spurious"] == 1 and summary["missed"] == 0, summary
    assert sign_row["verified"]["gt"] == 1 and sign_row["verified"]["tp"] == 1, sign_row

    # Missing gt_ids must yield an explicit warning, not a silent W.209 filter.
    no_ids = {k: v for k, v in gt.items() if k != "ids"}
    no_ids["image"] = "missing_ids.jpg"
    missing_row = ablation._evaluate_sign_only_row(no_ids, detections, final)
    assert missing_row["available"] is False, missing_row
    assert "gt_ids" in missing_row.get("warning", ""), missing_row
    agg_summary, _agg_verified, agg_meta = ablation._aggregate_sign_only_rows(
        [{"image": "missing_ids.jpg", "sign_only": missing_row}]
    )
    assert agg_summary["available"] is False and agg_summary["complete"] is False
    assert agg_summary["warnings"] and "gt_ids" in agg_summary["warnings"][0]
    assert agg_meta["missing_gt_ids_images"] == ["missing_ids.jpg"]

    # Sign-only CLI helper: build a tiny real-format eval fixture and run CLI.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        images = root / "train" / "images"
        labels = root / "train" / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        img = np.full((100, 200, 3), 230, np.uint8)
        cv2.rectangle(img, (10, 10), (50, 50), (0, 0, 220), -1)
        cv2.rectangle(img, (60, 10), (100, 50), (0, 200, 0), -1)
        _write_image(images / "sample.jpg", img)
        _write_label(labels / "sample.txt", [
            (22, 30 / 200, 30 / 100, 40 / 200, 40 / 100),
            (54, 80 / 200, 30 / 100, 40 / 200, 40 / 100),
        ])
        # Sanity-check gt_for returns model_class_id 22/54.
        _boxes, _codes, ids, _sizes = sign_only_gt_for(images / "sample.jpg", NAMES)
        assert ids == [22, 54], ids

        data_yaml = root / "data.yaml"
        data_yaml.write_text(yaml.safe_dump({"path": root.as_posix(), "train": "train/images", "names": NAMES}, allow_unicode=True), encoding="utf-8")
        eval_json = root / "eval.json"
        from scripts._impl.fix06_eval_context import build_eval_context
        eval_payload = {
            "dataset": {"yaml": data_yaml.as_posix(), "root": root.as_posix()},
            "split": "train",
            "images": [{
                "image": "sample.jpg",
                # no gt_ids on purpose -> warning expected
                "detections": [
                    {"code": "W.209", "bbox_px": [10, 10, 50, 50], "verified": True, "needs_review": False},
                    {"code": "W.209", "bbox_px": [60, 10, 100, 50], "verified": True, "needs_review": False},
                ],
            }],
            "evaluation_context": build_eval_context(
                data_yaml=data_yaml, params={}, split="train", device=None,
                detector_path=None, classifier_path=None, image_list=["sample.jpg"],
            ),
        }
        eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
        out_json = root / "sign_only.json"
        subprocess.run(
            [sys.executable, str(PROJECT / "scripts" / "_impl" / "eval_sign_only.py"),
             "--eval-json", str(eval_json), "--out-json", str(out_json)],
            check=True, cwd=str(PROJECT), capture_output=True, text=True,
        )
        out = json.loads(out_json.read_text(encoding="utf-8"))
        assert out["all_gt_summary"]["gt"] == 2, out["all_gt_summary"]
        assert out["summary"]["gt"] == 1 and out["summary"]["ignored_gt"] == 1, out["summary"]
        assert out["summary"]["ignored_det"] == 1 and out["summary"]["tp"] == 1, out["summary"]
        assert out["summary"]["spurious"] == 0 and out["summary"]["missed"] == 0, out["summary"]
        assert out["evaluation_tables"]["all_gt"]["gt"] == 2
        assert out["evaluation_tables"]["sign_only"]["gt"] == 1
        assert out["missing_gt_ids_images"] == ["sample.jpg"]
        assert out["warnings"] and "gt_ids" in out["warnings"][0]
    print("  [OK] sign-only drops ID 54/55 by model_class_id after matching; ID 22 kept; gt_ids warning")


def test_clean_split_builder_synthetic_no_leak_and_safe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images = root / "source" / "images"
        labels = root / "source" / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)

        # Build 10 independent scene clusters with varied patterns/classes.
        # Avoid trailing digits in the names so they are not interpreted as a
        # consecutive frame sequence (scene_0001/scene_0002 below tests that).
        bases: list[Path] = []
        for i, tag in enumerate("abcdefghij"):
            p = images / f"base_{tag}.jpg"
            _write_image(p, _make_pattern(100 + i))
            _write_label(labels / f"base_{tag}.txt", [((i % 5), 0.5, 0.5, 0.4, 0.4)])
            bases.append(p)

        # Exact SHA duplicate (same bytes + same label) -> same cluster.
        sha_copy = images / "sha_copy.jpg"
        shutil.copyfile(bases[0], sha_copy)
        _write_label(labels / "sha_copy.txt", [(0, 0.5, 0.5, 0.4, 0.4)])

        # Near duplicate (tiny pixel change, same pattern; dHash distance 0).
        near_img = cv2.imread(str(bases[1]))
        near_img[0, 0] = (near_img[0, 0].astype(int) + 1).clip(0, 255).astype(np.uint8)
        near_img[0, 1] = (near_img[0, 1].astype(int) + 1).clip(0, 255).astype(np.uint8)
        near_path = images / "near_dup.jpg"
        _write_image(near_path, near_img)
        _write_label(labels / "near_dup.txt", [((1 % 5), 0.5, 0.5, 0.4, 0.4)])
        near_hash = splitter.analyze_image_hashes(near_path)
        base1_hash = splitter.analyze_image_hashes(bases[1])
        assert near_hash and base1_hash
        assert (near_hash["dhash_original"] ^ base1_hash["dhash_original"]).bit_count() <= 6
        assert (near_hash["dhash_reduced8"] ^ base1_hash["dhash_reduced8"]).bit_count() <= 6

        # Consecutive same-prefix frame sequence with different pixels -> same cluster.
        _write_image(images / "scene_0001.jpg", _make_pattern(301))
        _write_label(labels / "scene_0001.txt", [(3, 0.5, 0.5, 0.4, 0.4)])
        _write_image(images / "scene_0002.jpg", _make_pattern(302))
        _write_label(labels / "scene_0002.txt", [(4, 0.5, 0.5, 0.4, 0.4)])

        # Invalid 6-field label file -> pending exclusion by default.
        _write_image(images / "bad_6fields.jpg", _make_pattern(401))
        _write_label(labels / "bad_6fields.txt", "0 0.5 0.5 0.4 0.4\n1 0 0.5 0.5 0.4 0.4\n")
        # Conflicting-label exact SHA duplicate group -> pending exclusion by default.
        _write_image(images / "conflict_a.jpg", _make_pattern(501))
        shutil.copyfile(images / "conflict_a.jpg", images / "conflict_b.jpg")
        _write_label(labels / "conflict_a.txt", [(0, 0.5, 0.5, 0.4, 0.4)])
        _write_label(labels / "conflict_b.txt", [(1, 0.45, 0.45, 0.35, 0.35)])

        before_files = {
            str(p.relative_to(root / "source")): (p.stat().st_size, p.read_bytes())
            for p in (root / "source").rglob("*") if p.is_file()
        }

        out_dir = root / "out" / "proposal"
        manifest = splitter.build_clean_split(
            out_dir=out_dir,
            source_specs=[("synthetic", images, labels)],
            dhash_threshold=6,
        )
        summary = manifest["summary"]
        assert summary["source_files"] == 17, summary
        assert summary["excluded_by_reason"].get("invalid_label_pending_review") == 1, summary
        assert summary["excluded_by_reason"].get("duplicate_label_conflict_pending_review") == 2, summary
        assert summary["conflict_duplicate_groups"] == 1, summary
        for split in ("train", "val", "test"):
            assert summary["splits"][split]["images"] > 0, summary["splits"]
        overlap = manifest["overlap_verification"]
        assert overlap["overlap_zero"] is True, overlap
        assert all(v == 0 for v in overlap["sha256_overlap"].values()), overlap["sha256_overlap"]
        assert all(v == 0 for v in overlap["dhash_original_le_threshold_overlap"].values()), overlap
        assert all(v == 0 for v in overlap["dhash_reduced8_le_threshold_overlap"].values()), overlap
        assert overlap["clusters_spanning_splits"] == 0
        assert manifest["splits"]["train"]["per_class"], manifest["splits"]["train"]

        # Verify manifest contains per-image SHA256 and no leak directly from rows.
        all_rows = []
        for split in ("train", "val", "test"):
            rows = manifest["splits"][split]["images_list"]
            all_rows.extend((split, r) for r in rows)
            for r in rows:
                assert len(r["sha256"]) == 64, r
                assert "dhash_original" in r and "dhash_reduced8" in r, r
        for i, (sa, ra) in enumerate(all_rows):
            for sb, rb in all_rows[i + 1:]:
                if sa == sb:
                    continue
                assert ra["sha256"] != rb["sha256"], (sa, sb, ra["path"], rb["path"])
                d_orig = (int(ra["dhash_original"]) ^ int(rb["dhash_original"])).bit_count()
                d_red = (int(ra["dhash_reduced8"]) ^ int(rb["dhash_reduced8"])).bit_count()
                assert d_orig > 6, (sa, sb, d_orig)
                assert d_red > 6, (sa, sb, d_red)

        # Exact duplicate, near duplicate, and frame sequence stay in one cluster.
        row_by_name = {Path(r["path"]).name: r for _, r in all_rows}
        assert row_by_name[bases[0].name]["cluster_id"] == row_by_name["sha_copy.jpg"]["cluster_id"]
        assert row_by_name[bases[0].name]["sha256"] == row_by_name["sha_copy.jpg"]["sha256"]
        assert row_by_name[bases[1].name]["cluster_id"] == row_by_name[near_path.name]["cluster_id"]
        assert row_by_name["scene_0001.jpg"]["cluster_id"] == row_by_name["scene_0002.jpg"]["cluster_id"]
        assert "bad_6fields.jpg" not in row_by_name
        assert "conflict_a.jpg" not in row_by_name and "conflict_b.jpg" not in row_by_name
        excluded_paths = {Path(x["path"]).name for x in manifest["excluded_cases"]}
        assert {"bad_6fields.jpg", "conflict_a.jpg", "conflict_b.jpg"} <= excluded_paths

        # Output is list/manifest only (never copies images) and source untouched.
        out_files = [p for p in out_dir.rglob("*") if p.is_file()]
        assert all(p.suffix.lower() in {".json", ".txt"} for p in out_files), out_files
        after_files = {
            str(p.relative_to(root / "source")): (p.stat().st_size, p.read_bytes())
            for p in (root / "source").rglob("*") if p.is_file()
        }
        assert after_files == before_files, "source files must never change"

        # Refuse to write into/equal/ancestor of source dirs.
        for unsafe in (images, root / "source", root):
            refused = False
            try:
                splitter.build_clean_split(
                    out_dir=unsafe,
                    source_specs=[("synthetic", images, labels)],
                )
            except SystemExit:
                refused = True
            assert refused, f"unsafe out_dir was accepted: {unsafe}"
        assert after_files == {
            str(p.relative_to(root / "source")): (p.stat().st_size, p.read_bytes())
            for p in (root / "source").rglob("*") if p.is_file()
        }

        # Existing non-empty out dir is refused without explicit allow_overwrite.
        refused = False
        try:
            splitter.build_clean_split(
                out_dir=out_dir,
                source_specs=[("synthetic", images, labels)],
            )
        except SystemExit:
            refused = True
        assert refused, "non-empty out_dir must be refused by default"

        # Review decisions file can resolve invalid label + conflict group.
        decisions_path = root / "decisions.json"
        conflict_id = manifest["conflict_groups"][0]["id"]
        decisions_path.write_text(json.dumps({
            "items": [
                {
                    "id": "label_bad_6fields",
                    "decision": "include_with_corrected_label",
                    "corrected_label": ["0 0.5 0.5 0.4 0.4"],
                },
                {
                    "id": conflict_id,
                    "decision": "keep_representative",
                    "keep_path": str(images.resolve() / "conflict_a.jpg"),
                },
            ]
        }, ensure_ascii=False), encoding="utf-8")
        out_dir2 = root / "out" / "proposal_approved"
        manifest2 = splitter.build_clean_split(
            out_dir=out_dir2,
            source_specs=[("synthetic", images, labels)],
            review_decisions_path=decisions_path,
            dhash_threshold=6,
        )
        assert manifest2["overlap_verification"]["overlap_zero"] is True
        names2 = {
            Path(r["path"]).name
            for split in ("train", "val", "test")
            for r in manifest2["splits"][split]["images_list"]
        }
        assert "bad_6fields.jpg" in names2
        assert "conflict_a.jpg" in names2 and "conflict_b.jpg" not in names2
        assert manifest2["review_decisions"]["applied"], manifest2["review_decisions"]
    print("  [OK] clean split builder: SHA/dHash zero leak, invalid label + conflict skipped, source untouched")


def run_all() -> int:
    print("[FIX 04 MAPPING & CLEAN SPLIT TESTS]")
    tests = [
        test_runtime_id54_55_separate_from_id22,
        test_sign_only_tables_use_model_class_id_not_w209_string,
        test_clean_split_builder_synthetic_no_leak_and_safe,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 04 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 04 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
