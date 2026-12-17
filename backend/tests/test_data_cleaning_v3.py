"""Unit tests for VN-TSR data cleaning v3 (CPU, synthetic fixtures).

Covers:
  * generic letterbox detection (640x640 letterbox, no hardcoded bars, real
    night photo not cropped),
  * strict label parser (6-field malformed line, NaN/Inf, class range, bounds),
  * box coordinate remap + reverse projection error <= 1 px,
  * duplicate SHA256 differing-label group classification (review workbench),
  * clean_det_v3 builder fixture: ID 54/55 and <6 px boxes dropped on TRAIN only,
    kept+flagged on VAL/TEST, 82-class schema unchanged, source untouched,
  * background selection excludes name / SHA256 / dHash<=6 leaks,
  * validate_dataset_v3 gate passes a clean fixture and fails an injected
    internal duplicate box.

Run:
    .venv\\Scripts\\python.exe backend/tests/test_data_cleaning_v3.py
"""

from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
import shutil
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

from scripts._impl import build_clean_det_v3 as builder  # noqa: E402
from scripts._impl import build_review_workbench_v3 as wb  # noqa: E402
from scripts._impl import data_cleaning_common as common  # noqa: E402
from scripts._impl import validate_dataset_v3 as validator  # noqa: E402
from scripts._impl import validate_cls_v9 as cls_validator  # noqa: E402

NAMES = [str(n) for n in yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]]


def _pattern(seed: int, w: int = 640, h: int = 640) -> np.ndarray:
    """High-contrast deterministic block texture with a varied dHash."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(8, 9), dtype=np.uint8)
    base = cv2.resize(bits * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    tint = rng.integers(0, 160, size=(h, w, 3), dtype=np.uint8)
    return np.clip(0.75 * base[:, :, None] + 0.25 * tint, 0, 255).astype(np.uint8)


def _write_image(path: Path, image: np.ndarray, ext: str = ".png") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, image)
    assert ok, path
    path.write_bytes(buf.tobytes())


def _write_label(path: Path, boxes: list[tuple[int, float, float, float, float]] | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(boxes, str):
        path.write_text(boxes, encoding="utf-8")
        return
    path.write_text(
        "\n".join(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes)
        + ("\n" if boxes else ""),
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_letterbox_geometry_and_night_photo() -> None:
    img = _pattern(1, 640, 640)
    img[:140, :] = 0
    img[500:, :] = 0
    lb = common.detect_letterbox_content(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert lb["has_letterbox"] is True, lb
    assert lb["bars"] == {"top": 140, "bottom": 140, "left": 0, "right": 0}, lb
    assert lb["content_bbox"] == [0, 140, 640, 360], lb

    # Generic geometry: 480x480 with 60 px bars (not hardcoded 140).
    img2 = _pattern(2, 480, 480)
    img2[:60, :] = 0
    img2[420:, :] = 0
    lb2 = common.detect_letterbox_content(img2)
    assert lb2["has_letterbox"] and lb2["bars"]["top"] == 60 and lb2["bars"]["bottom"] == 60, lb2

    # Real night photo: textured dark scene with noise/lights, no solid bars.
    rng = np.random.default_rng(7)
    night = rng.integers(18, 70, size=(480, 640, 3), dtype=np.uint8)
    night[220:260, 300:340] = 240
    lbn = common.detect_letterbox_content(night)
    assert lbn["has_letterbox"] is False, lbn
    assert lbn["content_bbox"] == [0, 0, 640, 480], lbn
    print("  [OK] letterbox 640x640 detected geometrically; 480x480/60px detected; night photo preserved")


def test_box_remap_error_le_1px_and_no_loss() -> None:
    content_bbox = [0, 140, 640, 360]  # [x, y, cw, ch]
    # Box fully inside content.
    box = {"class_id": 23, "cx": 0.5, "cy": 0.5, "w": 0.15, "h": 0.09}
    nb, info = common.remap_box_to_content(box, 640, 640, content_bbox)
    assert not info["lost"], info
    err = common.inverse_box_error_px(box, nb, 640, 640, content_bbox)
    assert err <= 1.0, err
    # Box touching the content boundary exactly (y1 = 140 -> content y=0).
    touch = {"class_id": 1, "cx": 0.5, "cy": 140.0 / 640.0 + 0.05, "w": 0.2, "h": 0.10}
    nb2, info2 = common.remap_box_to_content(touch, 640, 640, content_bbox)
    assert not info2["lost"] and not info2["clipped"], info2
    assert common.inverse_box_error_px(touch, nb2, 640, 640, content_bbox) <= 1.0
    # Box protruding 3 px into the black bar: safely clipped, no loss, <=1 px
    # relative to the content-clipped target.
    protrude = {"class_id": 2, "cx": 0.98, "cy": 0.5, "w": 0.10, "h": 0.08}
    nb3, info3 = common.remap_box_to_content(protrude, 640, 640, content_bbox)
    assert info3["clipped"] and not info3["lost"], info3
    assert common.inverse_box_error_px(protrude, nb3, 640, 640, content_bbox) <= 1.0
    # Box entirely in the black bar would be lost -> must be detected.
    bar_box = {"class_id": 2, "cx": 0.5, "cy": 70.0 / 640.0, "w": 0.1, "h": 0.05}
    _nb4, info4 = common.remap_box_to_content(bar_box, 640, 640, content_bbox)
    assert info4["lost"] is True, info4
    print("  [OK] box remap reverse projection <= 1.0 px; clip safe; loss detected")


def test_label_parser_six_fields_and_limits() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad6 = root / "bad6.txt"
        bad6.write_text("0 0.5 0.5 0.2 0.2\n1 0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        boxes, errors = common.parse_label_file_strict(bad6)
        assert len(boxes) == 1 and errors and errors[0]["reason"] == "expected_5_fields", errors
        nan = root / "nan.txt"
        nan.write_text("0 0.5 nan 0.2 0.2\n", encoding="utf-8")
        _b, errs = common.parse_label_file_strict(nan)
        assert any(e["reason"] == "non_finite" for e in errs), errs
        cls = root / "cls.txt"
        cls.write_text("82 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        _b, errs = common.parse_label_file_strict(cls)
        assert any(e["reason"] == "class_out_of_range" for e in errs), errs
        oob = root / "oob.txt"
        oob.write_text("0 0.99 0.5 0.2 0.1\n", encoding="utf-8")
        _b, errs = common.parse_label_file_strict(oob)
        assert any(e["reason"] == "box_outside_image" for e in errs), errs
        ok = root / "ok.txt"
        ok.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        boxes, errs = common.parse_label_file_strict(ok)
        assert not errs and len(boxes) == 1
    print("  [OK] strict parser: 6 fields / NaN / class range / bounds error detected")


def test_sha_conflict_group_classification() -> None:
    class_group = {
        "labels": {
            r"C:\dummy\a.jpg": "63 0.5 0.5 0.2 0.2\n54 0.2 0.2 0.1 0.1\n",
            r"C:\dummy\b.jpg": "55 0.5 0.5 0.2 0.2\n54 0.2 0.2 0.1 0.1\n",
        }
    }
    cls1 = wb._classify_conflict_group(class_group, NAMES)
    assert cls1["classification"] == "true_class_conflict_same_position", cls1
    subset_group = {
        "labels": {
            r"C:\dummy\a.jpg": "23 0.5 0.5 0.2 0.2\n",
            r"C:\dummy\b.jpg": "23 0.5 0.5 0.2 0.2\n55 0.1 0.1 0.02 0.02\n",
        }
    }
    cls2 = wb._classify_conflict_group(subset_group, NAMES)
    assert cls2["classification"] == "subset_missing_or_extra_one_small_box", cls2
    # Suggestions never contain an auto-applied decision field.
    assert "decision" not in cls1 and "decision" not in cls2
    print("  [OK] duplicate SHA differing labels: true class conflict + subset classification")


def _letterbox_fixture(seed: int, cid: int = 23) -> np.ndarray:
    img = _pattern(seed, 640, 640)
    img[:140, :] = 0
    img[500:, :] = 0
    return img


def _manifest_row(path: Path, label_path: Path, source: str, boxes: list[list[float]], split: str) -> dict:
    info = common.analyze_image_hashes_v3(path)
    assert info is not None
    sha = _sha(path)
    return {
        "image": path.name,
        "path": str(path),
        "label_path": str(label_path),
        "source": source,
        "sha256": sha,
        "dhash_original": int(info["dhash_original"]),
        "dhash_reduced8": int(info["dhash_reduced8"]),
        "content_dhash_original": int(info["content_dhash_original"]),
        "content_dhash_reduced8": int(info["content_dhash_reduced8"]),
        "content_bbox": info["content_bbox"],
        "has_letterbox": bool(info["letterbox"]["has_letterbox"]),
        "image_size": [info["width"], info["height"]],
        "cluster_id": f"c_{split}_{path.stem}",
        "box_count": len(boxes),
        "classes": sorted({int(b[0]) for b in boxes}),
        "boxes": boxes,
    }


def test_builder_fixture_id54_tiny_letterbox_schema_preserved() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "source"
        for split in ("train", "val", "test"):
            (src / split / "images").mkdir(parents=True)
            (src / split / "labels").mkdir(parents=True)

        # train: letterboxed 640x640 with ID54 + tiny ID0 + valid ID23.
        tr_img = src / "train" / "images" / "tr_letterbox.png"
        tr_lbl = src / "train" / "labels" / "tr_letterbox.txt"
        _write_image(tr_img, _letterbox_fixture(11))
        tr_boxes = [
            [23, 0.5, 0.5, 0.15625, 0.09375],       # inside content, >6 px -> kept
            [54, 0.3, 0.5, 0.03125, 0.03125],       # traffic light -> dropped train
            [0, 0.7, 0.5, 0.00625, 0.011111],       # 4 px short side -> dropped train
        ]
        _write_label(tr_lbl, [tuple(b) for b in tr_boxes])

        # val: letterboxed 640x640 with ID54 + tiny ID0 + valid ID23 -> all kept+flagged.
        va_img = src / "val" / "images" / "va_letterbox.png"
        va_lbl = src / "val" / "labels" / "va_letterbox.txt"
        _write_image(va_img, _letterbox_fixture(12))
        va_boxes = [
            [23, 0.5, 0.5, 0.15625, 0.09375],
            [54, 0.3, 0.5, 0.03125, 0.03125],
            [0, 0.7, 0.5, 0.00625, 0.011111],
        ]
        _write_label(va_lbl, [tuple(b) for b in va_boxes])

        # test: real night-like photo (no bars) -> bytes preserved 1:1.
        rng = np.random.default_rng(99)
        night = rng.integers(18, 90, size=(480, 640, 3), dtype=np.uint8)
        night[180:260, 260:380] = 230
        te_img = src / "test" / "images" / "te_night.png"
        te_lbl = src / "test" / "labels" / "te_night.txt"
        _write_image(te_img, night)
        te_boxes = [[1, 0.5, 460.0 / 960.0, 0.18, 0.17]]
        _write_label(te_lbl, [tuple(b) for b in te_boxes])

        manifest = {
            "config": {"content_dhash_enabled": True, "active_hash_keys": ["content_dhash_original", "content_dhash_reduced8"]},
            "excluded_cases": [
                {"path": str(src / "train" / "images" / "8380.png"), "reason": "invalid_label_pending_review", "errors": [{"reason": "expected_5_fields"}]},
                {"path": str(src / "train" / "images" / "dup.png"), "reason": "duplicate_label_conflict_pending_review", "sha256": "a" * 64},
            ],
            "conflict_groups": [{"id": "dup_" + "a" * 16, "sha256": "a" * 64, "images": ["x", "y"], "decision": "pending"}],
            "splits": {
                "train": {"images_list": [_manifest_row(tr_img, tr_lbl, "external_train/train", tr_boxes, "train")]},
                "val": {"images_list": [_manifest_row(va_img, va_lbl, "official82/val", va_boxes, "val")]},
                "test": {"images_list": [_manifest_row(te_img, te_lbl, "official82/test", te_boxes, "test")]},
            },
        }
        mf_path = root / "clean_split_manifest.json"
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}

        out = root / "clean_det_v3"
        rep = root / "report"
        result = builder.build_clean_det_v3(
            manifest_path=mf_path,
            out_dir=out,
            report_dir=rep,
            min_box_px=6.0,
            drop_non_sign_ids=(54, 55),
            add_backgrounds=False,
            allow_overwrite=True,
        )
        # Source bytes untouched.
        after = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
        assert before == after, "source fixture files modified"

        # 82-class schema/order unchanged.
        y = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        assert y["nc"] == 82 and list(y["names"]) == NAMES

        # Remap verification <=1 px, 0 lost, 0 out of bounds.
        rv = result["remap_verification"]
        assert rv["all_boxes_inverse_error_le_1px"] is True and rv["boxes_lost"] == 0, rv
        assert rv["max_inverse_error_px_vs_content_clipped_box"] <= 1.0, rv

        # Train letterboxed image cropped to content 640x360, only ID23 kept.
        tr_png = list((out / "train" / "images").glob("tr_letterbox*.png"))
        assert len(tr_png) == 1, list((out / "train" / "images").iterdir())
        im = cv2.imread(str(tr_png[0]))
        assert im is not None and im.shape[:2] == (360, 640), None if im is None else im.shape
        tr_out_boxes, tr_errs = common.parse_label_file_strict(out / "train" / "labels" / f"{tr_png[0].stem}.txt")
        assert not tr_errs and [b["class_id"] for b in tr_out_boxes] == [23], tr_out_boxes

        # Val labels preserved (not deleted) with flags logged in manifest.
        va_boxes_out, va_errs = common.parse_label_file_strict(out / "val" / "labels" / "va_letterbox.txt")
        assert not va_errs and sorted(b["class_id"] for b in va_boxes_out) == [0, 23, 54], va_boxes_out
        va_rec = result["images"]["val"][0]
        assert len(va_rec["flagged_non_sign_val_test"]) == 1 and len(va_rec["flagged_tiny_val_test"]) == 1, va_rec
        assert result["split_stats"]["train"]["boxes_dropped_non_sign_train"] == 1
        assert result["split_stats"]["train"]["boxes_dropped_tiny_train"] == 1
        assert result["non_sign_id54_55_analysis"]["per_split"]["val"]["kept_flagged_val_test"] == 1

        # Night image preserved byte-for-byte and not cropped.
        assert _sha(out / "test" / "images" / te_img.name) == _sha(te_img)
        te_out_boxes, te_errs = common.parse_label_file_strict(out / "test" / "labels" / te_lbl.name)
        assert not te_errs and len(te_out_boxes) == 1 and te_out_boxes[0]["class_id"] == 1
        # Invalid label + conflict group are excluded by default and recorded.
        assert result["invalid_label_and_sha_conflicts"]["invalid_label_case_count"] == 1
        assert result["invalid_label_and_sha_conflicts"]["sha_conflict_groups_count"] == 1
        print("  [OK] builder fixture: letterbox crop+remap<=1px, ID54/55+tiny drop train only, val/test flagged, 82-class schema, night preserved")


def _clean_street_texture(seed: int = 5, w: int = 640, h: int = 360) -> np.ndarray:
    """Low-saturation detailed texture (road/tree-like) passing quality/color filters."""
    rng = np.random.default_rng(seed)
    gray = rng.integers(28, 214, size=(h, w), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _hsv_color(h: int, s: int, v: int) -> tuple[int, int, int]:
    px = np.uint8([[[h, s, v]]])
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def test_assign_clusters_per_class_stratification_fixture() -> None:
    from scripts._impl import build_clean_holdout_split as splitter

    # 8 classes with 20 clusters each + one frequent class with 40 clusters.
    cluster_sets: list[list[int]] = []
    records: list[dict] = []
    for cid in range(8):
        for k in range(20):
            idx = len(records)
            records.append({"path": f"img_c{cid}_{k:03d}.jpg", "boxes": [{"class_id": cid, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]})
            cluster_sets.append([idx])
    for k in range(40):
        idx = len(records)
        records.append({"path": f"img_c99_{k:03d}.jpg", "boxes": [{"class_id": 99, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]})
        cluster_sets.append([idx])
    # Add a couple of multi-label clusters to exercise multi-class deficit logic.
    for k in range(4):
        idx = len(records)
        records.append({"path": f"img_multi_{k:03d}.jpg", "boxes": [
            {"class_id": 0, "cx": 0.3, "cy": 0.5, "w": 0.1, "h": 0.1},
            {"class_id": 1, "cx": 0.7, "cy": 0.5, "w": 0.1, "h": 0.1},
        ]})
        cluster_sets.append([idx])
    assigned = splitter._assign_clusters(cluster_sets, records, 0.15, 0.15)
    total_clusters_by_class: dict[int, int] = {}
    all_classes = set(c for _ci, recs in enumerate(records) for c in [b["class_id"] for b in recs["boxes"]])
    for cid in all_classes:
        total_clusters_by_class[cid] = sum(
            1 for ids in cluster_sets if any(b["class_id"] == cid for i in ids for b in records[i]["boxes"])
        )
    cls_clusters = {s: Counter() for s in ("train", "val", "test")}
    cls_boxes = {s: Counter() for s in ("train", "val", "test")}
    for s in ("train", "val", "test"):
        for ids in assigned[s]:
            for i in ids:
                for b in records[i]["boxes"]:
                    cls_boxes[s][b["class_id"]] += 1
                for cid in {b["class_id"] for b in records[i]["boxes"]}:
                    cls_clusters[s][cid] += 1
    for cid in all_classes:
        total = total_clusters_by_class[cid]
        if total >= 10:
            assert cls_clusters["val"][cid] >= 2, (cid, cls_clusters)
            assert cls_clusters["test"][cid] >= 2, (cid, cls_clusters)
        if total >= 30:
            assert cls_clusters["val"][cid] >= 4, (cid, cls_clusters)
            assert cls_clusters["test"][cid] >= 4, (cid, cls_clusters)
        assert cls_boxes["val"][cid] <= cls_boxes["train"][cid], (cid, cls_boxes)
        assert cls_boxes["test"][cid] <= cls_boxes["train"][cid], (cid, cls_boxes)
    # Every cluster appears exactly once across splits.
    seen = [tuple(sorted(ids)) for s in ("train", "val", "test") for ids in assigned[s]]
    assert sorted(seen) == sorted(tuple(sorted(ids)) for ids in cluster_sets)
    print("  [OK] _assign_clusters per-class stratification: >=10 clusters -> val/test>=2, >=30 -> >=4, no reversal")


def test_background_extract_only_train_and_gt_margin_filter() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "clean_det_v3"
        rep = root / "report"
        (out / "train" / "images").mkdir(parents=True)
        (out / "train" / "labels").mkdir(parents=True)
        (out / "val" / "images").mkdir(parents=True)
        (out / "val" / "labels").mkdir(parents=True)
        rep.mkdir(parents=True)
        parent_img = _clean_street_texture(31, 640, 360)
        parent_path = out / "train" / "images" / "parent_00.png"
        _write_image(parent_path, parent_img)
        # Dummy val image exists but no val/test parent is passed to extractor.
        _write_image(out / "val" / "images" / "val_only.png", _clean_street_texture(32, 320, 240))
        parent_sha = _sha(parent_path)
        gt_boxes = [
            [48.0, 120.0, 68.0, 140.0, 54],   # dropped traffic-light box (tiny) must still block crop
            [560.0, 40.0, 620.0, 100.0, 23],
        ]
        parents = [{
            "output_image": "train/images/parent_00.png",
            "path": str(parent_path),
            "width": 640,
            "height": 360,
            "parent_sha256": parent_sha,
            "parent_output_sha256": parent_sha,
            "parent_cluster_id": "cluster_train_fixture",
            "parent_source_image": "dataset/external_train/dataset/train/images/parent_00.png",
            "source": "external_train/train",
            "gt_boxes_xyxy": gt_boxes,
        }]
        payload = builder._select_backgrounds_from_train(
            out_dir=out,
            report_dir=rep,
            train_parents=parents,
            train_sign_count=12,
            existing_train_bg=0,
            target_ratio=0.075,
            min_total=1,
            max_total=1,
            forbidden_sets={},
            max_workers=2,
            pool_dir=root / "empty_pool",
        )
        assert payload["added_backgrounds"] == 1, payload
        sel = payload["selected"][0]
        assert sel["source"] == "clean_det_v3/train_gt_free_crop", sel
        assert sel["parent_split"] == "train", sel
        assert str(sel["parent_image"]).startswith("train/"), sel
        assert "val/" not in str(sel["parent_image"]) and "test/" not in str(sel["parent_image"]), sel
        x1, y1, x2, y2 = sel["crop_bbox_xyxy"]
        assert min(x2 - x1, y2 - y1) >= 224, sel
        assert 0.65 <= (x2 - x1) / float(y2 - y1) <= 1.6, sel
        for bx1, by1, bx2, by2, _cid in gt_boxes:
            margin = max(16.0, 0.25 * max(bx2 - bx1, by2 - by1))
            ex1, ey1, ex2, ey2 = bx1 - margin, by1 - margin, bx2 + margin, by2 + margin
            assert not (x1 < ex2 and x2 > ex1 and y1 < ey2 and y2 > ey1), (sel["crop_bbox_xyxy"], [ex1, ey1, ex2, ey2])
        # Output file and provenance fields exist.
        out_path = out / sel["output_image"]
        assert out_path.is_file() and (out / sel["output_label"]).read_text(encoding="utf-8") == ""
        for key in ("parent_image", "parent_sha256", "parent_cluster_id", "parent_split",
                    "crop_bbox_xyxy", "width", "height", "gray_std", "laplacian_var",
                    "max_sign_color_blob_px", "sha256", "dhash_original", "dhash_reduced8",
                    "content_dhash_original", "content_dhash_reduced8"):
            assert key in sel, key
        assert Path(payload["verify_sheet"]["path"]).is_file()
        # Tiny ID 54/55 box in 320x240 parent blocks the only full-size crop (expanded margin).
        import random
        small = _clean_street_texture(33, 320, 240)
        rect, _size = builder._find_gt_free_crop_rect(small, [[150.0, 110.0, 160.0, 120.0, 54]], random.Random(1))
        assert rect is None, rect
        print("  [OK] background extraction only from train, avoids expanded GT incl. dropped ID54 box, provenance fields present")


def test_background_color_filter_rejects_sign_blobs_and_keeps_clean() -> None:
    clean = _clean_street_texture(41, 256, 256)
    c_clean = builder._sign_color_filter(clean)
    q_clean = builder._background_crop_quality(clean)
    assert not c_clean["rejected"] and not q_clean["rejected"], (c_clean, q_clean)
    # Simulated unlabelled blue guide sign like bg_v3_00005.jpg.
    blue = _hsv_color(110, 220, 190)
    dirty_b = clean.copy()
    cv2.rectangle(dirty_b, (70, 60), (190, 190), blue, -1)
    rb = builder._sign_color_filter(dirty_b)
    assert rb["rejected"] and "blue_sign" in rb["reasons"], rb
    red = _hsv_color(0, 220, 220)
    dirty_r = clean.copy()
    cv2.rectangle(dirty_r, (70, 60), (190, 190), red, -1)
    rr = builder._sign_color_filter(dirty_r)
    assert rr["rejected"] and "red_sign" in rr["reasons"], rr
    yellow = _hsv_color(25, 200, 220)
    dirty_y = clean.copy()
    cv2.rectangle(dirty_y, (70, 60), (190, 190), yellow, -1)
    ry = builder._sign_color_filter(dirty_y)
    assert ry["rejected"] and "yellow_sign" in ry["reasons"], ry
    print("  [OK] HSV sign-colour blob filter rejects blue/red/yellow sign fixtures; clean texture kept")


def test_background_extract_rejects_compact_sign_blob_below_total_ratio() -> None:
    """End-to-end extractor must reject a compact sign-colour blob even when its
    total area is <4% (guards against dropping per-colour rejection reasons)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "ds"
        rep = root / "rep"
        (out / "train" / "images").mkdir(parents=True)
        (out / "train" / "labels").mkdir(parents=True)
        rep.mkdir()
        img = _clean_street_texture(43, 320, 240)
        blue = _hsv_color(110, 220, 190)
        # 20x15 = 300 px: >=180 px, compact (fill=1.0, aspect=1.33), total 0.39% <4%.
        cv2.rectangle(img, (100, 80), (119, 94), blue, -1)
        p = out / "train" / "images" / "sign_fixture.png"
        _write_image(p, img)
        sha = _sha(p)
        parents = [{
            "output_image": "train/images/sign_fixture.png",
            "path": str(p),
            "width": 320,
            "height": 240,
            "parent_sha256": sha,
            "parent_output_sha256": sha,
            "parent_cluster_id": "cluster_sign_fixture",
            "parent_source_image": "sign_fixture_src.png",
            "source": "external_train/train",
            "gt_boxes_xyxy": [],
        }]
        payload = builder._select_backgrounds_from_train(
            out_dir=out,
            report_dir=rep,
            train_parents=parents,
            train_sign_count=12,
            existing_train_bg=0,
            target_ratio=0.075,
            min_total=1,
            max_total=1,
            forbidden_sets={},
            max_workers=2,
            pool_dir=root / "none",
        )
        assert payload["added_backgrounds"] == 0, payload
        reasons = payload["candidate_pool"]["rejected_by_reason"]
        assert reasons.get("blue_sign", 0) >= 1, reasons
        assert "sign_color_total_area_ge4pct" not in reasons, reasons
        print("  [OK] compact sign-colour blob rejected end-to-end and counted under blue_sign (total area <4%)")


def test_background_selection_rejects_name_and_dhash_leaks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "ds"
        rep = root / "rep"
        (out / "train" / "images").mkdir(parents=True)
        (out / "train" / "labels").mkdir(parents=True)
        rep.mkdir()
        ref_dir = root / "ref"
        ref_dir.mkdir()
        # Parent 1: same source basename as forbidden reference -> name leak.
        p1_img = _clean_street_texture(101, 320, 240)
        p1 = out / "train" / "images" / "p1.png"
        _write_image(p1, p1_img)
        forbidden_name = ref_dir / "same_name.png"
        _write_image(forbidden_name, _clean_street_texture(301, 320, 240))
        # Parent 2: same pixel content as forbidden reference -> SHA/dHash leak.
        p2_img = _clean_street_texture(102, 320, 240)
        p2 = out / "train" / "images" / "p2.png"
        _write_image(p2, p2_img)
        forbidden_hash = ref_dir / "other_ref.png"
        _write_image(forbidden_hash, p2_img)
        # Parent 3: clean unique candidate -> must be selected.
        p3_img = _clean_street_texture(103, 320, 240)
        p3 = out / "train" / "images" / "p3.png"
        _write_image(p3, p3_img)

        def rec(path: Path, cluster: str, source_name: str) -> dict:
            sha = _sha(path)
            return {
                "output_image": f"train/images/{path.name}",
                "path": str(path),
                "width": 320,
                "height": 240,
                "parent_sha256": sha,
                "parent_output_sha256": sha,
                "parent_cluster_id": cluster,
                "parent_source_image": source_name,
                "source": "external_train/train",
                "gt_boxes_xyxy": [],
            }
        parents = [
            rec(p1, "c_p1", "same_name.png"),
            rec(p2, "c_p2", "p2.png"),
            rec(p3, "c_p3", "p3.png"),
        ]
        payload = builder._select_backgrounds_from_train(
            out_dir=out,
            report_dir=rep,
            train_parents=parents,
            train_sign_count=12,
            existing_train_bg=0,
            target_ratio=0.075,
            min_total=1,
            max_total=1,
            forbidden_sets={"fixture_forbidden": [forbidden_name, forbidden_hash]},
            max_workers=2,
            pool_dir=root / "none",
        )
        assert payload["added_backgrounds"] == 1, payload
        sel = payload["selected"][0]
        assert Path(sel["parent_image"]).name == "p3.png", sel
        reasons = payload["candidate_pool"]["rejected_by_reason"]
        assert reasons.get("leak_name", 0) >= 1, reasons
        assert reasons.get("leak_dhash_le6", 0) + reasons.get("leak_sha256", 0) >= 1, reasons
        # Selected hashes must be >6 from forbidden hashes.
        sel_info = common.analyze_image_hashes_v3(out / sel["output_image"])
        for ref in (forbidden_name, forbidden_hash):
            rinfo = common.analyze_image_hashes_v3(ref)
            for key in ("dhash_original", "dhash_reduced8", "content_dhash_original", "content_dhash_reduced8"):
                assert (int(sel_info[key]) ^ int(rinfo[key])).bit_count() > 6, (key, ref)
        print("  [OK] background extraction rejects name / SHA / dHash<=6 leaks and selects clean crop")


def _mini_clean_dataset(root: Path) -> Path:
    ds = root / "clean_det_v3"
    rep = root / "rep"
    rep.mkdir(parents=True, exist_ok=True)
    classes = [0, 28, 47, 9, 30, 35, 41, 16, 48, 77, 11, 31]
    boxes_template = []
    for i, cid in enumerate(classes):
        col = i % 4
        row = i // 4
        cx = 0.125 + 0.25 * col
        cy = 0.17 + 0.30 * row
        boxes_template.append((cid, cx, cy, 0.10, 0.10))
    extra_class0 = [(0, 0.10, 0.92, 0.08, 0.06), (0, 0.30, 0.92, 0.08, 0.06), (0, 0.50, 0.92, 0.08, 0.06)]
    for split, seed, n_extra0 in (("train", 501, 3), ("val", 502, 2), ("test", 503, 2)):
        (ds / split / "images").mkdir(parents=True)
        (ds / split / "labels").mkdir(parents=True)
        img_path = ds / split / "images" / f"{split}_00.png"
        _write_image(img_path, _pattern(seed, 240, 240))
        _write_label(ds / split / "labels" / f"{split}_00.txt", boxes_template + extra_class0[:n_extra0])
    # Train background fixture image.
    bg_path = ds / "train" / "images" / "bg_v3_00000.jpg"
    _write_image(bg_path, _clean_street_texture(777, 256, 256), ext=".jpg")
    (ds / "train" / "labels" / "bg_v3_00000.txt").write_text("", encoding="utf-8")
    sha_train = _sha(ds / "train" / "images" / "train_00.png")
    sha_val = _sha(ds / "val" / "images" / "val_00.png")
    sha_test = _sha(ds / "test" / "images" / "test_00.png")
    cleaning = {
        "images": {
            "train": [
                {"output_image": "train/images/train_00.png", "sha256_source": "sha_train", "sha256_output": sha_train,
                 "cluster_id": "cluster_train", "is_existing_background": False},
                {"output_image": "train/images/bg_v3_00000.jpg", "sha256_source": "sha_bg", "sha256_output": _sha(bg_path),
                 "cluster_id": None, "is_existing_background": True},
            ],
            "val": [{"output_image": "val/images/val_00.png", "sha256_source": "sha_val", "sha256_output": sha_val,
                     "cluster_id": "cluster_val", "is_existing_background": False}],
            "test": [{"output_image": "test/images/test_00.png", "sha256_source": "sha_test", "sha256_output": sha_test,
                      "cluster_id": "cluster_test", "is_existing_background": False}],
        },
        "background": {"added_backgrounds": 1, "shortfall_vs_target": 0, "candidate_pool": {"eligible_after_exclusion": 10}},
    }
    (ds / "_cleaning_manifest.json").write_text(json.dumps(cleaning), encoding="utf-8")
    verify_sheet = rep / "background_v3_verify_sheet.jpg"
    cv2.imwrite(str(verify_sheet), np.full((60, 120, 3), 120, np.uint8))
    bg_selection = {
        "schema": "data-cleaning-v3-background-selection-v2-train-gt-free-crops",
        "added_backgrounds": 1,
        "parent_provenance": {"source": "clean_det_v3/train_gt_free_crop", "parent_split": "train", "parent_in_val_test": 0},
        "verify_sheet": {"path": str(verify_sheet), "samples": 1},
        "selected": [{
            "output_image": "train/images/bg_v3_00000.jpg",
            "output_label": "train/labels/bg_v3_00000.txt",
            "source": "clean_det_v3/train_gt_free_crop",
            "parent_image": "train/images/train_00.png",
            "parent_sha256": "sha_train",
            "parent_output_sha256": sha_train,
            "parent_cluster_id": "cluster_train",
            "parent_split": "train",
            "crop_bbox_xyxy": [0, 0, 256, 256],
            "width": 256, "height": 256,
            "sha256": _sha(bg_path),
            "dhash_original": 1, "dhash_reduced8": 1,
            "content_dhash_original": 1, "content_dhash_reduced8": 1,
        }],
    }
    (ds / "background_selection.json").write_text(json.dumps(bg_selection), encoding="utf-8")
    # Content split manifest rows: class 0 has >=10 clusters with >=2 in val/test;
    # extra rows are cluster-accounting rows (validator only reads manifest counts).
    rows = {"train": [], "val": [], "test": []}
    for split_name, cluster, sha in (("train", "cluster_train", "sha_train"), ("val", "cluster_val", "sha_val"), ("test", "cluster_test", "sha_test")):
        rows[split_name].append({
            "cluster_id": cluster, "sha256": sha, "classes": classes,
            "boxes": [[cid, 0.5, 0.5, 0.1, 0.1] for cid in classes],
        })
    for i in range(9):
        rows["train"].append({"cluster_id": f"c0_tr_{i}", "sha256": f"sha0tr{i}", "classes": [0], "boxes": [[0, 0.5, 0.5, 0.1, 0.1]]})
    for i in range(2):
        rows["val"].append({"cluster_id": f"c0_val_{i}", "sha256": f"sha0val{i}", "classes": [0], "boxes": [[0, 0.5, 0.5, 0.1, 0.1]]})
        rows["test"].append({"cluster_id": f"c0_test_{i}", "sha256": f"sha0test{i}", "classes": [0], "boxes": [[0, 0.5, 0.5, 0.1, 0.1]]})
    content_manifest = root / "content_manifest.json"
    content_manifest.write_text(json.dumps({"splits": rows}), encoding="utf-8")
    return ds


def test_validator_gate_fixture_pass_and_fail_checks_14_15() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds = _mini_clean_dataset(root)
        expected_ids = [0, 28, 47, 9, 30, 35, 41, 16, 48, 77, 11, 31]
        empty_dir = root / "empty_qcvn_val"; empty_dir.mkdir()
        kwargs = dict(
            dataset_dir=ds,
            report_dir=root / "rep",
            content_manifest_path=root / "content_manifest.json",
            negatives100_manifest=root / "no_neg100.json",
            negatives_extra_manifest=root / "no_extra50.json",
            qcvn_val_bg_dir=empty_dir,
            expected_class_ids=expected_ids,
            drop_train_class_ids=(),
            min_background_ratio=0.0,
            max_background_ratio=1.0,
            require_cls_audit=False,
            write_report=True,
            max_workers=2,
        )
        payload = validator.validate_dataset_v3(**kwargs)
        assert payload["checks_total"] == 15, payload["checks_total"]
        assert payload["passed"] is True, [c for c in payload["checks"] if not c["passed"]]
        # Check #14 must fail when class 0 is stuck at 1 val cluster.
        cm_path = root / "content_manifest.json"
        original_cm = cm_path.read_text(encoding="utf-8")
        cm = json.loads(original_cm)
        cm["splits"]["val"] = [r for r in cm["splits"]["val"] if not r["cluster_id"].startswith("c0_val_")]
        cm_path.write_text(json.dumps(cm), encoding="utf-8")
        p14 = validator.validate_dataset_v3(**kwargs)
        failed14 = {c["name"] for c in p14["checks"] if not c["passed"]}
        assert "per_class_stratification_balanced" in failed14, failed14
        cm_path.write_text(original_cm, encoding="utf-8")
        # Check #15 must fail when a selected background parent_sha256 belongs to val.
        bg_path = ds / "background_selection.json"
        original_bg = bg_path.read_text(encoding="utf-8")
        bg = json.loads(original_bg)
        bg["selected"][0]["parent_sha256"] = "sha_val"
        bg_path.write_text(json.dumps(bg), encoding="utf-8")
        p15 = validator.validate_dataset_v3(**kwargs)
        failed15 = {c["name"] for c in p15["checks"] if not c["passed"]}
        assert "background_parent_provenance_strictly_train_only" in failed15, failed15
        # Also fail if source points to old qcvn257_cls background pool.
        bg2 = json.loads(original_bg)
        bg2["selected"][0]["source"] = "qcvn257_cls_v8/train/background"
        bg_path.write_text(json.dumps(bg2), encoding="utf-8")
        p15b = validator.validate_dataset_v3(**kwargs)
        failed15b = {c["name"] for c in p15b["checks"] if not c["passed"]}
        assert "background_parent_provenance_strictly_train_only" in failed15b, failed15b
        bg_path.write_text(original_bg, encoding="utf-8")
        # Gate still fails when an internal duplicate box is injected.
        val_lbl = ds / "val" / "labels" / "val_00.txt"
        original_lbl = val_lbl.read_text(encoding="utf-8")
        line0 = original_lbl.splitlines()[0]
        val_lbl.write_text(original_lbl + "\n" + line0 + "\n", encoding="utf-8")
        pdup = validator.validate_dataset_v3(**kwargs)
        failed_dup = {c["name"] for c in pdup["checks"] if not c["passed"]}
        assert "no_internal_duplicate_boxes_iou85" in failed_dup, failed_dup
        val_lbl.write_text(original_lbl, encoding="utf-8")
        print("  [OK] validator 15/15 fixture PASS; check14 stuck cluster FAIL; check15 val-parent/old-source FAIL; duplicate box FAIL")


def test_approved_review_decisions_v3_contract() -> None:
    path = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "review_workbench" / "approved_review_decisions_v3.json"
    assert path.is_file(), path
    data = json.loads(path.read_text(encoding="utf-8"))
    items = {it["id"]: it for it in data["items"]}
    assert len(data["items"]) == 98 and len(items) == 98, len(items)
    assert items["label_8380"]["decision"] == "include_with_corrected_label"
    assert items["label_8380"]["corrected_label"] == [
        "9 0.85 0.82734375 0.034375 0.0580078125",
        "12 0.6015625 0.5390625 0.025 0.0439453125",
        "24 0.85078125 0.7546875 0.040625 0.071875",
        "12 0.63125 0.53984375 0.025 0.0455078125",
    ]
    assert items["single_0241"]["decision"] == "relabel"
    assert items["single_0241"]["override_labels"] == [
        "54 0.356964 0.547338 0.018427 0.020969",
        "65 0.185958 0.300464 0.106896 0.108510",
    ]
    assert items["single_0602"]["decision"] == "exclude"
    assert items["single_da_lat"]["decision"] == "defer"
    for cid in (11, 13, 18, 31, 37):
        assert items[f"mapping_ID{cid}"]["decision"] == "keep_separate"
    dups = [it for it in data["items"] if it["id"].startswith("dup_")]
    assert len(dups) == 89 and all(it["decision"] == "exclude" for it in dups)
    from scripts._impl.build_clean_holdout_split import load_decisions

    decisions, meta = load_decisions(path)
    assert meta["items_loaded"] == 98 and len(decisions) == 98
    assert decisions["label_8380"]["decision"] == "include_with_corrected_label"
    assert decisions["single_0602"]["decision"] == "exclude"
    print("  [OK] approved_review_decisions_v3.json: 98 approved decisions load cleanly (8380/0241/0602/5 mapping/89 dup exclude)")


def test_validate_cls_v9_helpers_fixture() -> None:
    assert cls_validator._classify_filename("P.124c_r001.jpg") == "real_r"
    assert cls_validator._classify_filename("P.124c_s000.jpg") == "synthetic_s"
    assert cls_validator._classify_filename("P.124c_d001.jpg") == "degraded_or_aug_d"
    far_a = 0xAAAAAAAAAAAAAAAA
    far_b = 0x5555555555555555
    train_fps = {
        "t1": {"name": "t1.jpg", "sha256": "sha1", "dhash_original": 0, "dhash_reduced8": 0,
               "content_dhash_original": 0, "content_dhash_reduced8": 0},
        "t2": {"name": "t2.jpg", "sha256": "sha2", "dhash_original": far_a, "dhash_reduced8": far_a,
               "content_dhash_original": far_a, "content_dhash_reduced8": far_a},
    }
    refs_same = [{"name": "r1.jpg", "sha256": "sha1", "dhash_original": 0, "dhash_reduced8": 0,
                  "content_dhash_original": 0, "content_dhash_reduced8": 0}]
    st_bad = cls_validator._near_pair_stats(train_fps, refs_same)
    assert not st_bad["zero_leak"] and st_bad["sha256_overlap_count"] == 1
    refs_far = [{"name": "r2.jpg", "sha256": "shaX", "dhash_original": far_b, "dhash_reduced8": far_b,
                 "content_dhash_original": far_b, "content_dhash_reduced8": far_b}]
    st_ok = cls_validator._near_pair_stats(train_fps, refs_far)
    assert st_ok["zero_leak"] and st_ok["sha256_overlap_count"] == 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cls = root / "cls_v9"
        (cls / "train" / "C.1").mkdir(parents=True)
        (cls / "train" / "background").mkdir(parents=True)
        for i in range(16):
            _write_image(cls / "train" / "C.1" / f"C.1_r{i:03d}.jpg", _pattern(600 + i, 64, 64), ".jpg")
            _write_image(cls / "train" / "background" / f"bg_v9_{i:05d}.jpg", _pattern(700 + i, 64, 64), ".jpg")
        sheet = cls_validator._make_verify_sheet(cls, root / "cls_v9_verify_sheet.jpg", seed=13)
        assert sheet["exists"] and sheet["shape"] == [960, 2240], sheet
        assert sheet["grid_rows"] == 4 and sheet["grid_cols"] == 8
        assert sheet["real_crops_rendered"] == 16 and sheet["background_crops_rendered"] == 16
        # Clean split set extraction from _cleaning_manifest.json
        clean = root / "clean"
        (clean / "train" / "images").mkdir(parents=True)
        cleaning = {"images": {
            "train": [{"output_image": "train/images/a.png", "source_image": "/src/a.jpg",
                       "sha256_source": "sha_a", "sha256_output": "out_a", "cluster_id": "c_train"}],
            "val": [{"output_image": "val/images/b.png", "source_image": "/src/b.jpg",
                     "sha256_source": "sha_b", "sha256_output": "out_b", "cluster_id": "c_val"}],
            "test": [{"output_image": "test/images/c.png", "source_image": "/src/c.jpg",
                      "sha256_source": "sha_c", "sha256_output": "out_c", "cluster_id": "c_test"}],
        }}
        (clean / "_cleaning_manifest.json").write_text(json.dumps(cleaning), encoding="utf-8")
        cm = root / "cm.json"
        cm.write_text(json.dumps({"splits": {
            "train": {"images_list": [{"sha256": "sha_a", "cluster_id": "c_train", "path": "/src/a.jpg"}]},
            "val": {"images_list": [{"sha256": "sha_b", "cluster_id": "c_val", "path": "/src/b.jpg"}]},
            "test": {"images_list": [{"sha256": "sha_c", "cluster_id": "c_test", "path": "/src/c.jpg"}]},
        }}), encoding="utf-8")
        sets = cls_validator._build_clean_split_sets(clean, cm)
        assert "sha_a" in sets["train"]["source_shas"] and "out_a" in sets["train"]["output_shas"]
        assert "c_val" in sets["val"]["clusters"] and "sha_c" in sets["test"]["source_shas"]
    print("  [OK] validate_cls_v9 helpers: filename classes, near-hash leak stats, 4x8 sheet 16+16, clean split sets")


def run_all() -> int:
    print("[DATA CLEANING V3 TESTS]")
    tests = [
        test_letterbox_geometry_and_night_photo,
        test_box_remap_error_le_1px_and_no_loss,
        test_label_parser_six_fields_and_limits,
        test_sha_conflict_group_classification,
        test_builder_fixture_id54_tiny_letterbox_schema_preserved,
        test_assign_clusters_per_class_stratification_fixture,
        test_background_extract_only_train_and_gt_margin_filter,
        test_background_color_filter_rejects_sign_blobs_and_keeps_clean,
        test_background_extract_rejects_compact_sign_blob_below_total_ratio,
        test_background_selection_rejects_name_and_dhash_leaks,
        test_validator_gate_fixture_pass_and_fail_checks_14_15,
        test_approved_review_decisions_v3_contract,
        test_validate_cls_v9_helpers_fixture,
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
        print(f"[SUMMARY] {failed}/{len(tests)} data cleaning v3 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} data cleaning v3 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
