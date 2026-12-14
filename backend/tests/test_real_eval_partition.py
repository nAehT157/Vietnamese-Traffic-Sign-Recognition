"""Tests for one-to-one matching, size partitions, negatives and ignore regions."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.real_eval_common import (  # noqa: E402
    aggregate,
    evaluate_image,
    evaluate_partition,
    normalize_label,
)


def _label(labels, ignore_regions=None, seen=False):
    return {
        "image": "synthetic.jpg",
        "seen": seen,
        "seen_effective": seen,
        "confirmed": True,
        "labels": labels,
        "ignore_regions": ignore_regions or [],
    }


def _det(code, bbox, conf=0.9):
    return {"code": code, "bbox": bbox, "confidence": conf, "verified": True, "needs_review": False}


def test_two_size_partition_no_double_count() -> None:
    label = _label([
        {"code": "P.106a", "bbox": [0, 0, 100, 100]},
        {"code": "P.125", "bbox": [200, 200, 220, 220]},
    ])
    dets = [
        _det("P.106a", [2, 2, 98, 98]),
        _det("P.125", [201, 201, 219, 219]),
        _det("P.102", [150, 0, 250, 100]),       # extra large
        _det("P.102", [300, 300, 316, 316]),     # extra small
    ]

    def gt_group(gt, _label):
        side = min(gt["bbox"][2] - gt["bbox"][0], gt["bbox"][3] - gt["bbox"][1])
        return "small" if side < 48 else "large"

    def det_group(det, _label):
        side = min(det["bbox"][2] - det["bbox"][0], det["bbox"][3] - det["bbox"][1])
        return "small" if side < 48 else "large"

    groups = evaluate_partition(label, dets, 0.5, gt_group, det_group)
    assert groups["large"]["n_gt"] == 1 and groups["large"]["tp"] == 1
    assert groups["large"]["spurious"] == 1 and groups["large"]["n_det"] == 2
    assert groups["small"]["n_gt"] == 1 and groups["small"]["tp"] == 1
    assert groups["small"]["spurious"] == 1 and groups["small"]["n_det"] == 2
    assert sum(g["n_det"] for g in groups.values()) == 4
    assert sum(g["n_gt"] for g in groups.values()) == 2
    print("  [OK] large/small partition: each GT/det counted exactly once")


def test_negative_image_stays_in_precision() -> None:
    label = _label([])
    dets = [_det("P.102", [10, 10, 60, 60])]
    item = evaluate_image(label, dets)
    assert item["n_gt"] == 0 and item["n_det"] == 1 and item["n_spurious"] == 1
    assert item["precision"] == 0.0
    summary = aggregate([item])
    assert summary["images"] == 1 and summary["precision"] == 0.0
    groups = evaluate_partition(
        label, dets, 0.5,
        lambda _g, _l: "large", lambda _d, _l: "large",
    )
    assert groups["large"]["n_gt"] == 0 and groups["large"]["spurious"] == 1
    print("  [OK] approved negative image is not dropped from precision")


def test_duplicate_and_wrong_class() -> None:
    label = _label([{"code": "P.106a", "bbox": [0, 0, 100, 100]}])
    dup = [_det("P.106a", [0, 0, 100, 100]), _det("P.106a", [2, 2, 98, 98])]
    item = evaluate_image(label, dup)
    assert item["n_tp"] == 1 and item["n_spurious"] == 1, item
    wrong = evaluate_image(label, [_det("P.102", [0, 0, 100, 100])])
    assert wrong["n_tp"] == 0 and wrong["n_wrong"] == 1 and wrong["n_spurious"] == 0, wrong
    assert wrong["classification_acc"] == 0.0
    print("  [OK] duplicate detections -> one TP + one spurious; wrong code -> wrong")


def test_ignore_region_priority() -> None:
    label = _label(
        [{"code": "P.106a", "bbox": [0, 0, 100, 100]}],
        ignore_regions=[[200, 200, 300, 300]],
    )
    normalized = normalize_label({**label, "labels": label["labels"]}, "synthetic.jpg")
    assert normalized["ignore_regions"] == [[200.0, 200.0, 300.0, 300.0]], normalized
    assert normalized["labels"][0]["ignore"] is False, normalized
    dets = [
        _det("P.106a", [0, 0, 100, 100]),
        _det("P.102", [210, 210, 290, 290]),  # inside ignore -> not FP
    ]
    item = evaluate_image(label, dets)
    assert item["n_tp"] == 1 and item["n_spurious"] == 0 and item["n_ignored"] == 1, item
    assert item["precision"] == 1.0
    # A detection overlapping a valid GT is matched first, even if it also
    # touches an ignore region.
    overlap_label = _label(
        [{"code": "P.106a", "bbox": [0, 0, 100, 100]}],
        ignore_regions=[[0, 0, 120, 120]],
    )
    overlap = evaluate_image(overlap_label, [_det("P.106a", [10, 10, 90, 90])])
    assert overlap["n_tp"] == 1 and overlap["n_ignored"] == 0, overlap
    # GT marked ignore is excluded from the denominator.
    ignored_gt = _label([
        {"code": "P.106a", "bbox": [0, 0, 100, 100]},
        {"code": "P.102", "bbox": [200, 200, 300, 300], "ignore": True},
    ])
    item2 = evaluate_image(ignored_gt, [_det("P.106a", [0, 0, 100, 100])])
    assert item2["n_gt"] == 1, item2
    print("  [OK] ignore regions/GT excluded; valid GT matched first")


def run_all() -> None:
    print("[REAL-EVAL PARTITION TESTS]")
    test_two_size_partition_no_double_count()
    test_negative_image_stays_in_precision()
    test_duplicate_and_wrong_class()
    test_ignore_region_priority()
    print("[SUMMARY] one-to-one partition, negatives and ignore checks passed.")


if __name__ == "__main__":
    run_all()
