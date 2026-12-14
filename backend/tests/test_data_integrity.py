"""Dataset-label validation and classifier crop aspect tests."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(PROJECT))

from scripts._impl.build_clean_ext_dataset import _valid_boxes  # noqa: E402
from scripts._impl.build_qcvn257_cls import _crop_from_box, _read_detect_rows, deduplicate_crops  # noqa: E402


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_strict_label_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image_size = (640, 480)
        extra = _write(root / "extra.txt", "12 0 0.63125 0.53984375 0.025 0.0455078125\n")
        boxes, errors = _valid_boxes(extra, image_size)
        assert not boxes and errors and errors[0]["reason"] == "expected_5_fields", errors
        assert _read_detect_rows(extra, 640, 480) is None

        bad_class = _write(root / "class.txt", "82 0.5 0.5 0.1 0.1\n")
        _boxes, errors = _valid_boxes(bad_class, image_size)
        assert errors and errors[0]["reason"] == "class_out_of_range"

        nan_line = _write(root / "nan.txt", "0 0.5 nan 0.1 0.1\n")
        _boxes, errors = _valid_boxes(nan_line, image_size)
        assert errors and errors[0]["reason"] == "non_finite"

        outside = _write(root / "outside.txt", "0 0.99 0.5 0.2 0.1\n")
        _boxes, errors = _valid_boxes(outside, image_size)
        assert errors and errors[0]["reason"] == "box_outside_image"

        valid = _write(root / "valid.txt", "0 0.5 0.5 0.2 0.1\n")
        boxes, errors = _valid_boxes(valid, image_size)
        assert not errors and len(boxes) == 1
        assert _read_detect_rows(valid, 640, 480) == [(0, 0.5, 0.5, 0.2, 0.1)]
    print("  [OK] labels: exactly 5 fields, class 0..81, finite, inside image")


def test_classifier_crop_preserves_aspect() -> None:
    image = np.full((100, 300, 3), 255, np.uint8)
    cv2.circle(image, (150, 50), 25, (0, 0, 255), -1, cv2.LINE_AA)
    crop = _crop_from_box(image, [0.5, 0.5, 0.5, 1.0], pad_ratio=0.0)
    assert crop is not None and crop.shape == (224, 224, 3), crop.shape
    mask = cv2.inRange(crop, (0, 0, 200), (30, 30, 255))
    ys, xs = np.where(mask > 0)
    ratio = (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
    assert 0.90 <= ratio <= 1.10, ratio
    print(f"  [OK] classifier crop letterbox preserves aspect (w/h={ratio:.2f})")


def test_crop_deduplication():
    a, b, c = (np.full((8, 8, 3), value, np.uint8) for value in (10, 20, 30))
    train = {"A": [a, b, c, c.copy()], "B": [b.copy()]}
    val = {"A": [a.copy()]}
    assert deduplicate_crops(train, val) == {"duplicates": 2, "conflicts": 2}
    assert len(train["A"]) == 1 and np.array_equal(train["A"][0], c)
    assert not train["B"] and len(val["A"]) == 1


def run_all() -> None:
    print("[DATA INTEGRITY TESTS]")
    test_strict_label_validation()
    test_classifier_crop_preserves_aspect()
    test_crop_deduplication()
    print("[SUMMARY] dataset-label and crop checks passed.")


if __name__ == "__main__":
    run_all()
