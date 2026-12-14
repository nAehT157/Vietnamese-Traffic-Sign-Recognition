"""Mock tests for evaluation YAML/split selection (no training, no weights)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.eval_target import choose_eval_target  # noqa: E402

NAMES = ["Class A", "Class B"]


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _make_image(root: Path, split: str, name: str = "001.jpg") -> None:
    img = root / "official82" / split / "images" / name
    lbl = root / "official82" / split / "labels" / (Path(name).stem + ".txt")
    img.parent.mkdir(parents=True, exist_ok=True)
    lbl.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b"fake")
    lbl.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")


def _fixture(tmp: Path) -> Path:
    pre = tmp / "preprocessing_output"
    _make_image(pre, "test")
    _make_image(pre, "val")
    _make_image(pre, "train")
    official = {
        "path": str(pre / "official82"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": NAMES,
    }
    _write_yaml(pre / "data_official82.yaml", official)
    for name in ("data_official82_clean_ext.yaml", "data_official82_clean_ext_verified.yaml"):
        _write_yaml(pre / name, {
            "path": str(tmp),
            "train": "preprocessing_output/official82/train/images",
            "val": "preprocessing_output/official82/val/images",
            "nc": 2,
            "names": NAMES,
        })
    _write_yaml(pre / "custom_test.yaml", {
        "path": str(pre / "official82"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": NAMES,
    })
    _write_yaml(pre / "custom_val.yaml", {
        "path": str(pre / "official82"),
        "train": "train/images",
        "val": "val/images",
        "names": NAMES,
    })
    _write_yaml(pre / "custom_bad_names.yaml", {
        "path": str(pre / "official82"),
        "val": "val/images",
        "names": ["Class B", "Class A"],
    })
    return pre


def test_clean_ext_uses_official_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pre = _fixture(Path(tmp))
        for name in ("data_official82_clean_ext.yaml", "data_official82_clean_ext_verified.yaml"):
            res = choose_eval_target(pre / name, Path(tmp), model_names=NAMES)
            assert res["split"] == "test", res
            assert Path(res["eval_yaml"]) == pre / "data_official82.yaml", res
            assert res["reason"] == "clean_ext_uses_official_test", res
            assert res["manifest"]["image_count"] == 1, res
            assert res["manifest"]["label_count"] == 1, res
            assert res["manifest"]["manifest_sha256"], res
            assert res["class_order_ok"] is True, res
    print("  [OK] both clean_ext YAMLs evaluate on official test, class order checked")


def test_custom_yaml_respects_test_and_val() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pre = _fixture(Path(tmp))
        custom = choose_eval_target(pre / "custom_test.yaml", Path(tmp), model_names=NAMES)
        validation = choose_eval_target(pre / "data_official82.yaml", Path(tmp), requested_split="val")
        assert validation["split"] == "val" and validation["reason"] == "explicit_val"
        try:
            choose_eval_target(pre / "custom_val.yaml", Path(tmp), requested_split="test")
        except ValueError:
            pass
        else:
            raise AssertionError("An explicit test request must not silently switch to val")
        assert custom["split"] == "test" and custom["reason"] == "custom_test", custom
        fallback = choose_eval_target(pre / "custom_val.yaml", Path(tmp), model_names=NAMES)
        assert fallback["split"] == "val" and fallback["reason"] == "custom_no_test_uses_val", fallback
        assert fallback["class_order_ok"] is True, fallback
    print("  [OK] custom test respected; missing test reports val (never called test)")


def test_class_mismatch_is_visible() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pre = _fixture(Path(tmp))
        mismatch = choose_eval_target(pre / "custom_bad_names.yaml", Path(tmp), model_names=NAMES)
        assert mismatch["class_order_ok"] is False, mismatch
        assert mismatch["class_mismatch"] is not None, mismatch
        model_mismatch = choose_eval_target(pre / "custom_test.yaml", Path(tmp), model_names=["B", "A"])
        assert model_mismatch["class_order_ok"] is False, model_mismatch
    print("  [OK] YAML/model class-order mismatch is exposed")


def run_all() -> None:
    print("[EVAL-TARGET TESTS]")
    test_clean_ext_uses_official_test()
    test_custom_yaml_respects_test_and_val()
    test_class_mismatch_is_visible()
    print("[SUMMARY] evaluation target selection checks passed (mock only).")


if __name__ == "__main__":
    run_all()
