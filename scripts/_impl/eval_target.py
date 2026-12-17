"""Choose the evaluation YAML/split explicitly and hash its image manifest.

The clean-ext training YAMLs have no `test:` key (they point `val` at the
official validation split).  Ultralytics must never be told that split is
"test".  Both clean-ext variants therefore evaluate on the official
data_official82.yaml `test` split.  Custom YAMLs are parsed: a real `test:`
split is respected; otherwise `val` is reported as `val`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

CLEAN_EXT_NAMES = {
    "data_official82_clean_ext.yaml",
    "data_official82_clean_ext_verified.yaml",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML không phải mapping: {path}")
    return data


def _names_list(data: dict[str, Any]) -> list[str]:
    names = data.get("names") or []
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(v) for v in names]


def _root_for(data: dict[str, Any], yaml_path: Path) -> Path:
    raw = data.get("path")
    if not raw:
        return yaml_path.parent
    root = Path(str(raw))
    return root if root.is_absolute() else (yaml_path.parent / root)


def _resolve_entries(root: Path, value: Any) -> list[Path]:
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple)) else [value]
    out: list[Path] = []
    for item in values:
        p = Path(str(item))
        if not p.is_absolute():
            p = root / p
        if p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                q = Path(line)
                if not q.is_absolute():
                    q = root / q
                if q.is_file() and q.suffix.lower() in IMG_EXTS:
                    out.append(q)
        elif p.is_dir():
            out.extend(sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() in IMG_EXTS))
        elif p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.append(p)
    return sorted(set(out))


def _label_for(image: Path) -> Path:
    parts = list(image.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def _manifest(root: Path, images: list[Path]) -> dict[str, Any]:
    labels = [_label_for(p) for p in images]
    missing = [str(p) for p, lp in zip(images, labels) if not lp.is_file()]
    entries = sorted(
        f"{p.resolve().as_posix()}|{lp.resolve().as_posix() if lp.is_file() else 'MISSING'}"
        for p, lp in zip(images, labels)
    )
    digest = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return {
        "image_count": len(images),
        "label_count": sum(1 for p in labels if p.is_file()),
        "missing_labels": len(missing),
        "missing_label_samples": missing[:10],
        "manifest_sha256": digest,
        "root": str(root),
    }


def choose_eval_target(
    data_yaml: Path,
    project_root: Path,
    model_names: Any = None,
    *,
    requested_split: str | None = None,
) -> dict[str, Any]:
    """Return the exact YAML, split, class compatibility and manifest.

    Raises ValueError when a requested `test:` exists but resolves to no
    images, or when class order/names are incompatible.
    """
    data_yaml = Path(data_yaml)
    requested = _load_yaml(data_yaml)
    requested_names = _names_list(requested)
    official_yaml = project_root / "preprocessing_output" / "data_official82.yaml"

    if requested_split not in (None, "train", "val", "test"):
        raise ValueError(f"Unknown evaluation split: {requested_split}")
    if requested_split and (requested_split != "test" or data_yaml.name not in CLEAN_EXT_NAMES):
        eval_yaml = data_yaml
        eval_data = requested
        split = requested_split
        reason = f"explicit_{split}"
        if not requested.get(split):
            raise ValueError(f"{data_yaml} không khai báo split {split}")
    elif data_yaml.name in CLEAN_EXT_NAMES:
        if not official_yaml.is_file():
            raise ValueError(f"Thiếu YAML test chính thức: {official_yaml}")
        eval_yaml = official_yaml
        eval_data = _load_yaml(eval_yaml)
        split = "test"
        reason = "clean_ext_uses_official_test"
    else:
        eval_yaml = data_yaml
        eval_data = requested
        test_value = requested.get("test")
        test_root = _root_for(requested, data_yaml)
        test_images = _resolve_entries(test_root, test_value)
        if test_value is not None and not test_images:
            raise ValueError(
                f"YAML {data_yaml} có 'test' nhưng không tìm thấy ảnh: {test_value}"
            )
        if test_images:
            split = "test"
            reason = "custom_test"
        else:
            val_value = requested.get("val")
            val_images = _resolve_entries(_root_for(requested, data_yaml), val_value)
            if not val_images:
                raise ValueError(f"YAML {data_yaml} không có test/val ảnh hợp lệ")
            split = "val"
            reason = "custom_no_test_uses_val"

    root = _root_for(eval_data, eval_yaml)
    images = _resolve_entries(root, eval_data.get(split))
    if not images:
        raise ValueError(f"Split {split} của {eval_yaml} không có ảnh")

    eval_names = _names_list(eval_data)
    class_order_ok = eval_names == requested_names
    model_names_list = None
    if model_names:
        if isinstance(model_names, dict):
            model_names_list = [str(model_names[k]) for k in sorted(model_names, key=lambda x: int(x))]
        else:
            model_names_list = [str(v) for v in model_names]
        class_order_ok = class_order_ok and model_names_list == eval_names

    return {
        "requested_yaml": str(data_yaml),
        "eval_yaml": str(eval_yaml),
        "split": split,
        "reason": reason,
        "reporting_contract": {
            "all_gt_and_sign_only_tables": True,
            "non_sign_model_class_ids": [54, 55],
            "ignore_rule": "drop IDs 54/55 after 1-1 matching by model_class_id; keep ID 22 W.209; warn when gt_ids missing",
        },
        "class_names": eval_names,
        "class_order_ok": class_order_ok,
        "class_mismatch": (
            None if class_order_ok else {
                "requested_count": len(requested_names),
                "eval_count": len(eval_names),
                "model_count": len(model_names_list) if model_names_list is not None else None,
            }
        ),
        "manifest": _manifest(root, images),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()
    result = choose_eval_target(Path(args.data), Path(args.project_root))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
