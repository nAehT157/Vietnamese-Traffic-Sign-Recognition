"""Fix 07: create read-only staging copies for detector A/B (never touch backend/models)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_verified(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha256_file(dst) != sha256_file(src):
            raise RuntimeError(f"Staging destination exists with different hash: {dst}")
        return sha256_file(dst)
    shutil.copy2(src, dst)
    h_src, h_dst = sha256_file(src), sha256_file(dst)
    if h_src != h_dst:
        raise RuntimeError(f"Copy hash mismatch: {src} -> {dst}")
    return h_dst


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(PROJECT / "preprocessing_output/fix_07_post_train_ab"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    staging = out_dir / "staging"
    backend = PROJECT / "backend/models"
    clean_v2 = PROJECT / "runs/vn_traffic_yolov8s_clean_v2/weights/best.pt"
    cls_v8 = PROJECT / "runs/vn_qcvn257_cls_v8/weights/best.pt"
    serving_det = backend / "best.pt"
    serving_cls = backend / "best_cls257.pt"

    configurations = {
        "S_serving": (serving_det, serving_cls),
        "S_det_clean_v7": (clean_v2, serving_cls),
        "S_serving_v8": (serving_det, cls_v8),
    }
    manifest = {"schema": "fix07-staging-v1", "staging_root": str(staging), "configs": {}}
    for name, (det, cls) in configurations.items():
        target = staging / name
        det_dst = target / "best.pt"
        cls_dst = target / "best_cls257.pt"
        d_sha = copy_verified(det, det_dst)
        c_sha = copy_verified(cls, cls_dst)
        manifest["configs"][name] = {
            "dir": str(target),
            "detector_source": str(det),
            "detector_sha256": d_sha,
            "classifier_source": str(cls),
            "classifier_sha256": c_sha,
        }
    protected = {}
    for filename in ("best.pt", "best_cls257.pt", "best_cls257_prev.pt"):
        p = backend / filename
        protected[filename] = sha256_file(p) if p.is_file() else None
    manifest["protected_backend_models_after_staging"] = protected
    (out_dir / "staging_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
