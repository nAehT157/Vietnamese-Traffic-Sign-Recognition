"""Kiểm thử tầng phân vùng viền biển + chuẩn hoá + làm nét.

Chạy:
    .venv\\Scripts\\python.exe backend\\tests\\test_sign_segmentation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.sign_segmentation import enhance_sign, locate_sign, segment_and_enhance, warp_sign
from app.services.sample_scenes import render_sign_template


def make_scene(code: str, angle: float = 0.0, bright: float = 1.0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    rng = np.random.default_rng(7)
    scene = rng.normal(120, 18, (480, 640, 3)).clip(0, 255).astype(np.uint8)
    scene = cv2.GaussianBlur(scene, (5, 5), 0)
    patch, alpha = render_sign_template(code, 220)
    mat = cv2.getRotationMatrix2D((110, 110), angle, 1.0)
    patch = cv2.warpAffine(patch, mat, (220, 220), borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(alpha, mat, (220, 220), borderValue=0)
    patch = np.clip(patch.astype(np.float32) * bright, 0, 255).astype(np.uint8)

    x, y = 210, 130
    roi = scene[y:y + 220, x:x + 220]
    roi[alpha > 0] = patch[alpha > 0]
    return scene, (x, y, x + 220, y + 220)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1, ua + ub - inter)


def test_locate_signs() -> None:
    cases = [
        ("P.102", "prohibitory", 0.0),
        ("P.106a", "prohibitory", 0.0),
        ("W.201a", "warning", 0.0),
        ("W.224", "warning", 8.0),
        ("R.122", "mandatory", 0.0),
        ("I.408", "informatory", 0.0),
    ]
    for code, category, angle in cases:
        scene, box = make_scene(code, angle=angle, bright=0.85)
        geo = locate_sign(scene, prior_box=box)
        assert geo is not None, f"không tìm được viền cho {code}"
        score = iou(geo["bbox"], box)
        assert score > 0.55, f"{code}: IoU {score:.2f} quá thấp"
        if category == "warning":
            assert geo["shape"] in ("triangle", "diamond", "other"), (code, geo["shape"])
        print(f"  [OK] {code:8} shape={geo['shape']:9} IoU={score:.2f} method={geo['method']}")


def test_jittered_prior() -> None:
    scene, (x1, y1, x2, y2) = make_scene("P.102")
    bw, bh = x2 - x1, y2 - y1
    for dx, dy, scale in ((10, -8, 1.08), (-12, 10, 0.92), (0, 0, 1.15)):
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        nbw, nbh = bw * scale, bh * scale
        prior = (int(cx - nbw / 2), int(cy - nbh / 2), int(cx + nbw / 2), int(cy + nbh / 2))
        geo = locate_sign(scene, prior_box=prior)
        assert geo is not None, f"mất viền khi box lệch {dx},{dy} scale {scale}"
        assert iou(geo["bbox"], (x1, y1, x2, y2)) > 0.6
    print("  [OK] box lệch ±12 px / scale 0.92–1.15 vẫn tìm đúng viền")


def test_warp_and_enhance() -> None:
    scene, box = make_scene("W.202b", angle=6.0, bright=0.75)
    geo = locate_sign(scene, prior_box=box)
    assert geo is not None
    warped = warp_sign(scene, geo["quad"], size=224, fill=0.78)
    assert warped.shape == (224, 224, 3)
    assert float(warped.std()) > 5.0
    for strength in ("none", "light", "balanced", "strong"):
        out = enhance_sign(warped, strength)
        assert out.shape == warped.shape and out.dtype == np.uint8
    assert not np.array_equal(enhance_sign(warped, "balanced"), warped)
    print("  [OK] warp 224×224 + 4 mức làm nét giữ nguyên kích thước/kiểu")


def test_segment_and_enhance() -> None:
    scene, box = make_scene("P.125", bright=0.9)
    x1, y1, x2, y2 = box
    out = segment_and_enhance(scene[y1:y2, x1:x2], strength="light")
    assert out["image"].shape == (224, 224, 3)
    assert out["found"] is True
    assert out["shape"] in ("circle", "octagon", "other")
    print(f"  [OK] segment_and_enhance shape={out['shape']} method={out['method']}")


def run_all() -> None:
    print("[SEGMENTATION TESTS]")
    test_locate_signs()
    test_jittered_prior()
    test_warp_and_enhance()
    test_segment_and_enhance()
    print("[SUMMARY] Tất cả kiểm thử phân vùng/làm nét đều đạt.")


if __name__ == "__main__":
    run_all()
