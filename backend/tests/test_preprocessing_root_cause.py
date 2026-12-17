"""Unit tests for P2 preprocessing/ROI fixes (letterbox stats + tiny raw crop)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services import vision_engine as ve  # noqa: E402
from app.services.vision_engine import (  # noqa: E402
    TrafficSignVisionEngine,
    _image_stats_from_region,
    compute_image_stats,
    detect_letterbox_content,
)

MODELS = BACKEND / "models"


def _scene(h: int, w: int) -> np.ndarray:
    """Natural-ish non-uniform street-like content (bright sky + textured road)."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    img = np.empty((h, w, 3), np.float32)
    img[:, :, 0] = 150 - 90 * yy + 10 * xx
    img[:, :, 1] = 170 - 80 * yy + 20 * np.sin(xx * 8.0)
    img[:, :, 2] = 190 - 70 * yy + 15 * np.cos(yy * 9.0)
    # a couple of sign-like shapes so there is real structure
    cv2.circle(
        img, (w // 2, h // 2), max(8, min(h, w) // 10),
        (30, 30, 220), -1, cv2.LINE_AA,
    )
    cv2.rectangle(
        img, (int(0.15 * w), int(0.30 * h)), (int(0.30 * w), int(0.55 * h)),
        (230, 230, 230), -1,
    )
    return np.clip(img, 0, 255).astype(np.uint8)


def _letterbox(content: np.ndarray, canvas: int = 640) -> np.ndarray:
    h, w = content.shape[:2]
    canvas_img = np.zeros((canvas, canvas, 3), np.uint8)
    y0 = (canvas - h) // 2
    x0 = (canvas - w) // 2
    canvas_img[y0:y0 + h, x0:x0 + w] = content
    return canvas_img


def test_letterbox_640_removed() -> None:
    content = _scene(360, 640)
    img = _letterbox(content)
    info = detect_letterbox_content(img)
    assert info["applied"] is True, info
    assert info["content_bbox"] == [0, 140, 640, 500], info
    assert info["trimmed_px"] == {"top": 140, "bottom": 140, "left": 0, "right": 0}, info
    full_stats = compute_image_stats(img)
    content_stats = compute_image_stats(img, trim_letterbox=True)
    expected = _image_stats_from_region(content)
    assert content_stats["mean_luminance"] == expected["mean_luminance"], (content_stats, expected)
    assert full_stats["mean_luminance"] < 85.0 <= content_stats["mean_luminance"], (
        full_stats, content_stats, expected
    )
    print("  [OK] 640x640 letterbox: content_bbox/stats stripped, original full stats preserved")


def test_true_night_and_black_background_not_trimmed() -> None:
    rng = np.random.default_rng(5)
    night = _scene(640, 640).astype(np.float32) * 0.18
    night += rng.normal(0, 4.0, night.shape)
    night = np.clip(night, 0, 255).astype(np.uint8)
    info_night = detect_letterbox_content(night)
    assert info_night["applied"] is False and info_night["content_bbox"] == [0, 0, 640, 640], info_night
    assert compute_image_stats(night, trim_letterbox=True) == compute_image_stats(night)

    black = np.zeros((640, 640, 3), np.uint8)
    info_black = detect_letterbox_content(black)
    assert info_black["applied"] is False and info_black["content_bbox"] == [0, 0, 640, 640], info_black
    print("  [OK] true night scene and fully black background are not treated as padding")


def test_backlit_portrait_no_border_and_one_side_border() -> None:
    # Backlit: bright sky above, textured dark foreground below (not uniform).
    backlit = _scene(480, 640)
    backlit[260:, :] = np.clip(
        backlit[260:, :].astype(np.float32) * 0.20
        + np.random.default_rng(9).normal(0, 6, backlit[260:, :].shape),
        0, 255,
    ).astype(np.uint8)
    info_back = detect_letterbox_content(backlit)
    assert info_back["applied"] is False and info_back["content_bbox"] == [0, 0, 640, 480], info_back

    # Portrait content centered in square canvas -> left/right bars trimmed.
    portrait_content = _scene(640, 360)
    portrait = _letterbox(portrait_content, 640)
    info_portrait = detect_letterbox_content(portrait)
    assert info_portrait["applied"] is True, info_portrait
    assert info_portrait["content_bbox"] == [140, 0, 500, 640], info_portrait

    # No border at all.
    plain = _scene(360, 640)
    info_plain = detect_letterbox_content(plain)
    assert info_plain["applied"] is False and info_plain["content_bbox"] == [0, 0, 640, 360], info_plain

    # One-sided top black border (40 px) on otherwise real content.
    one_side = np.zeros((480, 640, 3), np.uint8)
    one_side[40:] = _scene(440, 640)
    info_one = detect_letterbox_content(one_side)
    assert info_one["applied"] is True, info_one
    assert info_one["content_bbox"] == [0, 40, 640, 480], info_one
    assert info_one["trimmed_px"] == {"top": 40, "bottom": 0, "left": 0, "right": 0}, info_one
    print("  [OK] backlit/no-border rejected; portrait bars + one-sided top bar trimmed")


def test_large_image_resize_keeps_border_stats_consistent() -> None:
    content = _scene(900, 1600)
    large = np.zeros((1200, 1600, 3), np.uint8)
    large[150:1050, :] = content
    info_large = detect_letterbox_content(large)
    assert info_large["applied"] is True, info_large
    assert info_large["content_bbox"] == [0, 150, 1600, 1050], info_large
    # The runtime resizes >1280 px images before stats; verify the detector works
    # on the resized working frame and content bbox remains inside that frame.
    scale = 1280.0 / 1600.0
    resized = cv2.resize(large, (1280, 960), interpolation=cv2.INTER_AREA)
    info_resized = detect_letterbox_content(resized)
    assert info_resized["applied"] is True, info_resized
    bx1, by1, bx2, by2 = info_resized["content_bbox"]
    assert 0 <= bx1 < bx2 <= 1280 and 0 <= by1 < by2 <= 960, info_resized
    assert abs((bx2 - bx1) - 1280) <= 2 and abs((by2 - by1) - int(round(900 * scale))) <= 3, info_resized
    stats = compute_image_stats(resized, trim_letterbox=True)
    assert stats["mean_luminance"] >= 85.0, stats
    print("  [OK] >1280 px image resized working frame: letterbox detected, content inside frame")


def test_small_raw_pad_only_for_raw_classifier() -> None:
    source = _scene(120, 160)
    small_box = [70, 50, 80, 60]  # 10x10 source box
    rel = TrafficSignVisionEngine._relative_padded_raw_crop(source, small_box)
    assert rel is not None
    raw_crop, raw_box = rel
    assert raw_box == [69, 49, 81, 61], raw_box
    assert raw_crop.shape[:2] == (12, 12), raw_crop.shape

    side20 = [60, 40, 80, 60]
    rel20 = TrafficSignVisionEngine._relative_padded_raw_crop(source, side20)
    assert rel20 is not None and rel20[1] == [58, 38, 82, 62], rel20[1]

    # In _analyze_crop, raw classifier uses the additional crop while the
    # colour/segmentation path keeps the context crop.
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    context = _scene(32, 32)
    raw = _scene(16, 16)
    seen = {"cls": [], "seg": []}
    orig_cls = eng._classify_257
    orig_seg = ve.segment_and_enhance
    orig_match = eng.prohibitory_matcher.match
    try:
        def fake_cls(crop):
            seen["cls"].append(tuple(crop.shape[:2]))
            return {
                "code": "P.102", "label": "P.102", "score": 0.99, "margin": 0.90,
                "top": [{"code": "P.102", "label": "P.102", "score": 0.99}],
            }

        def fake_seg(crop, **kwargs):
            seen["seg"].append(tuple(crop.shape[:2]))
            return dict(ve_empty_seg())

        eng._classify_257 = fake_cls
        ve.segment_and_enhance = fake_seg
        eng.prohibitory_matcher.match = lambda _crop: None
        res = eng._analyze_crop(
            context,
            yolo_code="P.102", yolo_conf=0.95, yolo_label="P.102",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=10, refiner_min_side=48,
            raw_classifier_crop=raw, raw_classifier_box=[10, 10, 26, 26],
        )
    finally:
        eng._classify_257 = orig_cls
        ve.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_match
    assert res is not None, res
    assert seen["cls"] == [(16, 16), (16, 16)] or seen["cls"][0] == (16, 16), seen
    assert seen["seg"] and seen["seg"][0] == (32, 32), seen
    assert all(shape == (16, 16) for shape in seen["cls"]), seen
    print("  [OK] tiny sign extra raw crop 12% min1; context crop kept for colour/segmentation")


def ve_empty_seg() -> dict:
    return {
        "found": False, "usable": False, "image": None, "mask": None,
        "method": "test", "shape": "", "coverage": 0.0, "solidity": 0.0,
        "bbox": [0, 0, 0, 0], "quality": 0.0, "quad": None,
    }


def run_all() -> int:
    print("[PREPROCESSING ROOT-CAUSE TESTS]")
    tests = [
        test_letterbox_640_removed,
        test_true_night_and_black_background_not_trimmed,
        test_backlit_portrait_no_border_and_one_side_border,
        test_large_image_resize_keeps_border_stats_consistent,
        test_small_raw_pad_only_for_raw_classifier,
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
        print(f"[SUMMARY] {failed}/{len(tests)} preprocessing checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} preprocessing checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
