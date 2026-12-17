"""Fix 07 tests: content_bbox edge semantics, crop-mode priority, post-train gates.

Run (CPU only):
    VISION_DEVICE=cpu .venv\\Scripts\\python.exe backend\\tests\\test_fix_07_post_train_ab.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services.vision_engine import TrafficSignVisionEngine, detect_letterbox_content  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402

_ENGINE: TrafficSignVisionEngine | None = None


def _engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    return _ENGINE


def _find_analysis_entry(res: dict, bbox: list[int], tol: int = 3) -> dict | None:
    debug = res.get("debug") or {}
    entries = list(debug.get("yolo_proposals") or []) + list(debug.get("fallback_proposals") or [])
    best = None
    best_dist = None
    for entry in entries:
        if not entry.get("analysis"):
            continue
        box = entry.get("det_bbox")
        if not box or len(box) != 4:
            continue
        dist = max(abs(float(box[i]) - float(bbox[i])) for i in range(4))
        if dist <= tol and (best_dist is None or dist < best_dist):
            best = entry
            best_dist = dist
    return best


def test_red_1424_content_bbox_touches_edge() -> None:
    eng = _engine()
    image = cv2.imread(str(PROJECT / "preprocessing_output/official82/val/images/1424.jpg"))
    assert image is not None
    res = eng.process_frame(image, {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
    debug = res.get("debug") or {}
    letterbox = debug.get("letterbox") or {}
    assert letterbox.get("applied") is True, letterbox
    assert debug.get("content_bbox") == [0, 140, 640, 500], debug.get("content_bbox")
    entry = _find_analysis_entry(res, [295, 140, 349, 164], tol=3)
    assert entry is not None, "missing YOLO proposal [295,140,349,164] in debug"
    # New explicit content-edge field must be present and True at y1=140.
    assert "touches_content_edge" in entry, entry
    assert entry.get("touches_content_edge") is True, entry.get("touches_content_edge")
    # Effective touches_edge must recognize the content border as a crop edge.
    assert entry.get("touches_edge") is True, entry.get("touches_edge")
    # Debug must keep the original canvas coordinates and content_bbox.
    # With C2 (det_v3) the same P.130 box shifts slightly; allow the P.130
    # region around x1~294, y1~140 while keeping all edge assertions intact.
    raw_bbox = entry.get("source_bbox_raw")
    assert raw_bbox and len(raw_bbox) == 4, raw_bbox
    assert abs(raw_bbox[0] - 294) <= 5 and abs(raw_bbox[1] - 140) <= 3, raw_bbox
    print("  [OK] 1424 [295,140,349,164] touches_content_edge=True and effective touches_edge=True")


def test_controls_no_border_and_night_not_content_edge() -> None:
    # Real no-border image from clean val.
    no_border = cv2.imread(str(PROJECT / "preprocessing_output/clean_det_v2/val/images/3612.jpg"))
    assert no_border is not None
    info = detect_letterbox_content(no_border)
    assert info.get("applied") is False and info.get("content_bbox") == [0, 0, 640, 640], info
    # Real dark/night image with no artificial letterbox border.
    night = cv2.imread(str(PROJECT / "preprocessing_output/clean_det_v2/val/images/3226.jpg"))
    assert night is not None
    assert float(cv2.cvtColor(night, cv2.COLOR_BGR2GRAY).mean()) < 85.0
    info_night = detect_letterbox_content(night)
    assert info_night.get("applied") is False, info_night
    assert info_night.get("content_bbox") == [0, 0, 640, 640], info_night
    # When the content border detector does not fire, content_bbox must not
    # manufacture a touch even for a box at the canvas edge.
    assert TrafficSignVisionEngine._touches_content_edge(
        [0, 0, 10, 10], [0, 0, 640, 640], False
    ) is False
    # Process the no-border control with debug and verify no content edge is flagged.
    res = _engine().process_frame(no_border, {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
    debug = res.get("debug") or {}
    assert (debug.get("letterbox") or {}).get("applied") is False, debug.get("letterbox")
    assert debug.get("content_bbox") == [0, 0, 640, 640]
    entries = list(debug.get("yolo_proposals") or []) + list(debug.get("fallback_proposals") or [])
    for entry in entries:
        if entry.get("analysis"):
            assert entry.get("touches_content_edge") is False, entry
    print("  [OK] controls: no-border 3612 and dark/night 3226 keep full content_bbox; no fake touches_content_edge")


def test_raw_classifier_crop_priority_mode() -> None:
    eng = _engine()
    image = cv2.imread(str(PROJECT / "preprocessing_output/official82/val/images/1424.jpg"))
    assert image is not None
    # Both flags on: relative_classifier_crop must replace small_raw_pad and
    # must not call the small_raw_pad helper (no double/overlapping pad).
    calls: list[tuple] = []
    original = TrafficSignVisionEngine._relative_padded_raw_crop

    def _forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    eng._relative_padded_raw_crop = _forbidden
    try:
        res = eng.process_frame(
            image,
            {
                **UPLOAD_PARAMS,
                "relative_classifier_crop": True,
                "small_raw_pad": True,
                "debug": True,
                "debug_images": False,
            },
        )
    finally:
        del eng._relative_padded_raw_crop
    assert not calls, f"small_raw_pad helper was called despite relative_classifier_crop=True: {len(calls)}"
    debug = res.get("debug") or {}
    entries = list(debug.get("yolo_proposals") or []) + list(debug.get("fallback_proposals") or [])
    analysis_entries = [e for e in entries if e.get("analysis")]
    assert analysis_entries, "no proposal debug entries"
    for entry in analysis_entries:
        assert entry.get("raw_classifier_crop_mode") in (
            "relative_classifier_crop", "small_raw_pad", "exact_only", "not_reached"
        ), entry.get("raw_classifier_crop_mode")
    eligible = [
        e for e in analysis_entries
        if e.get("raw_classifier_crop_mode") != "not_reached"
        and 9 <= int(e.get("source_min_side") or 0) < 32
    ]
    assert eligible, "no 9..31 px proposal found in 1424 debug to test crop-mode priority"
    for entry in eligible:
        assert entry.get("raw_classifier_crop_mode") == "relative_classifier_crop", entry
        padding = entry.get("raw_classifier_padding") or {}
        assert padding.get("mode") == "relative_12pct_per_dim_min1", padding
    # Pure mode-selection helper: relative wins over small_raw_pad.
    assert TrafficSignVisionEngine._raw_classifier_crop_mode(
        relative_classifier_crop=True, small_raw_pad=True, source_min_side=12, has_exact=True
    ) == "relative_classifier_crop"
    assert TrafficSignVisionEngine._raw_classifier_crop_mode(
        relative_classifier_crop=False, small_raw_pad=True, source_min_side=12, has_exact=True
    ) == "small_raw_pad"
    assert TrafficSignVisionEngine._raw_classifier_crop_mode(
        relative_classifier_crop=False, small_raw_pad=True, source_min_side=40, has_exact=True
    ) == "exact_only"
    print("  [OK] relative_classifier_crop replaces small_raw_pad; raw_classifier_crop_mode debug explicit")


def run_all() -> int:
    tests = [
        test_red_1424_content_bbox_touches_edge,
        test_controls_no_border_and_night_not_content_edge,
        test_raw_classifier_crop_priority_mode,
    ]
    print("[FIX 07 POST-TRAIN AB TESTS]")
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
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 07 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 07 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
