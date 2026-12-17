"""Regression tests for v7 post-deployment fixes (reproduce before fix).

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_v7_regressions.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.catalog import resolve_yolo_label  # noqa: E402
from app.services import vision_engine as ve_module  # noqa: E402
from app.services.face_evidence import inspect_face  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

MODELS = BACKEND / "models"  # active C2 detector+classifier
ASSETS = BACKEND / "app" / "assets" / "qcvn"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
FIXES_DIR = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15"
BG_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
REAL = PROJECT / "dataset" / "real_eval" / "images"

UPLOAD_PARAMS = {
    "detector_mode": "yolo",
    "yolo_conf": 0.45,
    "yolo_iou": 0.45,
    "yolo_imgsz": 640,
    "agnostic_nms": True,
    "enable_bilateral": True,
    "bilateral_d": 5,
    "sigma_color": 40,
    "sigma_space": 40,
    "enable_clahe": True,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "noise_sigma": 0,
    "blur_kernel": 1,
    "brightness_shift": 0,
    "rotate_deg": 0,
    "fast_stream": False,
    "debug": True,
    "debug_images": False,
}
BOARD_EXPECTED = [
    ["W.208", "R.308b", "P.106a", "R.122"],
    ["W.201a", "W.210", "R.303", "P.139"],
]


def load_asset(code: str) -> np.ndarray:
    path = ASSETS / f"{code}.png"
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, path
    return img


def tight_icon(code: str, size: int = 120) -> np.ndarray:
    canvas = size + 16
    img = np.full((canvas, canvas, 3), (238, 244, 248), np.uint8)
    icon = cv2.resize(load_asset(code), (size, size), interpolation=cv2.INTER_AREA)
    img[8:8 + size, 8:8 + size] = icon
    return img


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match_cells(detections: list[dict], width: int, height: int) -> dict[str, str]:
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    out: dict[str, str] = {}
    for det in detections:
        x1, y1, x2, y2 = det["bbox_px"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        col = int((cx - mx) // max(1, cellw))
        row = int((cy - my) // max(1, cellh))
        if 0 <= row < 2 and 0 <= col < 4:
            out[f"{row}:{col}"] = det["code"]
    return out


def analyze_stub(
    eng: TrafficSignVisionEngine,
    crop: np.ndarray,
    *,
    yolo_code: str | None = None,
    yolo_conf: float = 0.0,
    fallback: bool = False,
    yolo_present: bool = False,
    cls_code: str = "background",
    cls_score: float = 0.995,
    cls_margin: float = 0.99,
    source_min_side: int = 0,
):
    original_cls = eng._classify_257
    original_match = eng.prohibitory_matcher.match
    original_seg = ve_module.segment_and_enhance
    try:
        eng._classify_257 = lambda _crop: {
            "code": cls_code, "label": cls_code, "score": cls_score, "margin": cls_margin,
            "top": [{"code": cls_code, "label": cls_code, "score": cls_score}],
        }
        eng.prohibitory_matcher.match = lambda _crop: None
        ve_module.segment_and_enhance = lambda _crop, **_kw: {
            "found": False, "usable": False, "image": None, "mask": None,
            "method": "test", "shape": "", "coverage": 0.0, "solidity": 0.0,
            "bbox": [0, 0, 0, 0], "quality": 0.0, "quad": None,
        }
        return eng._analyze_crop(
            crop,
            yolo_code=yolo_code,
            yolo_conf=yolo_conf,
            yolo_label=yolo_code or "",
            fallback=fallback,
            yolo_present=yolo_present,
            color_gate_mode="graded",
            code_override_mode="yolo_only",
            source_min_side=source_min_side or int(min(crop.shape[:2])),
            refiner_min_side=48,
            debug={},
        )
    finally:
        eng._classify_257 = original_cls
        eng.prohibitory_matcher.match = original_match
        ve_module.segment_and_enhance = original_seg


def test_user_preview_and_rois(eng: TrafficSignVisionEngine) -> None:
    manifest_path = FIXES_DIR / "acceptance_after.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8")).get("manifest") or {})
    for name in ("preview_316x166", "preview_700x367", "roi_R308b", "roi_W201a", "roi_P138"):
        path = GPU_DIR / f"{name}.png"
        if not path.is_file():
            print(f"  [MISSING] {path}")
            continue
        expected_sha = manifest.get(name)
        assert expected_sha is None or sha256_file(path) == expected_sha, (name, "sha256 mismatch")
    for name, (width, height) in (
        ("preview_316x166", (316, 166)),
        ("preview_700x367", (700, 367)),
    ):
        path = GPU_DIR / f"{name}.png"
        if not path.is_file():
            continue
        image = cv2.imread(str(path))
        assert image is not None and (image.shape[1], image.shape[0]) == (width, height), path
        result = eng.process_frame(image, dict(UPLOAD_PARAMS))
        detections = result["detections"]
        assert len(detections) == 8, (name, [(d["code"], d["bbox_px"]) for d in detections])
        cells = match_cells(detections, width, height)
        assert len(cells) == 8, (name, cells)
        # Stage 3.5 P1: both 316x166 and 700x367 user boards must spell all
        # 8 cells correctly (R.308b + P.139 fixed by within-family symbol
        # arbitration), stay board=True / review-only, and keep a 2x4 board.
        for row, codes in enumerate(BOARD_EXPECTED):
            for col, code in enumerate(codes):
                assert cells.get(f"{row}:{col}") == code, (name, row, col, cells)
        board = result.get("board")
        assert board is not None and board.get("count") == 8, (name, board)
        assert board.get("rows") == 2 and board.get("cols") == 4, (name, board)
        for det in detections:
            assert det.get("board") is True, (name, det)
            assert det.get("needs_review") is True, (name, det)
            assert det.get("verified") is False, (name, det)
    for name, code in (("roi_R308b", "R.308b"), ("roi_W201a", "W.201a"), ("roi_P138", "P.138")):
        path = GPU_DIR / f"{name}.png"
        if not path.is_file():
            continue
        result = eng.process_frame(cv2.imread(str(path)), dict(UPLOAD_PARAMS))
        detections = result["detections"]
        assert len(detections) == 1, (name, [(d["code"], d["bbox_px"]) for d in detections])
        assert detections[0]["code"] == code, (name, detections[0])
    print("  [OK] user preview 8/8 + board flags on both sizes; three single ROIs restored")


def test_partial_board_missing_cell(eng: TrafficSignVisionEngine) -> None:
    # Same user screenshot: remove one detected cell by blanking its area.
    # The remaining boxes must still be protected as an incomplete illustration board.
    image = cv2.imread(str(GPU_DIR / "preview_700x367.png"))
    partial = image.copy()
    partial[30:163, 199:334] = (175, 249, 255)  # blank R.308b cell background (BGR)
    result = eng.process_frame(partial, dict(UPLOAD_PARAMS))
    detections = result["detections"]
    assert detections, "partial board detections missing"
    assert all(d.get("board") is True for d in detections), [
        (d["code"], d.get("board")) for d in detections
    ]
    assert all(d.get("needs_review") is True and d.get("verified") is False for d in detections), [
        (d["code"], d.get("needs_review"), d.get("verified")) for d in detections
    ]
    assert result.get("board") is not None, result.get("board")
    assert all(d.get("code") != "R.308b" for d in detections), "must not invent the missing cell"

    # Exact missed-box scenario: keep the original 700x367 image untouched
    # (the missing icon is still visible) and drop each of the 8 detections one
    # at a time before calling _detect_sign_board directly.
    full = eng.process_frame(image, dict(UPLOAD_PARAMS))
    full_dets = full["detections"]
    assert len(full_dets) == 8, [(d["code"], d["bbox_px"]) for d in full_dets]
    for drop_idx, dropped in enumerate(full_dets):
        remaining = [d for i, d in enumerate(full_dets) if i != drop_idx]
        board = eng._detect_sign_board(remaining, image)
        assert board is not None, (drop_idx, dropped.get("code"), dropped.get("bbox_px"))
        assert board.get("rows") == 2 and board.get("cols") == 4, (dropped.get("code"), board)
        assert board.get("count") == 7 and board.get("missing_cells") == 1, (
            dropped.get("code"), board
        )
    print("  [OK] partial illustration board still protected; drop-any-one-of-8 on original image detected as 2x4 with 1 missing cell; no missing cell invented")


def test_stop_negative_images(eng: TrafficSignVisionEngine) -> None:
    for name in ("bg_00136.jpg", "bg_00311.jpg"):
        path = BG_DIR / name
        if not path.is_file():
            print(f"  [MISSING] {path}")
            continue
        result = eng.process_frame(cv2.imread(str(path)), dict(UPLOAD_PARAMS))
        detections = result["detections"]
        assert not any(d["code"] in ("P.122", "R.122") for d in detections), (name, detections)
        assert not any(d.get("verified") for d in detections), (name, detections)

    path44 = BG_DIR / "bg_00044.jpg"
    if path44.is_file():
        result44 = eng.process_frame(cv2.imread(str(path44)), dict(UPLOAD_PARAMS))
        assert not any(d["code"] == "IE.465" for d in result44["detections"]), result44["detections"]
    print("  [OK] raincoat / taillight rejected instead of verified P.122; bg_00044 not IE.465")


def test_stop_controls(eng: TrafficSignVisionEngine) -> None:
    # Classifier strongly says background on a real STOP: independent shape+text
    # verification must still allow a real STOP through, and uncertain dark/clipped
    # STOP must stay review-only rather than verified.
    asset = load_asset("R.122")
    crop = np.full((160, 160, 3), (238, 244, 248), np.uint8)
    crop[16:144, 16:144] = asset
    result = analyze_stub(
        eng, crop, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
        cls_score=0.995, cls_margin=0.99, source_min_side=128,
    )
    assert result is not None, "real STOP must not be dropped when classifier says background"
    assert result["code"] in ("R.122", "P.122"), result
    assert result.get("verified") is True, result
    assert "stop_verifier" in result.get("bits", []), result

    tilted = cv2.warpAffine(crop, cv2.getRotationMatrix2D((80, 80), 15, 1.0), (160, 160),
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(238, 244, 248))
    res_tilt = analyze_stub(
        eng, tilted, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
        cls_score=0.995, cls_margin=0.99, source_min_side=128,
    )
    assert res_tilt is not None and res_tilt["code"] in ("R.122", "P.122"), res_tilt

    dark = np.clip(crop.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    res_dark = analyze_stub(
        eng, dark, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
        cls_score=0.995, cls_margin=0.99, source_min_side=128,
    )
    assert res_dark is not None, "dark STOP with sign shape should stay for review"
    assert res_dark.get("verified") is False and res_dark.get("needs_review") is True, res_dark

    # Negative controls (raincoat / taillight crops) with the same classifier objection.
    for name, box in (("bg_00136.jpg", [152, 19, 249, 127]), ("bg_00311.jpg", [0, 6, 148, 173])):
        img = cv2.imread(str(BG_DIR / name))
        if img is None:
            continue
        x1, y1, x2, y2 = box
        bad = img[y1:y2, x1:x2]
        res_bad = analyze_stub(
            eng, bad, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
            cls_score=0.995, cls_margin=0.99, source_min_side=int(min(bad.shape[:2])),
        )
        assert res_bad is None or (
            res_bad.get("verified") is False and res_bad.get("needs_review") is True
        ), (name, res_bad)

    # Border-attached and small STOP must not be rejected either.
    edge = cv2.copyMakeBorder(asset, 0, 12, 0, 12, cv2.BORDER_CONSTANT, value=(238, 244, 248))
    for label, sample in (("edge", edge), ("small", cv2.resize(asset, (48, 48)))):
        res_sample = analyze_stub(
            eng, sample, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
            cls_score=0.995, cls_margin=0.99, source_min_side=int(min(sample.shape[:2])),
        )
        assert res_sample is not None and res_sample["code"] in ("R.122", "P.122"), (label, res_sample)
        assert res_sample.get("verified") is True, (label, res_sample)

    # Synthetic non-STOP red circle with a single white bar must never verify.
    logo = np.full((128, 128, 3), 255, np.uint8)
    cv2.circle(logo, (64, 64), 56, (30, 30, 220), -1)
    cv2.rectangle(logo, (20, 55), (108, 73), (255, 255, 255), -1)
    res_logo = analyze_stub(
        eng, logo, yolo_code="P.122", yolo_conf=0.80, cls_code="background",
        cls_score=0.995, cls_margin=0.99, source_min_side=128,
    )
    assert res_logo is None or res_logo.get("verified") is False, res_logo

    # A genuine non-STOP sign with classifier background objection is kept for
    # review (not blanket-dropped) and never verified/voice.
    p130 = tight_icon("P.130", 120)
    res_other = analyze_stub(
        eng, p130, yolo_code="P.130", yolo_conf=0.85, cls_code="background",
        cls_score=0.995, cls_margin=0.99, source_min_side=120,
    )
    assert res_other is not None and res_other["code"] == "P.130", res_other
    assert res_other.get("verified") is False and res_other.get("needs_review") is True, res_other
    assert res_other.get("classifier_objection", {}).get("score") == 0.995, res_other
    print("  [OK] STOP controls: bright/tilted/edge/small survive, dark review-only, raincoat/taillight/logo never verified; non-STOP keeps objection review-only")


def test_r308b_symbol_and_controls(eng: TrafficSignVisionEngine) -> None:
    assert inspect_face(tight_icon("R.308b", 160)).symbol == "R.308b"
    assert inspect_face(tight_icon("R.308a", 160)).symbol == "R.308a"
    assert inspect_face(tight_icon("R.301f", 160)).symbol == "R.301f"
    for code in ("I.408", "I.409"):
        face = inspect_face(tight_icon(code, 160))
        assert face.shape == "blue_panel" and face.symbol == "", (code, face)
    blue_circle = np.full((140, 140, 3), (238, 244, 248), np.uint8)
    cv2.circle(blue_circle, (70, 70), 58, (200, 90, 20), -1)
    cv2.circle(blue_circle, (70, 70), 58, (250, 250, 250), 4)
    face_plain = inspect_face(blue_circle)
    assert face_plain.symbol != "R.308b", face_plain

    # A low-score R.308b (0.53) with the independent arrow+branch+bar symbol is
    # accepted through face_check, without lowering the global 0.60 gate.
    crop = tight_icon("R.308b", 120)
    res = analyze_stub(
        eng, crop, fallback=True, yolo_present=True, cls_code="R.308b",
        cls_score=0.53, cls_margin=0.29, source_min_side=120,
    )
    assert res is not None and res["code"] == "R.308b", res
    assert "face_check" in res.get("bits", []), res

    # Plain blue disc / wrong symbol with the same low score must not get R.308b.
    res_bad = analyze_stub(
        eng, blue_circle, fallback=True, yolo_present=True, cls_code="R.308b",
        cls_score=0.53, cls_margin=0.29, source_min_side=128,
    )
    assert res_bad is None, res_bad
    print("  [OK] R.308b independent arrow/branch/bar symbol accepted; R.308a/R.301f/I.408/I.409/plain disc distinct")


def test_p139_decision_chain(eng: TrafficSignVisionEngine) -> None:
    preview_path = GPU_DIR / "preview_700x367.png"
    if not preview_path.is_file():
        print(f"  [MISSING] {preview_path}")
    else:
        image = cv2.imread(str(preview_path))
        crop = eng._crop_from_source(image, [552, 213, 678, 339], image.shape[:2], pad_ratio=0.08)
        debug: dict = {}
        original_cls = eng._classify_257
        try:
            eng._classify_257 = lambda _crop: {
                "code": "P.139", "label": "P.139", "score": 0.5804, "margin": 0.2865,
                "top": [
                    {"code": "P.139", "label": "P.139", "score": 0.5804},
                    {"code": "P.136", "label": "P.136", "score": 0.2949},
                ],
            }
            res = eng._analyze_crop(
                crop, yolo_code="P.124e", yolo_conf=0.54,
                yolo_label="Cấm ô tô rẽ trái và quay đầu xe",
                color_gate_mode="graded", code_override_mode="yolo_only",
                source_min_side=126, refiner_min_side=48, debug=debug,
            )
        finally:
            eng._classify_257 = original_cls
        assert res is not None and res["code"] == "P.139", res
        assert "icon_verifier" not in res.get("bits", []), res
        assert "matcher" in res.get("bits", []), res
        chain = debug.get("decision_chain") or debug.get("trace") or []
        assert any(e.get("event") == "matcher" and e.get("to") == "P.139" for e in chain), chain
        assert any(
            e.get("event") == "icon_verifier_blocked"
            and e.get("candidate") == "P.112"
            and e.get("to") == "P.139"
            for e in chain
        ), chain
        scores = debug.get("code_scores") or {}
        icon_scores = (scores.get("icon") or {}).get("scores") or {}
        assert "P.112" in icon_scores and icon_scores.get("P.112", 0) > 0.35, scores
        matcher_scores = (scores.get("matcher") or {}).get("scores") or {}
        assert matcher_scores.get("P.139", 0) > matcher_scores.get("P.112", 1), scores

    # Preserve honest P.112 and the P.136/P.138/P.139/P.124c/d/e/P.104/P.110a families.
    cases = [
        ("P.112", "P.124c", "P.112"),
        ("P.136", "P.124e", "P.136"),
        ("P.138", "P.124e", "P.138"),
        ("P.139", "P.124e", "P.139"),
        ("P.124c", "P.124c", "P.124c"),
        ("P.124d", "P.124d", "P.124d"),
        ("P.124e", "P.124e", "P.124e"),
        ("P.104", "P.106a", "P.104"),
        ("P.110a", "P.106a", "P.110a"),
    ]
    for asset, yolo, expected in cases:
        res = eng._analyze_crop(
            tight_icon(asset, 120), yolo_code=yolo, yolo_conf=0.80,
            yolo_label=yolo, color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=120, refiner_min_side=48,
        )
        assert res is not None and res["code"] == expected, (asset, yolo, res)
    print("  [OK] P.139 preserved with decision chain/scores; P.112/P.136/P.138/P.139/P.124/P.104/P.110a intact")


def run_all() -> None:
    print("[V7 REGRESSION TESTS]")
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    test_user_preview_and_rois(eng)
    test_partial_board_missing_cell(eng)
    test_stop_negative_images(eng)
    test_stop_controls(eng)
    test_r308b_symbol_and_controls(eng)
    test_p139_decision_chain(eng)
    print("[SUMMARY] v7 regression checks passed.")


if __name__ == "__main__":
    run_all()
