"""Stage 3.5 P1 tests: board ROI/code arbitration and honest w211a residual.

Run (CPU only):
    VISION_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv\\Scripts\\python.exe ^
        backend\\tests\\test_stage3_5_p1_roi_arbitration.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.stage3_5_core import load_a4_params  # noqa: E402

GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
BOARD_EXPECTED = [
    ["W.208", "R.308b", "P.106a", "R.122"],
    ["W.201a", "W.210", "R.303", "P.139"],
]
_ENGINE: TrafficSignVisionEngine | None = None


def _engine() -> TrafficSignVisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    return _ENGINE


def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size, path
    return img


def _cells(dets: list[dict], w: int, h: int) -> dict[str, str]:
    mx, my = max(8, w // 20), max(8, h // 16)
    cw, ch = (w - 2 * mx) // 4, (h - 2 * my) // 2
    out: dict[str, str] = {}
    for d in dets:
        b = d["bbox_px"]
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        col, row = int((cx - mx) // max(1, cw)), int((cy - my) // max(1, ch))
        if 0 <= row < 2 and 0 <= col < 4:
            out[f"{row}:{col}"] = str(d.get("code") or "")
    return out


def test_preview_316_and_700_exact_8_of_8_review_only() -> None:
    eng = _engine()
    params = load_a4_params(False)
    for filename, w, h in (
        ("preview_316x166.png", 316, 166),
        ("preview_700x367.png", 700, 367),
    ):
        res = eng.process_frame(_load_bgr(GPU_DIR / filename), dict(params))
        dets = res["detections"]
        assert len(dets) == 8, (filename, [(d["code"], d["bbox_px"]) for d in dets])
        cells = _cells(dets, w, h)
        expected = {f"{r}:{c}": code for r, row in enumerate(BOARD_EXPECTED) for c, code in enumerate(row)}
        assert cells == expected, (filename, cells, expected)
        board = res.get("board") or {}
        assert board.get("rows") == 2 and board.get("cols") == 4 and board.get("count") == 8, board
        assert int(board.get("missing_cells") or 0) == 0, board
        for d in dets:
            assert d.get("board") is True and d.get("needs_review") is True and d.get("verified") is False, d
    print("  [OK] preview 316x166 + 700x367: exact 8/8 cells, board 2x4, review-only, no fake cells")


def test_preview_316_r308b_p139_decision_evidence() -> None:
    eng = _engine()
    img = _load_bgr(GPU_DIR / "preview_316x166.png")
    res = eng.process_frame(img, {**load_a4_params(False), "debug": True, "debug_images": False})
    dbg = res.get("debug") or {}
    props = (dbg.get("yolo_proposals") or []) + (dbg.get("fallback_proposals") or [])
    accepted = [p for p in props if p.get("status") == "accepted"]
    r308 = next((p for p in accepted if p.get("final_code") == "R.308b"), None)
    assert r308 is not None, [(p.get("final_code"), p.get("det_bbox")) for p in accepted]
    assert r308.get("yolo_code") == "R.301d" and (r308.get("cls_best") or {}).get("code") == "R.301f", r308
    assert (r308.get("face") or {}).get("symbol") == "R.308b", r308.get("face")
    p139 = next((p for p in accepted if p.get("final_code") == "P.139"), None)
    assert p139 is not None, [(p.get("final_code"), p.get("det_bbox")) for p in accepted]
    assert (p139.get("face") or {}).get("symbol") == "P.139", p139.get("face")
    trace = p139.get("decision_chain") or p139.get("trace") or []
    assert not any(e.get("event") == "icon_verifier" and e.get("to") == "P.112" for e in trace), trace
    print("  [OK] preview 316 arbitration evidence: R.308b from face/blue-disc family consensus; P.139 icon P.112 blocked")


def test_roi_controls_and_edge_unchanged() -> None:
    eng = _engine()
    params = load_a4_params(False)
    for filename, expected in (
        ("roi_R308b.png", "R.308b"),
        ("roi_W201a.png", "W.201a"),
        ("roi_P138.png", "P.138"),
    ):
        res = eng.process_frame(_load_bgr(GPU_DIR / filename), dict(params))
        dets = res.get("detections") or []
        assert len(dets) == 1 and dets[0]["code"] == expected, (filename, dets)
    # Edge-clipped 1424 still maps P.130 at content edge (not a board/ROI).
    edge = PROJECT / "preprocessing_output" / "official82" / "val" / "images" / "1424.jpg"
    if edge.is_file():
        res = eng.process_frame(_load_bgr(edge), dict(params))
        codes = {d["code"] for d in (res.get("detections") or [])}
        assert "P.130" in codes, codes
    print("  [OK] ROI R.308b/W.201a/P.138 + edge P.130 preserved")


def test_w211a_safety_invariants() -> None:
    eng = _engine()
    res = eng.process_frame(_load_bgr(REAL_IMAGES / "w211a-thuc-te (2).jpg"), load_a4_params(False))
    dets = res.get("detections") or []
    codes = {d["code"] for d in dets}
    assert "P.106a" in codes and not ({"DP.133", "IE.451", "I.422a"} & codes), sorted(codes)
    p106 = next(d for d in dets if d["code"] == "P.106a")
    assert p106["verified"] is True and p106["needs_review"] is False, p106
    others = [d for d in dets if d["code"] != "P.106a"]
    assert others, dets
    for d in others:
        assert d["verified"] is False and d["needs_review"] is True, d
    print(f"  [OK] w211a safety: P.106a verified, other candidates review-only; codes={sorted(codes)}")


def test_w211a_gt_code_accuracy_known_residual() -> None:
    """GT is P.106a + W.211a; do NOT accept W.221a as correct.

    Current C2 model predicts W.221a (review-only) for the warning box. This
    test intentionally remains a tracked failure until the model/data fix.
    """
    eng = _engine()
    res = eng.process_frame(_load_bgr(REAL_IMAGES / "w211a-thuc-te (2).jpg"), load_a4_params(False))
    codes = {d["code"] for d in (res.get("detections") or [])}
    assert "W.211a" in codes, f"GT W.211a not recognized; got {sorted(codes)}"


def run_all() -> int:
    print("[STAGE 3.5 P1 ROI / ARBITRATION + w211a TESTS]")
    tests = [
        test_preview_316_and_700_exact_8_of_8_review_only,
        test_preview_316_r308b_p139_decision_evidence,
        test_roi_controls_and_edge_unchanged,
        test_w211a_safety_invariants,
        test_w211a_gt_code_accuracy_known_residual,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    print(f"[SUMMARY] {len(tests) - failed}/{len(tests)} Stage 3.5 P1 checks passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
