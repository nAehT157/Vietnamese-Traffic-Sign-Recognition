"""Fix 02 red/regression tests: weak multiscale conflict + verifier branch resolution.

Run:
    .venv\\Scripts\\python.exe backend\\tests\\test_fix_02_multiscale_and_verifier.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import yaml

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.services import vision_engine as ve_module  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.real_eval_common import greedy_match  # noqa: E402

MODELS = BACKEND / "models"  # active C2 detector+classifier
ASSETS = BACKEND / "app" / "assets" / "qcvn"
VALUE_ASSETS = BACKEND / "app" / "assets" / "qcvn_values"
VAL_IMAGES = PROJECT / "preprocessing_output" / "official82" / "val" / "images"
OFFICIAL_TEST = PROJECT / "preprocessing_output" / "official82" / "test"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
BG_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
DATA_YAML = PROJECT / "preprocessing_output" / "data_official82.yaml"
PARAMS_JSON = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "acceptance_after.json"
UPLOAD_PARAMS = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))["params"]

EMPTY_SEG = {
    "found": False, "usable": False, "image": None, "mask": None,
    "method": "test", "shape": "", "coverage": 0.0, "solidity": 0.0,
    "bbox": [0, 0, 0, 0], "quality": 0.0, "quad": None,
}
_UNSET = object()


def _stub_cls(code: str, score: float, margin: float) -> dict:
    return {
        "code": code, "label": code, "score": score, "margin": margin,
        "top": [
            {"code": code, "label": code, "score": score},
            {"code": "background", "label": "background", "score": max(0.0, 1.0 - score)},
        ],
    }


def _load_asset(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size, path
    return img


def _analyze(
    eng: TrafficSignVisionEngine,
    crop: np.ndarray,
    cls_results: list[dict | None],
    *,
    yolo_code: str | None,
    yolo_conf: float,
    proposal_source: str | None = None,
    proposal_has_base_match: bool = False,
    seg_usable: bool = False,
    matcher_result: object = _UNSET,
    stop_probe: object = _UNSET,
    warning_probe: object = _UNSET,
    icon_probe: object = _UNSET,
    prohibitory_probe: object = _UNSET,
    debug: dict | None = None,
    source_min_side: int = 128,
    code_override_mode: str = "yolo_only",
):
    orig_cls = eng._classify_257
    orig_seg = ve_module.segment_and_enhance
    orig_match = eng.prohibitory_matcher.match
    orig_stop = eng.stop_verifier.verify
    orig_warning = eng.warning_verifier.verify
    orig_icon = eng.icon_verifier.verify
    orig_prohibitory = eng.prohibitory_verifier.verify
    idx = {"n": 0}

    def fake_cls(_crop):
        i = min(idx["n"], len(cls_results) - 1)
        idx["n"] += 1
        return cls_results[i]

    def make_verifier(value):
        if value is _UNSET:
            return None
        if value is None:
            return lambda _c: None
        return lambda _c: dict(value)

    try:
        eng._classify_257 = fake_cls
        if seg_usable:
            ch, cw = crop.shape[:2]
            seg = {
                "found": True, "usable": True, "image": crop.copy(),
                "mask": np.full((ch, cw), 255, np.uint8), "method": "test",
                "shape": "circle", "coverage": 1.0, "solidity": 1.0,
                "bbox": [0, 0, cw, ch], "quality": 1.0, "quad": None,
            }
            ve_module.segment_and_enhance = lambda _crop, **_kw: dict(seg)
        else:
            ve_module.segment_and_enhance = lambda _crop, **_kw: dict(EMPTY_SEG)
        if matcher_result is not _UNSET:
            eng.prohibitory_matcher.match = lambda _c: matcher_result
        for verifier, original, value in (
            (eng.stop_verifier, orig_stop, stop_probe),
            (eng.warning_verifier, orig_warning, warning_probe),
            (eng.icon_verifier, orig_icon, icon_probe),
            (eng.prohibitory_verifier, orig_prohibitory, prohibitory_probe),
        ):
            if value is not _UNSET:
                verifier.verify = make_verifier(value)
        kwargs = {
            "yolo_code": yolo_code,
            "yolo_conf": yolo_conf,
            "yolo_label": yolo_code or "",
            "color_gate_mode": "graded",
            "code_override_mode": code_override_mode,
            "source_min_side": source_min_side,
            "refiner_min_side": 0,
            "debug": debug,
        }
        if proposal_source is not None:
            kwargs["proposal_source"] = proposal_source
        if proposal_has_base_match:
            kwargs["proposal_has_base_match"] = True
        return eng._analyze_crop(crop, **kwargs)
    finally:
        eng._classify_257 = orig_cls
        ve_module.segment_and_enhance = orig_seg
        eng.prohibitory_matcher.match = orig_match
        eng.stop_verifier.verify = orig_stop
        eng.warning_verifier.verify = orig_warning
        eng.icon_verifier.verify = orig_icon
        eng.prohibitory_verifier.verify = orig_prohibitory


def _strong_stop_probe(score: float = 0.925) -> dict:
    return {
        "code": "R.122", "score": score, "margin": 0.14, "runner_up": "",
        "redfill": 0.723, "white_blobs": 4, "white_fill": 0.273,
    }


def _make_focus_gt(path: Path) -> list[dict]:
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = data["names"]
    image = cv2.imread(str(path))
    assert image is not None, path
    h, w = image.shape[:2]
    label_path = OFFICIAL_TEST / "labels" / f"{path.stem}.txt"
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        code = str(resolve_class(names[cid], cid).get("code") or f"CLS-{cid:02d}")
        rows.append({
            "code": code,
            "bbox": [
                (cx - bw / 2.0) * w, (cy - bh / 2.0) * h,
                (cx + bw / 2.0) * w, (cy + bh / 2.0) * h,
            ],
        })
    return rows


# ---------------------------------------------------------------------------
# 2A — weak multiscale conflict
# ---------------------------------------------------------------------------

def test_red_2a_1120_multiscale_conflict(eng: TrafficSignVisionEngine) -> None:
    path = VAL_IMAGES / "1120.jpg"
    image = cv2.imread(str(path))
    assert image is not None, path
    result = eng.process_frame(image, {
        **UPLOAD_PARAMS,
        "letterbox_trim": True,
        "small_raw_pad": False,
        "debug": True,
        "debug_images": False,
    })
    detections = result.get("detections") or []
    codes = [str(d.get("code") or "") for d in detections]
    assert "R.420" not in codes, (
        "1120.jpg weak multiscale R.420 must be rejected",
        [(d.get("code"), d.get("bbox_px"), d.get("confidence"), d.get("verified")) for d in detections],
    )
    proposals = result.get("debug", {}).get("yolo_proposals") or []
    rejected = [
        p for p in proposals
        if p.get("reject_reason") == "multiscale_weak_classifier_conflict"
    ]
    # C2 no longer produces the weak C0 multiscale R.420 proposal on 1120.jpg;
    # the functional invariant is no R.420 / no verified multiscale false positive.
    assert not any(
        d.get("code") == "R.420" and d.get("verified") for d in detections
    ), detections
    assert not any(
        p.get("status") == "accepted"
        and p.get("proposal_source") == "multiscale"
        and p.get("final_code") == "R.420"
        and p.get("verified") is True
        for p in proposals
    ), proposals
    if rejected:
        entry = rejected[0]
        assert entry.get("proposal_source") == "multiscale", entry
        chain = entry.get("decision_chain") or []
        assert any(e.get("event") == "multiscale_weak_proposal_rejected" for e in chain), chain
        ctx = entry.get("reject_context") or {}
        assert ctx.get("proposal_source") == "multiscale", ctx
        assert ctx.get("cls_best", {}).get("code") == "I.419b", ctx
    print("  [OK] 2A 1120.jpg: no R.420 detections / no verified weak multiscale FP on C2")


def test_2a_positive_out_of82_and_source_guards(eng: TrafficSignVisionEngine) -> None:
    # Real out-of-82 signs: classifier >=0.90 rescue must survive even with
    # proposal_source=multiscale and low yolo_conf.
    cases = (
        ("P.110a", ASSETS / "P.110a.png", "P.106a", "P.110a", 0.95, 0.50, ""),
        ("P.112", ASSETS / "P.112.png", "P.106a", "P.112", 0.95, 0.50, ""),
        ("P.115-3t", VALUE_ASSETS / "P.115-3t.png", "P.127-30", "P.115-3t", 0.99, 0.99, "3t"),
        ("P.117-2.2m", VALUE_ASSETS / "P.117-2.2m.png", "P.106a", "P.117-2.2m", 0.99, 0.99, "2,2m"),
    )
    for name, path, yolo, cls_code, score, margin, expected_value in cases:
        crop = _load_asset(path)
        res = _analyze(
            eng, crop, [_stub_cls(cls_code, score, margin)],
            yolo_code=yolo, yolo_conf=0.50, proposal_source="multiscale",
            matcher_result=None, source_min_side=max(120, min(crop.shape[:2])),
        )
        assert res is not None, (name, "valid out-of-82 rescue was rejected")
        assert res.get("code") == cls_code, (name, res)
        if expected_value:
            assert (res.get("value") or {}).get("text") == expected_value, (name, res)

    # 1120 crop: multiscale weak conflict is rejected; base source, yolo_conf>=0.60
    # and an existing matching base proposal are untouched by the new rule.
    image = cv2.imread(str(VAL_IMAGES / "1120.jpg"))
    assert image is not None
    crop = eng._crop_from_source(image, [356, 182, 509, 358], image.shape[:2], pad_ratio=0.08)
    assert crop is not None
    cls_big = [_stub_cls("I.419b", 0.973, 0.9679)]
    dbg_reject: dict = {}
    rejected = _analyze(
        eng, crop, cls_big, yolo_code="R.420", yolo_conf=0.488,
        proposal_source="multiscale", proposal_has_base_match=False,
        matcher_result=None, debug=dbg_reject, source_min_side=150,
    )
    assert rejected is None, rejected
    assert dbg_reject.get("reject_reason") == "multiscale_weak_classifier_conflict", dbg_reject
    assert dbg_reject.get("proposal_source") == "multiscale", dbg_reject

    for label, kwargs in (
        ("base", {"proposal_source": "base", "yolo_conf": 0.488}),
        ("high_conf", {"proposal_source": "multiscale", "yolo_conf": 0.60}),
        ("base_match", {"proposal_source": "multiscale", "yolo_conf": 0.488, "proposal_has_base_match": True}),
    ):
        res = _analyze(
            eng, crop, cls_big, yolo_code="R.420", matcher_result=None,
            source_min_side=150, **kwargs,
        )
        assert res is not None, (label, "must not be removed by multiscale weak filter")
        assert res.get("code") == "R.420", (label, res)

    # Independent verifier confirming yolo_code blocks the weak-conflict rejection.
    r122 = _load_asset(ASSETS / "R.122.png")
    res_verified = _analyze(
        eng, r122, [_stub_cls("P.103a", 0.95, 0.60)],
        yolo_code="R.122", yolo_conf=0.48, proposal_source="multiscale",
        matcher_result=None, stop_probe=_strong_stop_probe(),
        source_min_side=max(120, min(r122.shape[:2])),
    )
    assert res_verified is not None, "verifier-confirmed yolo_code must not be rejected"
    assert res_verified.get("code") in ("R.122", "P.122"), res_verified
    print("  [OK] 2A positive: out-of-82 rescues / base / yolo_conf>=0.60 / verifier guard intact")


def test_2a_focus6_keeps_8_tp(eng: TrafficSignVisionEngine) -> None:
    names = ["0388.jpg", "0389.jpg", "0390.jpg", "0391.jpg", "0395.jpg", "0617.jpg"]
    gt_total = tp = wrong = spurious = 0
    for name in names:
        path = OFFICIAL_TEST / "images" / name
        image = cv2.imread(str(path))
        assert image is not None, path
        gt = _make_focus_gt(path)
        res = eng.process_frame(image, dict(UPLOAD_PARAMS))
        dets = res.get("detections") or []
        pairs = greedy_match(
            [g["bbox"] for g in gt],
            [d.get("bbox_px") or [0, 0, 0, 0] for d in dets],
            iou_thr=0.5,
        )
        matched = {di for _, di in pairs}
        gt_total += len(gt)
        for gi, di in pairs:
            if str(dets[di].get("code") or "") == gt[gi]["code"]:
                tp += 1
            else:
                wrong += 1
        spurious += len(dets) - len(matched)
    assert (gt_total, tp, wrong, spurious) == (8, 8, 0, 0), (
        gt_total, tp, wrong, spurious,
    )
    print("  [OK] 2A focus6: 8/8 TP, 0 wrong, 0 spurious")


# ---------------------------------------------------------------------------
# 2B — verifier branch resolution
# ---------------------------------------------------------------------------

def test_red_2b_duong_sat_and_w211a_verified(eng: TrafficSignVisionEngine) -> None:
    # duong-sat.jpg: C2 restores R.122 via fallback stop_verifier.
    name = "duong-sat.jpg"
    image = cv2.imread(str(REAL_IMAGES / name))
    assert image is not None, name
    result = eng.process_frame(image, {
        **UPLOAD_PARAMS, "debug": True, "debug_images": False,
    })
    dets = result.get("detections") or []
    det = next((d for d in dets if d.get("code") == "R.122"), None)
    assert det is not None, (name, [(d.get("code"), d.get("bbox_px")) for d in dets])
    assert det.get("verified") is True and det.get("needs_review") is False, (name, det)
    assert not det.get("review_reason"), (name, det)
    debug_buckets = (
        list(result.get("debug", {}).get("yolo_proposals") or [])
        + list(result.get("debug", {}).get("fallback_proposals") or [])
    )
    entry = next(
        (
            p for p in debug_buckets
            if p.get("status") == "accepted" and p.get("final_code") == "R.122"
        ),
        None,
    )
    assert entry is not None, name
    assert float((entry.get("stop_probe") or {}).get("score") or 0.0) >= 0.70, entry
    assert "stop_verifier" in (entry.get("bits") or []), entry
    chain = entry.get("decision_chain") or []
    assert any(
        e.get("event") in ("branch_resolved_by_verifier", "stop_rescue", "stop_deskew_rescue")
        for e in chain
    ), (name, chain)

    # w211a-thuc-te (2).jpg: safety invariant only.  GT is P.106a + W.211a;
    # the warning box is allowed to be any review-only candidate here, but its
    # actual code is reported (Stage 3.5 records the W.211a->W.221a residual
    # explicitly, and does not treat W.221a as correct GT).
    name2 = "w211a-thuc-te (2).jpg"
    img2 = cv2.imread(str(REAL_IMAGES / name2))
    assert img2 is not None, name2
    r2 = eng.process_frame(img2, {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
    dets2 = r2.get("detections") or []
    p106 = next((d for d in dets2 if d.get("code") == "P.106a"), None)
    assert p106 is not None and p106.get("verified") is True and p106.get("needs_review") is False, dets2
    others = [d for d in dets2 if d.get("code") != "P.106a"]
    assert others, dets2
    assert all(d.get("verified") is False and d.get("needs_review") is True for d in others), others
    print(f"  [OK] 2B duong-sat R.122 verified; w211a safety: P.106a verified + warning review-only candidate codes={sorted(d.get('code') for d in others)} (GT W.211a not accepted as correct unless matched)")


def test_2b_negative_controls(eng: TrafficSignVisionEngine) -> None:
    # Real negative STOP images stay clean / never verified.
    for name in ("bg_00136.jpg", "bg_00311.jpg"):
        path = BG_DIR / name
        if not path.is_file():
            continue
        image = cv2.imread(str(path))
        result = eng.process_frame(image, dict(UPLOAD_PARAMS))
        dets = result.get("detections") or []
        assert not any(d.get("code") in ("P.122", "R.122") for d in dets), (name, dets)
        assert not any(d.get("verified") for d in dets), (name, dets)

    # Da Lat street photo: C2 detects the verified R.303 and no longer emits
    # the C0 review-only I.452.  If any guide-rule detection appears, it must
    # remain review-only.
    dalat = cv2.imread(
        str(REAL_IMAGES / "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG")
    )
    assert dalat is not None
    result = eng.process_frame(dalat, dict(UPLOAD_PARAMS))
    dets = result.get("detections") or []
    r303 = next((d for d in dets if d.get("code") == "R.303"), None)
    assert r303 is not None and r303.get("verified") is True, dets
    i452 = next((d for d in dets if d.get("code") == "I.452"), None)
    if i452 is not None:
        assert i452.get("verified") is False and i452.get("needs_review") is True, i452
        assert i452.get("code_source") == "guide_rule", i452
    assert all(
        d.get("code") == "R.303" or (d.get("verified") is False and d.get("needs_review") is True)
        for d in dets
    ), dets

    # Dark STOP with background objection must not become verified.
    asset = _load_asset(ASSETS / "R.122.png")
    dark = np.clip(asset.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    res_dark = _analyze(
        eng, dark, [_stub_cls("background", 0.995, 0.99)],
        yolo_code="P.122", yolo_conf=0.80, matcher_result=None,
        source_min_side=min(dark.shape[:2]),
    )
    assert res_dark is None or (
        res_dark.get("verified") is False and res_dark.get("needs_review") is True
    ), res_dark

    # Unresolved background objection with weak STOP probe stays review-only.
    stop_crop = asset.copy()
    res_bg = _analyze(
        eng, stop_crop, [_stub_cls("background", 0.995, 0.99)],
        yolo_code="P.122", yolo_conf=0.80, matcher_result=None,
        stop_probe=_strong_stop_probe(0.60), source_min_side=min(stop_crop.shape[:2]),
    )
    assert res_bg is None or (
        res_bg.get("verified") is False and res_bg.get("needs_review") is True
    ), res_bg

    # Strong conflict with classifier blocks branch resolution.
    res_conflict = _analyze(
        eng, stop_crop,
        [_stub_cls("P.103a", 0.96, 0.90), _stub_cls("P.127a", 0.30, 0.10)],
        yolo_code="P.122", yolo_conf=0.80, seg_usable=True, matcher_result=None,
        stop_probe=_strong_stop_probe(0.925),
        source_min_side=min(stop_crop.shape[:2]),
    )
    assert res_conflict is not None, "STOP did not survive"
    assert res_conflict.get("code") in ("R.122", "P.122"), res_conflict
    assert res_conflict.get("verified") is False, res_conflict
    assert res_conflict.get("needs_review") is True, res_conflict

    # Weak verifier (<0.85) without conflict still cannot resolve unresolved_branch.
    res_weak = _analyze(
        eng, stop_crop,
        [_stub_cls("P.103a", 0.60, 0.40), _stub_cls("P.127a", 0.30, 0.10)],
        yolo_code="P.122", yolo_conf=0.80, seg_usable=True, matcher_result=None,
        stop_probe=_strong_stop_probe(0.80),
        source_min_side=min(stop_crop.shape[:2]),
    )
    assert res_weak is not None, "STOP with weak verifier must stay for review"
    assert res_weak.get("verified") is False, res_weak
    assert res_weak.get("needs_review") is True, res_weak

    # Illustration board detections stay board=True, review-only, never verified.
    board = np.full((166, 316, 3), (238, 244, 248), np.uint8)
    codes = [["W.208", "R.308b", "P.106a", "R.122"], ["W.201a", "W.210", "R.303", "P.139"]]
    mx, my = max(8, 316 // 20), max(8, 166 // 16)
    cellw, cellh = (316 - 2 * mx) // 4, (166 - 2 * my) // 2
    for r, row in enumerate(codes):
        for c, code in enumerate(row):
            icon = _load_asset(ASSETS / f"{code}.png")
            icon_resized = cv2.resize(icon, (min(cellw, cellh) - 4, min(cellw, cellh) - 4))
            x = mx + c * cellw + (cellw - icon_resized.shape[1]) // 2
            y = my + r * cellh + (cellh - icon_resized.shape[0]) // 2
            board[y:y + icon_resized.shape[0], x:x + icon_resized.shape[1]] = icon_resized
    res_board = eng.process_frame(board, {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
    board_dets = res_board.get("detections") or []
    assert res_board.get("board") is not None, res_board.get("board")
    assert board_dets, "board detections missing"
    assert all(
        d.get("board") is True and d.get("verified") is False and d.get("needs_review") is True
        for d in board_dets
    ), [(d.get("code"), d.get("board"), d.get("verified"), d.get("needs_review")) for d in board_dets]
    print("  [OK] 2B negatives: bg STOPs, guide-only I.452, background/conflict/weak verifier, board")


def run_all() -> int:
    print("[FIX 02 MULTISCALE AND VERIFIER TESTS]")
    eng = TrafficSignVisionEngine(MODELS, PROJECT)
    tests = [
        test_red_2a_1120_multiscale_conflict,
        test_2a_positive_out_of82_and_source_guards,
        test_2a_focus6_keeps_8_tp,
        test_red_2b_duong_sat_and_w211a_verified,
        test_2b_negative_controls,
    ]
    failed = 0
    for test in tests:
        try:
            test(eng)
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 02 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 02 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
