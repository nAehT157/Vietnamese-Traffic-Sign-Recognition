"""Stage 3.5 P0 tests: contested speed values, OCR statuses, API/UI contract.

Run (CPU only):
    VISION_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv\\Scripts\\python.exe ^
        backend\\tests\\test_stage3_5_p0_speed_contract.py
"""
from __future__ import annotations

import io
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services import vision_engine as ve_module  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

CLEAN_TRAIN_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "train" / "images"
VALUES = BACKEND / "app" / "assets" / "qcvn_values"
TARGET5 = ("3706.jpg", "3717.jpg", "3741.jpg", "3753.jpg", "3755.jpg")
CONFLICT2 = ("3715.jpg", "4393.jpg")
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


def _vote(source: str, value: str, conf: float, usable: bool = True,
          accepted: bool = True, reason: str = "") -> dict:
    return {
        "source": source,
        "value": value,
        "suffix": "",
        "confidence": round(float(conf), 3),
        "usable": bool(usable),
        "accepted": bool(accepted),
        "reason": reason,
        "raw_text": "",
    }


def _value_result(
    votes: list[dict],
    *,
    ocr_text: str = "",
    ocr_conf: float = 0.0,
    source: str = "digit_template",
    value: str = "",
    code: str = "P.127-80",
) -> dict:
    top_conf = float(ocr_conf) if source in ("ocr", "ocr+digit") else 0.8
    return {
        "text": f"{value} km/h" if value else "",
        "value": value,
        "code": code,
        "source": source,
        "confidence": round(top_conf, 3),
        "usable": bool(value),
        "conflict": False,
        "independent": False,
        "votes": [dict(v) for v in votes],
        "ocr_text": ocr_text,
        "ocr_confidence": round(float(ocr_conf), 3),
        "rejection_reasons": [],
        "static_value": code.split("-", 1)[1] if "-" in code else "",
    }


def _run_mock_audit(ocr_mode: str, *, digit_value: str = "60",
                    digit_conf: float = 0.80, digit_usable: bool = True,
                    ocr_max_calls: int = 3):
    eng = _engine()
    crop = cv2.resize(_load_bgr(VALUES / "P.127-80.png"), (96, 96), interpolation=cv2.INTER_AREA)
    orig_cls = eng._classify_257
    orig_match = eng.prohibitory_matcher.match
    orig_read = ve_module.read_sign_value
    debug: dict = {}
    calls: list[str] = []
    digit_vote = _vote("digit_template", digit_value, digit_conf, digit_usable)
    classifier_vote = _vote("classifier_value", "80", 0.99, True, True, "classifier_specific_value_class")

    def fake_read(_crop, code, use_ocr=True):
        calls.append("ocr" if use_ocr else "digit")
        if not use_ocr:
            return _value_result([classifier_vote, digit_vote], source="classifier_value", value="80", code=code)
        if ocr_mode == "error":
            raise RuntimeError("simulated OCR failure")
        if ocr_mode == "empty":
            return _value_result([classifier_vote, digit_vote], ocr_text="", ocr_conf=0.0,
                                 source="classifier_value", value="80", code=code)
        if ocr_mode == "weak":
            weak = _vote("ocr", "60", 0.55, usable=True, accepted=False, reason="below_audit_conf")
            return _value_result([classifier_vote, digit_vote, weak], ocr_text="60", ocr_conf=0.55,
                                 source="ocr", value="60", code=code)
        if ocr_mode == "confirmed":
            ok_ocr = _vote("ocr", "80", 0.90, usable=True, accepted=True, reason="ocr_speed")
            return _value_result([classifier_vote, digit_vote, ok_ocr], ocr_text="80", ocr_conf=0.90,
                                 source="ocr", value="80", code=code)
        if ocr_mode == "opposed":
            bad_ocr = _vote("ocr", "60", 0.86, usable=True, accepted=True, reason="ocr_speed")
            return _value_result([classifier_vote, digit_vote, bad_ocr], ocr_text="60", ocr_conf=0.86,
                                 source="ocr", value="60", code=code)
        return _value_result([classifier_vote, digit_vote], ocr_text="", ocr_conf=0.0,
                             source="classifier_value", value="80", code=code)

    try:
        eng._classify_257 = lambda _crop: {
            "code": "P.127-80", "label": "P.127-80", "score": 0.99, "margin": 0.90,
            "top": [{"code": "P.127-80", "label": "P.127-80", "score": 0.99}],
        }
        eng.prohibitory_matcher.match = lambda _crop: None
        ve_module.read_sign_value = fake_read
        eng._ocr_calls = 0
        eng._ocr_max_calls = ocr_max_calls
        res = eng._analyze_crop(
            crop,
            yolo_code="P.127-80", yolo_conf=0.95, yolo_label="Giới hạn tốc độ 80km/h",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=96, refiner_min_side=48, debug=debug,
        )
    finally:
        eng._classify_257 = orig_cls
        eng.prohibitory_matcher.match = orig_match
        ve_module.read_sign_value = orig_read
    return res, debug, calls


def test_mocked_speed_audit_statuses_and_votes() -> None:
    # 1) Strong digit contradiction + OCR empty => conflict, keep candidate code, votes/reason present.
    res, debug, calls = _run_mock_audit("empty")
    assert res is not None and res["code"] == "P.127-80", res
    assert res["verified"] is False and res["needs_review"] is True, res
    assert res["review_reason"] == "value_conflict", res
    ev = res["value_evidence"]
    assert ev["conflict"] is True and res["value_conflict"] is True, res
    assert res["value"]["text"] == "80 km/h" and res["value"]["value"] == "80", res
    srcs = {(v["source"], v["value"]) for v in ev["votes"]}
    assert ("classifier_value", "80") in srcs and ("digit_template", "60") in srcs, srcs
    assert all(v["accepted"] is False for v in ev["votes"]), ev["votes"]
    audit = debug["speed_value_audit"]
    assert audit["outcome"] == "conflict" and audit["ocr_status"] == "empty", audit
    assert audit["conflict_trigger"] == "digit_template_contradicts_ocr_unresolved", audit
    chain = debug.get("decision_chain") or debug.get("trace") or []
    conflict_ev = next(
        (e for e in chain if e.get("event") == "speed_value_audit_conflict"), None
    )
    assert conflict_ev is not None, chain
    assert conflict_ev.get("trigger") == "digit_template_contradicts_ocr_unresolved", conflict_ev
    assert conflict_ev.get("ocr_status") == "empty", conflict_ev
    assert calls == ["digit", "ocr"], calls

    # 2) Digit contradiction + OCR weak (below audit threshold) => still conflict, not confirmed.
    res, debug, _ = _run_mock_audit("weak")
    assert res["verified"] is False and res["review_reason"] == "value_conflict", res
    assert debug["speed_value_audit"]["ocr_status"] == "weak", debug["speed_value_audit"]
    assert res["value_evidence"]["conflict"] is True

    # 3) OCR error is distinguished from empty/weak and cannot verify the sign.
    res, debug, _ = _run_mock_audit("error")
    assert res["verified"] is False and res["review_reason"] == "value_conflict", res
    audit = debug["speed_value_audit"]
    assert audit["ocr_status"] == "error" and audit["ocr_error"] == "RuntimeError", audit
    assert audit["outcome"] == "conflict", audit

    # 4) OCR budget exhausted: no second OCR call, status recorded, conflict remains review-only.
    res, debug, calls = _run_mock_audit("empty", ocr_max_calls=0)
    assert res["verified"] is False and res["review_reason"] == "value_conflict", res
    audit = debug["speed_value_audit"]
    assert audit["ocr_called"] is False and audit["ocr_status"] == "budget_exhausted", audit
    assert calls == ["digit"], calls

    # 5) OCR confirms the neural code => resolves the digit-template contradiction, verified stays true.
    res, debug, _ = _run_mock_audit("confirmed")
    assert res is not None and res["code"] == "P.127-80", res
    assert res["verified"] is True and res["needs_review"] is False, res
    assert res["review_reason"] == "" and res["value_conflict"] is False, res
    audit = debug["speed_value_audit"]
    assert audit["outcome"] == "confirmed_ocr" and audit["ocr_status"] == "confirmed", audit
    assert audit["ocr_value"] == "80" and audit["ocr_confidence"] == 0.9, audit

    # 6) OCR opposes the code => conflict/opposed, independent OCR vote recorded.
    res, debug, _ = _run_mock_audit("opposed")
    assert res["verified"] is False and res["review_reason"] == "value_conflict", res
    audit = debug["speed_value_audit"]
    assert audit["outcome"] == "conflict" and audit["ocr_status"] == "opposed", audit
    assert audit["conflict_trigger"] == "ocr_opposed", audit
    srcs = {(v["source"], v["value"]) for v in res["value_evidence"]["votes"]}
    assert ("ocr", "60") in srcs and ("classifier_value", "80") in srcs, srcs

    # 7) Strong agreeing digit reader stays on the 0-OCR path (no OCR call, confirmed_digit).
    dig80 = _vote("digit_template", "80", 0.85, True)
    orig_cls = _engine()._classify_257
    orig_read = ve_module.read_sign_value
    calls2: list[bool] = []
    try:
        _engine()._classify_257 = lambda _crop: {
            "code": "P.127-80", "label": "P.127-80", "score": 0.99, "margin": 0.90,
            "top": [{"code": "P.127-80", "label": "P.127-80", "score": 0.99}],
        }
        def fake_agree(_crop, code, use_ocr=True):
            calls2.append(bool(use_ocr))
            assert not use_ocr, "digit agreement at >=0.70 must not call OCR"
            return _value_result([dig80], source="digit_template", value="80", code=code)
        ve_module.read_sign_value = fake_agree
        _engine()._ocr_calls = 0
        _engine()._ocr_max_calls = 3
        res_ok, debug_ok, _ = None, {}, []
        crop = cv2.resize(_load_bgr(VALUES / "P.127-80.png"), (96, 96), interpolation=cv2.INTER_AREA)
        res_ok = _engine()._analyze_crop(
            crop, yolo_code="P.127-80", yolo_conf=0.95, yolo_label="Giới hạn tốc độ 80km/h",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=96, refiner_min_side=48, debug=debug_ok,
        )
    finally:
        _engine()._classify_257 = orig_cls
        ve_module.read_sign_value = orig_read
    assert res_ok is not None and res_ok["verified"] is True, res_ok
    assert debug_ok["speed_value_audit"]["outcome"] == "confirmed_digit", debug_ok["speed_value_audit"]
    assert debug_ok["speed_value_audit"]["ocr_called"] is False
    assert debug_ok["speed_value_audit"]["ocr_status"] == "not_called"
    assert calls2 == [False], calls2

    # 8) Weak/unusable digit evidence with no independent opposing vote does NOT blanket-demote.
    res, debug, _ = _run_mock_audit("empty", digit_value="4", digit_conf=0.75, digit_usable=False)
    assert res is not None and res["verified"] is True and res["review_reason"] == "", res
    assert debug["speed_value_audit"]["outcome"] == "inconclusive", debug["speed_value_audit"]
    assert res["value_evidence"]["conflict"] is False

    # 9) Decimal-separator normalization ("6.0" -> 60) is contradiction-only evidence.
    bad_vote = _vote("digit_template", "6.0", 0.80, usable=False, accepted=False, reason="value_not_in_family")
    orig_cls = _engine()._classify_257
    orig_read = ve_module.read_sign_value
    debug9: dict = {}
    try:
        _engine()._classify_257 = lambda _crop: {
            "code": "P.127-80", "label": "P.127-80", "score": 0.99, "margin": 0.90,
            "top": [{"code": "P.127-80", "label": "P.127-80", "score": 0.99}],
        }
        def fake_sep(_crop, code, use_ocr=True):
            if not use_ocr:
                return _value_result([bad_vote], source="classifier_value", value="80", code=code)
            return _value_result([bad_vote], ocr_text="", ocr_conf=0.0, source="classifier_value", value="80", code=code)
        ve_module.read_sign_value = fake_sep
        _engine()._ocr_calls = 0
        _engine()._ocr_max_calls = 3
        crop = cv2.resize(_load_bgr(VALUES / "P.127-80.png"), (96, 96), interpolation=cv2.INTER_AREA)
        res9 = _engine()._analyze_crop(
            crop, yolo_code="P.127-80", yolo_conf=0.95, yolo_label="Giới hạn tốc độ 80km/h",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=96, refiner_min_side=48, debug=debug9,
        )
    finally:
        _engine()._classify_257 = orig_cls
        ve_module.read_sign_value = orig_read
    assert res9 is not None and res9["verified"] is False and res9["review_reason"] == "value_conflict", res9
    audit9 = debug9["speed_value_audit"]
    assert audit9["digit_value_raw"] == "6.0" and audit9["digit_value"] == "60", audit9
    assert audit9["digit_normalized_from_separator"] is True, audit9
    vote60 = next(v for v in res9["value_evidence"]["votes"] if v["source"] == "digit_template")
    assert vote60["value"] == "60" and vote60["raw_value"] == "6.0" and vote60["normalized_value"] == "60", vote60
    print("  [OK] mocked audit statuses: empty/weak/error/budget/confirmed/opposed/not_called/agreement/no-blanket-demotion/6.0->60")


def test_five_real_60_cases_not_verified_80() -> None:
    eng = _engine()
    failures = []
    for name in TARGET5:
        res = eng.process_frame(_load_bgr(CLEAN_TRAIN_IMAGES / name), {})
        dets = res.get("detections") or []
        det = next((d for d in dets if str(d.get("code") or "").startswith("P.127")), None)
        if det is None:
            failures.append((name, "no P.127 detection", dets))
            continue
        if (
            det.get("code") != "P.127-80"
            or det.get("verified") is not False
            or det.get("needs_review") is not True
            or det.get("review_reason") != "value_conflict"
            or det.get("value_confirmed") is not False
            or (det.get("value_evidence") or {}).get("conflict") is not True
            or det.get("name_vi") != "Giới hạn tốc độ · Chưa xác định trị số"
            or det.get("display_code") != "P.127"
            or det.get("value_display_state") != "undetermined"
            or det.get("has_template") is not False
            or str(det.get("template_data_url") or "") != ""
            or not any(
                v.get("source") in ("digit_template", "ocr", "ocr+digit")
                and str(v.get("value") or "") in ("60",)
                for v in ((det.get("value_evidence") or {}).get("votes") or [])
            )
        ):
            failures.append((name, det))
    assert not failures, failures
    print("  [OK] real train 3706/3717/3741/3753/3755: not verified P.127-80; value_conflict + votes + generic display")


def test_3715_4393_keep_conflict_and_positive_controls() -> None:
    eng = _engine()
    for name, wrong_code, true_val in (("3715.jpg", "P.127-80", "60"), ("4393.jpg", "P.127-10", "40")):
        res = eng.process_frame(_load_bgr(CLEAN_TRAIN_IMAGES / name), {})
        dets = [d for d in res.get("detections") or [] if str(d.get("code") or "").startswith("P.127")]
        assert len(dets) == 1, (name, dets)
        det = dets[0]
        assert det["code"] == wrong_code and det["verified"] is False and det["needs_review"] is True, det
        assert det["review_reason"] == "value_conflict" and det["value_confirmed"] is False, det
        assert det["name_vi"] == "Giới hạn tốc độ · Chưa xác định trị số" and det["display_code"] == "P.127", det
        assert any(
            str(v.get("value") or "") == true_val and v.get("source") in ("ocr", "ocr+digit", "digit_template")
            for v in ((det.get("value_evidence") or {}).get("votes") or [])
        ), det.get("value_evidence")
    # Direct asset positive controls: common clean speed/confusable assets remain non-conflict.
    for asset_name, expected in (
        ("P.127-50.png", "P.127-50"),
        ("P.127-80.png", "P.127-80"),
        ("P.127-100.png", "P.127-100"),
        ("R.306-60.png", "R.306-60"),
        ("P.115-3t.png", "P.115-3t"),
        ("P.118-3.0m.png", "P.118-3.0m"),
    ):
        res = eng.process_frame(_load_bgr(VALUES / asset_name), {})
        dets = res.get("detections") or []
        matches = [d for d in dets if d.get("code") == expected]
        assert matches, (asset_name, [(d.get("code"), d.get("review_reason")) for d in dets])
        for d in matches:
            assert d.get("review_reason") != "value_conflict", (asset_name, d)
            assert (d.get("value_evidence") or {}).get("conflict") is not True, (asset_name, d)
    print("  [OK] 3715/4393 conflict preserved; asset positive controls P.127-50/80/100, R.306-60, P.115-3t, P.118-3.0m not conflict")


def test_api_debug_parity_and_legacy_contract() -> None:
    from app import create_app

    app = create_app()
    client = app.test_client()
    image_bytes = (CLEAN_TRAIN_IMAGES / "3706.jpg").read_bytes()
    results = {}
    for debug in (False, True):
        params = json_params = __import__("json").dumps({"debug": debug, "debug_images": False})
        resp = client.post(
            "/api/v1/process",
            data={"params": json_params, "image": (io.BytesIO(image_bytes), "3706.jpg")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200, resp.status_code
        results[debug] = resp.get_json()
    off_dets = results[False].get("detections") or []
    on_dets = results[True].get("detections") or []
    assert len(off_dets) == len(on_dets) == 1, (off_dets, on_dets)
    keys = ("code", "confidence", "bbox_px", "verified", "needs_review", "review_reason",
            "value_text", "value_confirmed", "value_conflict", "has_template",
            "name_vi", "action_vi", "display_code", "display_name_vi", "value_display_state",
            "candidate_code", "candidate_value_text")
    for k in keys:
        assert off_dets[0].get(k) == on_dets[0].get(k), (k, off_dets[0].get(k), on_dets[0].get(k))
    det = off_dets[0]
    # Legacy keys still exist; candidate code/value stay diagnostic; display fields are generic.
    for k in ("code", "name_vi", "action_vi", "value_text", "verified", "needs_review",
              "value_confirmed", "value_evidence", "template_data_url", "has_template"):
        assert k in det, k
    assert det["code"] == "P.127-80" and det["value_text"] == "80 km/h", det
    assert det["verified"] is False and det["needs_review"] is True and det["review_reason"] == "value_conflict", det
    assert det["value_confirmed"] is False and det["has_template"] is False and det["template_data_url"] == "", det
    assert det["name_vi"] == "Giới hạn tốc độ · Chưa xác định trị số", det
    assert "80" not in det["name_vi"] and "80" not in det["action_vi"], det
    assert det["display_code"] == "P.127" and det["candidate_code"] == "P.127-80", det
    assert det["candidate_value_text"] == "80 km/h" and det["value_display_state"] == "undetermined", det
    ev = det["value_evidence"]
    assert ev["conflict"] is True and ev["votes"], ev
    assert any(v.get("source") == "digit_template" and str(v.get("value")) == "60" for v in ev["votes"]), ev["votes"]
    assert "debug" in results[True] and "debug" not in results[False], list(results[True].keys())
    print("  [OK] API debug on/off parity: 3706 generic display + legacy keys/candidate diagnostics + value_conflict evidence")


def run_all() -> int:
    print("[STAGE 3.5 P0 SPEED + API/UI CONTRACT TESTS]")
    tests = [
        test_mocked_speed_audit_statuses_and_votes,
        test_five_real_60_cases_not_verified_80,
        test_3715_4393_keep_conflict_and_positive_controls,
        test_api_debug_parity_and_legacy_contract,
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
    print(f"[SUMMARY] {len(tests) - failed}/{len(tests)} Stage 3.5 P0 checks passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
