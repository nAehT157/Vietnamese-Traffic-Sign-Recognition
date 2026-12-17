"""Stage 3.4 — collect structured before/after evidence for the 3 real-bug fixes.

Runs on CPU against active C2 (backend/models) and writes bug_evidence.json into
preprocessing_output/stage3_4_real_bugs_and_c2_tests/.
"""
from __future__ import annotations

import os

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402

STAGE = PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
CLEAN_TRAIN_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "train" / "images"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
LEDGER_JS = PROJECT / "frontend" / "src" / "components" / "detectionLedger.js"

TARGET_TEST_FILES = [
    "test_v7_regressions.py",
    "test_bbox_and_pipeline.py",
    "test_fix_01_auxiliary_verified.py",
    "test_fix_02_multiscale_and_verifier.py",
    "test_fix_06_current_audit.py",
    "test_icon_regression.py",
    "test_recognition_cases.py",
]
EXPECTED_PREVIEW_CODES = {
    "W.208", "R.308b", "P.106a", "R.122",
    "W.201a", "W.210", "R.303", "P.139",
}


def load_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size, path
    return img


def det_summary(det: dict) -> dict:
    return {
        "code": det.get("code"),
        "confidence": round(float(det.get("confidence") or 0.0), 4),
        "bbox_px": det.get("bbox_px"),
        "code_source": det.get("code_source"),
        "verified": bool(det.get("verified")),
        "needs_review": bool(det.get("needs_review")),
        "review_reason": str(det.get("review_reason") or ""),
        "value_text": str(det.get("value_text") or ""),
        "value_confirmed": det.get("value_confirmed"),
        "board": bool(det.get("board")),
        "bits": list(det.get("bits") or []),
        "value_evidence": det.get("value_evidence") or {},
    }


def evidence_votes(evidence: dict) -> list[dict]:
    return [
        {
            "source": v.get("source"),
            "value": v.get("value"),
            "confidence": round(float(v.get("confidence") or 0.0), 4),
            "usable": bool(v.get("usable")),
            "accepted": v.get("accepted"),
            "reason": v.get("reason"),
        }
        for v in (evidence.get("votes") or [])
    ]


def main() -> int:
    eng = TrafficSignVisionEngine(PROJECT / "backend" / "models", PROJECT)
    out: dict = {
        "schema": "stage3_4.real-bugs-and-c2-tests.bug-evidence.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "engine_models_dir": str(PROJECT / "backend" / "models"),
    }

    # ---- Bug 1: small ROI default CLAHE + fallback retry stage0_img ----
    roi_expected = {
        "roi_R308b.png": "R.308b",
        "roi_W201a.png": "W.201a",
        "roi_P138.png": "P.138",
    }
    roi_cases: dict[str, dict] = {}
    for filename, expected_code in roi_expected.items():
        img = load_bgr(GPU_DIR / filename)
        default_res = eng.process_frame(img, {})
        default_dets = [det_summary(d) for d in (default_res.get("detections") or [])]
        debug_res = eng.process_frame(img, {"debug": True, "debug_images": False})
        debug_dets = [det_summary(d) for d in (debug_res.get("detections") or [])]
        dbg = debug_res.get("debug") or {}
        retry_entries = [
            {
                "status": p.get("status"),
                "final_code": p.get("final_code"),
                "stage_source": p.get("stage_source"),
                "fallback_unclahe_retry": p.get("fallback_unclahe_retry"),
                "raw_code": ((p.get("raw_cls") or {}).get("code") if isinstance(p.get("raw_cls"), dict) else None),
            }
            for p in (dbg.get("fallback_proposals") or [])
            if isinstance(p, dict) and p.get("stage_source") == "stage0_unclahe"
        ]
        roi_cases[filename] = {
            "expected_code": expected_code,
            "shape": list(img.shape),
            "default_detections": default_dets,
            "default_parity_with_debug": [
                (d["code"], d["bbox_px"], d["verified"], d["needs_review"], d["review_reason"])
                for d in default_dets
            ] == [
                (d["code"], d["bbox_px"], d["verified"], d["needs_review"], d["review_reason"])
                for d in debug_dets
            ],
            "debug_flags": {
                "fallback_unclahe_retry": dbg.get("fallback_unclahe_retry"),
                "fallback_unclahe_stage_source": dbg.get("fallback_unclahe_stage_source"),
                "stage0_unclahe_entries": retry_entries,
            },
            "pass": bool(
                len(default_dets) == 1
                and default_dets[0]["code"] == expected_code
            ),
        }
    out["bug1_roi_default_clahe"] = {
        "cases": roi_cases,
        "all_pass": all(c["pass"] for c in roi_cases.values()),
    }

    # Preview board regression (700x367): 8/8 exact codes + board 2x4
    preview_img = load_bgr(GPU_DIR / "preview_700x367.png")
    preview_res = eng.process_frame(preview_img, {})
    preview_dets = [det_summary(d) for d in (preview_res.get("detections") or [])]
    preview_codes = [d["code"] for d in preview_dets]
    preview_board = preview_res.get("board") or {}
    out["preview_700x367_regression"] = {
        "count": len(preview_dets),
        "codes": preview_codes,
        "has_r308b": "R.308b" in preview_codes,
        "board": preview_board,
        "all_board_true": all(d["board"] for d in preview_dets),
        "all_needs_review_true": all(d["needs_review"] for d in preview_dets),
        "all_verified_false": all(not d["verified"] for d in preview_dets),
        "pass": bool(
            len(preview_dets) == 8
            and set(preview_codes) == EXPECTED_PREVIEW_CODES
            and "R.308b" in preview_codes
            and preview_board.get("count") == 8
            and preview_board.get("rows") == 2
            and preview_board.get("cols") == 4
            and all(d["board"] for d in preview_dets)
            and all(d["needs_review"] for d in preview_dets)
            and all(not d["verified"] for d in preview_dets)
        ),
        "detections": preview_dets,
    }

    # ---- Bug 2: P.127-* independent OCR/digit audit conflicts ----
    conflict_specs = [
        ("3715.jpg", "P.127-80", "60"),
        ("4393.jpg", "P.127-10", "40"),
    ]
    speed_conflicts: dict[str, dict] = {}
    for filename, wrong_code, true_value in conflict_specs:
        res = eng.process_frame(load_bgr(CLEAN_TRAIN_IMAGES / filename), {})
        dets = [
            det_summary(d)
            for d in (res.get("detections") or [])
            if str(d.get("code") or "").startswith("P.127")
        ]
        det = dets[0] if len(dets) == 1 else None
        evidence = (det or {}).get("value_evidence") or {}
        votes = evidence_votes(evidence)
        ocr_votes = [
            v for v in votes
            if v["source"] in ("ocr", "ocr+digit", "digit_template")
            and str(v["value"]) == true_value
        ]
        speed_conflicts[filename] = {
            "expected_wrong_neural_code": wrong_code,
            "true_value": true_value,
            "detections": dets,
            "votes": votes,
            "ocr_true_value_votes": ocr_votes,
            "pass": bool(
                det is not None
                and det["code"] == wrong_code
                and det["verified"] is False
                and det["needs_review"] is True
                and det["review_reason"] == "value_conflict"
                and evidence.get("conflict") is True
                and ocr_votes
            ),
        }

    positive_cases = [
        (REAL_IMAGES / "bien_bao_4_zing.jpg", "P.127-50", "50 km/h"),
        (CLEAN_TEST_IMAGES / "0480.png", "P.127-40", "40 km/h"),
        (CLEAN_TEST_IMAGES / "1687.png", "P.127-50", "50 km/h"),
        (CLEAN_TEST_IMAGES / "1913.png", "P.127-60", "60 km/h"),
        (CLEAN_TEST_IMAGES / "1684.png", "P.127-80", "80 km/h"),
    ]
    positive_controls: list[dict] = []
    for path, expected_code, expected_value in positive_cases:
        res = eng.process_frame(load_bgr(path), {})
        matching = [
            det_summary(d)
            for d in (res.get("detections") or [])
            if str(d.get("code") or "") == expected_code
        ]
        verified = [
            d for d in matching
            if d["verified"] is True and d["needs_review"] is False
        ]
        ok = bool(
            verified
            and verified[0]["review_reason"] != "value_conflict"
            and verified[0]["value_text"] == expected_value
            and (verified[0].get("value_evidence") or {}).get("conflict") is not True
        )
        for d in matching:
            if "value_evidence" in d and isinstance(d["value_evidence"], dict):
                ev = d["value_evidence"]
                d["value_evidence"] = {
                    "conflict": ev.get("conflict"),
                    "source": ev.get("source"),
                    "value": ev.get("value"),
                    "votes": evidence_votes(ev),
                }
        positive_controls.append({
            "image": path.name,
            "expected_code": expected_code,
            "expected_value_text": expected_value,
            "matching_detections": matching,
            "pass": ok,
        })
    out["bug2_speed_value_audit"] = {
        "conflicts": speed_conflicts,
        "conflicts_all_pass": all(c["pass"] for c in speed_conflicts.values()),
        "positive_controls": positive_controls,
        "positive_controls_all_pass": all(c["pass"] for c in positive_controls),
    }

    # ---- Bug 3: 0/7 target tests mention/load archive_c0_serving ----
    tests_dir = PROJECT / "backend" / "tests"
    scanned = []
    offenders = []
    for filename in TARGET_TEST_FILES:
        path = tests_dir / filename
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        constants = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "archive_c0_serving" in node.value
        ]
        engine_lines = [
            ln.strip() for ln in source.splitlines()
            if "TrafficSignVisionEngine(" in ln
        ]
        has_mention = ("archive_c0_serving" in source) or bool(constants)
        if has_mention:
            offenders.append(filename)
        scanned.append({
            "file": filename,
            "mentions_archive_c0_serving": bool(has_mention),
            "engine_init_lines": engine_lines[:6],
        })
    out["bug3_unpin_c0"] = {
        "scanned_files": scanned,
        "offenders": offenders,
        "pass": len(offenders) == 0 and len(scanned) == 7,
    }

    # ---- UI compatibility: Vietnamese value_conflict message + speech guard ----
    ledger_text = LEDGER_JS.read_text(encoding="utf-8") if LEDGER_JS.is_file() else ""
    expected_msg = "Các nguồn đọc trị số mâu thuẫn; chưa xác minh giá trị."
    out["ui_value_conflict_compat"] = {
        "file": str(LEDGER_JS.relative_to(PROJECT)).replace("\\", "/"),
        "message_present": expected_msg in ledger_text,
        "is_unconfirmed_reason_includes_value_conflict": bool(
            "isUnconfirmedValueReason" in ledger_text and "value_conflict" in ledger_text
        ),
        "is_confirmed_detection_guards_review": bool(
            "isConfirmedDetection" in ledger_text and "needs_review" in ledger_text
        ),
    }

    out["all_bugs_pass"] = bool(
        out["bug1_roi_default_clahe"]["all_pass"]
        and out["bug2_speed_value_audit"]["conflicts_all_pass"]
        and out["bug2_speed_value_audit"]["positive_controls_all_pass"]
        and out["bug3_unpin_c0"]["pass"]
        and out["preview_700x367_regression"]["pass"]
    )
    out_path = STAGE / "bug_evidence.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(out_path),
        "all_bugs_pass": out["all_bugs_pass"],
        "bug1": out["bug1_roi_default_clahe"]["all_pass"],
        "bug2_conflicts": out["bug2_speed_value_audit"]["conflicts_all_pass"],
        "bug2_positive": out["bug2_speed_value_audit"]["positive_controls_all_pass"],
        "bug3": out["bug3_unpin_c0"]["pass"],
        "preview": out["preview_700x367_regression"]["pass"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if out["all_bugs_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
