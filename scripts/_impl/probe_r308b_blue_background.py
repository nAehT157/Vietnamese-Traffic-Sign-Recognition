"""Reproduce the blue-on-blue R.308b probe and write a small evidence JSON.

Uses the same saturated-blue board/single scenes as the regression test.
Does not modify source images, labels, checkpoints or old reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))
sys.path.insert(0, str(PROJECT / "backend" / "tests"))

from app.core.config import MODELS_DIR  # noqa: E402
from app.services.face_evidence import inspect_face  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from backend.tests import test_icon_regression as t  # noqa: E402

BLUE_BG = (150, 110, 40)  # BGR saturated blue


def _compact(result: dict) -> dict:
    return {
        "board": result.get("board"),
        "detections": [
            {
                "code": d.get("code"),
                "bbox_px": d.get("bbox_px"),
                "confidence": d.get("confidence"),
                "source_engine": d.get("source_engine"),
                "code_source": d.get("code_source"),
                "detection_reason": d.get("detection_reason"),
                "review_reason": d.get("review_reason"),
                "verified": d.get("verified"),
                "needs_review": d.get("needs_review"),
                "board": d.get("board"),
            }
            for d in result.get("detections") or []
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    eng = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    out: dict = {
        "blue_bg_bgr": list(BLUE_BG),
        "note": "Saturated blue board background makes the padded crop border blue.",
        "variants": {},
    }
    blue_board = t.variant_board(
        t.BOARD_CODES, 420, 220, BLUE_BG, (0.05, 0.08), 0.86, 1.0, 75,
    )
    result = eng.process_frame(
        blue_board, dict(t.UPLOAD_PARAMS, debug=True, debug_images=False),
    )
    out["variants"]["blue_board_2x4_debug"] = _compact(result)
    proposals = (
        (result.get("debug") or {}).get("yolo_proposals", [])
        + (result.get("debug") or {}).get("fallback_proposals", [])
    )
    r308 = next(
        (p for p in proposals if p.get("analysis") and p.get("final_code") == "R.308b"),
        None,
    )
    out["variants"]["blue_board_r308b_proposal"] = {
        k: (r308 or {}).get(k)
        for k in (
            "source", "proposal_id", "pre_gate_code", "final_code", "yolo_code",
            "yolo_conf", "bits", "code_source", "face", "color_gate",
        )
    }
    if r308 and r308.get("classifier_diag"):
        out["variants"]["blue_board_r308b_proposal"]["classifier_diag"] = r308["classifier_diag"]
    if r308 and r308.get("padding_diag"):
        pd = r308["padding_diag"]
        out["variants"]["blue_board_r308b_proposal"]["padding_diag"] = {
            "inner_shape": (pd.get("inner") or {}).get("shape"),
            "padded_shape": (pd.get("padded") or {}).get("shape"),
            "border_hsv_mean": (pd.get("padded") or {}).get("border_hsv_mean"),
            "border_blue_fraction": (pd.get("padded") or {}).get("border_blue_fraction"),
            "inner_relaxed": (pd.get("inner") or {}).get("relaxed"),
            "padded_relaxed": (pd.get("padded") or {}).get("relaxed"),
        }

    swapped = [
        ["R.122", "W.201a", "W.208", "R.308b"],
        ["W.210", "P.106a", "R.303", "P.139"],
    ]
    swapped_result = eng.process_frame(
        t.variant_board(swapped, 480, 260, BLUE_BG, (0.06, 0.08), 0.90, 0.85, 85),
        dict(t.UPLOAD_PARAMS),
    )
    out["variants"]["blue_board_swapped"] = _compact(swapped_result)

    for code, key in (("R.308b", "r308b"), ("I.409", "i409"), ("I.408", "i408")):
        for bg_name, bg in (("blue", BLUE_BG), ("neutral", (238, 244, 248))):
            res = eng.process_frame(
                t.single_scene(code, 110, 340, bg),
                dict(t.UPLOAD_PARAMS, debug=True, debug_images=False),
            )
            entry = {"result": _compact(res)}
            props = (
                (res.get("debug") or {}).get("yolo_proposals", [])
                + (res.get("debug") or {}).get("fallback_proposals", [])
            )
            prop = next(
                (p for p in props if p.get("analysis") and p.get("final_code") == code),
                None,
            )
            entry["face"] = (prop or {}).get("face")
            entry["code_source"] = (prop or {}).get("code_source")
            entry["bits"] = (prop or {}).get("bits")
            out["variants"][f"single_{key}_{bg_name}"] = entry

    out["direct_face_checks"] = {
        "r308b_asset": inspect_face(t.load_icon("R.308b")).__dict__,
        "i409_asset": inspect_face(t.load_icon("I.409")).__dict__,
        "i408_asset": inspect_face(t.load_icon("I.408")).__dict__,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
