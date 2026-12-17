"""C2 regressions for adjacent signs, turn symbols and printed units."""
from pathlib import Path
from unittest.mock import patch
import os
import sys

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.services import sign_value_reader as reader
from app.services.sign_symbol_refiner import distinguish_uturn_split, has_red_diagonal
from app.services.vision_engine import TrafficSignVisionEngine

ICONS = BACKEND / "app/assets/qcvn"


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def test_turn_shape():
    for size in (60, 110):
        for name in ("P.112", "P.136", "P.137", "P.124a"):
            icon = cv2.resize(read(ICONS / (name + ".png")), (size, size))
            if name in ("P.112", "P.136"):
                assert distinguish_uturn_split(icon) != "P.137", name
            else:
                assert distinguish_uturn_split(icon) == name, name
    assert has_red_diagonal(read(ICONS / "P.112.png"))
    for speed in (30, 60, 80, 100):
        assert not has_red_diagonal(read(ICONS / f"P.127-{speed}.png"))


def test_value_glyphs():
    # Isolate the digit parser, including a raised suffix and a narrow zero.
    mask = np.zeros((160, 160), np.uint8)
    for x, ch in ((12, "1"), (75, "0")):
        glyph = np.zeros((140, 125), np.uint8)
        cv2.putText(glyph, ch, (8, 111), cv2.FONT_HERSHEY_SIMPLEX, 4.9, 255, 15)
        x0, y0, w, h = cv2.boundingRect(glyph)
        mask[32:131, x:x+57] = cv2.resize(
            glyph[y0:y0+h, x0:x0+w], (57, 99), interpolation=cv2.INTER_NEAREST
        )
    cv2.rectangle(mask, (144, 28), (157, 84), 255, -1)
    with patch.object(reader, "_core_black", return_value=mask):
        result = reader._read_digit_value(mask, "P.115")
    assert result and result["value"] == "10", result

    # The comma is between the digits and extends below the baseline.
    mask.fill(0)
    cv2.rectangle(mask, (30, 33), (58, 104), 255, -1)
    cv2.rectangle(mask, (80, 54), (101, 97), 255, -1)
    with patch.object(reader, "_core_black", return_value=mask), patch.object(
        reader, "_classify_digit", return_value=("3", 0.9)
    ):
        assert reader._read_digit_value(mask, "P.117")["value"] == "33"
        cv2.rectangle(mask, (63, 85), (74, 121), 255, -1)
        assert reader._read_digit_value(mask, "P.117")["value"] == "3.3"


def test_grouped_traffic_signs():
    engine = TrafficSignVisionEngine(BACKEND / "models", ROOT)
    real = ROOT / "dataset/real_eval/images"
    for prefix in ("7565454-1689324647232", "img16758435478521675929745200"):
        photo = read(next(real.glob(prefix + "*")))
        result = engine.process_frame(photo, {"detector_mode": "yolo", "debug": True})
        assert any(d["code"] == "P.112" for d in result["detections"]), prefix
        for proposal in result["debug"]["yolo_proposals"]:
            if (proposal.get("status") == "accepted"
                    and (proposal.get("cls_best") or {}).get("code") == "P.112"
                    and proposal.get("yolo_code") == "P.124a"):
                assert proposal["final_code"] == "P.112", prefix

    # Optional external fixture. No user image is copied into the project.
    scene = os.environ.get("VN_TSR_GROUP_PHOTO")
    if scene:
        photo = read(Path(scene))
        assert photo.shape[:2] == (502, 850)
        outputs = []
        for debug in (False, True):
            result = engine.process_frame(photo, {"detector_mode": "yolo", "debug": debug})
            dets = result["detections"]
            outputs.append(sorted((d["code"], d["value_text"], d["verified"]) for d in dets))
            for x, y, code, value in (
                (235, 97, "P.102", ""), (310, 98, "P.107", ""),
                (386, 99, "P.117", "3,3m"), (466, 99, "P.110a", ""),
                (550, 99, "P.112", ""), (555, 158, "P.104", ""),
                (623, 135, "P.115", "10t"),
            ):
                hits = [(d["code"], d["value_text"]) for d in dets
                        for x1, y1, x2, y2 in [d["bbox_px"]]
                        if x1 <= x < x2 and y1 <= y < y2]
                assert hits == [(code, value)], (x, y, hits)
        assert outputs[0] == outputs[1], outputs


if __name__ == "__main__":
    test_turn_shape()
    test_value_glyphs()
    test_grouped_traffic_signs()
    print("Pedestrian, arrows and units OK")
