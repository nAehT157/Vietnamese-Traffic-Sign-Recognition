"""Automated Test Suite for Static-Image Vision Pipeline, 52-Class Mapping & RESTful API v1."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from app.domain.catalog import resolve_yolo_label
from app.services.sample_scenes import SAMPLE_SCENES, render_sample_scene


def run_all_tests() -> None:
    app = create_app()
    client = app.test_client()
    eng = app.config["VISION_ENGINE"]

    # 1. Health check & static-image scope verification
    resp_h = client.get("/api/v1/health")
    assert resp_h.status_code == 200
    health = resp_h.get_json()
    assert health["status"] == "ok"
    assert health["scope"] == "static-image"

    # 2. Verify removed out-of-scope dashcam endpoint returns 404
    resp_removed = client.post("/api/v1/dashcam", json={"step": 0})
    assert resp_removed.status_code == 404, f"Expected 404 for removed /dashcam, got {resp_removed.status_code}"

    # 3. Bootstrap endpoint
    resp_b = client.get("/api/v1/bootstrap")
    assert resp_b.status_code == 200
    boot = resp_b.get_json()
    assert len(boot["catalog_items"]) == 18
    assert len(boot["sample_cards"]) == 6

    # 4. Exact 1-to-1 QCVN label mapping verification across all 52 YOLO classes (regression check)
    critical_mapping_checks = {
        "Cấm dừng và đỗ xe": ("P.130", "prohibitory"),
        "Cấm rẽ phải và quay đầu": ("P.124d", "prohibitory"),
        "Cấm rẽ trái và phải": ("P.123c", "prohibitory"),
        "Cấm rẽ trái và quay đầu xe": ("P.124c", "prohibitory"),
        "Giới hạn tốc độ (50km/h)": ("P.127-50", "prohibitory"),
        "Giới hạn tốc độ (60km/h)": ("P.127-60", "prohibitory"),
        "Trẻ em": ("W.225", "warning"),
        "Cấm quay đầu": ("P.124a", "prohibitory"),
        "stop sign": ("P.122", "prohibitory"),
    }
    for raw_label, (exp_code, exp_cat) in critical_mapping_checks.items():
        resolved = resolve_yolo_label(raw_label)
        assert resolved is not None, f"Failed to resolve label: {raw_label}"
        assert resolved["code"] == exp_code, f"Label '{raw_label}' mapped to {resolved['code']}, expected {exp_code}"
        assert resolved["category"] == exp_cat, f"Label '{raw_label}' category {resolved['category']}, expected {exp_cat}"

    if eng.yolo_model is not None:
        names = eng.yolo_model.names
        unmapped = [f"{cid}:{lbl}" for cid, lbl in names.items() if resolve_yolo_label(str(lbl)) is None]
        assert not unmapped, f"Unmapped YOLO classes found: {unmapped}"
        print(f"[MAPPING] Verified 100% exact QCVN mapping for all {len(names)} YOLO classes.")

    # 5. False-positive rejection test on colorful non-sign background clutter
    clutter = np.full((540, 960, 3), (120, 125, 130), dtype=np.uint8)
    cv2.rectangle(clutter, (80, 90), (220, 220), (30, 30, 220), -1)     # solid red box (billboard)
    cv2.circle(clutter, (480, 260), 65, (200, 90, 20), -1)              # plain blue disk (no symbol)
    cv2.rectangle(clutter, (700, 140), (830, 270), (20, 200, 245), -1)  # yellow square (not warning triangle)
    ok_enc, buf = cv2.imencode(".jpg", clutter)
    assert ok_enc
    for mode in ("opencv", "hybrid", "yolo"):
        resp_fp = client.post(
            "/api/v1/process",
            data={"params": f'{{"detector_mode": "{mode}"}}', "image": (io.BytesIO(buf.tobytes()), "clutter.jpg")},
            content_type="multipart/form-data",
        )
        assert resp_fp.status_code == 200
        fp_dets = resp_fp.get_json()["detections"]
        assert len(fp_dets) == 0, f"False positive detected on non-sign clutter in mode={mode}: {fp_dets}"
    print("[FP-TEST] Zero false positives on red/blue/yellow non-sign clutter across opencv, hybrid, and yolo.")

    # 6. Verify 100% recognition across all 6 sample street scenes (12/12 signs) in OpenCV baseline
    matched = 0
    total = 0
    for sc in SAMPLE_SCENES:
        resp_p = client.post("/api/v1/process", json={"scene_id": sc["id"], "params": {"detector_mode": "opencv"}})
        assert resp_p.status_code == 200
        res = resp_p.get_json()
        expected = {s["code"] for s in sc["signs"]}
        got = {d["code"] for d in res["detections"]}
        total += len(expected)
        matched += len(expected & got)
        print(f"[SCENE] {sc['id']:26s} | {res['timing']['total_ms']:5.1f} ms | expected={sorted(expected)} | got={sorted(got)}")

    print(f"\n[SUMMARY] Matched {matched}/{total} Vietnamese traffic signs across all scenes.")
    assert matched == total, f"Expected {total}/{total} matches, got {matched}/{total}"

    # 7. Verify YOLO on dusk_no_stopping_left maps P.130 accurately (regression for P.130 -> P.122 bug)
    if eng.yolo_model is not None:
        resp_dusk = client.post(
            "/api/v1/process",
            json={"scene_id": "dusk_no_stopping_left", "params": {"detector_mode": "yolo", "yolo_conf": 0.45}},
        )
        assert resp_dusk.status_code == 200
        dusk_codes = {d["code"] for d in resp_dusk.get_json()["detections"]}
        assert "P.122" not in dusk_codes, f"Regression: P.130 mismapped to P.122! got={dusk_codes}"
        assert "P.130" in dusk_codes, f"Expected YOLO to detect P.130 cleanly, got={dusk_codes}"
        print(f"[YOLO-REGRESSION] dusk_no_stopping_left accurately resolved to {sorted(dusk_codes)} (no P.122 bug).")

    # 8. Verify static image multipart upload with yolo_imgsz=800 & agnostic_nms=True
    sample_bgr, _ = render_sample_scene("urban_no_entry_speed")
    ok_s, s_buf = cv2.imencode(".png", sample_bgr)
    assert ok_s
    resp_up = client.post(
        "/api/v1/process",
        data={
            "params": '{"detector_mode": "hybrid", "yolo_imgsz": 800, "agnostic_nms": true}',
            "image": (io.BytesIO(s_buf.tobytes()), "test.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp_up.status_code == 200
    up_res = resp_up.get_json()
    assert up_res["resolution"]["width"] == 960
    assert len(up_res["stages"]) == 5
    print("[UPLOAD] Multipart static image pipeline verified successfully.")


if __name__ == "__main__":
    run_all_tests()
