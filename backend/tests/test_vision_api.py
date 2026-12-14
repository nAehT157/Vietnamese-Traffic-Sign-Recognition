"""Automated Test Suite for Static-Image Vision Pipeline, 52-Class Mapping & RESTful API v1."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from app.domain.catalog import resolve_yolo_label
from app.services.sample_scenes import SAMPLE_SCENES, render_sample_scene, render_sign_template
from app.services.vision_engine import TrafficSignVisionEngine


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = float(value)

    def item(self) -> float:
        return self._value


class _FakeVector:
    def __init__(self, values) -> None:
        self._values = np.asarray(values, dtype=np.float32)

    def cpu(self) -> "_FakeVector":
        return self

    def numpy(self) -> np.ndarray:
        return self._values

    def tolist(self) -> list[float]:
        return self._values.tolist()


class _FakeBox:
    def __init__(self, bbox, cls_id: int, conf: float) -> None:
        self.xyxy = [_FakeVector(bbox)]
        self.cls = [_FakeScalar(cls_id)]
        self.conf = [_FakeScalar(conf)]


class _FakeResult:
    def __init__(self, names: dict[int, str], boxes: list[_FakeBox]) -> None:
        self.names = names
        self.boxes = boxes


class _FakeModel:
    def __init__(self, result: _FakeResult) -> None:
        self._result = result

    def predict(self, **_kwargs):
        return [self._result]


def test_catalog_and_warning_guards(eng) -> None:
    right = resolve_yolo_label("Đi về bên phải")
    left = resolve_yolo_label("Đi về bên trái")
    assert right is not None and right["code"] == "R.302a", right
    assert left is not None and left["code"] == "R.302b", left
    for label in ("Đèn xanh", "Đèn đỏ"):
        meta = resolve_yolo_label(label)
        assert meta is not None, f"missing mapping for {label}"
        assert meta.get("non_sign") is True, (label, meta)
    print("[CATALOG] Đi về bên phải→R.302a, bên trái→R.302b; đèn xanh/đỏ flagged non_sign.")

    # _predict_yolo_boxes must silently drop real traffic lights while keeping
    # a valid sign box from the same batch.
    source = np.zeros((480, 640, 3), np.uint8)
    fake_result = _FakeResult(
        {0: "Đèn xanh", 1: "Đèn đỏ", 2: "P.102"},
        [
            _FakeBox([20, 20, 100, 100], 0, 0.99),
            _FakeBox([150, 20, 230, 100], 1, 0.98),
            _FakeBox([300, 20, 380, 100], 2, 0.97),
        ],
    )
    original_model = eng.yolo_model
    try:
        eng.yolo_model = _FakeModel(fake_result)
        filtered = eng._predict_yolo_boxes(source, 0.25, 0.45, 640, True)
    finally:
        eng.yolo_model = original_model
    labels = [det["label"] for det in filtered]
    assert labels == ["P.102"], f"traffic lights not filtered: {labels}"
    print("[NON-SIGN] Đèn xanh/Đèn đỏ boxes filtered in _predict_yolo_boxes; P.102 kept.")

    def triangle(with_icon: bool) -> np.ndarray:
        canvas = np.full((256, 256, 3), 255, np.uint8)
        pts = np.array([[128, 10], [12, 236], [244, 236]], np.int32)
        cv2.fillPoly(canvas, [pts], (10, 200, 225), cv2.LINE_AA)  # nền vàng V≈225
        cv2.polylines(canvas, [pts], True, (30, 30, 220), 12, cv2.LINE_AA)
        if with_icon:
            icon = (125, 125, 125)  # mực biểu tượng phai nắng V≈125
            cv2.line(canvas, (128, 90), (128, 150), icon, 14, cv2.LINE_AA)
            cv2.circle(canvas, (128, 172), 10, icon, -1, cv2.LINE_AA)
        return canvas

    empty_ink = TrafficSignVisionEngine._triangle_core_ink(triangle(False))
    faded_ink = TrafficSignVisionEngine._triangle_core_ink(triangle(True))
    assert empty_ink < 0.01, f"empty triangle must stay empty, got {empty_ink}"
    assert faded_ink > 0.01, f"faded icon under sun treated as empty: {faded_ink}"
    print(f"[WARNING] triangle core ink: empty={empty_ink:.3f}, faded V≈125={faded_ink:.3f}.")

    # Even when glare makes the core look empty, a confident YOLO warning box
    # must survive (and must never be rewritten to W.247).
    crop, _mask = render_sign_template("W.201a", 220)
    original_ink = eng._triangle_core_ink
    original_cls = eng._classify_257
    original_verify = eng.warning_verifier.verify
    try:
        eng._triangle_core_ink = lambda _crop: 0.0
        eng._classify_257 = lambda _crop: None
        kept = eng._analyze_crop(
            crop, yolo_code="W.201a", yolo_conf=0.90,
            yolo_label="Cua gấp trái", fallback=False,
        )
        assert kept is not None and kept["code"] == "W.201a", kept

        eng._classify_257 = lambda _crop: {
            "code": "W.247", "label": "W.247", "score": 0.99, "margin": 0.95,
            "top": [
                {"code": "W.247", "label": "W.247", "score": 0.99},
                {"code": "W.201a", "label": "W.201a", "score": 0.01},
            ],
        }
        eng.warning_verifier.verify = lambda _crop: {"code": "W.247", "score": 0.9}
        guarded = eng._analyze_crop(
            crop, yolo_code="W.201a", yolo_conf=0.90,
            yolo_label="Cua gấp trái", fallback=False,
        )
        assert guarded is not None and guarded["code"] == "W.201a", guarded
        assert "warning_core_guard" in guarded.get("bits", []), guarded
    finally:
        eng._triangle_core_ink = original_ink
        eng._classify_257 = original_cls
        eng.warning_verifier.verify = original_verify
    print("[WARNING] empty core keeps confident YOLO warning box (W.201a, never W.247).")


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
        "Cấm rẽ trái và phải": ("P.137", "prohibitory"),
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

    test_catalog_and_warning_guards(eng)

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

    # 8b. fast_stream=true keeps detections/resolution but skips S0–S4 and
    # histogram encoding, so a live frame is materially faster than full mode.
    ok_fast, fast_buf = cv2.imencode(".jpg", sample_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok_fast

    def _post_stream(fast: bool):
        payload = {
            "detector_mode": "opencv",
            "fast_stream": fast,
            "ocr_max_calls": 4,
            "enable_tiling": True,
            "enable_multiscale": True,
            "yolo_imgsz": 960,
        }
        started = time.perf_counter()
        resp = client.post(
            "/api/v1/process",
            data={
                "params": json.dumps(payload),
                "image": (io.BytesIO(fast_buf.tobytes()), "live.jpg"),
            },
            content_type="multipart/form-data",
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        assert resp.status_code == 200
        return resp.get_json(), elapsed_ms

    full_res, full_ms = _post_stream(False)
    fast_res, fast_ms = _post_stream(True)
    assert fast_res["stages"] == [], fast_res["stages"]
    assert fast_res["histograms"] == {}, fast_res["histograms"]
    assert fast_res["fast_stream"] is True
    assert fast_res["resolution"] == full_res["resolution"] == {"width": 960, "height": 540}
    assert {d["code"] for d in fast_res["detections"]} == {
        d["code"] for d in full_res["detections"]
    }
    assert all(d.get("roi_data_url") and d.get("template_data_url") for d in fast_res["detections"])
    assert fast_res["timing"]["total_ms"] <= full_res["timing"]["total_ms"]
    assert fast_ms < full_ms, (fast_ms, full_ms)
    print(
        f"[FAST-STREAM] {len(fast_res['detections'])} detections · "
        f"wall {fast_ms:.1f} ms vs full {full_ms:.1f} ms · stages=0 histograms=0"
    )

    if eng.yolo_model is not None:
        yolo_fast = client.post(
            "/api/v1/process",
            json={
                "scene_id": "urban_no_entry_speed",
                "params": {"detector_mode": "yolo", "fast_stream": True},
            },
        )
        assert yolo_fast.status_code == 200
        yolo_payload = yolo_fast.get_json()
        assert yolo_payload["stages"] == []
        assert yolo_payload["detections"], yolo_payload
        assert all(
            d.get("roi_data_url") and d.get("template_data_url")
            for d in yolo_payload["detections"]
        )
        print(
            "[FAST-STREAM-YOLO] "
            f"{len(yolo_payload['detections'])} detections · "
            f"server {yolo_payload['timing']['total_ms']:.1f} ms · stages=0"
        )

    # 9. Debug mode is opt-in and never leaks into the normal API payload.
    resp_dbg = client.post(
        "/api/v1/process",
        json={"scene_id": "urban_no_entry_speed", "params": {"detector_mode": "yolo", "debug": True}},
    )
    assert resp_dbg.status_code == 200
    assert resp_dbg.get_json().get("debug", {}).get("enabled") is True
    assert resp_dbg.get_json()["debug"].get("yolo_proposals")
    resp_nodbg = client.post(
        "/api/v1/process",
        json={"scene_id": "urban_no_entry_speed", "params": {"detector_mode": "yolo"}},
    )
    assert resp_nodbg.status_code == 200
    nodbg_payload = resp_nodbg.get_json()
    assert "debug" not in nodbg_payload
    for key in ("resolution", "detections", "stages", "timing", "inference", "engine_mode"):
        assert key in nodbg_payload, key
    dbg_dets = resp_dbg.get_json()["detections"]
    nodbg_dets = nodbg_payload["detections"]
    assert [(d["code"], tuple(d["bbox_px"]), round(d["confidence"], 4), d.get("source_engine"), d.get("code_source")) for d in dbg_dets] == [
        (d["code"], tuple(d["bbox_px"]), round(d["confidence"], 4), d.get("source_engine"), d.get("code_source")) for d in nodbg_dets
    ], "debug must not change detections"
    assert all("source_engine" in d and "code_source" in d for d in nodbg_dets)
    assert all(not (d.get("needs_review") and d.get("verified")) for d in nodbg_dets)
    print("[DEBUG] Opt-in proposal logs verified; default API payload and detections unchanged.")


if __name__ == "__main__":
    run_all_tests()
