"""Automated Test Suite for Vision Pipeline (12/12 Traffic Signs) & RESTful API v1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from app.services.sample_scenes import SAMPLE_SCENES


def run_all_tests():
    app = create_app()
    client = app.test_client()

    # 1. Health check
    resp_h = client.get("/api/v1/health")
    assert resp_h.status_code == 200
    assert resp_h.get_json()["status"] == "ok"

    # 2. Bootstrap endpoint
    resp_b = client.get("/api/v1/bootstrap")
    assert resp_b.status_code == 200
    boot = resp_b.get_json()
    assert len(boot["catalog_items"]) == 18
    assert len(boot["sample_cards"]) == 6

    # 3. Verify 100% recognition across all 6 sample street scenes (12 traffic signs)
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


if __name__ == "__main__":
    run_all_tests()
