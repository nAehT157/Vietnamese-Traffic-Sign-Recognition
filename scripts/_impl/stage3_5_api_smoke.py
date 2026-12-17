"""Stage 3.5 — API smoke via Flask test client (no server start/stop).

Covers health/metrics, 0005, preview 316/700 (8/8 board review-only), ROI R.308b,
five 60-vs-80 speed conflict cases, 3715/4393 conflicts, debug on/off parity,
negative background, and records honest live GET state of 127.0.0.1:5050/health.
"""
from __future__ import annotations

import os

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import hashlib
import io
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app import create_app  # noqa: E402
from app.core.config import MODELS_DIR  # noqa: E402

STAGE = PROJECT / "preprocessing_output" / "stage3_5_c2_audit_fixes"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
CLEAN_TRAIN_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "train" / "images"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
PREVIEW_316 = GPU_DIR / "preview_316x166.png"
PREVIEW_700 = GPU_DIR / "preview_700x367.png"
ROI_R308B = GPU_DIR / "roi_R308b.png"
BG_VAL = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
TARGET5 = ["3706.jpg", "3717.jpg", "3741.jpg", "3753.jpg", "3755.jpg"]
EXPECTED_PREVIEW_CODES = {
    "W.208", "R.308b", "P.106a", "R.122",
    "W.201a", "W.210", "R.303", "P.139",
}
GENERIC_SPEED_NAME = "Giới hạn tốc độ · Chưa xác định trị số"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compact_det(det: dict) -> dict:
    keys = (
        "code", "model_class_id", "class_id", "confidence", "bbox_px", "verified",
        "needs_review", "review_reason", "code_source", "source_engine",
        "classifier_score", "board", "value_text", "value_confirmed", "value_conflict",
        "has_template", "display_code", "display_name_vi", "value_display_state",
        "candidate_code", "candidate_value_text", "name_vi", "name_en", "action_vi",
        "value_evidence",
    )
    return {k: det.get(k) for k in keys if k in det}


def live_health_check() -> dict:
    url = "http://127.0.0.1:5050/api/v1/health"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = body
            return {
                "url": url, "reachable": True,
                "http_status": int(getattr(resp, "status", resp.getcode())),
                "response": parsed,
            }
    except Exception as exc:
        return {"url": url, "reachable": False, "http_status": None, "error": f"{type(exc).__name__}: {exc}"}


def post_image(client, path: Path, params: dict | None = None) -> dict:
    started = time.perf_counter()
    with path.open("rb") as f:
        image_bytes = f.read()
    resp = client.post(
        "/api/v1/process",
        data={
            "params": json.dumps(params or {}),
            "image": (io.BytesIO(image_bytes), path.name),
        },
        content_type="multipart/form-data",
    )
    wall_ms = round((time.perf_counter() - started) * 1000.0, 1)
    payload = resp.get_json(silent=True) or {}
    dets = payload.get("detections") or []
    return {
        "status": resp.status_code,
        "wall_ms": wall_ms,
        "resolution": payload.get("resolution"),
        "fast_stream": payload.get("fast_stream"),
        "detections_count": len(dets),
        "verified_count": sum(1 for d in dets if bool(d.get("verified")) and not bool(d.get("needs_review"))),
        "codes": [d.get("code") for d in dets],
        "board": payload.get("board"),
        "detections": [compact_det(d) for d in dets],
        "warnings": payload.get("warnings") or [],
        "inference": payload.get("inference"),
        "timing_total_ms": (payload.get("timing") or {}).get("total_ms"),
        "stages_count": len(payload.get("stages") or []),
        "has_debug_key": bool(payload.get("debug")),
    }


def speed_conflict_check(posted: dict, expected_candidate_code: str) -> bool:
    dets = [d for d in (posted.get("detections") or []) if str(d.get("code") or "").startswith("P.127")]
    if posted.get("status") != 200 or len(dets) != 1:
        return False
    d = dets[0]
    ev = d.get("value_evidence") or {}
    return bool(
        d.get("code") == expected_candidate_code
        and d.get("verified") is False
        and d.get("needs_review") is True
        and str(d.get("review_reason") or "") == "value_conflict"
        and d.get("value_confirmed") is False
        and d.get("value_conflict") is True
        and d.get("display_code") == "P.127"
        and d.get("display_name_vi") == GENERIC_SPEED_NAME
        and d.get("value_display_state") == "undetermined"
        and d.get("name_vi") == GENERIC_SPEED_NAME
        and d.get("candidate_code") == expected_candidate_code
        and bool(d.get("candidate_value_text"))
        and d.get("value_text")
        and ev.get("conflict") is True
        and bool(ev.get("votes"))
    )


def preview_check(posted: dict) -> bool:
    board = posted.get("board") or {}
    dets = posted.get("detections") or []
    return bool(
        posted.get("status") == 200
        and posted.get("detections_count") == 8
        and set(posted.get("codes") or []) == EXPECTED_PREVIEW_CODES
        and board.get("count") == 8 and board.get("rows") == 2 and board.get("cols") == 4
        and int(board.get("missing_cells", 0)) == 0
        and all(d.get("board") is True for d in dets)
        and all(d.get("needs_review") is True and d.get("verified") is False for d in dets)
    )


def main() -> int:
    app = create_app()
    client = app.test_client()
    out: dict = {
        "schema": "stage3_5.c2-audit-fixes.api-smoke-test.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "client": "flask_test_client",
        "device_env": {
            "VISION_DEVICE": os.environ.get("VISION_DEVICE"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "model_hashes": {
            "best_pt": sha256_file(MODELS_DIR / "best.pt"),
            "best_cls257_pt": sha256_file(MODELS_DIR / "best_cls257.pt"),
        },
    }

    resp_h = client.get("/api/v1/health")
    health = resp_h.get_json(silent=True) or {}
    out["health"] = {
        "status": resp_h.status_code, "body": health,
        "pass": bool(
            resp_h.status_code == 200 and health.get("status") == "ok"
            and health.get("yolo_loaded") is True and health.get("classifier_loaded") is True
            and health.get("yolo_num_classes") == 82 and health.get("classifier_num_classes") == 346
            and health.get("inference_errors") == []
        ),
    }
    print(f"[health] HTTP {resp_h.status_code} yolo={health.get('yolo_num_classes')} cls={health.get('classifier_num_classes')}", flush=True)

    resp_m = client.get("/api/v1/metrics")
    metrics = resp_m.get_json(silent=True) or {}
    model_block = metrics.get("model") if isinstance(metrics, dict) else None
    cls_block = (model_block or {}).get("classifier") if isinstance(model_block, dict) else None
    metrics_sha = str((model_block or {}).get("sha256") or "").lower()
    metrics_cls_sha = str((cls_block or {}).get("sha256") or "").lower()
    out["metrics"] = {
        "status": resp_m.status_code,
        "model_sha256": metrics_sha, "classifier_sha256": metrics_cls_sha,
        "matches_active_best_pt": metrics_sha == out["model_hashes"]["best_pt"].lower(),
        "matches_active_best_cls257_pt": metrics_cls_sha == out["model_hashes"]["best_cls257_pt"].lower(),
        "pass": bool(
            resp_m.status_code == 200
            and metrics_sha == out["model_hashes"]["best_pt"].lower()
            and metrics_cls_sha == out["model_hashes"]["best_cls257_pt"].lower()
        ),
    }
    print(f"[metrics] HTTP {resp_m.status_code} sha_match={out['metrics']['matches_active_best_pt']}", flush=True)

    street = post_image(client, CLEAN_TEST_IMAGES / "0005.png")
    street["pass"] = bool(street["status"] == 200 and "P.131a" in street["codes"])
    out["process_0005"] = street
    print(f"[0005] HTTP {street['status']} det={street['detections_count']} codes={street['codes']}", flush=True)

    for key, path in (("process_preview_316x166", PREVIEW_316), ("process_preview_700x367", PREVIEW_700)):
        preview = post_image(client, path)
        preview["pass"] = preview_check(preview)
        out[key] = preview
        print(f"[{key}] HTTP {preview['status']} pass={preview['pass']} det={preview['detections_count']} board={preview['board']} codes={sorted(preview['codes'])}", flush=True)

    roi = post_image(client, ROI_R308B)
    roi["pass"] = bool(roi["status"] == 200 and roi["detections_count"] == 1 and roi["codes"] == ["R.308b"])
    out["process_roi_R308b"] = roi
    print(f"[roi_R308b] HTTP {roi['status']} det={roi['detections_count']} codes={roi['codes']}", flush=True)

    debug_off = post_image(client, CLEAN_TRAIN_IMAGES / "3706.jpg")
    debug_on = post_image(client, CLEAN_TRAIN_IMAGES / "3706.jpg", {"debug": True, "debug_images": False})
    on_codes = [(d.get("code"), d.get("verified"), d.get("review_reason"), d.get("display_code"), d.get("display_name_vi"), d.get("value_display_state"), d.get("candidate_code"), d.get("candidate_value_text"), d.get("value_text")) for d in debug_on["detections"]]
    off_codes = [(d.get("code"), d.get("verified"), d.get("review_reason"), d.get("display_code"), d.get("display_name_vi"), d.get("value_display_state"), d.get("candidate_code"), d.get("candidate_value_text"), d.get("value_text")) for d in debug_off["detections"]]
    out["debug_on_off_3706"] = {
        "debug_off": debug_off, "debug_on": debug_on,
        "parity": bool(on_codes == off_codes and debug_off["detections_count"] == 1),
        "pass": bool(on_codes == off_codes and debug_off["detections_count"] == 1 and speed_conflict_check(debug_off, "P.127-80") and speed_conflict_check(debug_on, "P.127-80")),
    }
    print(f"[debug_on_off_3706] parity={out['debug_on_off_3706']['parity']} pass={out['debug_on_off_3706']['pass']}", flush=True)

    for name in TARGET5:
        key = f"process_{name.replace('.jpg', '')}"
        posted = post_image(client, CLEAN_TRAIN_IMAGES / name)
        posted["pass"] = speed_conflict_check(posted, "P.127-80")
        out[key] = posted
        print(f"[{key}] HTTP {posted['status']} pass={posted['pass']} dets={[(d.get('code'), d.get('verified'), d.get('review_reason'), d.get('display_code'), d.get('display_name_vi'), d.get('candidate_value_text')) for d in posted['detections']]}", flush=True)

    p3715 = post_image(client, CLEAN_TRAIN_IMAGES / "3715.jpg")
    p3715["pass"] = speed_conflict_check(p3715, "P.127-80")
    out["process_3715"] = p3715
    print(f"[3715] HTTP {p3715['status']} pass={p3715['pass']}", flush=True)

    p4393 = post_image(client, CLEAN_TRAIN_IMAGES / "4393.jpg")
    p4393["pass"] = speed_conflict_check(p4393, "P.127-10")
    out["process_4393"] = p4393
    print(f"[4393] HTTP {p4393['status']} pass={p4393['pass']}", flush=True)

    negative = post_image(client, BG_VAL / "bg_00162.jpg")
    negative["pass"] = bool(negative["status"] == 200 and negative["detections_count"] == 0)
    out["process_bg_00162"] = negative
    print(f"[bg_00162] HTTP {negative['status']} det={negative['detections_count']}", flush=True)

    out["live_health_127_0_0_1_5050"] = live_health_check()
    out["all_pass"] = all([
        out["health"]["pass"], out["metrics"]["pass"], out["process_0005"]["pass"],
        out["process_preview_316x166"]["pass"], out["process_preview_700x367"]["pass"],
        out["process_roi_R308b"]["pass"], out["debug_on_off_3706"]["pass"],
        *[out[f"process_{n.replace('.jpg', '')}"]["pass"] for n in TARGET5],
        out["process_3715"]["pass"], out["process_4393"]["pass"], out["process_bg_00162"]["pass"],
    ])
    out_path = STAGE / "api_smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "all_pass": out["all_pass"], "live_health_reachable": out["live_health_127_0_0_1_5050"].get("reachable")}, ensure_ascii=False), flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
