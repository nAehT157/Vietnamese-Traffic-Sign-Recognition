"""Stage 3.3 Part 3 — API smoke test through the Flask test client (no server start).

Checks:
  - GET /api/v1/health  -> 200, 82 YOLO classes / 346 classifier classes
  - GET /api/v1/metrics -> 200, metrics SHA256 matches active C2 checkpoint
  - POST /api/v1/process with {} params (backend defaults):
      * clean_det_v3/test/images/0005.png
      * preview_700x367.png (8/8, has R.308b, board 2x4)
      * bg_00162.jpg (0 detection)
      * one dense real_eval web image
Also records the honest state of http://127.0.0.1:5050/api/v1/health (read-only,
never starts/stops/kills any server).
"""
from __future__ import annotations

import sys

import os

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app import create_app  # noqa: E402
from app.core.config import MODELS_DIR  # noqa: E402

STAGE = PROJECT / "preprocessing_output" / "stage3_3_c2_recall_tiling"
CLEAN_TEST_IMAGES = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images"
PREVIEW_BOARD = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14" / "preview_700x367.png"
BG_VAL = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
DENSE_IMAGE = REAL_IMAGES / "7565454-16893246472321345181082-0-0-437-700-crop-16893247093821108253262.jpg"
EXPECTED_PREVIEW_CODES = {
    "W.208", "R.308b", "P.106a", "R.122",
    "W.201a", "W.210", "R.303", "P.139",
}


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
        "classifier_score", "board", "value_text", "value_confirmed", "has_template",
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
                "url": url,
                "reachable": True,
                "http_status": int(getattr(resp, "status", resp.getcode())),
                "response": parsed,
            }
    except Exception as exc:  # connection refused / timeout / etc.
        return {
            "url": url,
            "reachable": False,
            "http_status": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def post_image(client, path: Path) -> dict:
    started = time.perf_counter()
    with path.open("rb") as f:
        image_bytes = f.read()
    resp = client.post(
        "/api/v1/process",
        data={
            "params": "{}",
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
        "verified_count": sum(
            1 for d in dets if bool(d.get("verified")) and not bool(d.get("needs_review"))
        ),
        "codes": [d.get("code") for d in dets],
        "board": payload.get("board"),
        "detections": [compact_det(d) for d in dets],
        "warnings": payload.get("warnings") or [],
        "inference": payload.get("inference"),
        "timing_total_ms": (payload.get("timing") or {}).get("total_ms"),
        "stages_count": len(payload.get("stages") or []),
    }


def main() -> int:
    app = create_app()
    client = app.test_client()
    out: dict = {
        "schema": "stage3_3.api-smoke-test.v1",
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
        "status": resp_h.status_code,
        "body": health,
        "pass": bool(
            resp_h.status_code == 200
            and health.get("status") == "ok"
            and health.get("yolo_loaded") is True
            and health.get("classifier_loaded") is True
            and health.get("yolo_num_classes") == 82
            and health.get("classifier_num_classes") == 346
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
        "model_sha256": metrics_sha,
        "classifier_sha256": metrics_cls_sha,
        "matches_active_best_pt": metrics_sha == out["model_hashes"]["best_pt"].lower(),
        "matches_active_best_cls257_pt": metrics_cls_sha == out["model_hashes"]["best_cls257_pt"].lower(),
        "evaluation_dataset": (metrics.get("evaluation") or {}).get("dataset") if isinstance(metrics, dict) else None,
        "evaluation_e2e": (metrics.get("evaluation") or {}).get("end_to_end_pipeline") if isinstance(metrics, dict) else None,
        "pass": bool(
            resp_m.status_code == 200
            and metrics_sha == out["model_hashes"]["best_pt"].lower()
            and metrics_cls_sha == out["model_hashes"]["best_cls257_pt"].lower()
        ),
    }
    print(f"[metrics] HTTP {resp_m.status_code} sha_match={out['metrics']['matches_active_best_pt']}", flush=True)

    # 0005.png street image
    street = post_image(client, CLEAN_TEST_IMAGES / "0005.png")
    street["pass"] = bool(street["status"] == 200 and "P.131a" in street["codes"])
    out["process_0005"] = street
    print(f"[0005] HTTP {street['status']} det={street['detections_count']} codes={street['codes']}", flush=True)

    # preview_700x367 board
    preview = post_image(client, PREVIEW_BOARD)
    board = preview.get("board") or {}
    preview["pass"] = bool(
        preview["status"] == 200
        and preview["detections_count"] == 8
        and set(preview["codes"]) == EXPECTED_PREVIEW_CODES
        and "R.308b" in preview["codes"]
        and board.get("count") == 8
        and board.get("rows") == 2
        and board.get("cols") == 4
        and int(board.get("missing_cells", 0)) == 0
        and all(d.get("board") is True for d in preview["detections"])
        and all(d.get("verified") is False for d in preview["detections"])
    )
    out["process_preview_700x367"] = preview
    print(f"[preview] HTTP {preview['status']} det={preview['detections_count']} board={board} codes={sorted(preview['codes'])}", flush=True)

    # negative bg_00162
    negative = post_image(client, BG_VAL / "bg_00162.jpg")
    negative["pass"] = bool(negative["status"] == 200 and negative["detections_count"] == 0)
    out["process_bg_00162"] = negative
    print(f"[bg_00162] HTTP {negative['status']} det={negative['detections_count']}", flush=True)

    # dense real_eval web image with default backend params
    dense = post_image(client, DENSE_IMAGE)
    dense["image"] = DENSE_IMAGE.name
    dense["pass"] = bool(dense["status"] == 200 and dense["detections_count"] > 0)
    out["process_dense_real_eval"] = dense
    print(f"[dense] HTTP {dense['status']} det={dense['detections_count']} codes={dense['codes']}", flush=True)

    out["live_health_127_0_0_1_5050"] = live_health_check()
    out["all_pass"] = all([
        out["health"]["pass"],
        out["metrics"]["pass"],
        out["process_0005"]["pass"],
        out["process_preview_700x367"]["pass"],
        out["process_bg_00162"]["pass"],
        out["process_dense_real_eval"]["pass"],
    ])
    out_path = STAGE / "api_smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "all_pass": out["all_pass"]}, ensure_ascii=False), flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
