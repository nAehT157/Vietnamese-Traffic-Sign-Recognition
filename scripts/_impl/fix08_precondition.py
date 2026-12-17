"""Fix 08: capture read-only preconditions (hashes, flags, env, server health).

Run:
    .venv\\Scripts\\python.exe scripts\\_impl\\fix08_precondition.py \
        --out preprocessing_output/fix_08/20261216_fix08_recognition/precondition.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))


def sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
        ).stdout.strip()
    except Exception as exc:
        return f"error:{exc}"


def health_check() -> dict:
    try:
        with socket.create_connection(("127.0.0.1", 5050), timeout=1.5):
            return {"reachable": True, "url": "http://127.0.0.1:5050/api/v1/health"}
    except OSError as exc:
        return {
            "reachable": False,
            "url": "http://127.0.0.1:5050/api/v1/health",
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    from app.services import vision_engine as ve

    checkpoints = {
        "backend/models/best.pt": sha(PROJECT / "backend/models/best.pt"),
        "backend/models/best_cls257.pt": sha(PROJECT / "backend/models/best_cls257.pt"),
        "backend/models/best_cls257_prev.pt": sha(PROJECT / "backend/models/best_cls257_prev.pt"),
        "runs/vn_traffic_yolov8s_clean_v2/weights/best.pt": sha(
            PROJECT / "runs/vn_traffic_yolov8s_clean_v2/weights/best.pt"
        ),
        "runs/vn_qcvn257_cls_v8/weights/best.pt": sha(
            PROJECT / "runs/vn_qcvn257_cls_v8/weights/best.pt"
        ),
    }
    code_files = [
        "backend/app/services/vision_engine.py",
        "backend/app/services/sign_value_reader.py",
        "backend/app/services/sign_number_refiner.py",
        "backend/app/services/sign_symbol_refiner.py",
        "backend/app/domain/value_classes.py",
        "backend/app/domain/catalog.py",
        "frontend/src/components/detectionLedger.js",
        "frontend/src/features/dashcamPage.js",
        "scripts/_impl/build_qcvn257_cls.py",
    ]
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "node": run(["node", "--version"]),
        "git_head": run(["git", "rev-parse", "HEAD"]),
    }
    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        versions["torch_error"] = str(exc)
    payload = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "git_status_porcelain": run(["git", "status", "--porcelain"]),
        "git_diff_stat": run(["git", "diff", "--stat"]),
        "checkpoint_sha256": checkpoints,
        "code_sha256": {p: sha(PROJECT / p) for p in code_files},
        "queue_sha256": {
            "review_queue.json": sha(PROJECT / "preprocessing_output/codex_audit_08/review_queue.json"),
            "summary.json": sha(PROJECT / "preprocessing_output/codex_audit_08/summary.json"),
            "links_v8.json": sha(PROJECT / "preprocessing_output/codex_audit_08/links_v8.json"),
        },
        "default_flags": {
            "letterbox_trim": ve.DEFAULT_ENABLE_LETTERBOX_TRIM,
            "small_raw_pad": ve.DEFAULT_ENABLE_SMALL_RAW_PAD,
            "relative_classifier_crop": ve.DEFAULT_ENABLE_RELATIVE_CLASSIFIER_CROP,
            "concordant_review_gate": ve.DEFAULT_ENABLE_CONCORDANT_REVIEW_GATE,
            "green_guide_require_cls": ve.DEFAULT_ENABLE_GREEN_GUIDE_REQUIRE_CLS,
        },
        "preset": {
            "detector_mode": "yolo", "yolo_conf": 0.45, "yolo_iou": 0.45,
            "yolo_imgsz": 640, "agnostic_nms": True, "fast_stream": False,
        },
        "device_env": {
            "VISION_DEVICE": os.environ.get("VISION_DEVICE"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "versions": versions,
        "server_5050": health_check(),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"[OK] wrote {out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
