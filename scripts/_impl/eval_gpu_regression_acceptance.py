"""Acceptance checks for the post-GPU regression fixes (current working tree).

Runs through the Flask test client, i.e. the real multipart upload endpoint
`POST /api/v1/process` with the frontend upload defaults, without stopping any
existing server and without overriding internal engine parameters.

Sets kept separate in the output JSON:
  - constructed 2x4 board (316x166, 700x367)
  - user screenshot preview (316x166, 700x367) and three single ROIs
  - six labelled real_eval images (seen flags preserved)
  - six official82 test images: 0388/0389/0390/0391/0395/0617
  - debug on/off parity and fast_stream timing on one real frame

Usage:
    $env:VISION_DEVICE='auto'
    $env:CUDA_VISIBLE_DEVICES='0'
    .venv\\Scripts\\python.exe scripts/_impl/eval_gpu_regression_acceptance.py ^
        --out-json preprocessing_output/gpu_regression_2026-12-14/acceptance.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
BACKEND = PROJECT / "backend"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))
sys.path.insert(0, str(PROJECT / "backend" / "tests"))
sys.path.insert(0, str(PROJECT / "scripts"))

os.environ.setdefault("VISION_DEVICE", "auto")

from app import create_app  # noqa: E402
from app.core.config import MODELS_DIR as ACTIVE_MODELS_DIR  # noqa: E402
from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for  # noqa: E402
from scripts._impl.fix06_eval_context import build_eval_context  # noqa: E402
from scripts._impl.real_eval_common import greedy_match, load_labels  # noqa: E402

OUT_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
FIXES_DIR = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
OFFICIAL_TEST = PROJECT / "preprocessing_output" / "official82" / "test" / "images"
DATA_YAML = PROJECT / "preprocessing_output" / "data_official82.yaml"

UPLOAD_PARAMS = {
    "detector_mode": "yolo",
    "yolo_conf": 0.45,
    "yolo_iou": 0.45,
    "yolo_imgsz": 640,
    "agnostic_nms": True,
    "enable_bilateral": True,
    "bilateral_d": 5,
    "sigma_color": 40,
    "sigma_space": 40,
    "enable_clahe": True,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "noise_sigma": 0,
    "blur_kernel": 1,
    "brightness_shift": 0,
    "rotate_deg": 0,
    "fast_stream": False,
}

REAL6 = [
    "2021_03_22_17_53_IMG_4997-6652ea3395824f8196967eef236f68de.jpg",
    "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG",
    "duong-sat.jpg",
    "bienbao-1-1493093381.jpg",
    "Bien-bao-cho-ngoat-phai-W_202b.jpg",
    "w211a-thuc-te (2).jpg",
]
FOCUS6 = ["0388.jpg", "0389.jpg", "0390.jpg", "0391.jpg", "0395.jpg", "0617.jpg"]
BOARD_EXPECTED = [
    ["W.208", "R.308b", "P.106a", "R.122"],
    ["W.201a", "W.210", "R.303", "P.139"],
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_det(det: dict) -> dict:
    keys = (
        "code", "model_class_id", "class_id", "name_vi", "confidence", "bbox_px", "bbox_yolo", "source_engine",
        "code_source", "detection_reason", "review_reason", "value_text",
        "verified", "needs_review", "board", "classifier_score", "has_template",
    )
    return {k: det.get(k) for k in keys if k in det}


def apply_param_overrides(base: dict, overrides: list[str]) -> dict:
    """Parse repeatable --set key=value overrides like eval_upload_pipeline_ablation."""
    params = dict(base)
    for item in overrides:
        key, _, raw = str(item).partition("=")
        key, raw = key.strip(), raw.strip()
        if not key:
            continue
        if raw.lower() in ("true", "false"):
            params[key] = raw.lower() == "true"
            continue
        try:
            number = float(raw)
        except ValueError:
            number = None
        if number is not None and key not in ("detector_mode",):
            params[key] = (
                int(number)
                if number.is_integer() and key.endswith(("imgsz", "_d", "grid", "calls", "side"))
                else number
            )
        else:
            params[key] = raw
    return params


def post_multipart(client, image_bytes: bytes, filename: str, params: dict) -> dict:
    started = time.perf_counter()
    resp = client.post(
        "/api/v1/process",
        data={"params": json.dumps(params), "image": (io.BytesIO(image_bytes), filename)},
        content_type="multipart/form-data",
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    payload = resp.get_json() or {}
    return {
        "status": resp.status_code,
        "wall_ms": round(elapsed, 1),
        "resolution": payload.get("resolution"),
        "detections": [compact_det(d) for d in payload.get("detections") or []],
        "board": payload.get("board"),
        "fast_stream": payload.get("fast_stream"),
        "stages_count": len(payload.get("stages") or []),
        "histograms_count": len(payload.get("histograms") or {}),
        "timing": payload.get("timing"),
        "inference": payload.get("inference"),
        "warnings": payload.get("warnings") or [],
        "raw": payload,
    }


def encode_image(bgr: np.ndarray, ext: str = ".png") -> bytes:
    ok, encoded = cv2.imencode(ext, bgr)
    assert ok
    return encoded.tobytes()


GATE_CASES = (
    ("P.115-3t", BACKEND / "app" / "assets" / "qcvn_values" / "P.115-3t.png", "P.115-3t", "3t"),
    ("P.110a", BACKEND / "app" / "assets" / "qcvn" / "P.110a.png", "P.110a", ""),
    ("P.104", BACKEND / "app" / "assets" / "qcvn" / "P.104.png", "P.104", ""),
    ("P.112", BACKEND / "app" / "assets" / "qcvn" / "P.112.png", "P.112", ""),
    ("P.107", BACKEND / "app" / "assets" / "qcvn" / "P.107.png", "P.107", ""),
    ("P.117", BACKEND / "app" / "assets" / "qcvn_values" / "P.117-2.2m.png", "P.117-2.2m", "2,2m"),
)


def load_reference_manifest() -> dict:
    for path in (
        PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "acceptance_after.json",
        OUT_DIR / "acceptance.json",
    ):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                manifest = data.get("manifest") or {}
                if manifest:
                    return {"path": str(path), "manifest": manifest}
            except Exception:
                continue
    return {"path": "", "manifest": {}}


def board_cell_codes(detections: list[dict], width: int, height: int) -> dict[str, str]:
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    out: dict[str, str] = {}
    for det in detections:
        box = det.get("bbox_px") or [0, 0, 0, 0]
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        col = int((cx - mx) // max(1, cellw))
        row = int((cy - my) // max(1, cellh))
        out[f"{row}:{col}"] = str(det.get("code") or "")
    return out


def expected_cell_map() -> dict[str, str]:
    return {
        f"{row}:{col}": code
        for row, codes in enumerate(BOARD_EXPECTED)
        for col, code in enumerate(codes)
    }


def board_check(
    detections: list[dict],
    board: dict | None,
    width: int,
    height: int,
    *,
    expected_cells: int = 8,
    require_complete: bool = True,
) -> dict:
    cells = board_cell_codes(detections, width, height)
    expected = expected_cell_map()
    correct = sum(
        1 for cell, code in expected.items() if cells.get(cell) == code
    )
    box_count = len(detections)
    extra_cells = sorted(set(cells) - set(expected))
    board_flags = {
        "present": board is not None,
        "count": (board or {}).get("count"),
        "rows": (board or {}).get("rows"),
        "cols": (board or {}).get("cols"),
        "all_board_true": bool(detections) and all(bool(d.get("board")) for d in detections),
        "all_needs_review": bool(detections) and all(bool(d.get("needs_review")) for d in detections),
        "all_verified_false": bool(detections) and all(d.get("verified") is False for d in detections),
    }
    verified_flags = {
        "verified_true": sum(1 for d in detections if d.get("verified") is True),
        "verified_false": sum(1 for d in detections if d.get("verified") is False),
        "needs_review_true": sum(1 for d in detections if d.get("needs_review") is True),
        "board_true": sum(1 for d in detections if d.get("board") is True),
    }
    reasons = []
    if box_count != expected_cells:
        reasons.append(f"box_count={box_count} expected={expected_cells}")
    if correct != expected_cells or extra_cells:
        reasons.append(f"correct_codes={correct}/{expected_cells} cells={cells}")
    if not board_flags["present"]:
        reasons.append("board=None")
    elif require_complete:
        if board_flags["count"] != expected_cells:
            reasons.append(f"board_count={board_flags['count']}")
        if board_flags["rows"] != 2 or board_flags["cols"] != 4:
            reasons.append(f"board_grid={board_flags['rows']}x{board_flags['cols']}")
    if not board_flags["all_board_true"]:
        reasons.append("not_all_board_true")
    if not board_flags["all_needs_review"]:
        reasons.append("not_all_needs_review")
    if not board_flags["all_verified_false"]:
        reasons.append("not_all_verified_false")
    return {
        "box_count": box_count,
        "correct_code_count": correct,
        "codes_by_cell": cells,
        "extra_cells": extra_cells,
        "board_state": board_flags,
        "verified_flags": verified_flags,
        "status": "PASS" if not reasons else "FAIL",
        "fail_reasons": reasons,
    }


def single_roi_check(detections: list[dict], expected_code: str) -> dict:
    codes = [str(d.get("code") or "") for d in detections]
    flags = {
        "verified_true": sum(1 for d in detections if d.get("verified") is True),
        "verified_false": sum(1 for d in detections if d.get("verified") is False),
        "needs_review_true": sum(1 for d in detections if d.get("needs_review") is True),
        "board_true": sum(1 for d in detections if d.get("board") is True),
    }
    reasons = []
    if len(detections) != 1:
        reasons.append(f"box_count={len(detections)} expected=1")
    if codes != [expected_code]:
        reasons.append(f"codes={codes} expected=[{expected_code}]")
    return {
        "box_count": len(detections),
        "correct_code_count": sum(1 for c in codes if c == expected_code),
        "codes": codes,
        "expected_code": expected_code,
        "board_state": {"present": any(bool(d.get("board")) for d in detections),
                        "all_board_true": bool(detections) and all(bool(d.get("board")) for d in detections)},
        "verified_flags": flags,
        "status": "PASS" if not reasons else "FAIL",
        "fail_reasons": reasons,
    }


def set_status(checks: list[dict]) -> str:
    statuses = [str(c.get("status") or "") for c in checks]
    if any(s == "FAIL" for s in statuses):
        return "FAIL"
    if any(s == "MISSING" for s in statuses):
        return "MISSING"
    return "PASS"


def make_board(width: int, height: int) -> np.ndarray:
    assets = BACKEND / "app" / "assets" / "qcvn"
    img = np.full((height, width, 3), (238, 244, 248), np.uint8)
    mx, my = max(8, width // 20), max(8, height // 16)
    cellw = (width - 2 * mx) // 4
    cellh = (height - 2 * my) // 2
    for row, codes in enumerate(BOARD_EXPECTED):
        for col, code in enumerate(codes):
            icon = cv2.imdecode(
                np.fromfile(str(assets / f"{code}.png"), dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if icon.shape[2] == 4:
                alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
                icon = np.clip(icon[:, :, :3] * alpha + 238.0 * (1 - alpha), 0, 255).astype(np.uint8)
            size = min(cellw, cellh) - 4
            icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            x = mx + col * cellw + (cellw - size) // 2
            y = my + row * cellh + (cellh - size) // 2
            img[y:y + size, x:x + size] = icon
    return img


def evaluate(detections: list[dict], gt_rows: list[dict], names: list[str]) -> dict:
    boxes = [list(map(float, g["bbox"])) for g in gt_rows]
    det_boxes = [list(map(float, d.get("bbox_px") or [0, 0, 0, 0])) for d in detections]
    pairs = greedy_match(boxes, det_boxes, iou_thr=0.5)
    pair_by_gt = {gi: di for gi, di in pairs}
    matched_det = {di for _, di in pairs}
    matches = []
    tp = wrong = 0
    for gi, gt in enumerate(gt_rows):
        di = pair_by_gt.get(gi)
        if di is None:
            matches.append({
                "gt_code": gt["code"], "status": "missed", "gt_bbox": gt["bbox"],
            })
            continue
        det = detections[di]
        ok = str(det.get("code") or "") == gt["code"]
        tp += int(ok)
        wrong += int(not ok)
        matches.append({
            "gt_code": gt["code"],
            "gt_bbox": gt["bbox"],
            "det_code": det.get("code"),
            "det_bbox": det.get("bbox_px"),
            "status": "tp" if ok else "wrong",
            "confidence": det.get("confidence"),
            "source_engine": det.get("source_engine"),
            "code_source": det.get("code_source"),
            "verified": det.get("verified"),
            "needs_review": det.get("needs_review"),
            "review_reason": det.get("review_reason"),
        })
    spurious = []
    for di, det in enumerate(detections):
        if di in matched_det:
            continue
        spurious.append({
            "det_code": det.get("code"),
            "det_bbox": det.get("bbox_px"),
            "confidence": det.get("confidence"),
            "source_engine": det.get("source_engine"),
            "code_source": det.get("code_source"),
            "verified": det.get("verified"),
            "needs_review": det.get("needs_review"),
            "review_reason": det.get("review_reason"),
        })
    keep = {
        i for i, d in enumerate(detections)
        if bool(d.get("verified")) and not bool(d.get("needs_review")) and not bool(d.get("board"))
    }
    pairs_v = [(gi, di) for gi, di in pairs if di in keep]
    v_tp = sum(
        1 for gi, di in pairs_v
        if str(detections[di].get("code") or "") == gt_rows[gi]["code"]
    )
    review_dets = sum(
        1 for d in detections
        if d.get("board") or d.get("needs_review") or d.get("verified") is False
    )
    by_source: dict[str, dict] = {}
    for di, det in enumerate(detections):
        key = str(det.get("source_engine") or "")
        row = by_source.setdefault(key, {"det": 0, "matched": 0, "tp": 0})
        row["det"] += 1
        if di in matched_det:
            row["matched"] += 1
        if any(di == pd for _, pd in pairs) and di in keep:
            row["tp"] += 1
    # Recompute TP per source from matches to keep provenance exact.
    for row in by_source.values():
        row["tp"] = 0
    for gi, di in pairs:
        if str(detections[di].get("code") or "") == gt_rows[gi]["code"]:
            by_source[str(detections[di].get("source_engine") or "")]["tp"] += 1
    n_gt, n_det = len(gt_rows), len(detections)
    v_det = len(keep)
    return {
        "gt": n_gt, "det": n_det, "matched": len(pairs), "tp": tp, "wrong": wrong,
        "missed": n_gt - len(pairs), "spurious": n_det - len(matched_det),
        "detection_recall": round(len(pairs) / n_gt, 4) if n_gt else None,
        "classification_acc": round(tp / len(pairs), 4) if pairs else None,
        "end_to_end_recall": round(tp / n_gt, 4) if n_gt else None,
        "precision": round(tp / n_det, 4) if n_det else None,
        "verified": {
            "det": v_det, "matched": len(pairs_v), "tp": v_tp,
            "wrong": len(pairs_v) - v_tp, "spurious": v_det - len(pairs_v),
            "precision": round(v_tp / v_det, 4) if v_det else None,
            "recall": round(v_tp / n_gt, 4) if n_gt else None,
        },
        "review_detections": review_dets,
        "review_rate": round(review_dets / n_det, 4) if n_det else None,
        "by_source": by_source,
        "matches": matches,
        "spurious_detections": spurious,
    }


def aggregate(items: list[dict]) -> dict:
    keys = ("gt", "det", "matched", "tp", "wrong", "missed", "spurious")
    totals = {k: sum(int(item[k]) for item in items) for k in keys}
    v = {k: sum(int(item["verified"][k]) for item in items) for k in ("det", "matched", "tp", "wrong", "spurious")}
    review = sum(int(item["review_detections"]) for item in items)
    n_gt, n_det = totals["gt"], totals["det"]
    v_det = v["det"]
    return {
        **totals,
        "detection_recall": round(totals["matched"] / n_gt, 4) if n_gt else None,
        "classification_acc": round(totals["tp"] / totals["matched"], 4) if totals["matched"] else None,
        "end_to_end_recall": round(totals["tp"] / n_gt, 4) if n_gt else None,
        "precision": round(totals["tp"] / n_det, 4) if n_det else None,
        "verified": {
            **v,
            "precision": round(v["tp"] / v_det, 4) if v_det else None,
            "recall": round(v["tp"] / n_gt, 4) if n_gt else None,
        },
        "review_detections": review,
        "review_rate": round(review / n_det, 4) if n_det else None,
    }


def gt_rows_real_eval(names: list[str], labels: dict) -> list[dict]:
    rows = []
    for name in REAL_IMAGES:
        pass
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default=str(OUT_DIR / "acceptance.json"))
    parser.add_argument(
        "--negatives-dir",
        default=str(PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"),
    )
    parser.add_argument("--negatives-limit", type=int, default=100)
    parser.add_argument(
        "--negatives-list",
        default="",
        help="Fix 07: optional JSON manifest/list of negative image names (overrides negatives100 list)",
    )
    parser.add_argument(
        "--negatives-strict-zero",
        action="store_true",
        help="Fix 05 gate: require exactly 0 detections and 0 verified on negatives100",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Fix 07: override upload param key=value (e.g. green_guide_require_cls=true)",
    )
    args = parser.parse_args()
    params = apply_param_overrides(UPLOAD_PARAMS, args.set)

    app = create_app()
    client = app.test_client()
    health = client.get("/api/v1/health").get_json()
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = [str(n) for n in data["names"]]
    labels = load_labels()
    ref = load_reference_manifest()
    ref_manifest = ref.get("manifest") or {}
    out: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "health": health,
        "params": params,
        "param_overrides": list(args.set),
        "weights": {
            "models_dir": str(ACTIVE_MODELS_DIR),
            "best.pt": sha256_file(ACTIVE_MODELS_DIR / "best.pt") if (ACTIVE_MODELS_DIR / "best.pt").is_file() else None,
            "best_cls257.pt": (
                sha256_file(ACTIVE_MODELS_DIR / "best_cls257.pt")
                if (ACTIVE_MODELS_DIR / "best_cls257.pt").is_file() else None
            ),
        },
        "reference_manifest": ref,
        "sets": {},
        "manifest": {},
        "checks": [],
    }
    out["evaluation_context"] = build_eval_context(
        data_yaml=DATA_YAML,
        params=params,
        split="acceptance",
        device=health.get("detector_device") or os.environ.get("VISION_DEVICE"),
        models_dir=ACTIVE_MODELS_DIR,
        extra={
            "evaluation_type": "acceptance",
            "health": health,
            "param_overrides": list(args.set),
            "negatives_list_path": str(args.negatives_list) if args.negatives_list else None,
            "negatives_list_sha256": (
                sha256_file(Path(args.negatives_list))
                if args.negatives_list and Path(args.negatives_list).is_file()
                else None
            ),
            "negatives_limit": args.negatives_limit,
        },
    )

    # 1. Constructed 2x4 board (separate from user screenshot).
    board_rows = []
    for width, height in ((316, 166), (700, 367)):
        bgr = make_board(width, height)
        data_bytes = encode_image(bgr, ".png")
        res = post_multipart(client, data_bytes, f"constructed_board_{width}x{height}.png", dict(params))
        res.pop("raw", None)
        expected = {c: True for row in BOARD_EXPECTED for c in row}
        got = Counter(d["code"] for d in res["detections"])
        check = board_check(
            res["detections"], res.get("board"), width, height,
            expected_cells=8, require_complete=True,
        )
        expected_sha = ref_manifest.get(f"constructed_board_{width}x{height}")
        board_rows.append({
            "size": [width, height],
            "sha256": sha256_bytes(data_bytes),
            "sha256_expected": expected_sha,
            "sha256_match": expected_sha is None or expected_sha == sha256_bytes(data_bytes),
            "result": res,
            "expected_codes": BOARD_EXPECTED,
            "codes_ok": sorted(got) == sorted(expected),
            "all_board_review": all(
                bool(d.get("board")) and bool(d.get("needs_review")) and d.get("verified") is False
                for d in res["detections"]
            ),
            "board_count": (res.get("board") or {}).get("count"),
            **check,
        })
        if expected_sha is not None and expected_sha != sha256_bytes(data_bytes):
            board_rows[-1]["status"] = "FAIL"
            board_rows[-1]["fail_reasons"].append("constructed sha256 mismatch")
        out["manifest"][f"constructed_board_{width}x{height}"] = sha256_bytes(data_bytes)
    out["sets"]["constructed_board"] = board_rows
    out["checks"].append({
        "set": "constructed_board",
        "status": set_status(board_rows),
        "items": [
            {
                "name": f"constructed_board_{r['size'][0]}x{r['size'][1]}",
                "status": r["status"],
                "box_count": r["box_count"],
                "correct_code_count": r["correct_code_count"],
                "board_state": r["board_state"],
                "verified_flags": r["verified_flags"],
                "fail_reasons": r["fail_reasons"],
            }
            for r in board_rows
        ],
    })

    # 2. User screenshot preview + single ROIs (local-only files, never
    # substituted with constructed boards).  SHA256 must match acceptance JSON.
    screenshot_rows = {}
    roi_expected = {
        "roi_R308b": "R.308b",
        "roi_W201a": "W.201a",
        "roi_P138": "P.138",
    }
    for name, filename in (
        ("preview_316x166", "preview_316x166.png"),
        ("preview_700x367", "preview_700x367.png"),
        ("roi_W201a", "roi_W201a.png"),
        ("roi_R308b", "roi_R308b.png"),
        ("roi_P138", "roi_P138.png"),
    ):
        path = OUT_DIR / filename
        expected_sha = ref_manifest.get(name)
        if not path.is_file():
            screenshot_rows[name] = {
                "missing": str(path),
                "sha256_expected": expected_sha,
                "status": "MISSING",
                "fail_reasons": [f"missing image: {path}"],
                "box_count": 0,
                "correct_code_count": 0,
            }
            continue
        data_bytes = path.read_bytes()
        actual_sha = sha256_bytes(data_bytes)
        res = post_multipart(client, data_bytes, filename, dict(params))
        res.pop("raw", None)
        resolution = res.get("resolution") or {}
        width = int(resolution.get("width") or 0)
        height = int(resolution.get("height") or 0)
        if name.startswith("preview_"):
            check = board_check(
                res["detections"], res.get("board"), width, height,
                expected_cells=8, require_complete=True,
            )
        else:
            check = single_roi_check(res["detections"], roi_expected[name])
        if expected_sha is not None and expected_sha != actual_sha:
            check["status"] = "FAIL"
            check["fail_reasons"].append("sha256 does not match reference manifest")
        screenshot_rows[name] = {
            "sha256": actual_sha,
            "sha256_expected": expected_sha,
            "sha256_match": expected_sha is None or expected_sha == actual_sha,
            "result": res,
            **check,
        }
        out["manifest"][name] = actual_sha
    preview_checks = [
        screenshot_rows[n] for n in ("preview_316x166", "preview_700x367")
        if n in screenshot_rows
    ]
    roi_checks = [screenshot_rows[n] for n in roi_expected if n in screenshot_rows]
    out["sets"]["user_screenshot_rois"] = screenshot_rows
    out["checks"].append({
        "set": "user_screenshot_rois",
        "status": set_status(preview_checks + roi_checks),
        "items": [
            {
                "name": name,
                "status": row.get("status", "MISSING"),
                "box_count": row.get("box_count", 0),
                "correct_code_count": row.get("correct_code_count", 0),
                "board_state": row.get("board_state"),
                "verified_flags": row.get("verified_flags"),
                "sha256_match": row.get("sha256_match"),
                "fail_reasons": row.get("fail_reasons", []),
            }
            for name, row in screenshot_rows.items()
        ],
    })

    # 3. Six labelled real_eval images.
    real_rows = []
    for name in REAL6:
        path = REAL_IMAGES / name
        label = labels.get(name) or {}
        gt = [
            {"code": str(g["code"]), "bbox": [float(v) for v in g["bbox"]]}
            for g in label.get("labels", [])
            if not g.get("ignore")
        ]
        data_bytes = path.read_bytes()
        res = post_multipart(client, data_bytes, name, dict(params))
        ev = evaluate(res["detections"], gt, names)
        out["manifest"][f"real_eval/{name}"] = sha256_bytes(data_bytes)
        res.pop("raw", None)
        detections = res.pop("detections")
        real_rows.append({
            "image": name,
            "seen": bool(label.get("seen", False)),
            "confirmed": bool(label.get("confirmed", False)),
            "sha256": sha256_bytes(data_bytes),
            "metrics": ev,
            "detections": detections,
            "result_meta": {
                k: res.get(k) for k in ("status", "wall_ms", "resolution", "board", "timing", "inference")
            },
        })
    real_summary = aggregate([r["metrics"] for r in real_rows])
    real_allowed = bool(
        real_summary.get("wrong", 1) == 0
        and int(real_summary.get("tp") or 0) >= 6
        and int((real_summary.get("verified") or {}).get("wrong") or 0) == 0
        and int((real_summary.get("verified") or {}).get("spurious") or 0) <= 1
    )
    out["sets"]["real_eval_6"] = {
        "images": real_rows,
        "summary": real_summary,
        "summary_unseen": aggregate([r["metrics"] for r in real_rows if not r["seen"]]),
        "box_count": real_summary.get("det"),
        "correct_code_count": real_summary.get("tp"),
        "board_state": {
            "board_detections": sum(
                1 for r in real_rows for d in r["detections"] if d.get("board")
            ),
        },
        "verified_flags": real_summary.get("verified"),
        "status": "PASS" if real_allowed else "FAIL",
    }
    out["checks"].append({
        "set": "real_eval_6",
        "status": out["sets"]["real_eval_6"]["status"],
        "items": [{
            "name": "real_eval_6",
            "status": out["sets"]["real_eval_6"]["status"],
            "box_count": real_summary.get("det"),
            "correct_code_count": real_summary.get("tp"),
            "verified_flags": real_summary.get("verified"),
            "fail_reasons": [] if real_allowed else [
                f"tp={real_summary.get('tp')} wrong={real_summary.get('wrong')}"
            ],
        }],
    })

    # 4. Six focus images on official82 test (0388..0395 + 0617).
    focus_rows = []
    for name in FOCUS6:
        path = OFFICIAL_TEST / name
        size = _image_size(path)
        raw, _errs = _valid_boxes(_label_for(path), size)
        gt = []
        for cid, vals in raw:
            cx, cy, bw, bh = (float(v) for v in vals)
            box = [
                (cx - bw / 2) * size[0], (cy - bh / 2) * size[1],
                (cx + bw / 2) * size[0], (cy + bh / 2) * size[1],
            ]
            code = str(resolve_class(names[cid], cid).get("code") or f"CLS-{cid:02d}")
            gt.append({"code": code, "bbox": box, "class_id": cid})
        data_bytes = path.read_bytes()
        res = post_multipart(client, data_bytes, name, dict(params))
        ev = evaluate(res["detections"], gt, names)
        out["manifest"][f"official82_test/{name}"] = sha256_bytes(data_bytes)
        res.pop("raw", None)
        detections = res.pop("detections")
        focus_rows.append({
            "image": name,
            "sha256": sha256_bytes(data_bytes),
            "metrics": ev,
            "detections": detections,
            "result_meta": {
                k: res.get(k) for k in ("status", "wall_ms", "resolution", "board", "timing", "inference")
            },
        })
    focus_summary = aggregate([r["metrics"] for r in focus_rows])
    focus_ok = bool(
        int(focus_summary.get("gt") or 0) == 8
        and int(focus_summary.get("tp") or 0) == 8
        and int(focus_summary.get("wrong") or 0) == 0
        and int(focus_summary.get("spurious") or 0) == 0
    )
    out["sets"]["official82_focus_6"] = {
        "images": focus_rows,
        "summary": focus_summary,
        "box_count": focus_summary.get("det"),
        "correct_code_count": focus_summary.get("tp"),
        "verified_flags": focus_summary.get("verified"),
        "status": "PASS" if focus_ok else "FAIL",
    }
    out["checks"].append({
        "set": "official82_focus_6",
        "status": out["sets"]["official82_focus_6"]["status"],
        "items": [{
            "name": "official82_focus_6",
            "status": out["sets"]["official82_focus_6"]["status"],
            "box_count": focus_summary.get("det"),
            "correct_code_count": focus_summary.get("tp"),
            "verified_flags": focus_summary.get("verified"),
            "fail_reasons": [] if focus_ok else [f"summary={focus_summary}"],
        }],
    })

    # 4b. Six gate cases from gate_recognition_ab.json (reference used yolo_sim;
    # here original asset images are uploaded through the real detector).
    gate_source = FIXES_DIR / "gate_recognition_ab.json"
    gate_ref = {}
    if gate_source.is_file():
        try:
            gate_ref = json.loads(gate_source.read_text(encoding="utf-8"))
        except Exception:
            gate_ref = {}
    gate_rows = {}
    for case_name, asset_path, expected_code, expected_value in GATE_CASES:
        if not asset_path.is_file():
            gate_rows[case_name] = {
                "missing": str(asset_path),
                "expected_code": expected_code,
                "expected_value": expected_value,
                "status": "MISSING",
                "box_count": 0,
                "correct_code_count": 0,
                "fail_reasons": [f"missing asset: {asset_path}"],
            }
            continue
        data_bytes = asset_path.read_bytes()
        res = post_multipart(client, data_bytes, asset_path.name, dict(params))
        res.pop("raw", None)
        dets = res["detections"]
        codes = [str(d.get("code") or "") for d in dets]
        values = [str(d.get("value_text") or "") for d in dets]
        matched = [
            d for d in dets
            if str(d.get("code") or "") == expected_code
            and (not expected_value or str(d.get("value_text") or "") == expected_value)
        ]
        reasons = []
        if len(dets) != 1:
            reasons.append(f"box_count={len(dets)} expected=1 codes={codes}")
        if not matched:
            reasons.append(f"expected={expected_code}/{expected_value!r} got={list(zip(codes, values))}")
        row = {
            "asset": str(asset_path),
            "sha256": sha256_bytes(data_bytes),
            "expected_code": expected_code,
            "expected_value": expected_value,
            "reference_yolo_sim": {
                "prev": (gate_ref.get("prev") or {}).get(case_name),
                "v7": (gate_ref.get("v7") or {}).get(case_name),
            },
            "box_count": len(dets),
            "correct_code_count": len(matched),
            "codes": codes,
            "values": values,
            "verified_flags": {
                "verified_true": sum(1 for d in dets if d.get("verified") is True),
                "verified_false": sum(1 for d in dets if d.get("verified") is False),
                "needs_review_true": sum(1 for d in dets if d.get("needs_review") is True),
            },
            "board_state": {"present": res.get("board") is not None},
            "result": res,
            "status": "PASS" if not reasons else "FAIL",
            "fail_reasons": reasons,
        }
        gate_rows[case_name] = row
        out["manifest"][f"gate_assets/{asset_path.name}"] = sha256_bytes(data_bytes)
    out["sets"]["gate_recognition_ab_6"] = {
        "reference_json": str(gate_source),
        "note": "Separate from constructed_board/user_screenshot_rois: original images uploaded through the real detector.",
        "items": gate_rows,
        "status": set_status(list(gate_rows.values())),
    }
    out["checks"].append({
        "set": "gate_recognition_ab_6",
        "status": out["sets"]["gate_recognition_ab_6"]["status"],
        "items": [
            {
                "name": k,
                "status": v.get("status", "MISSING"),
                "box_count": v.get("box_count", 0),
                "correct_code_count": v.get("correct_code_count", 0),
                "board_state": v.get("board_state"),
                "verified_flags": v.get("verified_flags"),
                "fail_reasons": v.get("fail_reasons", []),
            }
            for k, v in gate_rows.items()
        ],
    })

    # 4c. Same 100 negative crops (if requested), uploaded through the endpoint.
    negatives_summary = None
    if args.negatives_limit > 0:
        neg_dir = Path(args.negatives_dir)
        neg_names: list[str] = []
        if args.negatives_list:
            list_path = Path(args.negatives_list)
            list_data = json.loads(list_path.read_text(encoding="utf-8-sig"))
            raw_items = (
                list_data.get("items")
                or list_data.get("images")
                or list_data.get("names")
                or (list_data if isinstance(list_data, list) else [])
            )
            for item in raw_items:
                if isinstance(item, dict):
                    name = item.get("image") or item.get("name") or item.get("filename")
                    if name:
                        neg_names.append(str(name))
                elif item:
                    neg_names.append(str(item))
        prev_neg = FIXES_DIR / "negatives100_after.json"
        if not neg_names and prev_neg.is_file():
            try:
                prev_data = json.loads(prev_neg.read_text(encoding="utf-8"))
                neg_names = [
                    str(r.get("image")) for r in
                    ((prev_data.get("negatives") or {}).get("per_image") or [])
                ]
            except Exception:
                neg_names = []
        if not neg_names and neg_dir.is_dir():
            all_neg = sorted(
                p for p in neg_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
            )
            import random
            neg_names = [p.name for p in sorted(random.Random(42).sample(all_neg, min(args.negatives_limit, len(all_neg))))]
        neg_names = neg_names[: args.negatives_limit]
        neg_rows = []
        for name in neg_names:
            path = neg_dir / name
            if not path.is_file():
                neg_rows.append({"image": name, "missing": True, "status": "MISSING"})
                continue
            res = post_multipart(client, path.read_bytes(), name, dict(params))
            dets = res["detections"]
            neg_rows.append({
                "image": name,
                "box_count": len(dets),
                "codes": [d.get("code") for d in dets],
                "verified_true": sum(
                    1 for d in dets if bool(d.get("verified")) and not bool(d.get("needs_review"))
                ),
                "verified_flags": {
                    "verified_true": sum(1 for d in dets if d.get("verified") is True),
                    "needs_review_true": sum(1 for d in dets if d.get("needs_review") is True),
                    "board_true": sum(1 for d in dets if d.get("board") is True),
                },
                "status": "PASS",
            })
        neg_images = len(neg_rows)
        neg_with_det = sum(1 for r in neg_rows if r.get("box_count", 0) > 0)
        neg_dets = sum(r.get("box_count", 0) for r in neg_rows)
        neg_verified = sum(r.get("verified_true", 0) for r in neg_rows)
        neg_missing = sum(1 for r in neg_rows if r.get("status") == "MISSING")
        if args.negatives_strict_zero:
            neg_ok = bool(neg_missing == 0 and neg_verified == 0 and neg_dets == 0 and neg_with_det == 0)
        else:
            neg_ok = bool(neg_missing == 0 and neg_verified == 0 and neg_with_det <= 3)
        negatives_summary = {
            "folder": str(neg_dir),
            "list_file": str(args.negatives_list) if args.negatives_list else None,
            "images": neg_images,
            "images_with_detections": neg_with_det,
            "images_with_verified": sum(1 for r in neg_rows if r.get("verified_true", 0) > 0),
            "detections": neg_dets,
            "verified": neg_verified,
            "box_count": neg_dets,
            "correct_code_count": 0,
            "verified_flags": {"verified": neg_verified},
            "items": neg_rows,
            "status": "MISSING" if neg_missing else ("PASS" if neg_ok else "FAIL"),
            "fail_reasons": [] if neg_ok and not neg_missing else [
                (
                    f"images_with_detections={neg_with_det} (==0 strict), detections={neg_dets} (==0 strict), "
                    f"verified={neg_verified} (==0), missing={neg_missing}"
                    if args.negatives_strict_zero else
                    f"images_with_detections={neg_with_det} (<=3), verified={neg_verified} (==0), missing={neg_missing}"
                )
            ],
        }
        out["sets"]["negatives100"] = negatives_summary
        out["checks"].append({
            "set": "negatives100",
            "status": negatives_summary["status"],
            "items": [{
                "name": "negatives100",
                "status": negatives_summary["status"],
                "box_count": neg_dets,
                "correct_code_count": 0,
                "verified_flags": {"verified": neg_verified},
                "fail_reasons": negatives_summary["fail_reasons"],
            }],
        })

    # 5. Debug off/on parity through the same multipart API for both previews
    # and all three single ROIs.
    parity_names = (
        "preview_316x166.png",
        "preview_700x367.png",
        "roi_R308b.png",
        "roi_W201a.png",
        "roi_P138.png",
    )
    parity_keys = (
        "code", "bbox_px", "confidence", "verified", "needs_review",
        "board", "review_reason",
    )
    parity_items: dict[str, dict] = {}
    for filename in parity_names:
        path = OUT_DIR / filename
        if not path.is_file():
            parity_items[filename] = {
                "status": "MISSING",
                "equal": None,
                "fail_reasons": [f"missing image: {path}"],
            }
            continue
        data_bytes = path.read_bytes()
        off = post_multipart(client, data_bytes, filename, dict(params))
        on = post_multipart(client, data_bytes, filename, {**params, "debug": True, "debug_images": False})
        sig_off = [{k: d.get(k) for k in parity_keys} for d in off["detections"]]
        sig_on = [{k: d.get(k) for k in parity_keys} for d in on["detections"]]
        equal = sig_off == sig_on
        off_has_debug = bool((off.get("raw") or {}).get("debug"))
        on_has_debug = bool((on.get("raw") or {}).get("debug"))
        ok = bool(equal and on_has_debug and not off_has_debug)
        reasons = []
        if not equal:
            reasons.append("detections differ between debug off/on")
        if not on_has_debug:
            reasons.append("debug payload missing when debug=true")
        if off_has_debug:
            reasons.append("debug payload leaked when debug=false")
        parity_items[filename] = {
            "equal": equal,
            "status": "PASS" if ok else "FAIL",
            "off_detections": sig_off,
            "on_detections": sig_on,
            "on_has_debug": on_has_debug,
            "off_has_debug": off_has_debug,
            "fail_reasons": reasons,
        }
    parity_status = set_status(list(parity_items.values()))
    parity_equal = bool(
        parity_items
        and all(item.get("equal") is True for item in parity_items.values())
    )
    out["sets"]["debug_parity"] = {
        "equal": parity_equal,
        "status": parity_status,
        "keys": list(parity_keys),
        "items": parity_items,
    }
    out["checks"].append({
        "set": "debug_parity",
        "status": parity_status,
        "items": [
            {
                "name": filename,
                "status": item.get("status", "MISSING"),
                "box_count": len(item.get("on_detections") or []),
                "correct_code_count": None,
                "fail_reasons": item.get("fail_reasons", []),
            }
            for filename, item in parity_items.items()
        ],
    })

    # 6. fast_stream timing on a 960x540 JPEG frame from a real image.
    frame_path = REAL_IMAGES / REAL6[0]
    frame = cv2.imread(str(frame_path))
    if frame is not None:
        scale = max(960 / frame.shape[1], 540 / frame.shape[0])
        resized = cv2.resize(frame, (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale))))
        y0 = max(0, (resized.shape[0] - 540) // 2)
        x0 = max(0, (resized.shape[1] - 960) // 2)
        frame540 = resized[y0:y0 + 540, x0:x0 + 960]
        ok, enc = cv2.imencode(".jpg", frame540, [cv2.IMWRITE_JPEG_QUALITY, 82])
        frame_bytes = enc.tobytes() if ok else b""
        timings = {}
        samples = {}
        for label, fast in (("full", False), ("fast_stream", True)):
            stream_params = {**params, "fast_stream": fast}
            warm = post_multipart(client, frame_bytes, "live_960x540.jpg", stream_params)
            wall = []
            last = warm
            for _ in range(3):
                last = post_multipart(client, frame_bytes, "live_960x540.jpg", stream_params)
                wall.append(last["wall_ms"])
            timings[label] = round(statistics.median(wall), 1)
            samples[label] = {
                "wall_ms_median": timings[label],
                "wall_ms_runs": wall,
                "server_total_ms": (last.get("timing") or {}).get("total_ms"),
                "stages_count": last.get("stages_count"),
                "histograms_count": last.get("histograms_count"),
                "fast_stream": last.get("fast_stream"),
                "codes": [d.get("code") for d in last["detections"]],
                "detection_count": len(last["detections"]),
                "resolution": last.get("resolution"),
                "inference": last.get("inference"),
            }
        out["sets"]["fast_stream"] = samples

    overall_status = set_status(
        [{"status": c.get("status")} for c in out["checks"]]
    )
    out["overall_status"] = overall_status
    out["status_counts"] = dict(Counter(c.get("status") for c in out["checks"]))
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    for block in out["checks"]:
        print(f"[{block['status']}] {block['set']}")
        for item in block["items"]:
            board = item.get("board_state")
            board_txt = ""
            if isinstance(board, dict):
                board_txt = (
                    f" board={board.get('present')}/{board.get('count')}"
                    f"/{board.get('rows')}x{board.get('cols')}"
                    f" flags(b/r/vF)={board.get('all_board_true')}/{board.get('all_needs_review')}/{board.get('all_verified_false')}"
                )
            print(
                f"   [{item.get('status')}] {item.get('name')}"
                f" boxes={item.get('box_count')}"
                f" correct_codes={item.get('correct_code_count')}"
                f"{board_txt}"
                f" verified={item.get('verified_flags')}"
                f" sha_match={item.get('sha256_match')}"
                + (f" reasons={item.get('fail_reasons')}" if item.get("fail_reasons") else "")
            )
    print(f"OVERALL {overall_status}")
    print(json.dumps({
        "board": [(r["size"], r["status"], r["box_count"], r["correct_code_count"], r["board_count"]) for r in board_rows],
        "real_eval_6": out["sets"]["real_eval_6"]["summary"],
        "real_eval_unseen": out["sets"]["real_eval_6"]["summary_unseen"],
        "gate_recognition_ab_6": out["sets"]["gate_recognition_ab_6"]["status"],
        "negatives100": None if negatives_summary is None else {
            k: negatives_summary.get(k) for k in (
                "images", "images_with_detections", "images_with_verified",
                "detections", "verified", "status",
            )
        },
        "focus_6": out["sets"]["official82_focus_6"]["summary"],
        "debug_equal": (out["sets"].get("debug_parity") or {}).get("equal"),
        "overall_status": overall_status,
        "fast_stream_ms": (out["sets"].get("fast_stream") or {}),
    }, ensure_ascii=False, default=str))
    if overall_status == "FAIL":
        raise SystemExit(1)
    if overall_status == "MISSING":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
