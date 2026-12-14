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
from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for  # noqa: E402
from scripts._impl.real_eval_common import greedy_match, load_labels  # noqa: E402

OUT_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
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
        "code", "name_vi", "confidence", "bbox_px", "bbox_yolo", "source_engine",
        "code_source", "detection_reason", "review_reason", "value_text",
        "verified", "needs_review", "board", "classifier_score",
    )
    return {k: det.get(k) for k in keys if k in det}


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
    args = parser.parse_args()

    app = create_app()
    client = app.test_client()
    health = client.get("/api/v1/health").get_json()
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = [str(n) for n in data["names"]]
    labels = load_labels()
    out: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "health": health,
        "params": UPLOAD_PARAMS,
        "weights": {
            "best.pt": sha256_file(BACKEND / "models" / "best.pt"),
            "best_cls257.pt": sha256_file(BACKEND / "models" / "best_cls257.pt"),
        },
        "sets": {},
        "manifest": {},
    }

    # 1. Constructed 2x4 board (separate from user screenshot).
    board_rows = []
    for width, height in ((316, 166), (700, 367)):
        bgr = make_board(width, height)
        data_bytes = encode_image(bgr, ".png")
        res = post_multipart(client, data_bytes, f"constructed_board_{width}x{height}.png", dict(UPLOAD_PARAMS))
        res.pop("raw", None)
        expected = {c: True for row in BOARD_EXPECTED for c in row}
        got = Counter(d["code"] for d in res["detections"])
        board_rows.append({
            "size": [width, height],
            "sha256": sha256_bytes(data_bytes),
            "result": res,
            "expected_codes": BOARD_EXPECTED,
            "codes_ok": sorted(got) == sorted(expected),
            "all_board_review": all(
                bool(d.get("board")) and bool(d.get("needs_review")) and d.get("verified") is False
                for d in res["detections"]
            ),
            "board_count": (res.get("board") or {}).get("count"),
        })
        out["manifest"][f"constructed_board_{width}x{height}"] = sha256_bytes(data_bytes)
    out["sets"]["constructed_board"] = board_rows

    # 2. User screenshot preview + single ROIs (local-only files).
    screenshot_rows = {}
    for name, filename in (
        ("preview_316x166", "preview_316x166.png"),
        ("preview_700x367", "preview_700x367.png"),
        ("roi_W201a", "roi_W201a.png"),
        ("roi_R308b", "roi_R308b.png"),
        ("roi_P138", "roi_P138.png"),
    ):
        path = OUT_DIR / filename
        if not path.is_file():
            screenshot_rows[name] = {"missing": str(path)}
            continue
        data_bytes = path.read_bytes()
        res = post_multipart(client, data_bytes, filename, dict(UPLOAD_PARAMS))
        res.pop("raw", None)
        screenshot_rows[name] = {"sha256": sha256_bytes(data_bytes), "result": res}
        out["manifest"][name] = sha256_bytes(data_bytes)
    out["sets"]["user_screenshot_rois"] = screenshot_rows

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
        res = post_multipart(client, data_bytes, name, dict(UPLOAD_PARAMS))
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
    out["sets"]["real_eval_6"] = {
        "images": real_rows,
        "summary": aggregate([r["metrics"] for r in real_rows]),
        "summary_unseen": aggregate([r["metrics"] for r in real_rows if not r["seen"]]),
    }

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
        res = post_multipart(client, data_bytes, name, dict(UPLOAD_PARAMS))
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
    out["sets"]["official82_focus_6"] = {
        "images": focus_rows,
        "summary": aggregate([r["metrics"] for r in focus_rows]),
    }

    # 5. Debug off/on parity through the same multipart API.
    preview_path = OUT_DIR / "preview_316x166.png"
    if preview_path.is_file():
        data_bytes = preview_path.read_bytes()
        off = post_multipart(client, data_bytes, "preview_316x166.png", dict(UPLOAD_PARAMS))
        on = post_multipart(client, data_bytes, "preview_316x166.png", {**UPLOAD_PARAMS, "debug": True, "debug_images": False})
        keys = ("code", "bbox_px", "confidence", "verified", "needs_review", "review_reason", "source_engine", "code_source")
        sig_off = [{k: d.get(k) for k in keys} for d in off["detections"]]
        sig_on = [{k: d.get(k) for k in keys} for d in on["detections"]]
        out["sets"]["debug_parity"] = {
            "equal": sig_off == sig_on,
            "off_detections": sig_off,
            "on_detections": sig_on,
            "on_has_debug": bool((on.get("raw") or {}).get("debug")),
            "off_has_debug": bool((off.get("raw") or {}).get("debug")),
        }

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
            params = {**UPLOAD_PARAMS, "fast_stream": fast}
            warm = post_multipart(client, frame_bytes, "live_960x540.jpg", params)
            wall = []
            last = warm
            for _ in range(3):
                last = post_multipart(client, frame_bytes, "live_960x540.jpg", params)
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

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps({
        "board": [(r["size"], r["codes_ok"], r["all_board_review"], r["board_count"]) for r in board_rows],
        "real_eval_6": out["sets"]["real_eval_6"]["summary"],
        "real_eval_unseen": out["sets"]["real_eval_6"]["summary_unseen"],
        "focus_6": out["sets"]["official82_focus_6"]["summary"],
        "debug_equal": (out["sets"].get("debug_parity") or {}).get("equal"),
        "fast_stream_ms": (out["sets"].get("fast_stream") or {}),
    }, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
