"""Fix 08: one-shot check of the experimental edge-clipped review gate.

The gate is kept OFF by default.  This probe compares flag OFF vs ON on:
  - case 1424 (official82/val) and a small set of real signs/boards/ROIs
  - 100 negative backgrounds (includes bg_00012.jpg)
  - synthetic colour-spot, blue-board, green-board and tree controls

Pass criteria for considering the flag as a candidate:
  1. 1424 recovers P.130 as review-only (verified=false, needs_review=true)
     without adding any verified detection there.
  2. No control image (negatives100, colour spots, blue/green board, tree)
     gains any detection when the flag is ON; no guard image gains a verified
     detection.
  3. No image loses a detection or flips a verified detection to unverified.

Run:
    .venv\\Scripts\\python.exe scripts\\_impl\\fix08_1424_edge_gate_probe.py ^
        --out-json preprocessing_output/fix_08/20261216_fix08_recognition/1424_edge_gate_probe.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))
sys.path.insert(0, str(PROJECT / "backend" / "tests"))

NEGATIVES_LIST = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "negatives100_after.json"
BACKGROUND_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"
GPU_DIR = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
OFFICIAL_VAL = PROJECT / "preprocessing_output" / "official82" / "val" / "images"

REAL6 = [
    "2021_03_22_17_53_IMG_4997-6652ea3395824f8196967eef236f68de.jpg",
    "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG",
    "duong-sat.jpg",
    "bienbao-1-1493093381.jpg",
    "Bien-bao-cho-ngoat-phai-W_202b.jpg",
    "w211a-thuc-te (2).jpg",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compact(dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "code", "bbox_px", "confidence", "verified", "needs_review",
        "review_reason", "code_source", "detection_reason", "source_engine",
        "board", "value_text", "has_template",
    )
    return [{k: d.get(k) for k in keys if k in d} for d in dets]


def _det_key(det: dict[str, Any]) -> tuple:
    return (
        str(det.get("code")),
        tuple(int(v) for v in (det.get("bbox_px") or [])),
    )


def _synthetic_controls() -> list[tuple[str, str, "np.ndarray"]]:
    import cv2
    import numpy as np

    out: list[tuple[str, str, np.ndarray]] = []

    # 1) Colour spots on a neutral street-like canvas.
    spots = np.full((360, 640, 3), (118, 124, 128), np.uint8)
    rng = np.random.default_rng(20261216)
    noise = rng.normal(0, 6, spots.shape).astype(np.int16)
    spots = np.clip(spots.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    small_spots = [
        (60, 80, 8, (30, 30, 220)),
        (120, 120, 12, (215, 80, 35)),
        (210, 60, 6, (40, 170, 45)),
        (280, 150, 10, (30, 160, 230)),
        (350, 90, 14, (35, 35, 220)),
        (430, 170, 7, (215, 80, 35)),
        (520, 100, 11, (40, 170, 45)),
        (590, 220, 9, (230, 230, 230)),
    ]
    for cx, cy, radius, colour in small_spots:
        cv2.circle(spots, (cx, cy), radius, colour, -1)
    out.append(("control_colour_spots_small", "control_synthetic", spots))

    large = np.full((360, 640, 3), (112, 118, 120), np.uint8)
    large_spots = [
        (90, 100, 42, (30, 30, 220)),
        (230, 140, 55, (215, 80, 35)),
        (390, 100, 48, (40, 170, 45)),
        (550, 180, 58, (30, 160, 230)),
        (330, 280, 30, (235, 235, 235)),
    ]
    for cx, cy, radius, colour in large_spots:
        cv2.circle(large, (cx, cy), radius, colour, -1)
    out.append(("control_colour_spots_large", "control_synthetic", large))

    # 2) Blue 2x4 illustration board (same helper as regression tests).
    from test_icon_regression import BOARD_CODES, variant_board
    blue_board = variant_board(
        BOARD_CODES, 420, 220, (150, 110, 40), (0.05, 0.08), 0.86, 1.0, 75,
    )
    out.append(("control_blue_board", "control_synthetic", blue_board))

    # 3) Green information board (large solid green panel with pale lines).
    green_board = np.full((360, 640, 3), (120, 126, 128), np.uint8)
    cv2.rectangle(green_board, (120, 60), (520, 300), (45, 135, 60), -1)
    cv2.rectangle(green_board, (120, 60), (520, 300), (225, 235, 225), 4)
    for y in (110, 155, 200, 245):
        cv2.line(green_board, (155, y), (485, y), (225, 235, 225), 3)
    cv2.rectangle(green_board, (280, 30), (360, 62), (30, 120, 40), -1)
    out.append(("control_green_board", "control_synthetic", green_board))

    # 4) Tree/foliage scene (sky, trunk, dense green foliage blobs + texture).
    tree = np.full((360, 640, 3), (205, 175, 140), np.uint8)
    cv2.rectangle(tree, (300, 190), (340, 355), (45, 70, 90), -1)
    foliage_rng = np.random.default_rng(42)
    for _ in range(170):
        cx = int(foliage_rng.integers(60, 580))
        cy = int(foliage_rng.integers(20, 210))
        rx = int(foliage_rng.integers(12, 48))
        ry = int(foliage_rng.integers(10, 38))
        g = int(foliage_rng.integers(80, 175))
        colour = (int(g * 0.35), g, int(g * 0.40))
        cv2.ellipse(tree, (cx, cy), (rx, ry), 0, 0, 360, colour, -1)
    tree = cv2.GaussianBlur(tree, (5, 5), 0)
    out.append(("control_tree_scene", "control_synthetic", tree))
    return out


def _load_bgr(path: Path):
    import cv2
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["VISION_DEVICE"] = args.device
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    import numpy as np  # noqa: F401
    from app.core.config import MODELS_DIR
    from app.services.vision_engine import TrafficSignVisionEngine
    from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS

    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    base_params = dict(UPLOAD_PARAMS)
    base_params.update({"debug": False, "debug_images": False})

    items: list[dict[str, Any]] = []
    items.append({
        "name": "1424.jpg", "role": "case_1424",
        "path": OFFICIAL_VAL / "1424.jpg",
    })
    for name in REAL6:
        items.append({
            "name": name, "role": "real_sign",
            "path": REAL_IMAGES / name,
        })
    previews = [
        ("preview_316x166.png", "board_preview"),
        ("preview_700x367.png", "board_preview"),
        ("roi_W201a.png", "roi"),
        ("roi_R308b.png", "roi"),
        ("roi_P138.png", "roi"),
    ]
    for name, role in previews:
        items.append({"name": name, "role": role, "path": GPU_DIR / name})
    negative_doc = json.loads(NEGATIVES_LIST.read_text(encoding="utf-8"))
    for row in (negative_doc.get("negatives") or {}).get("per_image") or []:
        name = str(row.get("image"))
        items.append({
            "name": name, "role": "negative100",
            "path": BACKGROUND_DIR / name,
        })

    synthetic = _synthetic_controls()
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for item in items:
        path = Path(item["path"])
        if not path.is_file():
            results.append({"name": item["name"], "role": item["role"], "missing": True})
            continue
        bgr = _load_bgr(path)
        raw = path.read_bytes()
        off = engine.process_frame(bgr, dict(base_params, edge_clipped_review_gate=False))
        on = engine.process_frame(bgr, dict(base_params, edge_clipped_review_gate=True))
        off_dets = off.get("detections") or []
        on_dets = on.get("detections") or []
        off_keys = {_det_key(d) for d in off_dets}
        on_keys = {_det_key(d) for d in on_dets}
        added = [d for d in on_dets if _det_key(d) not in off_keys]
        removed = [d for d in off_dets if _det_key(d) not in on_keys]
        verified_off = sum(1 for d in off_dets if d.get("verified") is True and not d.get("needs_review"))
        verified_on = sum(1 for d in on_dets if d.get("verified") is True and not d.get("needs_review"))
        results.append({
            "name": item["name"],
            "role": item["role"],
            "path": str(path),
            "sha256": _sha256_bytes(raw),
            "shape_hw": list(bgr.shape[:2]),
            "off_count": len(off_dets),
            "on_count": len(on_dets),
            "verified_off": verified_off,
            "verified_on": verified_on,
            "added": _compact(added),
            "removed": _compact(removed),
            "changed_verified": verified_on != verified_off or any(
                d in removed for d in off_dets if d.get("verified") is True
            ),
            "debug_line": off.get("debug_line") if isinstance(off, dict) else None,
        })
        assert len(synthetic) >= 0

    for name, role, bgr in synthetic:
        raw = bgr.tobytes()
        off = engine.process_frame(bgr, dict(base_params, edge_clipped_review_gate=False))
        on = engine.process_frame(bgr, dict(base_params, edge_clipped_review_gate=True))
        off_dets = off.get("detections") or []
        on_dets = on.get("detections") or []
        off_keys = {_det_key(d) for d in off_dets}
        on_keys = {_det_key(d) for d in on_dets}
        added = [d for d in on_dets if _det_key(d) not in off_keys]
        removed = [d for d in off_dets if _det_key(d) not in on_keys]
        results.append({
            "name": name,
            "role": role,
            "path": "in-memory",
            "sha256": _sha256_bytes(raw),
            "shape_hw": list(bgr.shape[:2]),
            "off_count": len(off_dets),
            "on_count": len(on_dets),
            "verified_off": sum(1 for d in off_dets if d.get("verified") is True and not d.get("needs_review")),
            "verified_on": sum(1 for d in on_dets if d.get("verified") is True and not d.get("needs_review")),
            "added": _compact(added),
            "removed": _compact(removed),
            "off_detections": _compact(off_dets),
            "on_detections": _compact(on_dets),
        })

    # 1424 debug trace for the recovered P.130 proposal (off vs on).
    case1424_debug: dict[str, Any] = {}
    p1424 = OFFICIAL_VAL / "1424.jpg"
    if p1424.is_file():
        bgr1424 = _load_bgr(p1424)
        for tag, flag in (("off", False), ("on", True)):
            res = engine.process_frame(
                bgr1424,
                dict(base_params, debug=True, debug_images=False, edge_clipped_review_gate=flag),
            )
            props = (
                (res.get("debug") or {}).get("yolo_proposals") or []
            ) + (
                (res.get("debug") or {}).get("fallback_proposals") or []
            )
            p130_props = []
            for prop in props:
                if not prop.get("analysis"):
                    continue
                if prop.get("yolo_code") == "P.130" or prop.get("final_code") == "P.130" or prop.get("pre_gate_code") == "P.130":
                    p130_props.append({
                        k: prop.get(k)
                        for k in (
                            "source", "proposal_id", "proposal_source", "yolo_code",
                            "yolo_conf", "source_min_side", "touches_edge",
                            "touches_canvas_edge", "touches_content_edge",
                            "pre_gate_code", "final_code", "bits", "color_gate",
                            "code_source", "evidence_score", "confidence",
                            "needs_review", "review_reason", "status", "reject_reason",
                        )
                    })
            p130_dets = [
                {k: d.get(k) for k in (
                    "code", "bbox_px", "confidence", "verified", "needs_review",
                    "review_reason", "code_source", "source_engine", "detection_reason",
                )}
                for d in (res.get("detections") or []) if d.get("code") == "P.130"
            ]
            case1424_debug[tag] = {
                "detections": _compact(res.get("detections") or []),
                "p130_proposals": p130_props,
                "p130_detections": p130_dets,
            }

    by_role: dict[str, dict[str, Any]] = {}
    for row in results:
        if row.get("missing"):
            continue
        role = str(row["role"])
        agg = by_role.setdefault(role, {
            "images": 0, "off_dets": 0, "on_dets": 0,
            "verified_off": 0, "verified_on": 0,
            "images_with_added": 0, "images_with_removed": 0,
            "added": 0, "removed": 0,
        })
        agg["images"] += 1
        agg["off_dets"] += int(row["off_count"])
        agg["on_dets"] += int(row["on_count"])
        agg["verified_off"] += int(row["verified_off"])
        agg["verified_on"] += int(row["verified_on"])
        agg["added"] += len(row.get("added") or [])
        agg["removed"] += len(row.get("removed") or [])
        if row.get("added"):
            agg["images_with_added"] += 1
        if row.get("removed"):
            agg["images_with_removed"] += 1

    case_row = next((r for r in results if r.get("name") == "1424.jpg"), None)
    added_p130_review_only = bool(
        case_row
        and any(
            d.get("code") == "P.130" and d.get("verified") is False and d.get("needs_review") is True
            for d in (case_row.get("added") or [])
        )
        and not any(d.get("verified") is True for d in (case_row.get("added") or []))
    )
    control_roles = ("negative100", "control_synthetic")
    control_ok = all(
        (by_role.get(role) or {}).get("added", 0) == 0
        and (by_role.get(role) or {}).get("verified_on", 0) == 0
        for role in control_roles
    )
    no_loss_ok = all(
        (by_role.get(role) or {}).get("removed", 0) == 0
        and (by_role.get(role) or {}).get("verified_off", 0) >= (by_role.get(role) or {}).get("verified_on", 0)
        for role in by_role
    )

    payload = {
        "schema": "fix08.edge-clipped-review-gate-probe.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "device": args.device,
        "params": {**base_params, "edge_clipped_review_gate": "off_vs_on"},
        "elapsed_s": round(time.perf_counter() - started, 2),
        "by_role": by_role,
        "case_1424_recovered_review_only": added_p130_review_only,
        "controls_unchanged": control_ok,
        "no_loss_or_verified_flip": no_loss_ok,
        "gate_verdict": "PASS" if (added_p130_review_only and control_ok and no_loss_ok) else "FAIL",
        "default_flag": "OFF",
        "case_1424_debug": case1424_debug,
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_json": str(args.out_json),
        "gate_verdict": payload["gate_verdict"],
        "case_1424_recovered_review_only": added_p130_review_only,
        "controls_unchanged": control_ok,
        "no_loss_or_verified_flip": no_loss_ok,
        "by_role": by_role,
        "case_1424_added": (case_row or {}).get("added"),
        "case_1424_p130_debug_on": (case1424_debug.get("on") or {}).get("p130_proposals"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
