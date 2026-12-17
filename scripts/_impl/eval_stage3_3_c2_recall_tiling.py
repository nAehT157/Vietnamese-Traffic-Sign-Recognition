"""Stage 3.3 Part 1 — controlled GPU A/B for C2 recall thresholds & tiling.

Evaluates the fixed configuration matrix (B0, A1, A2, A3, A4) on:
  - negatives_extra_50 (50 images)
  - negatives100 (100 images)
  - dataset/real_eval/images (21 web/news images)
  - regression fixtures: preview_700x367, constructed_board 316x166 / 700x367,
    duong-sat.jpg, gate_recognition_ab 6 cases, P.115-10t, value_conflict 50,
    debug on/off parity.

Outputs one detailed JSON per configuration plus a compact summary JSON under
preprocessing_output/stage3_3_c2_recall_tiling/ab_quick/.

Usage:
    VISION_DEVICE=0 CUDA_VISIBLE_DEVICES=0 .venv\\Scripts\\python.exe ^
        scripts/_impl/eval_stage3_3_c2_recall_tiling.py --configs B0,A1,A2,A3,A4
"""
from __future__ import annotations

import os

os.environ.setdefault("VISION_DEVICE", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.core.config import MODELS_DIR  # noqa: E402
from app.services import vision_engine as ve_module  # noqa: E402
from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from scripts._impl.eval_clean_holdout_fix05 import load_bgr  # noqa: E402
from scripts._impl.eval_gpu_regression_acceptance import GATE_CASES, make_board  # noqa: E402
from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS  # noqa: E402
from scripts._impl.real_eval_common import (  # noqa: E402
    evaluate_image,
    list_images,
    load_labels,
)

STAGE = PROJECT / "preprocessing_output" / "stage3_3_c2_recall_tiling"
QUICK_DIR = STAGE / "ab_quick"
NEG_EXTRA50_MANIFEST = PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
NEG100_BUILD_MANIFEST = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json"
NEG100_BG_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
PREVIEW_BOARD = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14" / "preview_700x367.png"
QCVN_ASSETS = PROJECT / "backend" / "app" / "assets" / "qcvn"
VALUE_ASSETS = PROJECT / "backend" / "app" / "assets" / "qcvn_values"
REAL_IMAGES = PROJECT / "dataset" / "real_eval" / "images"

EXPECTED_PREVIEW_CODES = {
    "W.208", "R.308b", "P.106a", "R.122",
    "W.201a", "W.210", "R.303", "P.139",
}
DENSE_FOCUS_NAMES = {
    "7565454-16893246472321345181082-0-0-437-700-crop-16893247093821108253262.jpg",
    "bien-bao-giao-thong-duong-bo-6.webp",
    "biengiaothongtrinhnguyen14-1740571879620.webp",
    "z5652690634244adbba5388a3f9dea7708b379d38153b4-1721488337869991244078.jpg",
    "bien_bao_4_zing.jpg",
    "img16758435478521675929745200-011675930881258-1675988445279-16759884454211627995559.webp",
    "dan-tri-pr-3-m-giai-phap-an-toan-duong-sat-viet-nam-1-irisgo-1-1-1-docx-1577440674165.webp",
    "duong-sat.jpg",
}


def _conf_config(yolo_conf: float, tiling_min_side: int, gate: bool) -> dict[str, Any]:
    return {
        "yolo_conf": round(float(yolo_conf), 4),
        "tiling_min_side": int(tiling_min_side),
        "multiscale_conf": round(max(0.22, float(yolo_conf) * 0.92), 6),
        "tile_conf": round(max(0.22, float(yolo_conf) * 0.85), 6),
        "low_conf_cls_gate": bool(gate),
    }


CONFIGS: dict[str, dict[str, Any]] = {
    "B0": {
        "name": "B0 (Baseline)",
        "idea": "Stage 3.2 current state reference",
        **_conf_config(0.45, 1000, False),
    },
    "A1": {
        "name": "A1",
        "idea": "Lower conf + tiling from 800px",
        **_conf_config(0.35, 800, True),
    },
    "A2": {
        "name": "A2",
        "idea": "Balanced C2: expose 0.27-0.44 with cls_v9 gate",
        "yolo_conf": 0.30,
        "tiling_min_side": 800,
        "multiscale_conf": round(max(0.22, 0.30 * 0.90), 6),
        "tile_conf": round(max(0.22, 0.30 * 0.85), 6),
        "low_conf_cls_gate": True,
    },
    "A3": {
        "name": "A3",
        "idea": "Maximum sensitivity 0.25-0.44 with cls_v9 gate",
        **_conf_config(0.25, 800, True),
    },
    "A4": {
        "name": "A4 (Asymmetric)",
        "idea": "Compact base 0.35; multiscale+tile expand at 0.25",
        "yolo_conf": 0.35,
        "tiling_min_side": 800,
        "multiscale_conf": 0.25,
        "tile_conf": 0.25,
        "low_conf_cls_gate": True,
    },
}


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def compact_det(det: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": det.get("code"),
        "conf": round(float(det.get("confidence") or 0.0), 4),
        "confidence": round(float(det.get("confidence") or 0.0), 4),
        "source": det.get("source_engine"),
        "source_engine": det.get("source_engine"),
        "code_source": det.get("code_source"),
        "verified": bool(det.get("verified")),
        "needs_review": bool(det.get("needs_review")),
        "review_reason": str(det.get("review_reason") or ""),
        "bbox_px": det.get("bbox_px"),
        "classifier_score": det.get("classifier_score"),
        "model_class_id": det.get("model_class_id", det.get("class_id")),
        "board": bool(det.get("board")),
        "value_text": det.get("value_text"),
    }


def verified_count(dets: list[dict[str, Any]]) -> int:
    return sum(
        1 for d in dets
        if bool(d.get("verified")) and not bool(d.get("needs_review"))
    )


def make_params(cfg: dict[str, Any], *, debug: bool = False) -> dict[str, Any]:
    params = dict(UPLOAD_PARAMS)
    params.update({
        "yolo_conf": cfg["yolo_conf"],
        "tiling_min_side": cfg["tiling_min_side"],
        "multiscale_conf": cfg["multiscale_conf"],
        "tile_conf": cfg["tile_conf"],
        "low_conf_cls_gate": cfg["low_conf_cls_gate"],
        "debug": bool(debug),
        "debug_images": False,
    })
    return params


def _load_rows_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if cache_path is None or not cache_path.is_file():
        return cached
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            key = str(row.get("image") or "")
            if key:
                cached[key] = row
        except Exception:
            continue
    return cached


def _append_row_cache(cache_path: Path | None, row: dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def eval_negatives(
    engine: TrafficSignVisionEngine,
    params: dict[str, Any],
    entries: list[tuple[str, Path]],
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cached = _load_rows_cache(cache_path)
    n_computed = 0
    started = time.perf_counter()
    for name, path in entries:
        if name in cached:
            rows.append(cached[name])
            continue
        bgr = load_bgr(path)
        t0 = time.perf_counter()
        res = engine.process_frame(bgr, params)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        dets = res.get("detections") or []
        row = {
            "image": name,
            "path": rel_path(path),
            "detections_count": len(dets),
            "verified_count": verified_count(dets),
            "detections": [compact_det(d) for d in dets],
            "elapsed_ms": elapsed_ms,
        }
        rows.append(row)
        _append_row_cache(cache_path, row)
        n_computed += 1
        if n_computed % 10 == 0:
            gc.collect()
    gc.collect()
    elapsed = time.perf_counter() - started
    valid = len(rows)
    det_total = sum(r["detections_count"] for r in rows)
    ver_total = sum(r["verified_count"] for r in rows)
    summary = {
        "images": valid,
        "images_with_detections": sum(1 for r in rows if r["detections_count"] > 0),
        "images_with_verified": sum(1 for r in rows if r["verified_count"] > 0),
        "detections": det_total,
        "verified": ver_total,
        "zero_detection_images": sum(1 for r in rows if r["detections_count"] == 0),
        "ms_per_image": round(
            sum(float(r.get("elapsed_ms") or 0.0) for r in rows) / max(1, valid), 1
        ),
        "computed_this_run": n_computed,
        "cached_reused": valid - n_computed,
    }
    return {"summary": summary, "images": rows}


def load_negative_sets() -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    manifest = json.loads(NEG_EXTRA50_MANIFEST.read_text(encoding="utf-8-sig"))
    extra: list[tuple[str, Path]] = []
    for item in manifest["items"]:
        p = Path(item["path"])
        if not p.is_absolute():
            p = PROJECT / p
        extra.append((str(item.get("image") or p.name), p))
    assert len(extra) == 50, len(extra)

    build = json.loads(NEG100_BUILD_MANIFEST.read_text(encoding="utf-8-sig"))
    names = [str(n) for n in (build.get("forbidden_negative_eval_names") or [])]
    neg100: list[tuple[str, Path]] = []
    for name in names:
        p = NEG100_BG_DIR / name
        assert p.is_file(), p
        neg100.append((name, p))
    assert len(neg100) == 100, len(neg100)
    return extra, neg100


def eval_real_eval(
    engine: TrafficSignVisionEngine,
    params: dict[str, Any],
    labels: dict[str, dict[str, Any]],
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    images = list_images(REAL_IMAGES)
    rows: list[dict[str, Any]] = []
    cached = _load_rows_cache(cache_path)
    n_computed = 0
    started = time.perf_counter()
    for path in images:
        if path.name in cached:
            rows.append(cached[path.name])
            continue
        bgr = load_bgr(path)
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        res = engine.process_frame(bgr, params)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        dets = res.get("detections") or []
        row = {
            "image": path.name,
            "width": int(w),
            "height": int(h),
            "dense_focus": path.name in DENSE_FOCUS_NAMES,
            "detections_count": len(dets),
            "verified_count": verified_count(dets),
            "detections": [compact_det(d) for d in dets],
            "elapsed_ms": elapsed_ms,
        }
        if path.name in labels:
            ev_dets = [
                {
                    "code": d.get("code", ""),
                    "bbox": list(d.get("bbox_px") or [0, 0, 0, 0]),
                    "confidence": d.get("confidence", 0.0),
                    "verified": bool(d.get("verified")),
                    "needs_review": bool(d.get("needs_review")),
                    "source_engine": d.get("source_engine", ""),
                }
                for d in dets
            ]
            ev = evaluate_image(labels[path.name], ev_dets, iou_thr=0.5)
            row["label_eval"] = {
                "gt": ev["n_gt"],
                "det": ev["n_det"],
                "tp": ev["n_tp"],
                "wrong": ev["n_wrong"],
                "missed": ev["n_missed"],
                "spurious": ev["n_spurious"],
                "tp_rows": ev["tp"],
                "wrong_rows": ev["wrong"],
                "spurious_rows": ev["spurious"],
            }
        rows.append(row)
        _append_row_cache(cache_path, row)
        n_computed += 1
        if n_computed % 3 == 0:
            gc.collect()
    gc.collect()
    elapsed = time.perf_counter() - started
    labelled_agg = {"gt": 0, "det": 0, "tp": 0, "wrong": 0, "missed": 0, "spurious": 0}
    for row in rows:
        le = row.get("label_eval") or {}
        for key in labelled_agg:
            labelled_agg[key] += int(le.get(key) or 0)
    summary = {
        "images": len(rows),
        "detections": sum(r["detections_count"] for r in rows),
        "verified": sum(r["verified_count"] for r in rows),
        "images_with_detections": sum(1 for r in rows if r["detections_count"] > 0),
        "dense_focus_detections": sum(
            r["detections_count"] for r in rows if r["dense_focus"]
        ),
        "dense_focus_verified": sum(r["verified_count"] for r in rows if r["dense_focus"]),
        "ms_per_image": round(
            sum(float(r.get("elapsed_ms") or 0.0) for r in rows) / max(1, len(rows)), 1
        ),
        "labelled6": labelled_agg,
        "computed_this_run": n_computed,
        "cached_reused": len(rows) - n_computed,
    }
    return {"summary": summary, "images": rows}


def _board_check(result: dict[str, Any]) -> dict[str, Any]:
    dets = result.get("detections") or []
    board = result.get("board") or {}
    codes = [str(d.get("code") or "") for d in dets]
    ok = bool(
        len(dets) == 8
        and set(codes) == EXPECTED_PREVIEW_CODES
        and board.get("count") == 8
        and board.get("rows") == 2
        and board.get("cols") == 4
        and int(board.get("missing_cells", 0)) == 0
        and all(d.get("board") is True for d in dets)
        and all(d.get("needs_review") is True for d in dets)
        and all(d.get("verified") is False for d in dets)
    )
    return {
        "pass": ok,
        "count": len(dets),
        "codes": codes,
        "board": board,
        "all_board_true": all(d.get("board") is True for d in dets),
        "all_verified_false": all(d.get("verified") is False for d in dets),
        "all_needs_review_true": all(d.get("needs_review") is True for d in dets),
        "detections": [compact_det(d) for d in dets],
    }


def check_value_conflict_50(engine: TrafficSignVisionEngine, params: dict[str, Any]) -> dict[str, Any]:
    """Lock the live-testing value_conflict hotfix (50 stays P.127-50)."""
    asset = QCVN_ASSETS / "P.127-50.png"
    img = cv2.imdecode(np.fromfile(str(asset), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return {"pass": False, "error": f"missing {asset}"}
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = np.clip(
            img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha),
            0, 255,
        ).astype(np.uint8)
    crop = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    conflict_value = {
        "text": "60 km/h",
        "value": "60",
        "code": "P.127-50",
        "suffix": "",
        "unit": "km/h",
        "source": "digit_template",
        "confidence": 0.90,
        "independent": True,
        "conflict": True,
        "usable": True,
        "votes": [
            {
                "source": "digit_template", "value": "60", "suffix": "",
                "confidence": 0.90, "usable": True, "accepted": False,
                "reason": "test_digit_mismatch",
            },
            {
                "source": "ocr", "value": "50", "suffix": "",
                "confidence": 0.88, "usable": True, "accepted": True,
                "reason": "test_ocr",
            },
        ],
        "rejection_reasons": ["vote_conflict"],
    }
    original_cls = engine._classify_257
    original_read = ve_module.read_sign_value
    debug: dict[str, Any] = {}
    try:
        engine._classify_257 = lambda _crop: {
            "code": "P.127-50", "label": "P.127-50", "score": 0.80, "margin": 0.70,
            "top": [{"code": "P.127-50", "label": "P.127-50", "score": 0.80}],
        }
        ve_module.read_sign_value = lambda _crop, _code, use_ocr=True: dict(conflict_value)
        result = engine._analyze_crop(
            crop, yolo_code="P.127-50", yolo_conf=0.85, yolo_label="P.127-50",
            color_gate_mode="graded", code_override_mode="yolo_only",
            source_min_side=96, refiner_min_side=48, debug=debug,
        )
    finally:
        engine._classify_257 = original_cls
        ve_module.read_sign_value = original_read
    chain = debug.get("decision_chain") or debug.get("trace") or []
    code = (result or {}).get("code")
    value_text = str(((result or {}).get("value") or {}).get("text") or "")
    ok = bool(
        result is not None
        and code == "P.127-50"
        and code != "P.127-60"
        and value_text == "50 km/h"
        and any(e.get("event") == "value_conflict_resolved" for e in chain)
    )
    return {
        "pass": ok,
        "code": code,
        "value_text": value_text,
        "trace_events": [e.get("event") for e in chain],
        "resolved_event": next(
            (e for e in chain if e.get("event") == "value_conflict_resolved"), None
        ),
    }


def eval_regressions(
    engine: TrafficSignVisionEngine,
    cfg: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # preview_700x367.png
    preview_bgr = cv2.imread(str(PREVIEW_BOARD), cv2.IMREAD_COLOR)
    assert preview_bgr is not None, PREVIEW_BOARD
    preview_res = engine.process_frame(preview_bgr, params)
    preview_check = _board_check(preview_res)
    preview_check["has_r308b"] = "R.308b" in preview_check["codes"]
    out["preview_700x367"] = preview_check

    # constructed boards 316x166 and 700x367
    for width, height in ((316, 166), (700, 367)):
        board_bgr = make_board(width, height)
        res = engine.process_frame(board_bgr, params)
        out[f"constructed_board_{width}x{height}"] = _board_check(res)

    # duong-sat.jpg
    duong_path = REAL_IMAGES / "duong-sat.jpg"
    duong_res = engine.process_frame(load_bgr(duong_path), params)
    duong_dets = duong_res.get("detections") or []
    out["duong_sat"] = {
        "pass": any(d.get("code") == "R.122" for d in duong_dets),
        "codes": [d.get("code") for d in duong_dets],
        "detections": [compact_det(d) for d in duong_dets],
    }

    # gate_recognition_ab 6 cases
    gate_cases: dict[str, Any] = {}
    gate_all_ok = True
    for case_name, asset_path, expected_code, expected_value in GATE_CASES:
        res = engine.process_frame(load_bgr(asset_path), params)
        dets = res.get("detections") or []
        ok = bool(
            len(dets) == 1
            and dets[0].get("code") == expected_code
            and str(dets[0].get("value_text") or "") == str(expected_value)
        )
        gate_all_ok = gate_all_ok and ok
        gate_cases[case_name] = {
            "pass": ok,
            "expected_code": expected_code,
            "expected_value": expected_value,
            "detections": [compact_det(d) for d in dets],
        }
    # P.115-10t full pipeline value_text="10t" (same 0.30 full-res asset probe as Stage 3.2 test)
    p115_path = VALUE_ASSETS / "P.115-10t.png"
    p115_bgr = cv2.imread(str(p115_path), cv2.IMREAD_COLOR)
    p115_cls = engine._classify_257(p115_bgr) if p115_bgr is not None else None
    p115_params = {**params, "yolo_conf": 0.30}
    p115_res = engine.process_frame(p115_bgr, p115_params) if p115_bgr is not None else {}
    p115_dets = [d for d in (p115_res.get("detections") or []) if d.get("code") == "P.115-10t"]
    p115_ok = bool(
        p115_cls is not None
        and any(item.get("code") == "P.115-10t" for item in (p115_cls.get("top") or [])[:2])
        and p115_dets
        and p115_dets[0].get("value_text") == "10t"
    )
    out["gate_recognition_ab"] = {
        "pass": bool(gate_all_ok and p115_ok),
        "six_cases_pass": bool(gate_all_ok),
        "cases": gate_cases,
        "p115_10t": {
            "pass": p115_ok,
            "cls_top2": (p115_cls or {}).get("top", [])[:2] if p115_cls else [],
            "detections": [compact_det(d) for d in p115_dets],
        },
    }

    # value_conflict 50 live-testing hotfix
    out["value_conflict_50"] = check_value_conflict_50(engine, params)

    # debug on == off parity on 0005.png
    sample_path = PROJECT / "preprocessing_output" / "clean_det_v3" / "test" / "images" / "0005.png"
    if sample_path.is_file():
        sample = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
        off = engine.process_frame(sample, {**params, "debug": False})
        on = engine.process_frame(sample, {**params, "debug": True, "debug_images": False})
        off_sig = [
            (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4),
             bool(d.get("verified")), bool(d.get("needs_review")), str(d.get("review_reason") or ""))
            for d in (off.get("detections") or [])
        ]
        on_sig = [
            (d.get("code"), tuple(d.get("bbox_px") or []), round(float(d.get("confidence") or 0), 4),
             bool(d.get("verified")), bool(d.get("needs_review")), str(d.get("review_reason") or ""))
            for d in (on.get("detections") or [])
        ]
        out["debug_parity"] = {
            "pass": off_sig == on_sig,
            "image": "0005.png",
            "off": [list(x) for x in off_sig],
            "on": [list(x) for x in on_sig],
        }
    else:
        out["debug_parity"] = {"pass": False, "error": "missing 0005.png"}

    out["all_regression_checks"] = all(
        [
            out["preview_700x367"]["pass"],
            out["preview_700x367"]["has_r308b"],
            out["constructed_board_316x166"]["pass"],
            out["constructed_board_700x367"]["pass"],
            out["duong_sat"]["pass"],
            out["gate_recognition_ab"]["pass"],
            out["value_conflict_50"]["pass"],
            out["debug_parity"]["pass"],
        ]
    )
    return out


def evaluate_config(
    engine: TrafficSignVisionEngine,
    cfg_key: str,
    cfg: dict[str, Any],
    neg_extra: list[tuple[str, Path]],
    neg100: list[tuple[str, Path]],
    labels: dict[str, dict[str, Any]],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    params = make_params(cfg, debug=False)
    cache_extra = (cache_dir / f"{cfg_key}_neg_extra50.jsonl") if cache_dir else None
    cache_neg100 = (cache_dir / f"{cfg_key}_neg100.jsonl") if cache_dir else None
    cache_real = (cache_dir / f"{cfg_key}_real_eval.jsonl") if cache_dir else None
    print(f"[{cfg_key}] evaluating negatives_extra_50 ...", flush=True)
    neg_extra_res = eval_negatives(engine, params, neg_extra, cache_path=cache_extra)
    print(
        f"[{cfg_key}] extra50: det={neg_extra_res['summary']['detections']} "
        f"ver={neg_extra_res['summary']['verified']}",
        flush=True,
    )
    print(f"[{cfg_key}] evaluating negatives100 ...", flush=True)
    neg100_res = eval_negatives(engine, params, neg100, cache_path=cache_neg100)
    print(
        f"[{cfg_key}] neg100: det={neg100_res['summary']['detections']} "
        f"ver={neg100_res['summary']['verified']}",
        flush=True,
    )
    print(f"[{cfg_key}] evaluating real_eval/images (21) ...", flush=True)
    real_res = eval_real_eval(engine, params, labels, cache_path=cache_real)
    print(
        f"[{cfg_key}] real_eval: det={real_res['summary']['detections']} "
        f"ver={real_res['summary']['verified']} dense_det={real_res['summary']['dense_focus_detections']}",
        flush=True,
    )
    print(f"[{cfg_key}] evaluating regression gates ...", flush=True)
    reg_res = eval_regressions(engine, cfg, params)
    print(f"[{cfg_key}] regressions_all={reg_res['all_regression_checks']}", flush=True)

    payload = {
        "schema": "stage3_3.c2-recall-tiling.ab-quick.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config_key": cfg_key,
        "config": dict(cfg),
        "params": params,
        "engine": {
            "detector_device": engine._yolo_device,
            "classifier_device": engine._cls_device,
            "detector_path": engine.yolo_model_path,
            "classifier_path": engine.cls_model_path,
            "detector_sha256": sha256_file(MODELS_DIR / "best.pt"),
            "classifier_sha256": sha256_file(MODELS_DIR / "best_cls257.pt"),
        },
        "negatives_extra_50": neg_extra_res,
        "negatives100": neg100_res,
        "real_eval_images": real_res,
        "regression_checks": reg_res,
    }
    return payload


def _quick_summary_entry(payload: dict[str, Any], out_file: Path) -> dict[str, Any]:
    return {
        "config": payload["config"],
        "negatives_extra_50": payload["negatives_extra_50"]["summary"],
        "negatives100": payload["negatives100"]["summary"],
        "real_eval_images": payload["real_eval_images"]["summary"],
        "regressions_all": payload["regression_checks"]["all_regression_checks"],
        "preview_pass": payload["regression_checks"]["preview_700x367"]["pass"],
        "preview_r308b": payload["regression_checks"]["preview_700x367"]["has_r308b"],
        "duong_sat_pass": payload["regression_checks"]["duong_sat"]["pass"],
        "gate_recognition_ab_pass": payload["regression_checks"]["gate_recognition_ab"]["pass"],
        "value_conflict_50_pass": payload["regression_checks"]["value_conflict_50"]["pass"],
        "debug_parity_pass": payload["regression_checks"]["debug_parity"]["pass"],
        "out_file": rel_path(out_file),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="B0,A1,A2,A3,A4")
    parser.add_argument("--out-dir", default=str(QUICK_DIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [k.strip() for k in args.configs.split(",") if k.strip()]
    for key in keys:
        if key not in CONFIGS:
            raise SystemExit(f"Unknown config {key}; choices={sorted(CONFIGS)}")
    neg_extra, neg100 = load_negative_sets()
    labels = load_labels()
    engine = TrafficSignVisionEngine(MODELS_DIR, PROJECT)
    print(
        f"[init] detector_device={engine._yolo_device} cls_device={engine._cls_device} "
        f"models={engine.yolo_model_path}",
        flush=True,
    )
    summary_path = out_dir / "ab_quick_summary.json"
    summaries: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            summaries = dict(existing.get("configs") or {})
        except Exception:
            summaries = {}
    cache_dir = out_dir / "_cache"
    for key in keys:
        payload = evaluate_config(
            engine, key, CONFIGS[key], neg_extra, neg100, labels,
            cache_dir=cache_dir,
        )
        out_file = out_dir / f"{key}.json"
        out_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        summaries[key] = _quick_summary_entry(payload, out_file)
        gc.collect()
        print(f"[{key}] saved {out_file}", flush=True)
    # Backfill summary entries from existing per-config JSONs (e.g. after a
    # previous fresh-process run), without re-evaluating them.
    for key in CONFIGS:
        qfile = out_dir / f"{key}.json"
        if key in summaries or not qfile.is_file():
            continue
        try:
            summaries[key] = _quick_summary_entry(
                json.loads(qfile.read_text(encoding="utf-8")), qfile,
            )
        except Exception:
            pass
    summary_path.write_text(
        json.dumps(
            {
                "schema": "stage3_3.c2-recall-tiling.ab-quick-summary.v1",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "configs": {k: summaries[k] for k in CONFIGS if k in summaries} | {
                    k: v for k, v in summaries.items() if k not in CONFIGS
                },
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[done] summary {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
