"""Fix 06 evaluation context + fair-comparison guards.

Every long-lived evaluation/re-score output records:
  * SHA256 of the runtime/evaluation code that produced it,
  * resolved runtime/upload parameters AFTER defaults (including P2 flags),
  * detector/classifier checkpoint hashes,
  * dataset YAML + clean split manifest + class-name list hashes,
  * device and library versions.

Re-scoring / comparing saved outputs is blocked when this context is missing
(legacy JSON) or when any behaviour-affecting key differs outside an explicit
registered A/B difference list.  Old JSON files are never rewritten.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT = Path(__file__).resolve().parents[2]

# Behaviour-affecting source files.  `code_fingerprint` covers all of them.
CONTEXT_CODE_FILES = (
    "backend/app/services/vision_engine.py",
    "backend/app/services/face_evidence.py",
    "backend/app/services/icon_verifier.py",
    "backend/app/services/sign_number_refiner.py",
    "backend/app/services/sign_symbol_refiner.py",
    "backend/app/services/sign_value_reader.py",
    "backend/app/services/stop_verifier.py",
    "backend/app/services/warning_verifier.py",
    "backend/app/domain/catalog.py",
    "backend/app/domain/sign_registry.py",
    "backend/app/domain/value_classes.py",
    "scripts/_impl/eval_upload_pipeline_ablation.py",
    "scripts/_impl/eval_sign_only.py",
    "scripts/_impl/eval_clean_holdout_fix05.py",
    "scripts/_impl/eval_gpu_regression_acceptance.py",
    "scripts/_impl/real_eval_common.py",
)

# Deterministic defaults mirroring frontend DEFAULT_PARAMS + process_frame().
RUNTIME_DEFAULTS: dict[str, Any] = {
    "detector_mode": "yolo",
    "yolo_conf": 0.45,
    "yolo_iou": 0.45,
    "yolo_imgsz": 640,
    "agnostic_nms": True,
    "enable_bilateral": True,
    "bilateral_d": 5,
    "sigma_color": 40.0,
    "sigma_space": 40.0,
    "enable_clahe": True,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "noise_sigma": 0.0,
    "blur_kernel": 1,
    "brightness_shift": 0.0,
    "rotate_deg": 0.0,
    "fast_stream": False,
    "max_side": 1280,
    "ocr_max_calls": 3,
    "review_conf": 0.55,
    "enable_tiling": True,
    "enable_multiscale": True,
    "enable_fallback": True,
    "color_gate_mode": "graded",
    "keep_edge_clipped": True,
    "fallback_require_verifier": True,
    "code_override_mode": "yolo_only",
    "refiner_min_side": 48,
    "min_box_side": 8,
    "letterbox_trim": False,
    "small_raw_pad": False,
    "relative_classifier_crop": False,
    "concordant_review_gate": False,
    "green_guide_require_cls": True,
}

# Keys that do not change detections (instrumentation only).
NON_BEHAVIOUR_KEYS = frozenset({"debug", "debug_images"})

# Keys relevant for fairness when comparing two saved runs.
CONTEXT_BLOCK_KEYS = (
    "detector_sha256",
    "classifier_sha256",
    "code_fingerprint",
    "data_yaml_sha256",
    "class_names_sha256",
    "manifest_sha256",
    "split",
)


def sha256_file(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolved_path(raw: str | Path | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        p = PROJECT / p
    return p


def code_hashes() -> dict[str, str | None]:
    return {rel: sha256_file(PROJECT / rel) for rel in CONTEXT_CODE_FILES}


def code_fingerprint(hashes: dict[str, str | None] | None = None) -> str:
    hashes = hashes or code_hashes()
    return sha256_text(json.dumps(hashes, sort_keys=True, ensure_ascii=False))


def library_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("torch", "ultralytics", "opencv-python", "opencv-python-headless", "numpy", "Pillow"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        import cv2  # lightweight compared with torch
        out["cv2_runtime"] = cv2.__version__
    except Exception:
        pass
    return out


def resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve upload params with runtime defaults, mirroring process_frame()."""
    p = dict(params or {})
    merged = {**RUNTIME_DEFAULTS, **p}
    resolved: dict[str, Any] = {}
    for key, value in merged.items():
        if key in NON_BEHAVIOUR_KEYS:
            continue
        resolved[key] = value
    # Mirror process_frame clamps/defaults for the keys that affect outcomes.
    resolved["detector_mode"] = str(resolved.get("detector_mode", "yolo")).lower()
    resolved["yolo_conf"] = max(0.10, min(0.95, float(resolved.get("yolo_conf", 0.45))))
    resolved["yolo_iou"] = max(0.15, min(0.90, float(resolved.get("yolo_iou", 0.45))))
    try:
        imgsz = int(resolved.get("yolo_imgsz", 640))
    except Exception:
        imgsz = 640
    resolved["yolo_imgsz"] = imgsz if imgsz in (640, 800, 960, 1024, 1280) else 640
    resolved["agnostic_nms"] = bool(resolved.get("agnostic_nms", True))
    resolved["fast_stream"] = bool(resolved.get("fast_stream", False))
    resolved["review_conf"] = max(0.10, min(0.95, float(resolved.get("review_conf", 0.55))))
    resolved["color_gate_mode"] = (
        str(resolved.get("color_gate_mode", "graded")).lower()
        if str(resolved.get("color_gate_mode", "graded")).lower() in ("strict", "graded")
        else "graded"
    )
    resolved["code_override_mode"] = (
        str(resolved.get("code_override_mode", "yolo_only")).lower()
        if str(resolved.get("code_override_mode", "yolo_only")).lower()
        in ("current", "conservative", "yolo_first", "yolo_only")
        else "yolo_only"
    )
    resolved["refiner_min_side"] = max(0, min(128, int(resolved.get("refiner_min_side", 48))))
    resolved["min_box_side"] = max(6, min(64, int(resolved.get("min_box_side", 8))))
    for key in (
        "enable_bilateral", "enable_clahe", "enable_tiling", "enable_multiscale",
        "enable_fallback", "keep_edge_clipped", "fallback_require_verifier",
        "letterbox_trim", "small_raw_pad", "relative_classifier_crop",
        "concordant_review_gate", "green_guide_require_cls",
    ):
        resolved[key] = bool(resolved.get(key, RUNTIME_DEFAULTS[key]))
    if resolved["fast_stream"]:
        resolved["enable_tiling"] = False
        resolved["enable_multiscale"] = False
        resolved["enable_fallback"] = False
        resolved["yolo_imgsz"] = min(int(resolved["yolo_imgsz"]), 640)
        resolved["max_side"] = min(int(resolved.get("max_side", 1280)), 960)
    # Round floats to avoid representation noise.
    for key, value in list(resolved.items()):
        if isinstance(value, float):
            resolved[key] = round(value, 6)
    return resolved


def _weights_hashes(
    detector_path: str | Path | None,
    classifier_path: str | Path | None,
    models_dir: str | Path | None = None,
) -> tuple[str | None, str | None]:
    det = _resolved_path(detector_path) if detector_path else None
    cls = _resolved_path(classifier_path) if classifier_path else None
    if models_dir:
        mdir = _resolved_path(models_dir)
        if det is None and mdir is not None:
            det = mdir / "best.pt"
        if cls is None and mdir is not None:
            cls = mdir / "best_cls257.pt"
    return sha256_file(det), sha256_file(cls)


def build_eval_context(
    *,
    data_yaml: str | Path | None,
    params: dict[str, Any] | None,
    split: str | None,
    device: str | None = None,
    detector_path: str | Path | None = None,
    classifier_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    image_list: Iterable[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import yaml

    data_path = _resolved_path(data_yaml) if data_yaml else None
    names: list[str] = []
    root: str | None = None
    if data_path is not None and data_path.is_file():
        try:
            data = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
            names = [str(v) for v in (data.get("names") or [])]
            root = str(Path(str(data.get("path") or data_path.parent)))
        except Exception:
            pass
    manifest_path = None
    manifest_sha = None
    if data_path is not None:
        candidates = []
        local_manifest = data_path.parent / "_build_manifest.json"
        if local_manifest.is_file():
            candidates.append(local_manifest)
        # Only attach the Fix 04 clean split manifest to datasets actually built
        # from it; legacy official82 is not the same split.
        if "clean_det_v2" in str(data_path).replace("\\", "/"):
            clean_manifest = PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split" / "proposal" / "clean_split_manifest.json"
            if clean_manifest.is_file():
                candidates.append(clean_manifest)
        for cand in candidates:
            manifest_path = str(cand)
            manifest_sha = sha256_file(cand)
            if cand.name == "_build_manifest.json":
                break
    det_sha, cls_sha = _weights_hashes(detector_path, classifier_path, models_dir)
    hashes = code_hashes()
    image_list_sha = None
    if image_list is not None:
        names_list = sorted(str(x) for x in image_list)
        image_list_sha = sha256_text(json.dumps(names_list, ensure_ascii=False))
    ctx: dict[str, Any] = {
        "schema": "fix06-eval-context-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "detector_path": str(detector_path) if detector_path else None,
        "classifier_path": str(classifier_path) if classifier_path else None,
        "detector_sha256": det_sha,
        "classifier_sha256": cls_sha,
        "data_yaml": str(data_path) if data_path else None,
        "data_yaml_sha256": sha256_file(data_path) if data_path else None,
        "data_root": root,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "split": split,
        "class_names_count": len(names),
        "class_names_sha256": sha256_text(json.dumps(names, ensure_ascii=False)),
        "image_list_sha256": image_list_sha,
        "requested_params": {k: v for k, v in (params or {}).items() if k not in NON_BEHAVIOUR_KEYS},
        "resolved_params": resolve_params(params),
        "device": str(device) if device is not None else None,
        "library_versions": library_versions(),
        "code_hashes": hashes,
        "code_fingerprint": code_fingerprint(hashes),
    }
    if extra:
        ctx.update(extra)
    return ctx


def context_from_eval_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    ctx = payload.get("evaluation_context") if isinstance(payload, dict) else None
    if isinstance(ctx, dict) and ctx.get("schema") == "fix06-eval-context-v1":
        return ctx
    return None


def compare_contexts(
    source: dict[str, Any],
    target: dict[str, Any],
    *,
    allowed_param_diffs: Iterable[str] = (),
    allowed_context_diffs: Iterable[str] = (),
    require_context: bool = True,
) -> dict[str, Any]:
    """Return {ok, blockers, warnings, param_diffs, context_diffs}."""
    blockers: list[str] = []
    warnings: list[str] = []
    if not isinstance(source, dict) or source.get("schema") != "fix06-eval-context-v1":
        return {
            "ok": False,
            "blockers": ["missing_evaluation_context_in_source"],
            "warnings": [],
            "param_diffs": {},
            "context_diffs": {},
        }
    allowed_param_diffs = set(allowed_param_diffs)
    allowed_context_diffs = set(allowed_context_diffs)
    context_diffs: dict[str, Any] = {}
    for key in CONTEXT_BLOCK_KEYS:
        sv, tv = source.get(key), target.get(key)
        if sv != tv:
            if key in allowed_context_diffs:
                warnings.append(f"allowed_context_diff:{key}:{sv}->{tv}")
            else:
                blockers.append(f"context_mismatch:{key}:{sv}!={tv}")
            context_diffs[key] = {"source": sv, "target": tv}
    # image list hash only when both sides recorded it
    if source.get("image_list_sha256") and target.get("image_list_sha256"):
        if source["image_list_sha256"] != target["image_list_sha256"] and "image_list_sha256" not in allowed_context_diffs:
            blockers.append("context_mismatch:image_list_sha256")
            context_diffs["image_list_sha256"] = {
                "source": source["image_list_sha256"], "target": target["image_list_sha256"]
            }
    sp = source.get("resolved_params") or {}
    tp = target.get("resolved_params") or {}
    param_diffs: dict[str, Any] = {}
    for key in sorted(set(sp) | set(tp)):
        if key in NON_BEHAVIOUR_KEYS:
            continue
        if sp.get(key) != tp.get(key):
            param_diffs[key] = {"source": sp.get(key), "target": tp.get(key)}
            if key in allowed_param_diffs:
                warnings.append(f"allowed_param_diff:{key}:{sp.get(key)}->{tp.get(key)}")
            else:
                blockers.append(f"param_mismatch:{key}:{sp.get(key)}!={tp.get(key)}")
    # device difference is reported as warning only (behaviour key set above)
    if source.get("device") != target.get("device"):
        warnings.append(f"device_diff:{source.get('device')}->{target.get('device')}")
    return {
        "ok": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "param_diffs": param_diffs,
        "context_diffs": context_diffs,
    }


def recompute_context_for_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Build the context that current code+defaults would produce for a saved payload."""
    dataset = payload.get("dataset") or {}
    config = payload.get("config") or {}
    weights = payload.get("weights") or {}
    images = payload.get("images") or []
    if isinstance(images, list):
        image_names = [str(r.get("image")) for r in images if isinstance(r, dict) and r.get("image")]
    else:
        image_names = []
    det_path = weights.get("best") or weights.get("detector_path")
    cls_path = weights.get("classifier") or weights.get("classifier_path")
    models_dir = weights.get("models_dir")
    if models_dir:
        mdir = _resolved_path(models_dir)
        if mdir is not None and det_path is None:
            det_path = mdir / "best.pt"
        if mdir is not None and cls_path is None:
            cls_path = mdir / "best_cls257.pt"
    src_ctx = context_from_eval_payload(payload) or {}
    data_yaml = (
        dataset.get("yaml")
        or dataset.get("data_yaml")
        or payload.get("data_yaml")
        or src_ctx.get("data_yaml")
    )
    split = payload.get("split") or src_ctx.get("split")
    if not data_yaml and str(split or "").startswith(("acceptance", "negatives")):
        data_yaml = PROJECT / "preprocessing_output" / "data_official82.yaml"
    device = config.get("device")
    if device is None and isinstance(payload.get("health"), dict):
        device = (payload.get("health") or {}).get("detector_device")
    if device is None and isinstance(payload.get("inference"), dict):
        device = (payload.get("inference") or {}).get("detector_device")
    if device is None:
        device = src_ctx.get("device")
    return build_eval_context(
        data_yaml=data_yaml,
        params=config.get("params") or payload.get("params") or {},
        split=split,
        device=device,
        detector_path=det_path,
        classifier_path=cls_path,
        image_list=image_names or None,
        extra={"recomputed_for_saved_payload": True},
    )


def validate_saved_payload(
    payload: dict[str, Any],
    *,
    allowed_param_diffs: Iterable[str] = (),
    allowed_context_diffs: Iterable[str] = (),
) -> dict[str, Any]:
    """Validate saved payload provenance against current code/defaults.

    Missing source context is always a blocker (legacy JSON cannot be re-scored
    or compared as if it were produced by current defaults).
    """
    source_ctx = context_from_eval_payload(payload)
    if source_ctx is None:
        return {
            "ok": False,
            "blockers": ["missing_evaluation_context_in_source"],
            "warnings": [
                "Legacy payload has no evaluation_context (params/flags/code version unverified)."
            ],
            "param_diffs": {},
            "context_diffs": {},
            "source_context": None,
            "recomputed_context": recompute_context_for_payload(payload),
        }
    recomputed = recompute_context_for_payload(payload)
    cmp = compare_contexts(
        source_ctx,
        recomputed,
        allowed_param_diffs=allowed_param_diffs,
        allowed_context_diffs=allowed_context_diffs,
    )
    cmp["source_context"] = source_ctx
    cmp["recomputed_context"] = recomputed
    return cmp
