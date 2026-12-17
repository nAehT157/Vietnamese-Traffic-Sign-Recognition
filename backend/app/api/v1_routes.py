"""RESTful API v1 Endpoints for Static-Image Vietnamese Traffic Sign Recognition."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, request
from werkzeug.utils import secure_filename

from app.core.config import MODELS_DIR, PROJECT_ROOT
from app.domain.catalog import DATASET_METADATA, SIGN_CATEGORIES, TRAFFIC_SIGNS
from app.services.sample_scenes import SAMPLE_SCENES, render_sample_scene
from app.services.vision_engine import TrafficSignVisionEngine, encode_jpeg_data_url

api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")


def _get_engine() -> TrafficSignVisionEngine:
    return current_app.config["VISION_ENGINE"]


_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_file(path: Path) -> str | None:
    """SHA256 with an mtime/size cache; returns None when the file is absent."""
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _SHA256_CACHE.get(key)
    if cached:
        return cached
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    value = digest.hexdigest()
    _SHA256_CACHE[key] = value
    return value


def _resolve_model_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_trained_metrics(eng: TrafficSignVisionEngine) -> tuple[dict | None, dict]:
    """Load metrics.json only when it belongs to the checkpoint actually loaded.

    A metrics file without a checkpoint hash, or with a different hash, is not
    evidence for the active model.  The old 99.12% file is kept on disk for
    reference but is never returned as current model metrics.
    """
    metrics_path = MODELS_DIR / "metrics.json"
    status: dict = {
        "path": str(metrics_path),
        "state": "missing",
        "message": "Chưa có backend/models/metrics.json.",
        "expected_sha256": None,
        "actual_sha256": None,
    }
    if not metrics_path.is_file():
        return None, status

    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception as exc:
        status.update(state="invalid", message=f"metrics.json không đọc được: {exc}")
        return None, status

    model = payload.get("model") if isinstance(payload, dict) else None
    evaluation = payload.get("evaluation") if isinstance(payload, dict) else None
    if not isinstance(model, dict) or not isinstance(evaluation, dict):
        status.update(
            state="legacy",
            message="metrics.json thuộc schema cũ, không có khối model/evaluation; không hiển thị.",
        )
        return None, status

    expected = str(model.get("sha256") or "").strip().lower()
    actual_path = _resolve_model_path(eng.yolo_model_path) or (MODELS_DIR / "best.pt")
    actual = (_sha256_file(actual_path) or "").lower()
    status["expected_sha256"] = expected or None
    status["actual_sha256"] = actual or None
    status["checkpoint"] = str(actual_path)

    if not expected:
        status.update(
            state="unverified",
            message="metrics.json thiếu SHA256 checkpoint; không dùng để hiển thị điểm.",
        )
        return None, status
    if actual != expected:
        status.update(
            state="mismatch",
            message="SHA256 checkpoint đang nạp không khớp metrics.json; không hiển thị điểm.",
        )
        return None, status

    status.update(state="ok", message="metrics.json khớp SHA256 checkpoint đang nạp.")
    return payload, status


def _decode_request_image() -> tuple[np.ndarray | None, dict]:
    if request.content_type and "multipart/form-data" in request.content_type:
        params_raw = request.form.get("params", "{}")
        try:
            params = json.loads(params_raw)
        except json.JSONDecodeError:
            params = {}
        file = request.files.get("image")
        if file:
            raw_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            return img, params
        return None, params

    payload = request.get_json(silent=True) or {}
    params = payload.get("params", {})

    scene_id = payload.get("scene_id")
    if scene_id:
        img, _ = render_sample_scene(str(scene_id))
        return img, params

    data_url = payload.get("image_base64", "")
    if data_url:
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        try:
            raw_bytes = np.frombuffer(base64.b64decode(data_url), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            return img, params
        except Exception:
            return None, params

    return None, params


@api_v1.route("/metrics", methods=["GET"])
def metrics():
    """Returns trained metrics.json only when it matches the active checkpoint."""
    eng = _get_engine()
    payload, status = _load_trained_metrics(eng)
    if payload is None:
        return jsonify({"ok": False, "trained_metrics": None, "trained_metrics_status": status}), 409
    return jsonify(payload)


@api_v1.route("/health", methods=["GET"])
def health():
    eng = _get_engine()
    return jsonify({
        "status": "ok",
        "service": "vn-traffic-sign-recognition-api",
        "scope": "static-image",
        "yolo_loaded": eng.yolo_model is not None,
        "yolo_model_path": eng.yolo_model_path,
        "yolo_num_classes": eng.get_yolo_num_classes(),
        "detector_device": eng._yolo_device,
        "classifier_loaded": eng.cls_model is not None,
        "classifier_model_path": eng.cls_model_path,
        "classifier_num_classes": eng.get_classifier_num_classes(),
        "classifier_device": eng._cls_device,
        "inference_errors": list(eng._inference_errors),
    })


def build_bootstrap_payload(eng: TrafficSignVisionEngine) -> dict:
    """Builds initial catalog, synthetic QCVN scenes, dataset metadata, and initial S0..S4 result."""
    if not hasattr(eng, "_cached_cards"):
        sample_cards = []
        for scene in SAMPLE_SCENES:
            thumb_bgr, _ = render_sample_scene(scene["id"])
            thumb_small = cv2.resize(thumb_bgr, (240, 135), interpolation=cv2.INTER_AREA)
            sample_cards.append({
                "id": scene["id"],
                "title": scene["title"],
                "condition": scene["condition"],
                "thumb_url": encode_jpeg_data_url(thumb_small, 86),
            })

        catalog_items = []
        for item in TRAFFIC_SIGNS:
            tpl = eng.templates[item["code"]]
            catalog_items.append({
                **item,
                "category_vi": SIGN_CATEGORIES[item["category"]]["name_vi"],
                "thumb_url": tpl["thumb_url"],
            })

        init_bgr, _ = render_sample_scene(SAMPLE_SCENES[0]["id"])
        eng._cached_cards = sample_cards
        eng._cached_catalog = catalog_items
        eng._cached_init_bgr = init_bgr

    trained_metrics, metrics_status = _load_trained_metrics(eng)

    # Initial specimen is a synthetic QCVN graphic scene -> use hybrid (strict OpenCV fallback)
    # so the initial demo plate always shows accurate detections cleanly, while uploaded real photos default to YOLO.
    initial_result = eng.process_frame(
        eng._cached_init_bgr,
        {"detector_mode": "hybrid" if eng.yolo_model is not None else "opencv"},
    )

    return {
        "sample_cards": eng._cached_cards,
        "sign_categories": list(SIGN_CATEGORIES.values()),
        "catalog_items": eng._cached_catalog,
        "dataset_meta": DATASET_METADATA,
        "yolo_loaded": eng.yolo_model is not None,
        "yolo_path": eng.yolo_model_path,
        "yolo_num_classes": eng.get_yolo_num_classes(),
        "detector_device": eng._yolo_device,
        "classifier_loaded": eng.cls_model is not None,
        "classifier_path": eng.cls_model_path,
        "classifier_num_classes": eng.get_classifier_num_classes(),
        "classifier_device": eng._cls_device,
        "available_models": eng.list_available_models(),
        "trained_metrics": trained_metrics,
        "trained_metrics_status": metrics_status,
        "initial_result": initial_result,
    }


@api_v1.route("/bootstrap", methods=["GET"])
def bootstrap():
    """Returns initial catalog, sample scenes, dataset metadata, and initial S0..S4 result."""
    eng = _get_engine()
    return jsonify(build_bootstrap_payload(eng))


@api_v1.route("/process", methods=["POST"])
def process_image():
    eng = _get_engine()
    bgr, params = _decode_request_image()
    if bgr is None:
        return jsonify({"error": "Không đọc được dữ liệu ảnh đầu vào. Vui lòng chọn tệp JPG/PNG/WebP/BMP hợp lệ."}), 400
    result = eng.process_frame(bgr, params)
    return jsonify(result)


@api_v1.route("/models", methods=["POST"])
def load_or_upload_model():
    eng = _get_engine()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if request.is_json:
        payload = request.get_json(silent=True) or {}
        model_name = str(payload.get("model_name", "")).strip()
        if not model_name:
            return jsonify({"ok": False, "message": "Chưa chọn tên mô hình."}), 400
        target = MODELS_DIR / model_name if (MODELS_DIR / model_name).exists() else Path(model_name)
        ok, msg = eng.load_yolo_weights(target)
        return jsonify({
            "ok": ok,
            "message": msg,
            "yolo_loaded": eng.yolo_model is not None,
            "yolo_path": eng.yolo_model_path,
            "yolo_num_classes": eng.get_yolo_num_classes(),
            "available_models": eng.list_available_models(),
        }), (200 if ok else 400)

    file = request.files.get("model_file")
    if not file or not file.filename:
        return jsonify({"ok": False, "message": "Vui lòng chọn tệp trọng số .pt hợp lệ."}), 400
    safe_name = secure_filename(file.filename)
    if not safe_name.lower().endswith(".pt"):
        return jsonify({"ok": False, "message": "Chỉ hỗ trợ tệp trọng số định dạng .pt của Ultralytics YOLO."}), 400

    save_path = MODELS_DIR / safe_name
    file.save(str(save_path))
    ok, msg = eng.load_yolo_weights(save_path)
    return jsonify({
        "ok": ok,
        "message": msg,
        "yolo_loaded": eng.yolo_model is not None,
        "yolo_path": eng.yolo_model_path,
        "yolo_num_classes": eng.get_yolo_num_classes(),
        "classifier_loaded": eng.cls_model is not None,
        "classifier_path": eng.cls_model_path,
        "classifier_num_classes": eng.get_classifier_num_classes(),
        "available_models": eng.list_available_models(),
    }), (200 if ok else 400)
