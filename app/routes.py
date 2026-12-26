import json
import math
from time import perf_counter

from flask import Blueprint, current_app, render_template, request
from PIL import Image, ImageOps

from src.sahi_detector import draw_regions, regions, slice_settings
from src.preprocessing import filter_settings, lightness_histogram, preprocess
from src.visualization import image_url

api = Blueprint("api", __name__)


@api.get("/")
def index():
    return render_template("index.html")


@api.get("/api/v1/bootstrap")
@api.get("/api/v1/health")
def health():
    loaded = current_app.extensions["detector"] is not None
    return {
        "status": "ok" if loaded else "unavailable",
        "yolo_loaded": loaded,
        "yolo_model_path": "models/best.pt",
        "yolo_num_classes": 52 if loaded else 0,
        "error": "" if loaded else "Không nạp được models/best.pt. Kiểm tra nhật ký Flask.",
    }


@api.app_errorhandler(413)
def too_large(error):
    return {"error": "Dung lượng yêu cầu vượt quá 16 MB."}, 413


@api.post("/api/v1/process")
def process():
    return process_image(webcam=False)


@api.post("/api/v1/webcam")
def webcam():
    return process_image(webcam=True)


def process_image(webcam):
    detector = current_app.extensions["detector"]
    if detector is None:
        return {"error": health()["error"]}, 503

    upload = request.files.get("image")
    if upload is None:
        return {"error": "Hãy chọn ảnh đầu vào."}, 400
    try:
        params = json.loads(request.form.get("params", "{}"))
        if not isinstance(params, dict):
            raise ValueError
        conf = params.get("yolo_conf", 0.25)
        iou = params.get("yolo_iou", 0.70)
        if not all(type(x) in (int, float) and 0 <= x <= 1 and math.isfinite(x)
                   for x in (conf, iou)):
            raise ValueError
    except ValueError:
        return {"error": "Ngưỡng tin cậy và IoU phải nằm trong khoảng 0 đến 1."}, 400

    try:
        if webcam and params.get("experiment", "E0") != "E0":
            return {"error": "Webcam chỉ dùng cấu hình E0."}, 400
        settings = filter_settings(params)
        slicing = slice_settings(params)
    except ValueError as error:
        return {"error": str(error)}, 400

    try:
        with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP", "BMP"]) as source:
            if source.width * source.height > current_app.config["MAX_IMAGE_PIXELS"]:
                return {"error": "Ảnh vượt quá 24 triệu điểm ảnh."}, 413
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return {"error": "Không đọc được ảnh. Hãy chọn JPG, PNG, WebP hoặc BMP."}, 400

    try:
        tiles = regions(*image.size, slicing) if slicing else None
    except ValueError as error:
        return {"error": str(error)}, 400

    try:
        started = perf_counter()
        if webcam:
            return detector.predict_frame(image, conf=float(conf), iou=float(iou))
        stages = preprocess(image, settings)
        model_input = next(reversed(stages.values()), image)
        elapsed = (perf_counter() - started) * 1000
        result = detector.predict(
            model_input, conf=float(conf), iou=float(iou), regions=tiles,
            merge_iou=slicing["merge_iou"] if slicing else 0.5,
            original=image if slicing else None,
        )
        if slicing:
            result["sahi"] = {**slicing, "regions": tiles, "filter": settings["experiment"]}
            result["regions_url"] = image_url(draw_regions(model_input, tiles))
        result["timing"]["preprocessing_ms"] = round(elapsed, 2)
        result["timing"]["total_ms"] = round(result["timing"]["total_ms"] + elapsed, 2)
        result["stages"] = {key: image_url(value) for key, value in stages.items()}
        result["histograms"] = {"S0": lightness_histogram(image)}
        for key, value in stages.items():
            result["histograms"][key] = lightness_histogram(value)
        return result
    except Exception:
        current_app.logger.exception("Inference failed")
        return {"error": "Không thể nhận diện ảnh. Kiểm tra nhật ký Flask."}, 500
