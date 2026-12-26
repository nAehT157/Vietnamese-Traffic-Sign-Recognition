"""Single-image YOLO11m inference."""
import threading
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from src.sahi_detector import predict_sliced
from src.visualization import annotate, image_url


CLASS_NAMES_VI = [
    "Đường người đi bộ cắt ngang",
    "Đường giao nhau (ngã ba bên phải)",
    "Cấm đi ngược chiều",
    "Phải đi vòng sang bên phải",
    "Giao nhau với đường đồng cấp",
    "Giao nhau với đường không ưu tiên",
    "Chỗ ngoặt nguy hiểm vòng bên trái",
    "Cấm rẽ trái",
    "Bến xe buýt",
    "Nơi giao nhau chạy theo vòng xuyến",
    "Cấm dừng và đỗ xe",
    "Chỗ quay xe",
    "Biển gộp làn đường theo phương tiện",
    "Đi chậm",
    "Cấm xe tải",
    "Đường bị thu hẹp về phía phải",
    "Giới hạn chiều cao",
    "Cấm quay đầu",
    "Cấm ô tô khách và ô tô tải",
    "Cấm rẽ phải và quay đầu",
    "Cấm ô tô",
    "Đường bị thu hẹp về phía trái",
    "Gồ giảm tốc phía trước",
    "Cấm xe hai và ba bánh",
    "Kiểm tra",
    "Chỉ dành cho xe máy*",
    "Chướng ngoại vật phía trước",
    "Trẻ em",
    "Xe tải và xe công*",
    "Cấm mô tô và xe máy",
    "Chỉ dành cho xe tải*",
    "Đường có camera giám sát",
    "Cấm rẽ phải",
    "Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải",
    "Cấm xe sơ-mi rơ-moóc",
    "Cấm rẽ trái và phải",
    "Cấm đi thẳng và rẽ phải",
    "Đường giao nhau (ngã ba bên trái)",
    "Giới hạn tốc độ (50km/h)",
    "Giới hạn tốc độ (60km/h)",
    "Giới hạn tốc độ (80km/h)",
    "Giới hạn tốc độ (40km/h)",
    "Các xe chỉ được rẽ trái",
    "Chiều cao tĩnh không thực tế",
    "Nguy hiểm khác",
    "Đường một chiều",
    "Cấm đỗ xe",
    "Cấm ô tô quay đầu xe (được rẽ trái)",
    "Giao nhau với đường sắt có rào chắn",
    "Cấm rẽ trái và quay đầu xe",
    "Chỗ ngoặt nguy hiểm vòng bên phải",
    "Chú ý chướng ngại vật – vòng tránh sang bên phải"
]


class Detector:
    def __init__(self, weights: Path):
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")
        root = Path(__file__).resolve().parents[1]
        data = yaml.safe_load((root / "configs/dataset.yaml").read_text(encoding="utf-8"))
        self.codes = data["names"]
        if set(self.codes) != set(range(52)) or len(CLASS_NAMES_VI) != 52:
            raise ValueError("Expected 52 classes in dataset configuration")
        self.model = YOLO(str(weights))
        if self.model.task != "detect" or self.model.names != self.codes:
            raise ValueError("Model classes do not match configs/dataset.yaml")
        self.lock = threading.Lock()

    def predict_boxes(self, image, conf, iou, *, regions=None, merge_iou=0.5):
        """Return xyxy, score and class without drawing or encoding images."""
        def infer(frame):
            with self.lock:
                result = self.model.predict(
                    source=frame, conf=conf, iou=iou, imgsz=960,
                    rect=False, agnostic_nms=False, verbose=False,
                )[0]
                return result.boxes.data.tolist()

        if regions:
            return predict_sliced(image, regions, infer, merge_iou)
        boxes = infer(image)
        return boxes, len(boxes)

    def predict_frame(self, image, conf, iou):
        """Return metadata only. The browser retains the corresponding video frame."""
        start = time.perf_counter()
        boxes, _ = self.predict_boxes(image, conf, iou)
        return {
            "detections": [
                {"code": self.codes[int(cls)], "name_vi": CLASS_NAMES_VI[int(cls)],
                 "confidence": score, "bbox_px": [x1, y1, x2, y2]}
                for x1, y1, x2, y2, score, cls in boxes
            ],
            "inference_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    def predict(self, image, conf: float, iou: float, *, regions=None, merge_iou=0.5, original=None):
        started = time.perf_counter()
        width, height = image.size

        boxes, candidates = self.predict_boxes(image, conf, iou, regions=regions, merge_iou=merge_iou)
        inference_ms = (time.perf_counter() - started) * 1000
        if original is not None:
            image = original
        detections = []
        for x1, y1, x2, y2, score, category in boxes:
            class_id = int(category)
            crop = image.crop((int(x1), int(y1), max(int(x1) + 1, int(x2)),
                               max(int(y1) + 1, int(y2))))
            detections.append({
                "class_id": class_id,
                "code": self.codes[class_id],
                "name_vi": CLASS_NAMES_VI[class_id],
                "confidence": float(score),
                "bbox_px": [x1, y1, x2, y2],
                "crop_url": image_url(crop),
            })
        annotated = annotate(image, detections)
        return {
            "resolution": {"width": width, "height": height},
            "detections": detections,
            "timing": {"inference_ms": round(inference_ms, 2), "total_ms": round((time.perf_counter() - started) * 1000, 2)},
            "engine_mode": "sahi" if regions else "yolo",
            "candidate_count": candidates if regions else len(boxes),
            "annotated_url": image_url(annotated),
        }
