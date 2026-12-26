"""Sliced inference using the same YOLO instance as full-image detection."""

from math import ceil

import numpy as np
from PIL import ImageDraw
from sahi.postprocess.combine import batched_nms
from sahi.slicing import get_slice_bboxes


def slice_settings(params):
    if params.get("experiment") not in ("E5", "E6"):
        return None
    size = params.get("slice_size", 640)
    overlap = params.get("slice_overlap", 0.2)
    threshold = params.get("merge_iou", 0.5)
    if type(size) is not int or size not in (320, 480, 640, 960):
        raise ValueError("Cạnh vùng SAHI phải là 320, 480, 640 hoặc 960 px.")
    if type(overlap) not in (float, int) or not 0 <= overlap <= 0.5:
        raise ValueError("Độ chồng lấn phải từ 0 đến 50%.")
    if type(threshold) not in (float, int) or not 0.1 <= threshold <= 1:
        raise ValueError("IoU ghép vùng phải từ 0,1 đến 1.")
    return {"size": size, "overlap": overlap, "merge_iou": threshold}


def regions(width, height, settings):
    size, overlap = settings["size"], settings["overlap"]
    stride = size - int(size * overlap)
    counts = [1 + ceil(max(0, side - size) / stride) for side in (width, height)]
    if counts[0] * counts[1] > 128:
        raise ValueError("Quá 128 vùng. Hãy tăng kích thước vùng hoặc giảm độ chồng lấn.")
    return get_slice_bboxes(
        image_height=height, image_width=width,
        slice_height=min(height, size), slice_width=min(width, size),
        auto_slice_resolution=False, overlap_height_ratio=overlap, overlap_width_ratio=overlap,
    )


def predict_sliced(image, boxes, predict, merge_iou):
    """Shift local xyxy boxes to the original frame, then suppress duplicates by class."""
    candidates = []
    for region in boxes:
        left, top = region[:2]
        for x1, y1, x2, y2, score, category in predict(image.crop(region)):
            candidates.append([x1 + left, y1 + top, x2 + left, y2 + top, score, category])
    if len(boxes) == 1 or not candidates:
        return candidates, len(candidates)
    keep = batched_nms(np.asarray(candidates, dtype=np.float32),
                       match_metric="IOU", match_threshold=merge_iou)
    return [candidates[i] for i in keep], len(candidates)


def draw_regions(image, boxes):
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        color = ("#00f5a0", "#ffba46", "#62ceff", "#ff87bc")[i % 4]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=3)
        draw.rectangle((x1, y1, x1 + 31, y1 + 20), fill=color)
        draw.text((x1 + 4, y1 + 3), str(i + 1), fill="black")
    return preview
