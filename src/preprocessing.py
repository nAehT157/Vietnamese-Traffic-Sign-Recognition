"""RGB preprocessing for single-image YOLO experiments."""

import cv2
import numpy as np
from PIL import Image


# Default, minimum and maximum values for the interactive demo.
FILTERS = {
    "diameter": (5, 3, 11),
    "sigma_color": (40, 1, 150),
    "sigma_space": (40, 1, 150),
    "clip_limit": (2.0, 0.5, 8.0),
    "grid": (8, 2, 16),
    "gamma": (0.8, 0.2, 3.0),
}


def filter_settings(params):
    mode = params.get("experiment", "E0")
    if mode == "E5":
        mode = "E0"
    elif mode == "E6":
        mode = params.get("sahi_filter", "E1")
        if mode not in ("E1", "E2", "E3", "E4"):
            raise ValueError("E6 cần một bộ lọc từ E1 đến E4.")
    if mode not in ("E0", "E1", "E2", "E3", "E4"):
        raise ValueError("Cấu hình phải thuộc E0–E6.")
    settings = {"experiment": mode}
    for key, (default, low, high) in FILTERS.items():
        value = params.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} phải nằm trong khoảng {low}–{high}.")
        if isinstance(default, int) and type(value) is not int:
            raise ValueError(f"{key} phải là số nguyên.")
        settings[key] = value
    if settings["diameter"] % 2 == 0:
        raise ValueError("Đường kính bộ lọc phải là số lẻ.")
    return settings


def preprocess(image: Image.Image, settings: dict):
    """Return only applied stages in order. E0 leaves the input untouched."""
    mode = settings["experiment"]
    stages = {}
    rgb = np.asarray(image)
    if mode in ("E1", "E4"):
        rgb = cv2.bilateralFilter(rgb, settings["diameter"], settings["sigma_color"],
                                  settings["sigma_space"])
        stages["S1"] = Image.fromarray(rgb)
    if mode in ("E2", "E4"):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        grid = settings["grid"]
        clahe = cv2.createCLAHE(float(settings["clip_limit"]), (grid, grid))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        stages["S2"] = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    elif mode == "E3":
        # gamma < 1 brightens the image, gamma > 1 darkens it.
        lut = np.rint(255 * (np.arange(256) / 255) ** settings["gamma"]).astype(np.uint8)
        stages["S2"] = Image.fromarray(cv2.LUT(rgb, lut))
    return stages


def lightness_histogram(image: Image.Image):
    lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
    return np.bincount(lab[:, :, 0].ravel(), minlength=256).tolist()
