"""
Static-Image Digital Image Processing & Vietnamese Traffic Sign Recognition Engine.
Implements a transparent 5-stage pipeline for QCVN 41:2019/BGTVT recognition:
  S0. Input Image & Optional Environmental Degradation Lab (Noise, Blur, Brightness, Rotation)
  S1. Edge-Preserving Denoising (Bilateral Filter)
  S2. Local Contrast Enhancement on CIE LAB Lightness (CLAHE) + Histogram & Metrics
  S3. HSV Chromatic Segmentation + Morphological Filtering + Canny Edge Extraction
  S4. Static-Image Detection & Classification (Ultralytics YOLO with Agnostic NMS / Strict OpenCV QCVN / Hybrid)
"""

from __future__ import annotations

import base64
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.domain.catalog import (
    QCVN_INDEX,
    SIGN_BY_CODE,
    SIGN_CATEGORIES,
    SPEED_LIMIT_VALUES,
    TRAFFIC_SIGNS,
    resolve_yolo_label,
)
from app.domain.value_classes import VALUE_CLASSES
from app.services.icon_verifier import FAMILY_CODES as ICON_FAMILY_CODES
from app.services.icon_verifier import IconVerifier
from app.services.prohibitory_matcher import ProhibitoryMatcher
from app.services.prohibitory_verifier import ProhibitoryVerifier
from app.services.sample_scenes import render_sign_template
from app.services.sign_number_refiner import HEIGHT_CODES, refine_number_sign
from app.services.sign_segmentation import locate_sign, segment_and_enhance
from app.services.sign_symbol_refiner import (
    distinguish_123_124,
    distinguish_124_variants,
    distinguish_uturn_split,
)
from app.services.sign_value_reader import PLACE_TEXT_CODES, read_place_text, read_sign_value
from app.services.stop_verifier import StopVerifier
from app.services.warning_verifier import WarningVerifier


def _load_vietnamese_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
    ):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def encode_jpeg_data_url(bgr: np.ndarray, quality: int = 92) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def encode_png_data_url(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def compute_image_stats(bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    rms_contrast = float(np.std(gray))
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(1.0, float(gray.size))
    nonzero = prob[prob > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "mean_luminance": round(mean_lum, 1),
        "rms_contrast": round(rms_contrast, 1),
        "entropy_bits": round(entropy, 2),
        "sharpness_laplacian": round(lap_var, 1),
    }


def compute_psnr(ref_bgr: np.ndarray, target_bgr: np.ndarray) -> float:
    mse = float(np.mean((ref_bgr.astype(np.float32) - target_bgr.astype(np.float32)) ** 2))
    if mse < 1e-6:
        return 99.0
    return round(10.0 * math.log10((255.0 ** 2) / mse), 2)


def compute_histogram_series(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    bins: int = 64,
) -> dict[str, list[float]]:
    """Computes normalized 64-bin luminance & RGB histograms for responsive SVG plotting."""
    g_before = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    g_after = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)

    def norm_hist(channel: np.ndarray) -> list[float]:
        h = cv2.calcHist([channel], [0], None, [bins], [0, 256]).ravel()
        peak = float(np.max(h)) if np.max(h) > 0 else 1.0
        return [round(float(v / peak), 4) for v in h]

    b_ch, g_ch, r_ch = cv2.split(after_bgr)
    return {
        "lum_before": norm_hist(g_before),
        "lum_after": norm_hist(g_after),
        "red": norm_hist(r_ch),
        "green": norm_hist(g_ch),
        "blue": norm_hist(b_ch),
    }


class TrafficSignVisionEngine:
    """Static-image Vietnamese traffic sign processing and recognition engine."""

    MAX_WORKING_SIDE = 1280

    def __init__(self, models_dir: Path, project_root: Path | None = None):
        self.models_dir = models_dir
        self.project_root = project_root or models_dir.parents[1]
        self.templates: dict[str, dict[str, Any]] = {}
        self.yolo_model = None
        self.yolo_model_path: str | None = None
        self.cls_model = None
        self.cls_model_path: str | None = None
        self._cls_device: str | None = None
        self._qcvn_thumb_cache: dict[str, str] = {}
        self._ocr_calls = 0
        self._ocr_max_calls = 2
        self.prohibitory_matcher = ProhibitoryMatcher()
        self.prohibitory_verifier = ProhibitoryVerifier()
        self.icon_verifier = IconVerifier()
        self.stop_verifier = StopVerifier()
        self.warning_verifier = WarningVerifier()
        self._build_reference_templates()
        self._discover_optional_weights()

    def _build_reference_templates(self) -> None:
        """Pre-computes 64x64 tight-cropped color, mask, and gradient templates for QCVN 41:2019."""
        sz = 64
        for sign in TRAFFIC_SIGNS:
            code = sign["code"]
            raw_bgr, raw_mask = render_sign_template(code, 128)
            raw_hsv = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2HSV)
            mr, mb, my = self._hsv_masks(raw_hsv)
            hsv_union = cv2.bitwise_or(cv2.bitwise_or(mr, mb), my)
            crop_mask = hsv_union if np.count_nonzero(hsv_union) > 100 else raw_mask
            ys, xs = np.where(crop_mask > 0)
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            x1, x2 = int(xs.min()), int(xs.max()) + 1

            bgr = cv2.resize(raw_bgr[y1:y2, x1:x2], (sz, sz), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(raw_mask[y1:y2, x1:x2], (sz, sz), interpolation=cv2.INTER_NEAREST)

            bgr_masked = bgr.copy()
            bgr_masked[mask == 0] = (128, 128, 128)
            gray = cv2.cvtColor(bgr_masked, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad = cv2.magnitude(gx, gy)
            core = gray[16:48, 16:48]
            _, ink = cv2.threshold(core, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            color_vec = self._hsv_signature(hsv, mask)

            self.templates[code] = {
                "meta": sign,
                "bgr": bgr_masked,
                "gray": gray,
                "core": core,
                "ink": ink,
                "grad": grad,
                "mask": mask,
                "color_vec": color_vec,
                "thumb_url": encode_png_data_url(raw_bgr),
            }

    def _discover_optional_weights(self) -> None:
        if not self.models_dir.exists():
            return
        # Prefer best.pt explicitly before any other .pt file
        preferred = self.models_dir / "best.pt"
        candidates: list[Path] = []
        if preferred.exists():
            candidates.append(preferred)
        for p in sorted(self.models_dir.glob("*.pt")):
            if p != preferred:
                candidates.append(p)
        for p in candidates:
            ok, _ = self.load_yolo_weights(p)
            if ok:
                break
        self._load_classifier_model()

    def _load_classifier_model(self) -> None:
        """Loads the 257-class QCVN second-stage classifier (best_cls257.pt)."""
        if not self.models_dir.exists():
            return
        candidates: list[Path] = []
        for name in ("best_cls257.pt", "best_cls.pt"):
            p = self.models_dir / name
            if p.exists():
                candidates.append(p)
        for p in sorted(self.models_dir.glob("*cls*.pt")):
            if p not in candidates:
                candidates.append(p)
        for p in candidates:
            try:
                from ultralytics import YOLO  # type: ignore

                model = YOLO(str(p))
                if getattr(model, "task", "") != "classify":
                    continue
                self.cls_model = model
                try:
                    self.cls_model_path = str(p.resolve().relative_to(self.project_root.resolve()))
                except ValueError:
                    self.cls_model_path = p.name
                return
            except Exception:
                continue

    def list_available_models(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        return [p.name for p in sorted(self.models_dir.glob("*.pt"))]

    def get_yolo_num_classes(self) -> int:
        if self.yolo_model is None:
            return 0
        names = getattr(self.yolo_model, "names", None)
        return len(names) if names else 0

    def get_classifier_num_classes(self) -> int:
        if self.cls_model is None:
            return 0
        names = getattr(self.cls_model, "names", None)
        return len(names) if names else 0

    def model_info(self) -> dict[str, Any]:
        return {
            "detector": {
                "path": self.yolo_model_path,
                "classes": self.get_yolo_num_classes(),
            },
            "classifier": {
                "path": self.cls_model_path,
                "classes": self.get_classifier_num_classes(),
            },
            "postprocessing": [
                "prohibitory_matcher",
                "prohibitory_verifier",
                "icon_verifier",
                "warning_verifier",
                "stop_verifier",
                "sign_number_refiner",
                "sign_value_reader",
                "sign_symbol_refiner",
                "sign_segmentation",
            ],
        }

    def _qcvn_template_url(self, code: str) -> str:
        if code in self._qcvn_thumb_cache:
            return self._qcvn_thumb_cache[code]
        # Luôn ưu tiên PNG chuẩn trong assets/qcvn (và qcvn_values cho lớp số)
        # trước hình vẽ thủ công nền đen của sample_scenes.
        path = None
        entry = QCVN_INDEX.get(code)
        if entry and entry.get("file"):
            path = Path(__file__).resolve().parents[1] / "assets" / "qcvn" / str(entry["file"])
        if path is None or not path.exists():
            path = Path(__file__).resolve().parents[1] / "assets" / "qcvn_values" / f"{code}.png"
        if path.exists():
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif img.shape[2] == 4:
                    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = img[:, :, :3].astype(np.float32)
                    img = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
                thumb = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
                url = encode_png_data_url(thumb)
                self._qcvn_thumb_cache[code] = url
                return url
        if code in self.templates:
            url = self.templates[code]["thumb_url"]
            self._qcvn_thumb_cache[code] = url
            return url
        self._qcvn_thumb_cache[code] = ""
        return ""

    def load_yolo_weights(self, target: Path | str) -> tuple[bool, str]:
        try:
            from ultralytics import YOLO  # type: ignore

            path_obj = Path(target)
            if not path_obj.is_absolute():
                candidate = self.models_dir / path_obj
                if candidate.exists():
                    path_obj = candidate
            model = YOLO(str(path_obj))
            task = str(getattr(model, "task", "detect") or "detect")
            if task not in ("detect", "segment"):
                return False, (
                    f"Tệp {path_obj.name} là mô hình {task}, không phải mô hình phát hiện. "
                    "Hãy chọn best.pt (detect) cho tầng phát hiện."
                )
            self.yolo_model = model
            try:
                self.yolo_model_path = str(path_obj.resolve().relative_to(self.project_root.resolve()))
            except ValueError:
                self.yolo_model_path = path_obj.name
            return True, f"Đã nạp mô hình YOLO: {self.yolo_model_path} ({len(model.names)} lớp)"
        except Exception as exc:
            return False, f"Không nạp được mô hình YOLO: {exc}"

    # ------------------------------------------------------------------
    # Stage-4 detection helpers (multi-scale YOLO + second-stage QCVN 257)
    # ------------------------------------------------------------------
    @staticmethod
    def _iou_xyxy(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = float(iw * ih)
        area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
        area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
        return inter / max(1.0, area_a + area_b - inter)

    @staticmethod
    def _tile_windows(w: int, h: int, grid: int = 2, overlap: float = 0.18) -> list[tuple[int, int, int, int]]:
        """Returns overlapping tile windows covering the image."""
        tw = int(round(w / (grid - (grid - 1) * overlap)))
        th = int(round(h / (grid - (grid - 1) * overlap)))
        step_x = max(1, int(round((w - tw) / max(1, grid - 1))))
        step_y = max(1, int(round((h - th) / max(1, grid - 1))))
        windows: list[tuple[int, int, int, int]] = []
        for gy in range(grid):
            for gx in range(grid):
                x0 = min(max(0, gx * step_x), max(0, w - tw))
                y0 = min(max(0, gy * step_y), max(0, h - th))
                windows.append((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
        return windows

    def _predict_yolo_boxes(
        self,
        source: np.ndarray,
        conf: float,
        iou: float,
        imgsz: int,
        agnostic_nms: bool,
        offset: tuple[int, int] = (0, 0),
        frame_size: tuple[int, int] | None = None,
        tag: str = "base",
    ) -> list[dict[str, Any]]:
        if self.yolo_model is None or source is None or source.size == 0:
            return []
        try:
            results = self.yolo_model.predict(
                source=source,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                agnostic_nms=agnostic_nms,
                verbose=False,
            )
        except Exception:
            return []
        if not results:
            return []
        res0 = results[0]
        names_map = res0.names or getattr(self.yolo_model, "names", {})
        if res0.boxes is None:
            return []
        if frame_size is None:
            frame_size = (source.shape[1], source.shape[0])
        fw, fh = frame_size
        ox, oy = offset
        out: list[dict[str, Any]] = []
        for box in res0.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            x1, x2 = x1 + ox, x2 + ox
            y1, y2 = y1 + oy, y2 + oy
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 20:
                continue
            aspect = bw / float(max(1, bh))
            if not (0.22 <= aspect <= 4.5):
                continue
            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            raw_label = str(names_map.get(cls_id, f"Class {cls_id}"))
            out.append({
                "bbox": [x1, y1, x2, y2],
                "conf": conf_val,
                "cls_id": cls_id,
                "label": raw_label,
                "tag": tag,
            })
        return out

    @staticmethod
    def _dedup_proposals(proposals: list[dict[str, Any]], iou_thresh: float = 0.45) -> list[dict[str, Any]]:
        ordered = sorted(proposals, key=lambda p: p["conf"], reverse=True)
        kept: list[dict[str, Any]] = []
        for prop in ordered:
            box = prop["bbox"]
            area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            duplicate = False
            for other in kept:
                obox = other["bbox"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if TrafficSignVisionEngine._iou_xyxy(box, obox) > iou_thresh:
                    duplicate = True
                    break
                if inter / max(1.0, min(area, o_area)) > 0.80:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(prop)
        return kept

    @staticmethod
    def _add_uncovered_proposals(
        target: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        coverage_thresh: float = 0.50,
    ) -> None:
        """Adds tile/scale proposals only when the base pass missed the sign.

        A partial tile box inside a full base box is discarded; a full tile box
        that contains a small base box is kept.
        """
        for cand in candidates:
            box = cand["bbox"]
            c_area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            covered = False
            for existing in target:
                obox = existing["bbox"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if (
                    inter / max(1.0, min(c_area, o_area)) >= coverage_thresh
                    and c_area <= 1.35 * o_area
                ):
                    covered = True
                    break
            if not covered:
                target.append(cand)

    @staticmethod
    def _crop_from_source(
        source: np.ndarray,
        box: list[int] | tuple[int, ...],
        detect_shape: tuple[int, int],
        pad_ratio: float = 0.08,
    ) -> np.ndarray | None:
        """Crops the ROI from the *original* (unblurred) image, with padding."""
        if source is None or source.size == 0:
            return None
        dh, dw = detect_shape[:2]
        sh, sw = source.shape[:2]
        if dh <= 0 or dw <= 0:
            return None
        sx, sy = sw / float(dw), sh / float(dh)
        x1, y1, x2, y2 = box
        X1, X2 = x1 * sx, x2 * sx
        Y1, Y2 = y1 * sy, y2 * sy
        side = max(X2 - X1, Y2 - Y1)
        pad = max(4.0, pad_ratio * side)
        if side < 64.0:
            pad = max(pad, 0.15 * side)
        X1, Y1 = max(0, int(math.floor(X1 - pad))), max(0, int(math.floor(Y1 - pad)))
        X2, Y2 = min(sw, int(math.ceil(X2 + pad))), min(sh, int(math.ceil(Y2 + pad)))
        if X2 <= X1 or Y2 <= Y1:
            return None
        return source[Y1:Y2, X1:X2].copy()

    @staticmethod
    def _crop_has_sign_structure(crop: np.ndarray) -> bool:
        """Rejects solid colour blobs (billboards/disks) with no internal symbol."""
        if crop is None or crop.size == 0:
            return False
        h, w = crop.shape[:2]
        if h < 12 or w < 12:
            return False
        mx, my = int(0.18 * w), int(0.18 * h)
        core = crop[my:h - my, mx:w - mx] if (h - 2 * my) >= 8 and (w - 2 * mx) >= 8 else crop
        gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray)) >= 16.0:
            return True
        edges = cv2.Canny(gray, 50, 150)
        if float(np.count_nonzero(edges)) / float(edges.size or 1) >= 0.025:
            return True
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 55, 255]))
        dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 90]))
        total = float(core.shape[0] * core.shape[1])
        if float(np.count_nonzero(white)) / total >= 0.04:
            return True
        if float(np.count_nonzero(dark)) / total >= 0.03:
            return True
        return False

    def _classify_257(self, crop: np.ndarray) -> dict[str, Any] | None:
        if self.cls_model is None or crop is None or crop.size == 0:
            return None
        try:
            if self._cls_device:
                res = self.cls_model.predict(
                    source=crop, imgsz=224, verbose=False, device=self._cls_device
                )[0]
            else:
                res = self.cls_model.predict(source=crop, imgsz=224, verbose=False)[0]
        except Exception:
            if self._cls_device != "cpu":
                try:
                    res = self.cls_model.predict(
                        source=crop, imgsz=224, verbose=False, device="cpu"
                    )[0]
                    self._cls_device = "cpu"
                except Exception:
                    return None
            else:
                return None
        probs = getattr(res, "probs", None)
        if probs is None:
            return None
        names = res.names or getattr(self.cls_model, "names", {})
        try:
            ids = [int(v) for v in probs.top5]
            confs = [float(v) for v in probs.top5conf]
        except Exception:
            return None
        top: list[dict[str, Any]] = []
        for idx, conf in zip(ids, confs):
            label = str(names.get(idx, idx))
            meta = resolve_yolo_label(label)
            canon = meta["code"] if meta else label
            top.append({"code": canon, "label": label, "score": conf})
        if not top:
            return None
        top.sort(key=lambda item: item["score"], reverse=True)
        margin = top[0]["score"] - top[1]["score"] if len(top) > 1 else top[0]["score"]
        return {
            "code": top[0]["code"],
            "label": top[0]["label"],
            "score": top[0]["score"],
            "margin": margin,
            "top": top,
        }

    def _top3_entries(self, code: str, confidence: float, cls_res: dict[str, Any] | None) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        meta = resolve_yolo_label(code)
        if meta is None:
            return entries
        entries.append({"code": code, "name_vi": meta["name_vi"], "score": round(float(confidence), 3)})
        if cls_res:
            for item in cls_res.get("top", []):
                if str(item.get("code", "")).strip().lower() == "background":
                    continue
                if item["code"] == code:
                    continue
                item_meta = resolve_yolo_label(item["code"])
                entries.append({
                    "code": item["code"],
                    "name_vi": item_meta["name_vi"] if item_meta else item["code"],
                    "score": round(float(item["score"]), 3),
                })
                if len(entries) >= 3:
                    break
        return entries

    def _make_detection(
        self,
        code: str,
        confidence: float,
        bbox: list[int] | tuple[int, ...],
        frame_shape: tuple[int, int],
        class_id: int | None,
        source_engine: str,
        roi_bgr: np.ndarray | None = None,
        top3: list[dict[str, Any]] | None = None,
        extras: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        meta = resolve_yolo_label(code)
        if meta is None:
            return None
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(0, x2 - x1), max(0, y2 - y1)
        yc_x = ((x1 + x2) / 2.0) / float(max(1, w))
        yc_y = ((y1 + y2) / 2.0) / float(max(1, h))
        yc_w = bw / float(max(1, w))
        yc_h = bh / float(max(1, h))
        cat_info = SIGN_CATEGORIES[meta["category"]]
        tpl_url = self._qcvn_template_url(str(meta.get("template_code") or meta["code"]))
        roi_thumb = (
            cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
            if roi_bgr is not None and roi_bgr.size
            else np.zeros((96, 96, 3), np.uint8)
        )
        payload: dict[str, Any] = {
            "code": meta["code"],
            "class_id": int(class_id) if class_id is not None else -1,
            "name_vi": meta["name_vi"],
            "name_en": meta["name_en"],
            "category": meta["category"],
            "category_vi": cat_info["name_vi"],
            "action_vi": meta["action_vi"],
            "visual_cue": meta["visual_cue"],
            "confidence": round(float(confidence), 3),
            "detected_geometry": f"QCVN {meta['geometry']}",
            "circularity": 0.0,
            "vertices": 0,
            "bbox_px": [x1, y1, x2, y2],
            "bbox_yolo": [round(yc_x, 4), round(yc_y, 4), round(yc_w, 4), round(yc_h, 4)],
            "roi_data_url": encode_jpeg_data_url(roi_thumb, 92),
            "template_data_url": tpl_url,
            "has_template": bool(tpl_url),
            "top3": top3 or [{"code": meta["code"], "name_vi": meta["name_vi"], "score": round(float(confidence), 3)}],
            "source_engine": source_engine,
            "verified": bool(confidence >= 0.55),
            "needs_review": bool(confidence < 0.55),
            "board": False,
            "value_text": "",
            "value": "",
            "value_confidence": None,
        }
        if extras:
            payload.update(extras)
        # Very small ROIs are useful proposals but not reliable enough to be
        # presented as "verified" without a human check.
        if (bw * bh) / float(max(1, w * h)) < 0.0012:
            payload["verified"] = False
            payload["needs_review"] = True
            payload["review_reason"] = "Vùng biển quá nhỏ để xác nhận tự động."
        return payload

    def _analyze_crop(
        self,
        crop: np.ndarray,
        yolo_code: str | None = None,
        yolo_conf: float = 0.0,
        yolo_label: str = "",
        fallback: bool = False,
        yolo_present: bool = False,
    ) -> dict[str, Any] | None:
        """Classifies a high-resolution crop and runs the QCVN verifier stack."""
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 16:
            return None

        raw_cls = self._classify_257(crop)
        seg_cls = None
        try:
            norm = segment_and_enhance(crop, size=224, fill=0.82)
            if norm.get("found") and norm.get("image") is not None:
                seg_cls = self._classify_257(norm["image"])
        except Exception:
            seg_cls = None
        cls_best = raw_cls
        if seg_cls is not None and (cls_best is None or seg_cls["score"] > cls_best["score"] + 0.02):
            cls_best = seg_cls
        cls_score = float(cls_best["score"]) if cls_best else 0.0
        cls_margin = float(cls_best["margin"]) if cls_best else 0.0

        # Classifier tầng 2 có lớp `background`: box fallback hoặc box YOLO
        # conf thấp mà top-1 là background thì loại ngay, không đoán bừa.
        if cls_best is not None and str(cls_best.get("code")).strip().lower() == "background":
            if fallback or yolo_code is None or yolo_conf < 0.60:
                return None
            cls_best = None
            cls_score = 0.0
            cls_margin = 0.0

        code = yolo_code
        bits: list[str] = []
        yolo_meta = resolve_yolo_label(yolo_code) if yolo_code else None

        if cls_best is not None and code is not None:
            override = False
            # Biển cấm ghép xích lô + xe lam (P.113) dễ bị YOLO nhận thành
            # P.104/P.105. Cho classifier P.113 ghi đè khi YOLO chỉ trung bình.
            p113_override = bool(
                code in ("P.104", "P.105")
                and yolo_conf < 0.80
                and str(cls_best.get("code")) == "P.113"
                and cls_score >= 0.45
                and cls_margin >= 0.08
            )
            r411_override = bool(
                code == "R.420"
                and str(cls_best.get("code")) == "R.411"
                and cls_score >= 0.55
                and cls_margin >= 0.08
            )
            yolo_is_warning = bool(
                yolo_meta is not None and yolo_meta["category"] == "warning"
            )
            trusted_yolo = bool(
                yolo_meta is not None
                and yolo_meta["category"] != "prohibitory"
                and yolo_conf >= 0.70
            )
            if yolo_is_warning:
                # Warning signs are easy to confuse (W.201a ↔ W.247,
                # W.245a ↔ W.247 …).  Only let QCVN257 override when the
                # warning verifier confirms it, or the classifier is
                # overwhelmingly certain.
                warning_probe = None
                if cls_best["code"] != code:
                    try:
                        warning_probe = self.warning_verifier.verify(crop)
                    except Exception:
                        warning_probe = None
                warning_confirmed = bool(
                    warning_probe is not None
                    and warning_probe.get("code") == cls_best["code"]
                )
                guarded = {"W.201a", "W.201b", "W.202a", "W.202b", "W.247"}
                if code in guarded and cls_best["code"] in guarded:
                    override = warning_confirmed
                else:
                    score_need = 0.90 if yolo_conf >= 0.70 else 0.82
                    margin_need = 0.40 if yolo_conf >= 0.70 else 0.25
                    override = warning_confirmed or (
                        cls_score >= score_need and cls_margin >= margin_need
                    )
            elif trusted_yolo:
                # A confident non-prohibitory YOLO class is usually right; only
                # a very strong QCVN257 result may override it.
                override = cls_score >= 0.85 and cls_margin >= 0.25
            elif cls_score >= 0.62 and cls_margin >= 0.12:
                override = True
            elif yolo_conf < 0.55 and cls_score >= 0.42 and cls_margin >= 0.10:
                override = True
            elif (
                yolo_meta is not None
                and yolo_meta["category"] == "prohibitory"
                and cls_score >= 0.55
                and cls_margin >= 0.15
            ):
                override = True
            if p113_override:
                override = True
            if r411_override:
                override = True
            if override and cls_best["code"] != code:
                code = cls_best["code"]
                bits.append("cls257")
        elif cls_best is not None and code is None:
            if cls_score >= 0.30 and cls_margin >= 0.03:
                code = cls_best["code"]
                bits.append("cls257")

        # Lớp giá trị rời rạc (P.127-20, P.115-10t, P.117-3.3m, R.306-60, …):
        # classifier được train trực tiếp theo từng mức số nên được quyền
        # quyết định trước bộ đọc số/OCR khi ảnh mờ.  Chỉ cần confidence vừa phải.
        value_from_classifier = False
        cls_value = VALUE_CLASSES.get(str(cls_best.get("code"))) if cls_best else None
        if cls_value is not None and cls_score >= 0.35 and cls_margin >= 0.03:
            if code != cls_best["code"]:
                code = cls_best["code"]
            if "cls257_value" not in bits:
                bits.append("cls257_value")
            value_from_classifier = True

        # Guard hình học: classifier đôi khi bỏ qua chữ "t"/tam giác và nhầm
        # P.115/P.117/P.118 thành P.127-*. Chỉ sửa *họ biển*, không đụng mức số
        # mà classifier đã học (nếu top-5 có lớp con đúng họ thì dùng lớp đó).
        if value_from_classifier and cls_value is not None:
            base_code = str(cls_value.get("base_code") or "")
            ref = None
            try:
                if base_code == "P.127":
                    ref = refine_number_sign(crop, code)
                elif base_code in ("P.115", "P.117", "P.118"):
                    ref = refine_number_sign(crop, base_code)
            except Exception:
                ref = None
            ref_code = str((ref or {}).get("code") or "")
            if ref_code and ref_code != base_code and ref_code in ("P.115", "P.117", "P.118"):
                best_sub = None
                for item in (cls_best.get("top") or []):
                    candidate = VALUE_CLASSES.get(str(item.get("code")))
                    if candidate and candidate.get("base_code") == ref_code:
                        best_sub = str(item["code"])
                        break
                if best_sub:
                    code = best_sub
                    cls_value = VALUE_CLASSES[best_sub]
                else:
                    code = ref_code
                    cls_value = None
                    value_from_classifier = False
                bits.append("value_family_guard")
            elif fallback and base_code in ("P.115", "P.117", "P.118") and not ref_code:
                # Fallback OpenCV crop không có dấu "t"/tam giác: classifier dễ
                # nhầm "60" thành "6t". Nếu top-5 có lớp tốc độ, ưu tiên lớp đó.
                best_speed = None
                for item in (cls_best.get("top") or []):
                    candidate = VALUE_CLASSES.get(str(item.get("code")))
                    if candidate and candidate.get("base_code") == "P.127":
                        best_speed = str(item["code"])
                        break
                if best_speed:
                    code = best_speed
                    cls_value = VALUE_CLASSES[best_speed]
                    bits.append("value_family_guard")

        # Railway-crossing triangles (W.210/W.211a/W.211b) are often labelled
        # as P.106a by the detector and as a round mandatory sign by QCVN257.
        # A cheap red-triangle check + warning verifier rescues them without
        # touching W.201a/W.247 decisions.
        if code is not None:
            pre_meta = resolve_yolo_label(code)
            if (
                pre_meta is not None
                and pre_meta["category"] != "warning"
                and self._red_triangle_closed(crop)
            ):
                try:
                    railway = self.warning_verifier.verify(crop)
                except Exception:
                    railway = None
                if railway is None:
                    ch, cw = crop.shape[:2]
                    for frac in (0.86, 0.82, 0.78):
                        mx, my = int((1.0 - frac) * cw / 2.0), int((1.0 - frac) * ch / 2.0)
                        inner = crop[my:ch - my, mx:cw - mx]
                        if inner.size < 16:
                            continue
                        try:
                            railway = self.warning_verifier.verify(inner)
                        except Exception:
                            railway = None
                        if railway is not None:
                            break
                if (
                    railway is not None
                    and railway["code"] in ("W.210", "W.211a", "W.211b")
                    and railway["score"] >= 0.34
                ):
                    code = railway["code"]
                    bits.append("warning_verifier")

        # All-prohibitory template matcher (P.110a/P.111a/P.112/P.115/P.117/P.118 …)
        matcher_res = None
        if not value_from_classifier:
            try:
                matcher_res = self.prohibitory_matcher.match(crop)
            except Exception:
                matcher_res = None
        if matcher_res is not None and matcher_res["best_score"] >= 0.56 and matcher_res["margin"] >= 0.015:
            current_meta = resolve_yolo_label(code) if code else None
            if code is None or (current_meta is not None and current_meta["category"] == "prohibitory"):
                baseline = float(matcher_res.get("scores", {}).get(code or "", 0.0))
                if code is None or matcher_res["best_score"] >= baseline + 0.06:
                    if matcher_res["best_code"] != code:
                        code = matcher_res["best_code"]
                        bits.append("matcher")

        if code is None:
            try:
                pv = self.prohibitory_verifier.verify(crop)
            except Exception:
                pv = None
            if pv:
                code = pv["code"]
                bits.append("prohibitory_verifier")

        # Numeric sign structure: P.127 vs P.115/P.117/P.118, plus light OCR.
        number_ref = None
        number_value = None
        geometry_confirmed = None
        if value_from_classifier and cls_value is not None:
            raw_value = str(cls_value.get("value_text") or "")
            number_value = {
                "text": raw_value,
                "value": raw_value.split()[0].replace(",", ".").rstrip("tm") if raw_value else "",
                "code": code,
                "suffix": "",
                "source": "classifier_value",
            }
            geometry_confirmed = code
        elif code and (
            code.startswith("P.127-")
            or code in HEIGHT_CODES
            or code.startswith("R.306")
            or code in VALUE_CLASSES
        ):
            try:
                number_ref = refine_number_sign(crop, code)
            except Exception:
                number_ref = None
            if number_ref and number_ref.get("code"):
                if number_ref["code"] != code or number_ref.get("confirmed"):
                    code = number_ref["code"]
                    bits.append("number_refiner")
                if number_ref.get("confirmed"):
                    geometry_confirmed = number_ref["code"]

        if not value_from_classifier and code and (
            code.startswith("P.127-")
            or code in HEIGHT_CODES
            or code.startswith("R.306")
            or code in VALUE_CLASSES
            or code.startswith("S.508")
        ):
            # OCR is a second opinion: only run it when geometry is not
            # confirmed, the sign is an auxiliary text plate, or a speed
            # prediction is uncertain.  This keeps normal speed signs fast.
            need_ocr = bool(
                code.startswith("S.508")
                or (code in HEIGHT_CODES and geometry_confirmed is None)
                or (
                    code.startswith("P.127-")
                    and (cls_score < 0.75 or yolo_conf < 0.60)
                )
            )
            if need_ocr:
                if self._ocr_calls >= self._ocr_max_calls:
                    need_ocr = False
                else:
                    self._ocr_calls += 1
            try:
                number_value = read_sign_value(crop, code, use_ocr=need_ocr)
            except Exception:
                number_value = None
            if number_value is None and not need_ocr:
                if self._ocr_calls < self._ocr_max_calls:
                    self._ocr_calls += 1
                    try:
                        number_value = read_sign_value(crop, code, use_ocr=True)
                    except Exception:
                        number_value = None

            if not code.startswith("S.508") and geometry_confirmed is None:
                suggested = str((number_value or {}).get("code") or "")
                raw_value = str((number_value or {}).get("value") or "").strip()
                ocr_suffix = str((number_value or {}).get("ocr_suffix") or "")
                if (
                    suggested
                    and suggested != code
                    and (suggested.startswith("P.127-") or suggested in HEIGHT_CODES)
                ):
                    code = suggested
                    source = str((number_value or {}).get("source") or "")
                    bits.append("ocr_value" if "ocr" in source else "number_refiner")
                elif code == "P.115" and ocr_suffix != "t" and raw_value.isdigit():
                    numeric = int(raw_value)
                    if numeric in SPEED_LIMIT_VALUES and numeric >= 40:
                        code = f"P.127-{numeric}"
                        bits.append("speed_value")

            # Rebuild the display text to match the final code.
            if number_value is not None:
                if code.startswith("P.127-"):
                    speed_value = str(
                        number_value.get("value") or code.split("-", 1)[1]
                    )
                    number_value["text"] = f"{speed_value} km/h"
                    number_value["value"] = speed_value
                    number_value["code"] = code
                    number_value["suffix"] = ""
                elif code in HEIGHT_CODES:
                    raw_value = str(number_value.get("value") or "")
                    if raw_value:
                        suffix = "t" if code in ("P.115", "P.116") else "m"
                        display = raw_value.replace(".", ",")
                        number_value["text"] = f"{display}{suffix}"
                        number_value["code"] = code
                        number_value["suffix"] = suffix

        # P.124c/d/e/f and P.124a/P.137 symbol variants
        if code in ("P.124c", "P.124d", "P.124e", "P.124f"):
            try:
                variant = distinguish_124_variants(crop, code)
            except Exception:
                variant = None
            if variant and variant != code:
                code = variant
                bits.append("sign_symbol_refiner")
        elif code in ("P.124a", "P.137"):
            try:
                variant = distinguish_uturn_split(crop)
            except Exception:
                variant = None
            if variant and variant != code:
                code = variant
                bits.append("sign_symbol_refiner")
        if code in ("P.124c", "P.124d"):
            try:
                variant = distinguish_123_124(crop, code)
            except Exception:
                variant = None
            if variant and variant != code:
                code = variant
                bits.append("sign_symbol_refiner")

        # Icon verifier for the P.104/P.110a/P.111a/P.112 family
        current_meta = resolve_yolo_label(code) if code else None
        need_icon = (
            code is None
            or (
                code in ICON_FAMILY_CODES
                and (cls_best is None or cls_score < 0.60 or yolo_conf < 0.55)
            )
            or (
                current_meta is not None
                and current_meta["category"] == "prohibitory"
                and (cls_best is None or cls_score < 0.55)
            )
        )
        if need_icon:
            try:
                icon = self.icon_verifier.verify(crop)
            except Exception:
                icon = None
            if icon and icon["code"] != code:
                code = icon["code"]
                bits.append("icon_verifier")

        # Warning verifier for the seven triangular QCVN templates
        current_meta = resolve_yolo_label(code) if code else None
        if code is None or (
            current_meta is not None
            and current_meta["category"] == "warning"
            and cls_score < 0.55
            and yolo_conf < 0.60
        ):
            try:
                warning = self.warning_verifier.verify(crop)
            except Exception:
                warning = None
            if warning and warning["code"] != code:
                code = warning["code"]
                bits.append("warning_verifier")

        # STOP octagon
        if code is None:
            try:
                stop = self.stop_verifier.verify(crop)
            except Exception:
                stop = None
            if stop:
                code = "R.122"
                bits.append("stop_verifier")

        if code is None:
            return None
        meta = resolve_yolo_label(code)
        if meta is None:
            return None

        # Tam giác vàng rỗng ruột: không đủ căn cứ gán bất kỳ biển cảnh báo nào.
        if meta.get("category") == "warning" and self._triangle_core_ink(crop) < 0.01:
            return None

        # Quy tắc màu cho biển cao tốc / tiêu phản quang: classifier đôi khi
        # nhầm bảng xanh lá thành biển tốc độ, hoặc sọc vàng-đen thành DP.135.
        hsv_gate = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        red_g, blue_g, yellow_g = self._hsv_masks(hsv_gate)
        total_g = float(crop.shape[0] * crop.shape[1])
        green_g = cv2.inRange(hsv_gate, np.array([35, 55, 35]), np.array([92, 255, 255]))
        green_ratio = float(np.count_nonzero(green_g)) / total_g
        blue_ratio = float(np.count_nonzero(blue_g)) / total_g
        white_g = cv2.inRange(hsv_gate, np.array([0, 0, 170]), np.array([180, 60, 255]))
        white_ratio = float(np.count_nonzero(white_g)) / total_g
        yellow_ratio = float(np.count_nonzero(yellow_g)) / total_g
        red_ratio = float(np.count_nonzero(red_g)) / total_g
        gray_g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        dark_ratio = float(np.count_nonzero(gray_g < 80)) / total_g
        aspect_g = crop.shape[1] / float(max(1, crop.shape[0]))
        if (
            code != "IE.465"
            and yellow_ratio >= 0.15
            and dark_ratio >= 0.15
            and red_ratio < 0.05
            and blue_ratio < 0.05
            and aspect_g < 0.95
        ):
            code = "IE.465"
            meta = resolve_yolo_label(code) or meta
            bits.append("stripe_rule")
        elif green_ratio >= 0.15 and aspect_g >= 0.90 and not str(code).startswith("IE."):
            best_ie = None
            best_ie_score = 0.0
            for item in (cls_best or {}).get("top", []):
                candidate = str(item.get("code", ""))
                if candidate.startswith("IE.") and float(item.get("score", 0.0)) > best_ie_score:
                    best_ie = candidate
                    best_ie_score = float(item.get("score", 0.0))
            if best_ie in ("IE.450", "IE.454") and best_ie_score >= 0.50:
                code = best_ie
            else:
                code = "IE.451"
            meta = resolve_yolo_label(code) or meta
            bits.append("green_guide_rule")
        # Quy tắc nền xanh dương có chữ trắng: I.452/I.463a/I.440 dễ bị classifier
        # nhầm với I.419a/I.444. Dùng top-5 + OCR "CẦU" để chọn đúng mã.
        if (
            blue_ratio >= 0.18
            and white_ratio >= 0.05
            and aspect_g >= 0.90
            and not str(code).startswith(("I.440", "I.452", "I.463a"))
        ):
            top_codes = [str(item.get("code")) for item in (cls_best or {}).get("top", [])]
            if any(candidate in top_codes for candidate in ("I.440", "I.452", "I.463a")):
                place_text = ""
                if self._ocr_calls < self._ocr_max_calls:
                    self._ocr_calls += 1
                    try:
                        _place = read_place_text(crop)
                    except Exception:
                        _place = None
                    if _place:
                        place_text = str(_place.get("text", ""))
                        number_value = {
                            "text": place_text, "value": "", "code": code,
                            "suffix": "", "source": "rapidocr_place",
                        }
                text_upper = place_text.upper()
                if "CẦU" in text_upper or "CAU" in text_upper:
                    code = "I.440"
                elif str((cls_best or {}).get("code")) == "I.463a" and cls_score >= 0.55:
                    code = "I.463a"
                else:
                    code = "I.452"
                meta = resolve_yolo_label(code) or meta
                bits.append("blue_guide_rule")


        # Reject physically impossible colour/geometry (sky classed as a red sign,
        # red square borders that are not a QCVN prohibitory circle, …)
        guide_rule_hit = any(
            bit in bits for bit in ("green_guide_rule", "stripe_rule", "blue_guide_rule")
        )
        if not guide_rule_hit and not str(code).startswith("S.") and code not in ("P.122", "R.122"):
            if self._color_is_hopeless(crop, meta):
                return None
        if (
            meta["category"] == "prohibitory"
            and code not in ("P.122", "R.122")
            and self._red_square_corners(crop)
        ):
            return None

        # OCR địa danh cho biển chỉ dẫn (IE.*, I.414*, I.440, S.509) — chỉ chạy
        # sau khi đã qua cổng màu/hình học, và trong hạn mức OCR mỗi frame.
        if code in PLACE_TEXT_CODES and self._ocr_calls < self._ocr_max_calls:
            self._ocr_calls += 1
            try:
                place = read_place_text(crop)
            except Exception:
                place = None
            if place and place.get("text"):
                number_value = {
                    "text": str(place["text"]),
                    "value": "",
                    "code": code,
                    "suffix": "",
                    "source": "rapidocr_place",
                }
                bits.append("ocr_place")

        if fallback:
            ch, cw = crop.shape[:2]
            crop_aspect = cw / float(max(1, ch))
            category = str(meta.get("category") or "")
            if category in ("prohibitory", "mandatory") and not (0.70 <= crop_aspect <= 1.40):
                return None
            matcher_ok = bool(
                matcher_res is not None
                and (
                    float(matcher_res.get("best_score", 0.0)) >= 0.50
                    or float(matcher_res.get("scores", {}).get(code, 0.0)) >= 0.50
                )
            )
            verifier_ok = any(
                bit in bits
                for bit in (
                    "icon_verifier", "warning_verifier", "stop_verifier", "prohibitory_verifier",
                    "green_guide_rule", "stripe_rule", "blue_guide_rule", "ocr_place",
                )
            )
            template_support = matcher_ok or verifier_ok
            only_cls_source = not template_support and not yolo_present
            if only_cls_source:
                # No YOLO box, no template matcher and no verifier: the box may
                # only survive if QCVN257 is overwhelmingly confident *and*
                # the strict colour/geometry gate above already passed.
                if cls_best is None or cls_score < 0.80 or cls_margin < 0.20:
                    return None
            else:
                need_score = 0.80 if yolo_present else 0.70
                need_margin = 0.20 if yolo_present else 0.15
                if template_support:
                    need_score = min(need_score, 0.68)
                    need_margin = min(need_margin, 0.12)
                strong = bool(
                    (cls_best is not None and cls_score >= need_score and cls_margin >= need_margin)
                    or (matcher_res is not None and matcher_res["best_score"] >= 0.66)
                    or verifier_ok
                )
                if not strong:
                    return None
            if cls_best is not None and cls_score < 0.40 and matcher_res is None:
                return None

        if ("cls257" in bits or "cls257_value" in bits) and cls_best is not None:
            confidence = 0.45 * yolo_conf + 0.55 * cls_score if yolo_conf > 0 else cls_score
        elif matcher_res is not None and "matcher" in bits:
            confidence = max(yolo_conf, float(matcher_res["best_score"]))
        elif bits:
            confidence = max(yolo_conf, cls_score, 0.60)
        else:
            confidence = yolo_conf
        confidence = float(min(0.99, max(0.0, confidence)))

        value = number_value if code and (
            code.startswith("P.127-")
            or code.startswith("R.306")
            or code in ("P.115", "P.116", "P.117", "P.118", "P.119")
            or code in VALUE_CLASSES
            or code in PLACE_TEXT_CODES
            or code.startswith("S.508")
        ) else None

        return {
            "code": code,
            "confidence": confidence,
            "cls_score": cls_score,
            "cls_margin": cls_margin,
            "matcher_score": float(matcher_res["best_score"]) if matcher_res else 0.0,
            "bits": bits,
            "top3": self._top3_entries(code, confidence, cls_best),
            "value": value,
            "yolo_label": yolo_label,
        }

    def _run_yolo_detections(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float,
        imgsz: int = 640,
        agnostic_nms: bool = True,
        classify_src: np.ndarray | None = None,
        enable_tiling: bool = False,
        enable_multiscale: bool = False,
        review_conf: float = 0.55,
    ) -> list[dict[str, Any]]:
        if self.yolo_model is None:
            return []
        h, w = bgr_img.shape[:2]
        # On small images, upscaling to 800/960 mostly amplifies JPEG noise and
        # makes the detector confuse similar triangular signs.  640 is the
        # model's native scale and is more stable for 680×454 street photos.
        if max(h, w) < 1000:
            imgsz = min(imgsz, 640)
        source = classify_src if classify_src is not None and classify_src.size else bgr_img
        proposals = self._predict_yolo_boxes(
            bgr_img, conf_thresh, iou_thresh, imgsz, agnostic_nms,
            frame_size=(w, h), tag="base",
        )

        if enable_multiscale:
            hi_imgsz = 960 if imgsz < 960 else (1280 if imgsz < 1280 else imgsz)
            if hi_imgsz > imgsz:
                self._add_uncovered_proposals(
                    proposals,
                    self._predict_yolo_boxes(
                        bgr_img, max(0.22, conf_thresh * 0.92), iou_thresh, hi_imgsz,
                        agnostic_nms, frame_size=(w, h), tag="multiscale",
                    ),
                    coverage_thresh=0.55,
                )

        if enable_tiling and max(h, w) >= 1000:
            tile_imgsz = min(800, max(640, imgsz))
            tile_conf = max(0.22, conf_thresh * 0.80)
            tile_props: list[dict[str, Any]] = []
            for x0, y0, x1, y1 in self._tile_windows(w, h, grid=2, overlap=0.18):
                tile = bgr_img[y0:y1, x0:x1]
                if tile.size == 0 or min(tile.shape[:2]) < 160:
                    continue
                tile_props.extend(self._predict_yolo_boxes(
                    tile, tile_conf, iou_thresh, tile_imgsz, agnostic_nms,
                    offset=(x0, y0), frame_size=(w, h), tag="tile",
                ))
            self._add_uncovered_proposals(proposals, tile_props, coverage_thresh=0.45)

        proposals = self._dedup_proposals(proposals, iou_thresh=0.45)[:32]
        out: list[dict[str, Any]] = []
        for prop in proposals:
            x1, y1, x2, y2 = prop["bbox"]
            crop = self._crop_from_source(source, prop["bbox"], (h, w), pad_ratio=0.08)
            if crop is None or min(crop.shape[:2]) < 16:
                continue
            if not self._crop_has_sign_structure(crop):
                continue
            label_meta = resolve_yolo_label(prop["label"])
            yolo_code = label_meta["code"] if label_meta else None
            analysis = self._analyze_crop(
                crop, yolo_code=yolo_code, yolo_conf=prop["conf"],
                yolo_label=prop["label"],
            )
            if analysis is None:
                continue
            extras = {
                "verified": analysis["confidence"] >= 0.55,
                "needs_review": analysis["confidence"] < review_conf,
                "value_text": (analysis["value"] or {}).get("text", ""),
                "value": (analysis["value"] or {}).get("value", ""),
                "value_confidence": (analysis["value"] or {}).get("confidence"),
                "detection_reason": ",".join(analysis["bits"]),
                "classifier_score": round(float(analysis["cls_score"]), 3),
                "matcher_score": round(float(analysis["matcher_score"]), 3),
            }
            source_engine = "YOLO+QCVN257" if analysis["bits"] else "YOLO"
            det = self._make_detection(
                analysis["code"], analysis["confidence"], prop["bbox"], (h, w),
                prop["cls_id"], source_engine, roi_bgr=crop,
                top3=analysis["top3"], extras=extras,
            )
            if det is not None:
                out.append(det)
        return out

    def _fallback_boxes(
        self,
        detect_img: np.ndarray,
        masks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> list[list[int]]:
        h, w = detect_img.shape[:2]
        min_side = max(20, int(min(h, w) * 0.028))
        max_side = int(min(h, w) * 0.92)
        raw: list[tuple[int, int, int, int, float]] = []
        source_masks = list(masks)
        # White/light auxiliary plates (S.508a/b time plates, I.449 name
        # plates, …) have S≈0 and are invisible to the RGB colour masks.
        hsv = cv2.cvtColor(detect_img, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 55, 255]))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        source_masks.append(white)
        for mask in source_masks:
            if mask is None or mask.size == 0:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < float(min_side * min_side * 0.35):
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < min_side or bh < min_side or bw > max_side or bh > max_side:
                    continue
                aspect = bw / float(max(1, bh))
                if not (0.50 <= aspect <= 2.0):
                    continue
                hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                solidity = area / max(1.0, hull_area)
                if solidity < 0.55:
                    continue
                raw.append((x, y, x + bw, y + bh, area * solidity))
        boxes = self._nms_boxes(raw, iou_thresh=0.40)

        # One full-image segmentation proposal helps close-up signs whose
        # contour touches the frame border (e.g. I.408 filling the image).
        try:
            geo = locate_sign(detect_img)
        except Exception:
            geo = None
        if geo and geo.get("bbox"):
            gx, gy, gw, gh = [int(v) for v in geo["bbox"]]
            if gw >= min_side and gh >= min_side:
                box = [max(0, gx), max(0, gy), min(w, gx + gw), min(h, gy + gh)]
                if box[2] > box[0] and box[3] > box[1]:
                    boxes.append(box)
        return boxes[:14]

    @staticmethod
    def _near_yolo_sign(
        box: list[int] | tuple[int, ...],
        yolo_boxes: list[list[int] | tuple[int, ...]],
        img_shape: tuple[int, int],
    ) -> bool:
        """True when a fallback proposal is beside/above/below a YOLO sign."""
        bx1, by1, bx2, by2 = box
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        for ybox in yolo_boxes:
            yx1, yy1, yx2, yy2 = [int(v) for v in ybox]
            yw, yh = max(1, yx2 - yx1), max(1, yy2 - yy1)
            ycx, ycy = (yx1 + yx2) / 2.0, (yy1 + yy2) / 2.0
            ix1, iy1 = max(bx1, yx1), max(by1, yy1)
            ix2, iy2 = min(bx2, yx2), min(by2, yy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1.0, min(bw * bh, yw * yh)) > 0.20:
                return True
            # Same horizontal row (e.g. P.110a beside P.104 on a gantry).
            if abs(bcy - ycy) <= 0.75 * max(bh, yh):
                x_gap = max(0, max(bx1, yx1) - min(bx2, yx2))
                if x_gap <= 1.25 * max(bw, yw):
                    return True
            # Directly above/below with horizontal overlap (e.g. S.508b
            # time plate under P.115).
            inter_x = max(0, min(bx2, yx2) - max(bx1, yx1))
            if inter_x >= 0.30 * min(bw, yw):
                y_gap = max(0, max(by1, yy1) - min(by2, yy2))
                if y_gap <= 1.25 * max(bh, yh):
                    return True
        return False

    def _run_fallback_detections(
        self,
        detect_img: np.ndarray,
        masks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        classify_src: np.ndarray,
        existing_detections: list[dict[str, Any]],
        review_conf: float = 0.55,
        restrict_to_yolo_context: bool = False,
    ) -> list[dict[str, Any]]:
        h, w = detect_img.shape[:2]
        yolo_boxes = [det.get("bbox_px") for det in existing_detections if det.get("bbox_px")]
        restrict_context = bool(restrict_to_yolo_context and yolo_boxes)
        out: list[dict[str, Any]] = []
        for box in self._fallback_boxes(detect_img, masks):
            if restrict_context and not self._near_yolo_sign(box, yolo_boxes, (h, w)):
                continue
            b_area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            overlaps = False
            for det in existing_detections + out:
                obox = det["bbox_px"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if (
                    self._iou_xyxy(box, obox) > 0.30
                    or inter / max(1.0, min(b_area, o_area)) > 0.55
                ):
                    overlaps = True
                    break
            if overlaps:
                continue
            crop = self._crop_from_source(classify_src, box, (h, w), pad_ratio=0.10)
            if crop is None or min(crop.shape[:2]) < 18:
                continue
            if not self._crop_has_sign_structure(crop):
                continue
            analysis = self._analyze_crop(
                crop, yolo_code=None, yolo_conf=0.0, fallback=True,
                yolo_present=bool(existing_detections),
            )
            if analysis is None:
                continue
            extras = {
                "verified": analysis["confidence"] >= 0.55,
                "needs_review": analysis["confidence"] < review_conf,
                "value_text": (analysis["value"] or {}).get("text", ""),
                "value": (analysis["value"] or {}).get("value", ""),
                "value_confidence": (analysis["value"] or {}).get("confidence"),
                "detection_reason": ",".join(analysis["bits"]),
                "classifier_score": round(float(analysis["cls_score"]), 3),
                "matcher_score": round(float(analysis["matcher_score"]), 3),
            }
            det = self._make_detection(
                analysis["code"], analysis["confidence"], box, (h, w),
                None, "QCVN fallback", roi_bgr=crop,
                top3=analysis["top3"], extras=extras,
            )
            if det is not None:
                out.append(det)
            if len(out) >= 8:
                break
        return out

    @staticmethod
    def _merge_detections(detections: list[dict[str, Any]], iou_thresh: float = 0.55) -> list[dict[str, Any]]:
        ordered = sorted(
            detections,
            key=lambda d: (bool(d.get("verified", True)), float(d.get("confidence", 0.0))),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for det in ordered:
            box = det.get("bbox_px")
            if not box or len(box) != 4:
                continue
            area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            duplicate = False
            for other in kept:
                obox = other["bbox_px"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if TrafficSignVisionEngine._iou_xyxy(box, obox) > iou_thresh:
                    duplicate = True
                    break
                if inter / max(1.0, min(area, o_area)) > 0.82:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(det)
        kept.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        return kept

    @staticmethod
    def _detect_sign_board(detections: list[dict[str, Any]], image: np.ndarray) -> dict[str, Any] | None:
        """Detects a regular 2-D grid of sign icons on an information board.

        Only returns a board when the gaps between icons have a continuous,
        light or solid-blue background.  A grid pasted over dark tree foliage
        is deliberately rejected.
        """
        if image is None or image.size == 0 or len(detections) < 4:
            return None
        h, w = image.shape[:2]
        boxes: list[tuple[float, float, float, float]] = []
        for det in detections:
            box = det.get("bbox_px")
            if not box or len(box) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append((x1, y1, x2, y2))
        if len(boxes) < 4:
            return None

        widths = sorted(b[2] - b[0] for b in boxes)
        heights = sorted(b[3] - b[1] for b in boxes)
        mw = widths[len(widths) // 2]
        mh = heights[len(heights) // 2]
        if mw < 8 or mh < 8:
            return None
        boxes = [
            b for b in boxes
            if 0.55 * mw <= (b[2] - b[0]) <= 1.8 * mw
            and 0.55 * mh <= (b[3] - b[1]) <= 1.8 * mh
        ]
        if len(boxes) < 4:
            return None

        rows: list[dict[str, Any]] = []
        for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0):
            cy = (box[1] + box[3]) / 2.0
            for row in rows:
                if abs(cy - row["cy"]) <= 0.55 * mh:
                    row["boxes"].append(box)
                    row["cy"] = sum((b[1] + b[3]) / 2.0 for b in row["boxes"]) / len(row["boxes"])
                    break
            else:
                rows.append({"cy": cy, "boxes": [box]})
        if len(rows) < 2 or any(len(row["boxes"]) < 2 for row in rows):
            return None

        col_centers: list[float] = []
        for box in sorted(boxes, key=lambda b: (b[0] + b[2]) / 2.0):
            cx = (box[0] + box[2]) / 2.0
            if not col_centers or all(abs(cx - c) > 0.55 * mw for c in col_centers):
                col_centers.append(cx)
        if len(col_centers) < 2:
            return None

        bx1 = int(max(0, min(b[0] for b in boxes)))
        by1 = int(max(0, min(b[1] for b in boxes)))
        bx2 = int(min(w, max(b[2] for b in boxes)))
        by2 = int(min(h, max(b[3] for b in boxes)))
        if bx2 <= bx1 or by2 <= by1:
            return None
        board_area = float((bx2 - bx1) * (by2 - by1))
        if board_area / float(w * h) > 0.80:
            return None

        mask = np.full((by2 - by1, bx2 - bx1), 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                mask,
                (int(x1) - bx1 - 2, int(y1) - by1 - 2),
                (int(x2) - bx1 + 2, int(y2) - by1 + 2),
                0, -1,
            )
        if np.count_nonzero(mask) < 80:
            return None
        region = image[by1:by2, bx1:bx2]
        bg_pixels = region[mask > 0]
        if bg_pixels.size == 0:
            return None
        gray = cv2.cvtColor(bg_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).ravel()
        hsv = cv2.cvtColor(bg_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        mean_v = float(np.mean(gray))
        std_v = float(np.std(gray))
        sat = float(np.mean(hsv[:, 1]))
        blue_ratio = float(np.count_nonzero((hsv[:, 0] >= 96) & (hsv[:, 0] <= 134))) / float(len(hsv))
        light_board = mean_v >= 120.0 and sat <= 110.0
        solid_board = std_v < 60.0 and mean_v >= 55.0 and (sat <= 90.0 or blue_ratio >= 0.50)
        if not (light_board or solid_board):
            return None

        return {
            "bbox_px": [bx1, by1, bx2, by2],
            "count": len(boxes),
            "rows": len(rows),
            "cols": len(col_centers),
        }

    @staticmethod
    def _contour_metrics(mask: np.ndarray) -> dict[str, Any] | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 40.0:
            return None
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 8 or bh < 8:
            return None
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 1e-3 else 0.0
        extent = area / max(1.0, float(bw * bh))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / max(1.0, hull_area)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        return {
            "contour": contour,
            "area": area,
            "bbox": (x, y, bw, bh),
            "circularity": circularity,
            "extent": extent,
            "solidity": solidity,
            "vertices": len(approx),
        }

    @staticmethod
    def _red_ring_closed(roi_bgr: np.ndarray, allow_colored_center: bool = False) -> bool:
        """True when the red border is a closed ring/disc around a non-red core."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        if metrics["extent"] < 0.55 or metrics["circularity"] < 0.45:
            return False
        if metrics["solidity"] < 0.72:
            return False
        if allow_colored_center:
            # P.130/P.131a… have a blue centre crossed by red lines.
            return True
        x, y, bw, bh = metrics["bbox"]
        cx1, cx2 = x + int(0.30 * bw), x + int(0.70 * bw)
        cy1, cy2 = y + int(0.30 * bh), y + int(0.70 * bh)
        center = red[cy1:cy2, cx1:cx2]
        if center.size == 0:
            return False
        center_red = float(np.count_nonzero(center)) / float(center.size)
        # A solid red blob (tail-light, billboard) has a red centre.  A QCVN
        # prohibitory sign has a white/blue core inside the red ring.
        return center_red < 0.55

    @staticmethod
    def _red_triangle_closed(roi_bgr: np.ndarray) -> bool:
        """True when the red border forms a closed triangle (warning sign)."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        if not (3 <= metrics["vertices"] <= 5):
            return False
        if not (0.30 <= metrics["extent"] <= 0.80):
            return False
        if metrics["solidity"] < 0.78:
            return False
        # A closed triangle border is hollow: its centre is yellow/black, not
        # a solid red blob (red helmet, red jacket, tail-light).
        x, y, bw, bh = metrics["bbox"]
        cx1, cx2 = x + int(0.30 * bw), x + int(0.70 * bw)
        cy1, cy2 = y + int(0.30 * bh), y + int(0.70 * bh)
        center = red[cy1:cy2, cx1:cx2]
        if center.size == 0:
            return False
        if float(np.count_nonzero(center)) / float(center.size) >= 0.55:
            return False
        # A closed triangle border is not a nearly perfect disc.
        return metrics["circularity"] < 0.82

    @staticmethod
    def _triangle_core_ink(roi_bgr: np.ndarray) -> float:
        """Tỉ lệ pixel tối trong lõi tam giác vàng; ~0 nếu tam giác rỗng ruột."""
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return 0.0
        x, y, bw, bh = metrics["bbox"]
        cx1, cx2 = x + int(0.30 * bw), x + int(0.70 * bw)
        cy1, cy2 = y + int(0.32 * bh), y + int(0.80 * bh)
        inner = hsv[cy1:cy2, cx1:cx2]
        if inner.size == 0:
            return 0.0
        yellow_core = yellow[cy1:cy2, cx1:cx2]
        yellow_ratio = float(np.count_nonzero(yellow_core)) / float(yellow_core.size)
        if yellow_ratio < 0.12:
            return 0.0
        dark = ((inner[:, :, 2] < 95) & (inner[:, :, 1] < 175)).astype(np.uint8)
        return float(np.count_nonzero(dark)) / float(dark.size)

    @staticmethod
    def _blue_disc_closed(roi_bgr: np.ndarray) -> bool:
        """True when the crop is dominated by a blue circular mandatory sign."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        _red, blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(blue)
        if metrics is None:
            return False
        _x, _y, bw, bh = metrics["bbox"]
        aspect = bw / float(max(1, bh))
        return (
            metrics["extent"] >= 0.55
            and metrics["circularity"] >= 0.82
            and metrics["solidity"] >= 0.75
            and 0.72 <= aspect <= 1.38
        )

    @staticmethod
    def _blue_sign_compact(roi_bgr: np.ndarray) -> bool:
        """True for a compact blue mandatory sign (circle or square/arrow)."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        _red, blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        total = float(blue.shape[0] * blue.shape[1])
        ys, xs = np.where(blue > 0)
        if len(xs) < 0.18 * total:
            return False
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        if bw < 12 or bh < 12:
            return False
        bbox_ratio = float(bw * bh) / total
        aspect = bw / float(max(1, bh))
        return bbox_ratio >= 0.35 and 0.55 <= aspect <= 1.80

    @staticmethod
    def _blue_rect_closed(roi_bgr: np.ndarray) -> bool:
        """True when the crop contains a solid blue rectangular information sign."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        _red, blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(blue)
        if metrics is None:
            return False
        _x, _y, bw, bh = metrics["bbox"]
        aspect = bw / float(max(1, bh))
        return (
            metrics["extent"] >= 0.50
            and metrics["solidity"] >= 0.70
            and metrics["vertices"] <= 8
            and 0.50 <= aspect <= 2.00
        )

    @staticmethod
    def _green_rect_closed(roi_bgr: np.ndarray) -> bool:
        """True when the crop contains a solid green expressway information sign."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([35, 55, 35]), np.array([92, 255, 255]))
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(green)
        if metrics is None:
            return False
        _x, _y, bw, bh = metrics["bbox"]
        aspect = bw / float(max(1, bh))
        return (
            metrics["extent"] >= 0.45
            and metrics["solidity"] >= 0.65
            and metrics["vertices"] <= 8
            and 0.40 <= aspect <= 3.20
        )

    @staticmethod
    def _white_plate_closed(roi_bgr: np.ndarray) -> bool:
        """True for a white/light auxiliary plate with dark digits/text."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(white)
        if metrics is None:
            return False
        _x, _y, bw, bh = metrics["bbox"]
        aspect = bw / float(max(1, bh))
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        dark_ratio = float(np.count_nonzero(gray < 110)) / float(gray.size or 1)
        return (
            metrics["extent"] >= 0.45
            and metrics["solidity"] >= 0.65
            and metrics["vertices"] <= 8
            and 0.45 <= aspect <= 2.20
            and dark_ratio >= 0.008
        )

    @staticmethod
    def _color_gate_single(roi_bgr: np.ndarray, meta: dict[str, Any]) -> bool:
        """Strict QCVN colour/geometry gate for one crop."""
        if roi_bgr is None or roi_bgr.size == 0:
            return True
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, blue, yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        total = float(hsv.shape[0] * hsv.shape[1])
        red_ratio = float(np.count_nonzero(red)) / total
        blue_ratio = float(np.count_nonzero(blue)) / total
        yellow_ratio = float(np.count_nonzero(yellow)) / total
        category = str(meta.get("category") or "")
        code = str(meta.get("code") or "")
        if code in ("P.122", "R.122"):
            red_disc = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            metrics = TrafficSignVisionEngine._contour_metrics(red_disc)
            if metrics is None or metrics["circularity"] < 0.55 or metrics["extent"] < 0.55:
                return True
            white_ratio = float(np.count_nonzero(
                cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 60, 255]))
            )) / total
            return white_ratio < 0.02
        if category == "prohibitory":
            if code.startswith("DP."):
                # "Hết ..." signs are white with a black diagonal stripe.
                return False
            if red_ratio < 0.08:
                return True
            if code in ("P.101", "P.102", "P.122", "R.122"):
                red_disc = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                metrics = TrafficSignVisionEngine._contour_metrics(red_disc)
                if (
                    metrics is None
                    or metrics["circularity"] < 0.55
                    or metrics["extent"] < 0.55
                ):
                    return True
                white_ratio = float(np.count_nonzero(
                    cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 60, 255]))
                )) / total
                # No-entry / STOP signs have a white bar or white letters.
                return white_ratio < 0.02
            if code in ("P.130", "P.131a", "P.131b", "P.131c"):
                if blue_ratio < 0.05:
                    return True
                return not TrafficSignVisionEngine._red_ring_closed(
                    roi_bgr, allow_colored_center=True
                )
            return not TrafficSignVisionEngine._red_ring_closed(roi_bgr)
        if category == "warning":
            if yellow_ratio < 0.15 or red_ratio < 0.02:
                return True
            return not TrafficSignVisionEngine._red_triangle_closed(roi_bgr)
        if code.startswith("IE."):
            if code == "IE.465":
                gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
                dark_ratio = float(np.count_nonzero(gray < 80)) / total
                return not (yellow_ratio >= 0.08 and dark_ratio >= 0.08)
            green = cv2.inRange(hsv, np.array([35, 55, 35]), np.array([92, 255, 255]))
            green_ratio = float(np.count_nonzero(green)) / total
            white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
            white_ratio = float(np.count_nonzero(white)) / total
            if green_ratio < 0.15 or white_ratio < 0.03:
                return True
            return not TrafficSignVisionEngine._green_rect_closed(roi_bgr)
        if category == "mandatory":
            if blue_ratio < 0.18:
                return True
            return not TrafficSignVisionEngine._blue_sign_compact(roi_bgr)
        if code.startswith("S."):
            white_ratio = float(np.count_nonzero(
                cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
            )) / total
            if white_ratio < 0.12:
                return True
            return not TrafficSignVisionEngine._white_plate_closed(roi_bgr)
        if blue_ratio < 0.15:
            return True
        return not TrafficSignVisionEngine._blue_rect_closed(roi_bgr)

    @staticmethod
    def _color_is_hopeless(roi_bgr: np.ndarray, meta: dict[str, Any]) -> bool:
        """Strict gate, retrying a tighter centre crop for small/distant signs."""
        if roi_bgr is None or roi_bgr.size == 0:
            return True
        if TrafficSignVisionEngine._color_gate_single(roi_bgr, meta):
            h, w = roi_bgr.shape[:2]
            for frac in (0.86, 0.82, 0.78):
                mx, my = int((1.0 - frac) * w / 2.0), int((1.0 - frac) * h / 2.0)
                inner = roi_bgr[my:h - my, mx:w - mx]
                if inner.size and not TrafficSignVisionEngine._color_gate_single(inner, meta):
                    return False
            return True
        return False

    @staticmethod
    def _red_square_corners(roi_bgr: np.ndarray) -> bool:
        """True when the red border forms a square/rectangle (not a QCVN circle)."""
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, _yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 20 or bh < 20:
            return False
        if area / max(1.0, float(bw * bh)) < 0.82:
            return False
        perimeter = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        return len(approx) == 4

    @staticmethod
    def _hsv_masks(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        red1 = cv2.inRange(hsv, np.array([0, 75, 50]), np.array([11, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([166, 75, 50]), np.array([180, 255, 255]))
        red = cv2.bitwise_or(red1, red2)
        blue = cv2.inRange(hsv, np.array([96, 80, 45]), np.array([134, 255, 255]))
        yellow = cv2.inRange(hsv, np.array([15, 85, 65]), np.array([35, 255, 255]))
        return red, blue, yellow

    @classmethod
    def _hsv_signature(cls, hsv: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        red, blue, yellow = cls._hsv_masks(hsv)
        white = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([180, 58, 255]))
        dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 75]))
        if mask is not None and np.count_nonzero(mask) > 20:
            active = mask > 0
            denom = float(np.count_nonzero(active))
            vals = [
                np.count_nonzero(red[active]) / denom,
                np.count_nonzero(blue[active]) / denom,
                np.count_nonzero(yellow[active]) / denom,
                np.count_nonzero(white[active]) / denom,
                np.count_nonzero(dark[active]) / denom,
            ]
        else:
            denom = float(hsv.shape[0] * hsv.shape[1])
            vals = [
                np.count_nonzero(red) / denom,
                np.count_nonzero(blue) / denom,
                np.count_nonzero(yellow) / denom,
                np.count_nonzero(white) / denom,
                np.count_nonzero(dark) / denom,
            ]
        return np.array(vals, dtype=np.float32)

    @staticmethod
    def _apply_degradation(
        bgr: np.ndarray,
        noise_sigma: float,
        blur_kernel: int,
        brightness_shift: float,
        rotate_deg: float,
    ) -> tuple[np.ndarray, list[str]]:
        out = bgr.copy()
        applied: list[str] = []

        if abs(rotate_deg) >= 0.5:
            h, w = out.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotate_deg, 1.0)
            out = cv2.warpAffine(
                out,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
            applied.append(f"Xoay {rotate_deg:+.1f}°")

        if abs(brightness_shift) >= 1.0:
            out = np.clip(out.astype(np.float32) + brightness_shift, 0, 255).astype(np.uint8)
            applied.append(f"Độ sáng {brightness_shift:+.0f}")

        if blur_kernel > 1:
            k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
            out = cv2.GaussianBlur(out, (k, k), 0)
            applied.append(f"Mờ Gaussian {k}×{k}")

        if noise_sigma >= 0.5:
            rng = np.random.default_rng(42)
            noise = rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            applied.append(f"Nhiễu Gaussian σ={noise_sigma:.1f}")

        return out, applied

    @staticmethod
    def _nms_boxes(
        boxes: list[tuple[int, int, int, int, float]],
        iou_thresh: float = 0.35,
    ) -> list[tuple[int, int, int, int]]:
        if not boxes:
            return []
        ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2, _ in ordered:
            area_a = max(1, (x2 - x1) * (y2 - y1))
            discard = False
            for kx1, ky1, kx2, ky2 in kept:
                ix1, iy1 = max(x1, kx1), max(y1, ky1)
                ix2, iy2 = min(x2, kx2), min(y2, ky2)
                iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
                inter = iw * ih
                area_b = max(1, (kx2 - kx1) * (ky2 - ky1))
                union = area_a + area_b - inter
                if inter / max(1, min(area_a, area_b)) > 0.72 or inter / max(1, union) > iou_thresh:
                    discard = True
                    break
            if not discard:
                kept.append((x1, y1, x2, y2))
        return kept

    def _classify_roi(self, roi_bgr: np.ndarray, roi_union_mask: np.ndarray) -> dict[str, Any]:
        """
        Strict calibrated classical QCVN ROI classifier.
        Uses true non-negative NCC (clamped at 0 instead of shifting [-1,1]->[0,1])
        so uncorrelated background clutter never passes acceptance gates.
        """
        sz = 64
        roi_resized = cv2.resize(roi_bgr, (sz, sz), interpolation=cv2.INTER_AREA)
        mask_resized = cv2.resize(roi_union_mask, (sz, sz), interpolation=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected_geom = "circle"
        circularity = 0.0
        vertices = 0
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            peri = float(cv2.arcLength(cnt, True))
            if peri > 1e-3:
                circularity = 4.0 * math.pi * area / (peri * peri)
                approx = cv2.approxPolyDP(cnt, 0.042 * peri, True)
                vertices = len(approx)
                _, _, bw, bh = cv2.boundingRect(cnt)
                extent = area / max(1.0, float(bw * bh))
                if vertices == 3 or (extent < 0.62 and circularity < 0.72):
                    detected_geom = "triangle"
                elif vertices == 4 and extent > 0.80 and circularity < 0.84:
                    detected_geom = "square"
                elif 7 <= vertices <= 9 and 0.78 <= circularity <= 0.90:
                    detected_geom = "octagon"
                else:
                    detected_geom = "circle"

        roi_masked = roi_resized.copy()
        filled_silhouette = mask_resized
        if np.count_nonzero(mask_resized) > 64 and contours:
            filled_silhouette = np.zeros_like(mask_resized)
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            cv2.fillConvexPoly(filled_silhouette, hull, 255)
            roi_masked[filled_silhouette == 0] = (128, 128, 128)

        roi_hsv = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2HSV)
        roi_color_vec = self._hsv_signature(roi_hsv, filled_silhouette)

        roi_gray = cv2.cvtColor(roi_masked, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
        roi_grad = cv2.magnitude(gx, gy)
        roi_core = roi_gray[16:48, 16:48]
        _, roi_ink = cv2.threshold(roi_core, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        scored: list[tuple[float, str, float, float, float, float]] = []
        # Measure max per-channel color std inside the sign core (handles red-on-blue signs like P.130/P.131a)
        core_bgr = roi_masked[16:48, 16:48]
        core_std = float(np.max(np.std(core_bgr.astype(np.float32), axis=(0, 1))))
        for code, tpl in self.templates.items():
            # 1. Chromatic signature agreement
            color_dist = float(np.linalg.norm(roi_color_vec - tpl["color_vec"]))
            color_score = max(0.0, 1.0 - color_dist * 1.25)

            # 2. True non-negative Sobel gradient NCC
            grad_corr = float(cv2.matchTemplate(roi_grad, tpl["grad"], cv2.TM_CCOEFF_NORMED)[0, 0])
            edge_score = max(0.0, grad_corr)

            # 3. True non-negative masked BGR + inner core NCC + Otsu ink IoU
            bgr_corr = float(cv2.matchTemplate(roi_masked, tpl["bgr"], cv2.TM_CCOEFF_NORMED)[0, 0])
            core_corr = float(cv2.matchTemplate(roi_core, tpl["core"], cv2.TM_CCOEFF_NORMED)[0, 0])
            bgr_pos = max(0.0, bgr_corr)
            core_pos = max(0.0, core_corr)

            tpl_ink = tpl["ink"]
            ink_inter = float(np.count_nonzero((roi_ink > 0) & (tpl_ink > 0)))
            ink_union = float(np.count_nonzero((roi_ink > 0) | (tpl_ink > 0)))
            ink_iou = ink_inter / ink_union if ink_union > 16 else 0.0

            appearance_score = 0.42 * bgr_pos + 0.35 * core_pos + 0.23 * ink_iou

            # 4. Geometry agreement
            expected_geom = tpl["meta"]["geometry"]
            if expected_geom == detected_geom:
                geom_score = 1.0
            elif {expected_geom, detected_geom} == {"circle", "octagon"}:
                geom_score = 0.85
            else:
                geom_score = 0.25

            total = (
                0.46 * appearance_score
                + 0.24 * edge_score
                + 0.20 * color_score
                + 0.10 * geom_score
            )
            scored.append((total, code, bgr_pos, core_pos, color_score, edge_score))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_total, best_code, best_bgr_pos, best_core_pos, best_color, best_edge = scored[0]

        # Honest calibrated confidence (no artificial 52% floor)
        confidence = float(min(0.99, max(0.0, best_total)))

        raw_vals = np.array([s[0] for s in scored[:5]], dtype=np.float64)
        exp_vals = np.exp((raw_vals - np.max(raw_vals)) * 12.0)
        probs = exp_vals / np.sum(exp_vals)

        top3 = []
        for idx in range(min(3, len(scored))):
            c_code = scored[idx][1]
            c_meta = SIGN_BY_CODE[c_code]
            p_val = confidence if idx == 0 else float((1.0 - confidence) * probs[idx])
            top3.append({
                "code": c_code,
                "name_vi": c_meta["name_vi"],
                "score": round(p_val, 3),
            })

        return {
            "code": best_code,
            "meta": SIGN_BY_CODE[best_code],
            "confidence": round(confidence, 3),
            "raw_similarity": round(float(best_total), 3),
            "bgr_corr": round(float(best_bgr_pos), 3),
            "core_corr": round(float(best_core_pos), 3),
            "core_std": round(float(core_std), 2),
            "color_score": round(float(best_color), 3),
            "edge_score": round(float(best_edge), 3),
            "detected_geometry": detected_geom,
            "circularity": round(circularity, 3),
            "vertices": vertices,
            "top3": top3,
        }

    def _run_opencv_detections(
        self,
        stage2_img: np.ndarray,
        m_red: np.ndarray,
        m_blue: np.ndarray,
        m_yellow: np.ndarray,
        union_closed: np.ndarray,
        existing_detections: list[dict[str, Any]],
        strict_fallback: bool = False,
    ) -> list[dict[str, Any]]:
        h, w = stage2_img.shape[:2]
        min_side = max(26, int(min(h, w) * 0.045))
        max_side = int(min(h, w) * 0.65)

        raw_candidates: list[tuple[int, int, int, int, float]] = []
        for source_mask in (m_red, m_blue, m_yellow, union_closed):
            contours, _ = cv2.findContours(source_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < float(min_side * min_side * 0.40):
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < min_side or bh < min_side or bw > max_side or bh > max_side:
                    continue
                aspect = bw / float(bh)
                if not (0.65 <= aspect <= 1.48):
                    continue
                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity = area / max(1.0, hull_area)
                if solidity < 0.62:
                    continue
                raw_candidates.append((x, y, x + bw, y + bh, area * solidity))

        merged_boxes = self._nms_boxes(raw_candidates, iou_thresh=0.35)

        # Strict acceptance gates to eliminate background false positives (including solid colored disks/signs)
        min_total = 0.70 if strict_fallback else 0.56
        min_bgr_corr = 0.60 if strict_fallback else 0.42
        min_core_corr = 0.50 if strict_fallback else 0.32
        min_color = 0.55 if strict_fallback else 0.40
        min_core_std = 12.0 if strict_fallback else 10.0

        out: list[dict[str, Any]] = []
        for x1, y1, x2, y2 in merged_boxes[:8]:
            box_area = max(1.0, float((x2 - x1) * (y2 - y1)))
            if strict_fallback and box_area / float(w * h) > 0.35:
                continue
            overlapped = False
            contained = 0
            for ydet in existing_detections:
                yx1, yy1, yx2, yy2 = ydet["bbox_px"]
                ix1, iy1 = max(x1, yx1), max(y1, yy1)
                ix2, iy2 = min(x2, yx2), min(y2, yy2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = max(1, (x2 - x1) * (y2 - y1) + (yx2 - yx1) * (yy2 - yy1) - inter)
                y_area = max(1.0, float((yx2 - yx1) * (yy2 - yy1)))
                coverage = inter / max(1.0, min(box_area, y_area))
                if strict_fallback and coverage > 0.55:
                    overlapped = True
                    break
                if inter / union > 0.25:
                    overlapped = True
                    break
                cx, cy = (yx1 + yx2) / 2.0, (yy1 + yy2) / 2.0
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    contained += 1
            if strict_fallback and contained >= 2:
                overlapped = True
            if overlapped:
                continue

            rx1, ry1, rx2, ry2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            roi_bgr = stage2_img[ry1:ry2, rx1:rx2]
            roi_mask = union_closed[ry1:ry2, rx1:rx2]
            if roi_bgr.size == 0:
                continue

            cls_res = self._classify_roi(roi_bgr, roi_mask)
            if (
                cls_res["raw_similarity"] < min_total
                or cls_res["bgr_corr"] < min_bgr_corr
                or cls_res["core_corr"] < min_core_corr
                or cls_res["core_std"] < min_core_std
                or cls_res["color_score"] < min_color
            ):
                continue

            meta = cls_res["meta"]
            cat_info = SIGN_CATEGORIES[meta["category"]]

            yc_x = ((x1 + x2) / 2.0) / float(w)
            yc_y = ((y1 + y2) / 2.0) / float(h)
            yc_w = (x2 - x1) / float(w)
            yc_h = (y2 - y1) / float(h)

            roi_thumb = cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
            out.append({
                "code": cls_res["code"],
                "class_id": meta["class_id"],
                "name_vi": meta["name_vi"],
                "name_en": meta["name_en"],
                "category": meta["category"],
                "category_vi": cat_info["name_vi"],
                "action_vi": meta["action_vi"],
                "visual_cue": meta["visual_cue"],
                "confidence": cls_res["confidence"],
                "detected_geometry": cls_res["detected_geometry"],
                "circularity": cls_res["circularity"],
                "vertices": cls_res["vertices"],
                "bbox_px": [int(x1), int(y1), int(x2), int(y2)],
                "bbox_yolo": [round(yc_x, 4), round(yc_y, 4), round(yc_w, 4), round(yc_h, 4)],
                "roi_data_url": encode_jpeg_data_url(roi_thumb, 92),
                "template_data_url": self.templates[cls_res["code"]]["thumb_url"],
                "has_template": True,
                "top3": cls_res["top3"],
                "source_engine": "OpenCV-QCVN",
            })

        return out

    @staticmethod
    def _draw_annotated_output(bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        font = _load_vietnamese_font(15)
        h, w = bgr.shape[:2]

        cat_colors = {
            "prohibitory": (214, 34, 36),
            "warning": (217, 119, 6),
            "mandatory": (0, 87, 184),
            "informatory": (13, 110, 110),
        }

        occupied: list[tuple[int, int, int, int]] = []
        for idx, det in enumerate(detections, start=1):
            x1, y1, x2, y2 = det["bbox_px"]
            col = cat_colors.get(det["category"], (11, 59, 46))
            draw.rectangle((x1, y1, x2, y2), outline=col, width=3)

            label = f"#{idx} {det['code']} · {int(round(det['confidence'] * 100))}%"
            tb = draw.textbbox((0, 0), label, font=font)
            lw = (tb[2] - tb[0]) + 14
            lh = (tb[3] - tb[1]) + 8

            px = max(4, min(x1, w - lw - 4))
            py = y1 - lh - 4 if y1 - lh - 4 >= 4 else min(h - lh - 4, y2 + 4)
            for ox1, oy1, ox2, oy2 in occupied:
                if not (px + lw <= ox1 or px >= ox2 or py + lh <= oy1 or py >= oy2):
                    py = min(h - lh - 4, oy2 + 4)

            draw.rounded_rectangle((px, py, px + lw, py + lh), radius=4, fill=col)
            draw.text((px + 7, py + 3), label, fill=(255, 255, 255), font=font)
            occupied.append((px, py, px + lw, py + lh))

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def process_frame(self, bgr_raw: np.ndarray, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = params or {}
        t_start = time.perf_counter()
        self._ocr_calls = 0
        self._ocr_max_calls = max(0, min(4, int(p.get("ocr_max_calls", 2))))

        # Preserve higher detail for static images (up to 1280px max side by default)
        h0, w0 = bgr_raw.shape[:2]
        max_side = max(640, min(1920, int(p.get("max_side", self.MAX_WORKING_SIDE))))
        if max(h0, w0) > max_side:
            scale = float(max_side) / float(max(h0, w0))
            bgr_base = cv2.resize(
                bgr_raw,
                (int(round(w0 * scale)), int(round(h0 * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            bgr_base = bgr_raw.copy()

        # Preprocessing parameters (aligned with preprocessing_yolo.py)
        bilateral_d = max(1, min(15, int(p.get("bilateral_d", 5))))
        sigma_color = max(5.0, min(150.0, float(p.get("sigma_color", 40.0))))
        sigma_space = max(5.0, min(150.0, float(p.get("sigma_space", 40.0))))
        clahe_clip = max(0.5, min(8.0, float(p.get("clahe_clip", 2.0))))
        clahe_grid = max(2, min(16, int(p.get("clahe_grid", 8))))
        enable_bilateral = bool(p.get("enable_bilateral", True))
        enable_clahe = bool(p.get("enable_clahe", True))

        # Detector parameters: default to pure YOLO when weights are loaded to eliminate OpenCV FP noise
        requested_mode = str(p.get("detector_mode", "auto")).lower()
        if requested_mode == "auto":
            detector_mode = "yolo" if self.yolo_model is not None else "opencv"
        elif requested_mode in ("yolo", "hybrid", "opencv"):
            detector_mode = requested_mode
        else:
            detector_mode = "yolo" if self.yolo_model is not None else "opencv"

        yolo_conf = max(0.10, min(0.95, float(p.get("yolo_conf", 0.45))))
        yolo_iou = max(0.15, min(0.90, float(p.get("yolo_iou", 0.45))))
        yolo_imgsz = int(p.get("yolo_imgsz", 640))
        if yolo_imgsz not in (640, 800, 960, 1024, 1280):
            yolo_imgsz = 640
        agnostic_nms = bool(p.get("agnostic_nms", True))
        enable_tiling = bool(p.get("enable_tiling", True))
        enable_multiscale = bool(p.get("enable_multiscale", True))
        enable_fallback = bool(p.get("enable_fallback", True))
        review_conf = max(0.10, min(0.95, float(p.get("review_conf", 0.55))))

        # Environmental degradation lab parameters
        noise_sigma = max(0.0, min(40.0, float(p.get("noise_sigma", 0.0))))
        blur_kernel = max(1, min(11, int(p.get("blur_kernel", 1))))
        brightness_shift = max(-80.0, min(80.0, float(p.get("brightness_shift", 0.0))))
        rotate_deg = max(-20.0, min(20.0, float(p.get("rotate_deg", 0.0))))

        # Stage 0: Input & Optional Degradation
        t0 = time.perf_counter()
        stage0_img, applied_deg = self._apply_degradation(
            bgr_base, noise_sigma, blur_kernel, brightness_shift, rotate_deg
        )
        t_stage0 = (time.perf_counter() - t0) * 1000.0

        # Stage 1: Bilateral Filter (Edge-preserving denoising)
        t1 = time.perf_counter()
        if enable_bilateral:
            stage1_img = cv2.bilateralFilter(
                stage0_img, d=bilateral_d, sigmaColor=sigma_color, sigmaSpace=sigma_space
            )
        else:
            stage1_img = stage0_img.copy()
        t_stage1 = (time.perf_counter() - t1) * 1000.0

        # Stage 2: CIE LAB CLAHE Contrast Enhancement
        t2 = time.perf_counter()
        if enable_clahe:
            lab = cv2.cvtColor(stage1_img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
            l_eq = clahe.apply(l_ch)
            stage2_img = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        else:
            stage2_img = stage1_img.copy()
        t_stage2 = (time.perf_counter() - t2) * 1000.0

        # Stage 3: HSV Color Segmentation + Morphology + Canny Edges
        t3 = time.perf_counter()
        hsv = cv2.cvtColor(stage2_img, cv2.COLOR_BGR2HSV)
        mask_red, mask_blue, mask_yellow = self._hsv_masks(hsv)

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        m_red = cv2.morphologyEx(cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        m_blue = cv2.morphologyEx(cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        m_yellow = cv2.morphologyEx(cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        union_mask = cv2.bitwise_or(cv2.bitwise_or(m_red, m_blue), m_yellow)
        union_closed = cv2.morphologyEx(union_mask, cv2.MORPH_CLOSE, kernel_close)

        gray_enh = cv2.cvtColor(stage2_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_enh, 70, 160)

        stage3_vis = (stage2_img.astype(np.float32) * 0.22).astype(np.uint8)
        stage3_vis[m_red > 0] = (46, 46, 232)
        stage3_vis[m_blue > 0] = (224, 112, 24)
        stage3_vis[m_yellow > 0] = (24, 198, 248)
        stage3_vis[edges > 0] = (170, 245, 208)
        t_stage3 = (time.perf_counter() - t3) * 1000.0

        # Stage 4: Static-Image Detection & Classification
        t4 = time.perf_counter()
        h, w = stage2_img.shape[:2]
        detections: list[dict[str, Any]] = []
        warnings: list[str] = []
        classify_src = stage0_img if applied_deg else bgr_raw

        if self.yolo_model is not None and detector_mode in ("yolo", "hybrid"):
            detections.extend(
                self._run_yolo_detections(
                    stage2_img,
                    conf_thresh=yolo_conf,
                    iou_thresh=yolo_iou,
                    imgsz=yolo_imgsz,
                    agnostic_nms=agnostic_nms,
                    classify_src=classify_src,
                    enable_tiling=enable_tiling,
                    enable_multiscale=enable_multiscale,
                    review_conf=review_conf,
                )
            )

        if (
            self.yolo_model is not None
            and detector_mode in ("yolo", "hybrid")
            and enable_fallback
        ):
            detections.extend(
                self._run_fallback_detections(
                    stage2_img,
                    (m_red, m_blue, m_yellow, union_closed),
                    classify_src,
                    existing_detections=detections,
                    review_conf=review_conf,
                    restrict_to_yolo_context=(detector_mode == "yolo"),
                )
            )

        if detector_mode == "opencv" or (detector_mode == "hybrid"):
            detections.extend(
                self._run_opencv_detections(
                    stage2_img=stage2_img,
                    m_red=m_red,
                    m_blue=m_blue,
                    m_yellow=m_yellow,
                    union_closed=union_closed,
                    existing_detections=detections,
                    strict_fallback=(detector_mode == "hybrid" and self.yolo_model is not None),
                )
            )

        detections = self._merge_detections(detections)
        board = self._detect_sign_board(detections, stage2_img)
        if board:
            bx1, by1, bx2, by2 = board["bbox_px"]
            for det in detections:
                dx1, dy1, dx2, dy2 = det["bbox_px"]
                cx, cy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    det["board"] = True
                    det["verified"] = False
                    det["needs_review"] = True
            warnings.append(
                f"Phát hiện bảng thông tin {board['rows']}×{board['cols']} "
                f"({board['count']} biểu tượng): đây là biểu tượng trên bảng, "
                "không phải biển báo thực địa."
            )
        if self.cls_model is None:
            warnings.append(
                "Chưa nạp best_cls257.pt: chỉ dùng YOLO + bộ xác minh QCVN."
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        stage4_img = self._draw_annotated_output(stage2_img, detections)
        t_stage4 = (time.perf_counter() - t4) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        stats_in = compute_image_stats(stage0_img)
        stats_enh = compute_image_stats(stage2_img)
        psnr_bilateral = compute_psnr(stage0_img, stage1_img)
        psnr_clahe = compute_psnr(stage0_img, stage2_img)
        mask_coverage = round(100.0 * float(np.count_nonzero(union_closed)) / float(h * w), 2)

        if detector_mode == "yolo":
            active_engine_label = (
                f"Ultralytics YOLO ({self.yolo_model_path or 'chưa nạp .pt'})"
                + (" + QCVN257" if self.cls_model is not None else "")
            )
        elif detector_mode == "opencv":
            active_engine_label = "OpenCV HSV + Mẫu QCVN 41:2019"
        else:
            active_engine_label = (
                f"Hybrid: YOLO ({self.yolo_model_path}) + QCVN257 + OpenCV lọc chặt"
                if self.yolo_model
                else "Hybrid: OpenCV + QCVN (Chưa nạp .pt)"
            )

        s4_imgsz = min(yolo_imgsz, 640) if max(h, w) < 1000 else yolo_imgsz
        tiling_active = enable_tiling and max(h, w) >= 1000
        s4_tech = (
            f"YOLO {s4_imgsz}px"
            + (" + tiling" if tiling_active else "")
            + (" + multi-scale" if enable_multiscale else "")
            + (f" · cls257" if self.cls_model is not None else "")
            + f" · conf≥{yolo_conf:.2f}"
            if detector_mode == "yolo"
            else ("OpenCV NCC + QCVN" if detector_mode == "opencv" else f"Hybrid {s4_imgsz}px · cls257 · conf≥{yolo_conf:.2f}")
        )

        return {
            "engine_mode": active_engine_label,
            "detector_mode": detector_mode,
            "yolo_loaded": self.yolo_model is not None,
            "yolo_model_path": self.yolo_model_path,
            "yolo_num_classes": self.get_yolo_num_classes(),
            "classifier_loaded": self.cls_model is not None,
            "classifier_model_path": self.cls_model_path,
            "classifier_num_classes": self.get_classifier_num_classes(),
            "model_info": self.model_info(),
            "warnings": warnings,
            "board": board,
            "resolution": {"width": w, "height": h},
            "applied_degradations": applied_deg,
            "timing": {
                "total_ms": round(total_ms, 1),
                "stage0_ms": round(t_stage0, 2),
                "stage1_ms": round(t_stage1, 2),
                "stage2_ms": round(t_stage2, 2),
                "stage3_ms": round(t_stage3, 2),
                "stage4_ms": round(t_stage4, 2),
            },
            "metrics": {
                "input": stats_in,
                "enhanced": stats_enh,
                "psnr_bilateral_db": psnr_bilateral,
                "psnr_clahe_db": psnr_clahe,
                "contrast_delta": round(stats_enh["rms_contrast"] - stats_in["rms_contrast"], 1),
                "mask_coverage_pct": mask_coverage,
                "detected_count": len(detections),
            },
            "histograms": compute_histogram_series(stage0_img, stage2_img, bins=64),
            "stages": [
                {
                    "id": "input",
                    "step_code": "S0",
                    "name": "Ảnh đầu vào",
                    "tech_label": "RGB / Giả lập môi trường" if applied_deg else f"RGB {w}×{h}",
                    "time_ms": round(t_stage0, 2),
                    "metric_badge": f"Lum {stats_in['mean_luminance']}",
                    "rationale": "Ảnh tĩnh nạp vào hệ thống (kèm biến đổi nhiễu/mờ/ánh sáng/góc xoay nếu bật kiểm thử độ bền vững).",
                    "image_url": encode_jpeg_data_url(stage0_img, 92),
                },
                {
                    "id": "bilateral",
                    "step_code": "S1",
                    "name": "Khử nhiễu Bilateral",
                    "tech_label": (
                        f"d={bilateral_d}, σC={int(sigma_color)}, σS={int(sigma_space)}"
                        if enable_bilateral
                        else "Đã tắt bước lọc"
                    ),
                    "time_ms": round(t_stage1, 2),
                    "metric_badge": f"PSNR {psnr_bilateral} dB",
                    "rationale": "Làm mịn nhiễu cảm biến trên nền đường/bầu trời nhưng giữ sắc nét biên hình học của biển báo nhờ trọng số không gian và cường độ.",
                    "image_url": encode_jpeg_data_url(stage1_img, 92),
                },
                {
                    "id": "clahe",
                    "step_code": "S2",
                    "name": "Cân bằng LAB-CLAHE",
                    "tech_label": (
                        f"Clip={clahe_clip:.1f}, Grid={clahe_grid}×{clahe_grid}"
                        if enable_clahe
                        else "Đã tắt CLAHE"
                    ),
                    "time_ms": round(t_stage2, 2),
                    "metric_badge": f"ΔRMS {stats_enh['rms_contrast'] - stats_in['rms_contrast']:+.1f}",
                    "rationale": "Tăng tương phản cục bộ riêng trên kênh độ chói L (không gian CIE LAB) để cứu chi tiết vùng ngược sáng/thiếu sáng mà không lệch màu biển báo.",
                    "image_url": encode_jpeg_data_url(stage2_img, 92),
                },
                {
                    "id": "segmentation",
                    "step_code": "S3",
                    "name": "Phân đoạn HSV & Biên",
                    "tech_label": "HSV Mask + Morph + Canny",
                    "time_ms": round(t_stage3, 2),
                    "metric_badge": f"Mask {mask_coverage}%",
                    "rationale": "Tách vùng màu đặc trưng biển báo (Đỏ, Xanh lam, Vàng) trong không gian HSV, đóng/mở hình thái học khử nhiễu hạt và trích biên Canny.",
                    "image_url": encode_jpeg_data_url(stage3_vis, 92),
                },
                {
                    "id": "recognition",
                    "step_code": "S4",
                    "name": "Nhận dạng biển báo",
                    "tech_label": s4_tech,
                    "time_ms": round(t_stage4, 2),
                    "metric_badge": f"{len(detections)} biển",
                    "rationale": "Phát hiện đa tỉ lệ (YOLO + tiling), cắt ROI từ ảnh gốc và phân loại lại bằng QCVN257; hậu xử lý mẫu cấm, biển số, cảnh báo, STOP và biểu tượng trước khi lọc chồng lấn.",
                    "image_url": encode_jpeg_data_url(stage4_img, 94),
                },
            ],
            "detections": detections,
        }
