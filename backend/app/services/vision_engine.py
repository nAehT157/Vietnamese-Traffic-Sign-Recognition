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
import logging
import math
import os
import re
import threading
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
from app.services.face_evidence import inspect_face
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

logger = logging.getLogger(__name__)


def _classifier_debug_entry(result: dict[str, Any] | None, *, ran: bool, missing_reason: str = "") -> dict[str, Any]:
    """Normalize a raw/seg classifier result for debug trace without conflating missing/background/0."""
    if not ran:
        return {
            "present": False, "ran": False, "status": "not_run",
            "missing_reason": missing_reason or "not_run",
            "code": None, "score": None, "margin": None, "is_background": False,
        }
    if not result:
        return {
            "present": False, "ran": True, "status": "missing",
            "missing_reason": missing_reason or "no_result",
            "code": None, "score": None, "margin": None, "is_background": False,
        }
    code = str(result.get("code") or "")
    score = round(float(result.get("score", 0.0)), 6)
    margin = round(float(result.get("margin", 0.0)), 6)
    is_background = code.strip().lower() == "background"
    status = "background" if is_background else ("zero_score" if score == 0.0 else "present")
    return {
        "present": True, "ran": True, "status": status, "missing_reason": "",
        "code": code, "score": score, "margin": margin, "is_background": is_background,
    }


def _build_classifier_debug_diag(
    raw_cls: dict[str, Any] | None,
    seg_cls: dict[str, Any] | None,
    cls_best: dict[str, Any] | None,
    cls_score: float,
    cls_margin: float,
    branch: str,
    branch_reason: str,
    *,
    raw_ran: bool = True,
    raw_missing_reason: str = "",
    seg_ran: bool = False,
    seg_missing_reason: str = "",
    dropped_background: bool = False,
    background_reject: bool = False,
) -> dict[str, Any]:
    raw = _classifier_debug_entry(raw_cls, ran=raw_ran, missing_reason=raw_missing_reason)
    seg = _classifier_debug_entry(seg_cls, ran=seg_ran, missing_reason=seg_missing_reason)
    present = cls_best is not None and not background_reject
    gate_code = str(cls_best.get("code") or "") if present else None
    gate_score = round(float(cls_score), 6) if present else None
    gate_margin = round(float(cls_margin), 6) if present else None
    is_bg = bool(present and gate_code and gate_code.strip().lower() == "background")
    if background_reject:
        gate_status = "background_rejected"
    elif dropped_background:
        gate_status = "background_dropped"
    elif present:
        gate_status = "background" if is_bg else ("zero_score" if gate_score == 0.0 else "present")
    elif raw["present"] or seg["present"]:
        gate_status = "none"
    else:
        gate_status = "missing"
    gate_branch = "none" if not present else (branch if branch in ("raw", "seg") else "raw")
    return {
        "raw": raw,
        "seg": seg,
        "branch": gate_branch,
        "branch_before_background": branch,
        "branch_reason": branch_reason,
        "raw_ran": bool(raw_ran),
        "seg_ran": bool(seg_ran),
        "dropped_background": bool(dropped_background),
        "background_rejected": bool(background_reject),
        "gate": {
            "present": present,
            "code": gate_code,
            "score": gate_score,
            "margin": gate_margin,
            "score_passed": None if background_reject else round(float(cls_score), 6),
            "margin_passed": None if background_reject else round(float(cls_margin), 6),
            "is_background": is_bg,
            "status": gate_status,
        },
    }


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

    @staticmethod
    def _select_device(preference: str | None = None) -> str:
        """Return an explicit Ultralytics device string.

        ``VISION_DEVICE=cpu`` forces CPU.  Otherwise CUDA is used only when
        torch reports it as available; every other case safely falls back to
        CPU instead of passing an invalid device id to predict().
        """
        raw = (preference or os.environ.get("VISION_DEVICE", "auto")).strip().lower()
        if raw in ("cpu", "mps"):
            return raw
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        return "cpu"

    def _record_inference_error(self, source: str, device: str, error: Exception | str) -> None:
        message = f"{source} inference failed on device={device}: {error}"
        self._inference_errors.append(message)
        logger.warning(message)

    def _record_fallback(self, source: str, from_device: str, to_device: str) -> None:
        event = {"source": source, "from": from_device, "to": to_device}
        self._inference_fallback_events.append(event)
        logger.warning("%s inference fallback: %s -> %s", source, from_device, to_device)

    def _next_proposal_id(self) -> int:
        self._proposal_seq += 1
        return self._proposal_seq

    def __init__(self, models_dir: Path, project_root: Path | None = None):
        # Flask shares one engine. Per-frame OCR budgets, traces and the
        # model's mutable predictor must not be shared across concurrent calls.
        self._frame_lock = threading.RLock()
        self.models_dir = models_dir
        self.project_root = project_root or models_dir.parents[1]
        self.templates: dict[str, dict[str, Any]] = {}
        self.yolo_model = None
        self._detector_value_codes_cache: set[str] | None = None
        self.yolo_model_path: str | None = None
        self.cls_model = None
        self.cls_model_path: str | None = None
        self._device_requested = os.environ.get("VISION_DEVICE", "auto")
        self._yolo_device: str | None = self._select_device()
        self._cls_device: str | None = self._select_device()
        self._inference_errors: list[str] = []
        self._inference_fallback_events: list[dict[str, str]] = []
        self._qcvn_thumb_cache: dict[str, str] = {}
        self._ocr_calls = 0
        self._ocr_max_calls = 2
        self._proposal_seq = 0
        self._debug_images = True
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
        """Loads the 344-class QCVN second-stage classifier (best_cls257.pt)."""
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
                "device": self._yolo_device,
            },
            "classifier": {
                "path": self.cls_model_path,
                "classes": self.get_classifier_num_classes(),
                "device": self._cls_device,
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
        with self._frame_lock:
            return self._load_detector(target)

    def _load_detector(self, target: Path | str) -> tuple[bool, str]:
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
            self._detector_value_codes_cache = None
            self._yolo_device = self._select_device()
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
        min_box_side: int = 20,
        debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if self.yolo_model is None or source is None or source.size == 0:
            return []
        device = self._yolo_device or self._select_device()
        try:
            results = self.yolo_model.predict(
                source=source,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                agnostic_nms=agnostic_nms,
                verbose=False,
                device=device,
            )
            self._yolo_device = device
        except Exception as exc:
            self._record_inference_error("detector", device, exc)
            if device == "cpu":
                return []
            try:
                results = self.yolo_model.predict(
                    source=source,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    agnostic_nms=agnostic_nms,
                    verbose=False,
                    device="cpu",
                )
                self._yolo_device = "cpu"
                self._record_fallback("detector", device, "cpu")
            except Exception as exc2:
                self._record_inference_error("detector", "cpu", exc2)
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
            proposal_id = self._next_proposal_id()
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            x1, x2 = x1 + ox, x2 + ox
            y1, y2 = y1 + oy, y2 + oy
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            bw, bh = x2 - x1, y2 - y1
            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            raw_label = str(names_map.get(cls_id, f"Class {cls_id}"))
            if debug is not None:
                entry = {
                    "source": "yolo",
                    "tag": tag,
                    "proposal_id": proposal_id,
                    "det_bbox": [x1, y1, x2, y2],
                    "det_frame_shape": [int(fh), int(fw)],
                    "pass_shape": [int(source.shape[0]), int(source.shape[1])],
                    "offset": [int(ox), int(oy)],
                    "label": raw_label,
                    "yolo_conf": round(conf_val, 4),
                    "status": "raw_proposal",
                }
                debug.append(entry)
                if bw < min_box_side or bh < min_box_side:
                    entry.update({"status": "rejected", "reject_reason": "box_too_small"})
                    continue
                aspect = bw / float(max(1, bh))
                if not (0.22 <= aspect <= 4.5):
                    entry.update({"status": "rejected", "reject_reason": "aspect_out_of_range"})
                    continue
                label_meta = resolve_yolo_label(raw_label)
                if (label_meta is not None and label_meta.get("non_sign")) or raw_label.strip() in (
                    "Đèn xanh",
                    "Đèn đỏ",
                ):
                    entry.update({"status": "rejected", "reject_reason": "non_sign_class"})
                    continue
            else:
                if bw < min_box_side or bh < min_box_side:
                    continue
                aspect = bw / float(max(1, bh))
                if not (0.22 <= aspect <= 4.5):
                    continue
                label_meta = resolve_yolo_label(raw_label)
                if (label_meta is not None and label_meta.get("non_sign")) or raw_label.strip() in (
                    "Đèn xanh",
                    "Đèn đỏ",
                ):
                    continue
            out.append({
                "bbox": [x1, y1, x2, y2],
                "conf": conf_val,
                "cls_id": cls_id,
                "label": raw_label,
                "tag": tag,
                "proposal_id": proposal_id,
            })
        return out

    @staticmethod
    def _dedup_proposals(
        proposals: list[dict[str, Any]],
        iou_thresh: float = 0.45,
        debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        ordered = sorted(proposals, key=lambda p: p["conf"], reverse=True)
        kept: list[dict[str, Any]] = []
        for prop in ordered:
            box = prop["bbox"]
            area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            duplicate = False
            duplicate_reason = ""
            for other in kept:
                obox = other["bbox"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if TrafficSignVisionEngine._iou_xyxy(box, obox) > iou_thresh:
                    duplicate = True
                    duplicate_reason = "iou"
                    break
                if inter / max(1.0, min(area, o_area)) > 0.80:
                    duplicate = True
                    duplicate_reason = "containment"
                    break
            if duplicate:
                if debug is not None:
                    debug.append({
                        "source": "yolo",
                        "tag": prop.get("tag", "base"),
                        "proposal_id": prop.get("proposal_id"),
                        "det_bbox": list(prop["bbox"]),
                        "label": prop.get("label", ""),
                        "yolo_conf": round(float(prop.get("conf", 0.0)), 4),
                        "status": "dedup_dropped",
                        "reject_reason": duplicate_reason,
                    })
            else:
                kept.append(prop)
        return kept

    @staticmethod
    def _add_uncovered_proposals(
        target: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        coverage_thresh: float = 0.50,
        debug: list[dict[str, Any]] | None = None,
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
            if covered:
                if debug is not None:
                    debug.append({
                        "source": "yolo",
                        "tag": cand.get("tag", "multiscale"),
                        "proposal_id": cand.get("proposal_id"),
                        "det_bbox": list(box),
                        "label": cand.get("label", ""),
                        "yolo_conf": round(float(cand.get("conf", 0.0)), 4),
                        "status": "dedup_dropped",
                        "reject_reason": "covered_by_existing",
                    })
            else:
                target.append(cand)

    @staticmethod
    def _source_box_exact(
        source: np.ndarray,
        box: list[int] | tuple[int, ...],
        detect_shape: tuple[int, int],
    ) -> tuple[list[int], list[float], list[float], tuple[float, float]] | None:
        """Map det bbox to source pixels with zero padding; return box, raw size, raw box, scale."""
        if source is None or source.size == 0:
            return None
        dh, dw = detect_shape[:2]
        sh, sw = source.shape[:2]
        if dh <= 0 or dw <= 0:
            return None
        sx, sy = sw / float(dw), sh / float(dh)
        x1, y1, x2, y2 = [float(v) for v in box]
        X1 = max(0, int(math.floor(x1 * sx)))
        Y1 = max(0, int(math.floor(y1 * sy)))
        X2 = min(sw, int(math.ceil(x2 * sx)))
        Y2 = min(sh, int(math.ceil(y2 * sy)))
        if X2 <= X1 or Y2 <= Y1:
            return None
        return (
            [X1, Y1, X2, Y2],
            [round((x2 - x1) * sx, 2), round((y2 - y1) * sy, 2)],
            [round(x1 * sx, 2), round(y1 * sy, 2), round(x2 * sx, 2), round(y2 * sy, 2)],
            (sx, sy),
        )

    @staticmethod
    def _debug_padding_diag(
        source: np.ndarray,
        box: list[int] | tuple[int, ...],
        detect_shape: tuple[int, int],
        padded_crop: np.ndarray | None,
        padded_box: list[int] | None,
        scale: tuple[float, float] | None,
        meta: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Debug-only comparison of the exact bbox crop vs padded crop on the same proposal."""
        if source is None or padded_crop is None:
            return None
        mapped = TrafficSignVisionEngine._source_box_exact(source, box, detect_shape)
        if mapped is None:
            return None
        inner_box, source_size_raw, source_bbox_raw, (sx, sy) = mapped
        ix1, iy1, ix2, iy2 = inner_box
        inner = source[iy1:iy2, ix1:ix2].copy()
        if inner.size == 0:
            return None
        sh, sw = source.shape[:2]

        def hsv_mean(region: np.ndarray) -> list[float]:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            return [round(float(v), 2) for v in hsv.reshape(-1, 3).mean(axis=0)]

        def summary(region: np.ndarray) -> dict[str, Any]:
            return {
                "shape": list(region.shape[:2]),
                "hsv_mean": hsv_mean(region),
                "color_profile": TrafficSignVisionEngine._sign_color_profile(region),
                "relaxed": TrafficSignVisionEngine._relaxed_color_metrics(region),
                "strict_hopeless": (
                    bool(TrafficSignVisionEngine._color_is_hopeless(region, meta))
                    if meta is not None else None
                ),
                "red_square_corners": bool(TrafficSignVisionEngine._red_square_corners(region)),
            }

        h, w = padded_crop.shape[:2]
        border_mask = np.ones((h, w), bool)
        bx, by = max(1, int(0.15 * w)), max(1, int(0.15 * h))
        border_mask[by:h - by, bx:w - bx] = False
        border_pixels = padded_crop[border_mask]
        border_hsv_mean = (
            [round(float(v), 2) for v in cv2.cvtColor(
                border_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV
            ).reshape(-1, 3).mean(axis=0)]
            if border_pixels.size else None
        )
        padding_added = None
        if padded_box is not None:
            px1, py1, px2, py2 = padded_box
            padding_added = {
                "left": int(ix1 - px1), "top": int(iy1 - py1),
                "right": int(px2 - ix2), "bottom": int(py2 - iy2),
                "source_pad_total": int((ix1 - px1) + (px2 - ix2) + (iy1 - py1) + (py2 - iy2)),
            }
        return {
            "meta_code": (meta or {}).get("code"),
            "det_frame_shape": [int(detect_shape[0]), int(detect_shape[1])],
            "source_shape": [int(sh), int(sw)],
            "source_scale": [round(float(sx), 6), round(float(sy), 6)],
            "det_size_px": [int(box[2] - box[0]), int(box[3] - box[1])],
            "source_bbox_raw": source_bbox_raw,
            "source_size_raw": source_size_raw,
            "source_min_side_raw": int(min(source_size_raw)),
            "exact_source_box": inner_box,
            "inner": summary(inner),
            "padded": {
                **summary(padded_crop),
                "source_box": list(padded_box) if padded_box else None,
                "padding_added_px": padding_added,
                "border_hsv_mean": border_hsv_mean,
                "border_blue_fraction": round(
                    float(np.count_nonzero(
                        (cv2.cvtColor(
                            border_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV
                        ).reshape(-1, 3)[:, 0] >= 90)
                        & (cv2.cvtColor(
                            border_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV
                        ).reshape(-1, 3)[:, 0] <= 142)
                    )) / float(max(1, border_pixels.shape[0])), 4
                ) if border_pixels.size else None,
            },
        }

    @staticmethod
    def _padded_box_from_source(
        source: np.ndarray,
        box: list[int] | tuple[int, ...],
        detect_shape: tuple[int, int],
        pad_ratio: float = 0.08,
    ) -> tuple[list[int], tuple[float, float]] | None:
        """Maps a detection box to source pixels and returns padded box + scale."""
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
        return [X1, Y1, X2, Y2], (sx, sy)

    @staticmethod
    def _crop_from_source(
        source: np.ndarray,
        box: list[int] | tuple[int, ...],
        detect_shape: tuple[int, int],
        pad_ratio: float = 0.08,
    ) -> np.ndarray | None:
        """Crops the ROI from the *original* (unblurred) image, with padding."""
        mapped = TrafficSignVisionEngine._padded_box_from_source(
            source, box, detect_shape, pad_ratio=pad_ratio
        )
        if mapped is None:
            return None
        (X1, Y1, X2, Y2), _scale = mapped
        return source[Y1:Y2, X1:X2].copy()

    @staticmethod
    def _letterbox_square(bgr: np.ndarray, size: int = 224) -> np.ndarray:
        """Resizes preserving aspect ratio and pads to a square (no distortion)."""
        if bgr is None or bgr.size == 0:
            return np.zeros((size, size, 3), np.uint8)
        h, w = bgr.shape[:2]
        if h <= 0 or w <= 0:
            return np.zeros((size, size, 3), np.uint8)
        scale = min(size / float(w), size / float(h))
        nw = max(1, min(size, int(round(w * scale))))
        nh = max(1, min(size, int(round(h * scale))))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        top = (size - nh) // 2
        bottom = size - nh - top
        left = (size - nw) // 2
        right = size - nw - left
        return cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_REPLICATE
        )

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
        work = self._letterbox_square(crop, 224)
        device = self._cls_device or self._select_device()
        try:
            res = self.cls_model.predict(
                source=work, imgsz=224, verbose=False, device=device
            )[0]
            self._cls_device = device
        except Exception as exc:
            self._record_inference_error("classifier", device, exc)
            if device == "cpu":
                return None
            try:
                res = self.cls_model.predict(
                    source=work, imgsz=224, verbose=False, device="cpu"
                )[0]
                self._cls_device = "cpu"
                self._record_fallback("classifier", device, "cpu")
            except Exception as exc2:
                self._record_inference_error("classifier", "cpu", exc2)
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

    def _detector_value_codes(self) -> set[str]:
        """Value-class codes actually present in the loaded detector names."""
        cached = getattr(self, "_detector_value_codes_cache", None)
        if cached is not None:
            return cached
        codes: set[str] = set()
        names = getattr(self.yolo_model, "names", None) if self.yolo_model is not None else None
        values = names.values() if isinstance(names, dict) else (names or [])
        for name in values:
            meta = resolve_yolo_label(str(name))
            code = str((meta or {}).get("code") or "")
            if code in VALUE_CLASSES:
                codes.add(code)
        self._detector_value_codes_cache = codes
        return codes

    @staticmethod
    def _value_base(code: str | None) -> str:
        code_s = str(code or "")
        meta = VALUE_CLASSES.get(code_s)
        if meta is not None:
            return str(meta.get("base_code") or code_s)
        for base in ("P.115", "P.116", "P.117", "P.118", "P.119", "R.306"):
            if code_s == base or code_s.startswith(base + "-"):
                return base
        if code_s.startswith("P.127-"):
            return "P.127"
        return code_s

    @staticmethod
    def _is_value_like(code: str | None) -> bool:
        code_s = str(code or "")
        return bool(
            code_s in VALUE_CLASSES
            or code_s.startswith("P.127-")
            or code_s.startswith("R.306")
            or code_s in ("P.115", "P.116", "P.117", "P.118", "P.119")
        )

    def _value_change_keeps_family(self, current: str, proposed: str) -> bool:
        if current == proposed:
            return True
        if not (self._is_value_like(current) and self._is_value_like(proposed)):
            return True
        return self._value_base(current) == self._value_base(proposed)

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
        source_min_side: int | None = None,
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
            TrafficSignVisionEngine._letterbox_square(roi_bgr, 96)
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
        if meta.get("unconfirmed_mapping"):
            payload.update(verified=False, needs_review=True, review_reason="unconfirmed_mapping")
        review_side = int(source_min_side) if source_min_side and source_min_side > 0 else min(bw, bh)
        if review_side < 20 or (bw * bh) / float(max(1, w * h)) < 0.0012:
            payload["verified"] = False
            payload["needs_review"] = True
            if payload.get("review_reason") != "small_sign_rescue":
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
        review_conf: float = 0.55,
        touches_edge: bool = False,
        color_gate_mode: str = "graded",
        keep_edge_clipped: bool = True,
        fallback_require_verifier: bool = False,
        code_override_mode: str = "current",
        refiner_min_side: int = 0,
        fast_mode: bool = False,
        source_min_side: int = 0,
        debug: dict[str, Any] | None = None,
        inner_crop: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Classifies a high-resolution crop and runs the QCVN verifier stack."""
        if debug is not None:
            debug.update({
                "crop_shape": list(crop.shape[:2]) if crop is not None else [],
                "yolo_code": yolo_code,
                "yolo_conf": round(float(yolo_conf), 4),
                "yolo_label": yolo_label,
                "fallback": bool(fallback),
                "trace": [],
            })
            if crop is not None and crop.size and self._debug_images:
                debug["crop_data_url"] = encode_jpeg_data_url(crop, 84)

        def reject(reason: str):
            if debug is not None:
                debug["status"] = "rejected"
                debug["reject_reason"] = reason
                debug["reject_context"] = {
                    "yolo_code": debug.get("yolo_code"),
                    "yolo_conf": debug.get("yolo_conf"),
                    "cls_best": debug.get("cls_best"),
                    "classifier_diag": debug.get("classifier_diag"),
                    "matcher": debug.get("matcher"),
                    "face": debug.get("face"),
                    "pre_gate_code": debug.get("pre_gate_code"),
                    "pre_gate_bits": debug.get("pre_gate_bits"),
                    "pre_gate_cls_score": debug.get("pre_gate_cls_score"),
                    "pre_gate_yolo_conf": debug.get("pre_gate_yolo_conf"),
                    "color_gate": debug.get("color_gate"),
                    "stop_probe": debug.get("stop_probe"),
                    "stop_fallback_check": debug.get("stop_fallback_check"),
                    "raw_top": ((debug.get("raw_cls") or {}).get("top") or [])[:5],
                    "seg_top": ((debug.get("seg_cls") or {}).get("top") or [])[:5],
                }
            return None

        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 16:
            return reject("crop_too_small")

        raw_cls = self._classify_257(crop)
        raw_ran = True
        raw_missing_reason = (
            "no_result" if raw_cls is None and self.cls_model is not None
            else ("classifier_model_missing" if raw_cls is None else "")
        )
        seg_cls = None
        norm = None
        seg_ran = False
        seg_missing_reason = "fast_mode" if fast_mode else "segmentation_unavailable"
        if not fast_mode:
            # The warped/segmented branch costs an extra classifier pass.  The
            # live-stream path uses the raw crop plus QCVN verifiers only.
            try:
                norm = segment_and_enhance(crop, size=224, fill=0.82)
                if norm.get("found") and norm.get("usable", True) and norm.get("image") is not None:
                    seg_ran = True
                    seg_missing_reason = "no_result"
                    seg_cls = self._classify_257(norm["image"])
                else:
                    seg_missing_reason = (
                        "segmentation_not_found" if not norm.get("found")
                        else "segmentation_unusable"
                    )
            except Exception:
                seg_cls = None
                seg_missing_reason = "segmentation_error"
        if debug is not None:
            debug["node"] = norm.get("method") if norm else None
            debug["norm"] = {
                "found": bool((norm or {}).get("found")),
                "usable": bool((norm or {}).get("usable", False)),
                "shape": (norm or {}).get("shape"),
                "coverage": (norm or {}).get("coverage"),
                "solidity": (norm or {}).get("solidity"),
                "bbox": list((norm or {}).get("bbox", []) or []),
                "method": (norm or {}).get("method"),
                "quality": (norm or {}).get("quality"),
                "quad": (norm or {}).get("quad"),
                "image_data_url": encode_jpeg_data_url(norm["image"], 84) if self._debug_images and norm and norm.get("image") is not None else "",
                "mask_data_url": encode_png_data_url(norm["mask"]) if self._debug_images and norm and norm.get("mask") is not None else "",
            }
            debug["raw_cls"] = raw_cls
            debug["seg_cls"] = seg_cls
        cls_best = raw_cls
        branch = "raw"
        branch_reason = "raw_only"
        if seg_cls is not None and norm is not None and norm.get("usable", True):
            raw_code = str((raw_cls or {}).get("code") or "")
            seg_code = str(seg_cls.get("code") or "")
            raw_score = float((raw_cls or {}).get("score", 0.0))
            raw_margin = float((raw_cls or {}).get("margin", 0.0))
            seg_score = float(seg_cls.get("score", 0.0))
            yolo_agrees_raw = bool(
                yolo_code is not None
                and yolo_code == raw_code
                and yolo_conf >= 0.55
                and raw_score >= 0.55
            )
            if raw_cls is None:
                cls_best = seg_cls
                branch, branch_reason = "seg", "raw_missing"
            elif raw_code == seg_code:
                if seg_score > raw_score:
                    cls_best = seg_cls
                    branch, branch_reason = "seg", "same_code_higher_score"
            elif yolo_agrees_raw and raw_score >= 0.55 and raw_margin >= 0.08:
                # YOLO and the original crop independently agree.  The warped
                # branch alone is not enough evidence to replace that code.
                branch, branch_reason = "raw", "yolo_raw_agree_keep_raw"
            elif seg_score >= raw_score + 0.10 and seg_score >= 0.60:
                cls_best = seg_cls
                branch, branch_reason = "seg", "seg_better_by_0.10"
            else:
                branch, branch_reason = "raw", "seg_not_decisive"
        if debug is not None:
            debug["branch"] = branch
            debug["branch_reason"] = branch_reason
            debug["cls_best"] = (
                {
                    "code": cls_best.get("code"),
                    "score": round(float(cls_best.get("score", 0.0)), 4),
                    "margin": round(float(cls_best.get("margin", 0.0)), 4),
                }
                if cls_best
                else None
            )
            debug["trace"].append({"event": "branch", "branch": branch, "reason": branch_reason})
        cls_score = float(cls_best["score"]) if cls_best else 0.0
        cls_margin = float(cls_best["margin"]) if cls_best else 0.0
        dropped_background = False

        # Classifier tầng 2 có lớp `background`: box fallback hoặc box YOLO
        # conf thấp mà top-1 là background thì loại ngay, không đoán bừa.
        if cls_best is not None and str(cls_best.get("code")).strip().lower() == "background":
            if fallback or yolo_code is None or yolo_conf < 0.60:
                if debug is not None:
                    debug["classifier_diag"] = _build_classifier_debug_diag(
                        raw_cls, seg_cls, cls_best, cls_score, cls_margin, branch, branch_reason,
                        raw_ran=raw_ran, raw_missing_reason=raw_missing_reason,
                        seg_ran=seg_ran, seg_missing_reason=seg_missing_reason,
                        dropped_background=True, background_reject=True,
                    )
                return reject("classifier_background")
            cls_best = None
            cls_score = 0.0
            cls_margin = 0.0
            dropped_background = True
        if debug is not None and "classifier_diag" not in debug:
            debug["classifier_diag"] = _build_classifier_debug_diag(
                raw_cls, seg_cls, cls_best, cls_score, cls_margin, branch, branch_reason,
                raw_ran=raw_ran, raw_missing_reason=raw_missing_reason,
                seg_ran=seg_ran, seg_missing_reason=seg_missing_reason,
                dropped_background=dropped_background,
            )

        code = yolo_code
        bits: list[str] = []
        verifier_score = 0.0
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
            r306_override = bool(
                code not in ("R.306",)
                and str(cls_best.get("code")) == "R.306"
                and cls_score >= 0.90
                and cls_margin >= 0.30
                and yolo_conf < 0.75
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
                    if code_override_mode == "yolo_first":
                        score_need = 0.97 if yolo_conf >= 0.70 else 0.94
                        margin_need = 0.55 if yolo_conf >= 0.70 else 0.45
                    elif code_override_mode == "conservative":
                        score_need = 0.95 if yolo_conf >= 0.70 else 0.90
                        margin_need = 0.50 if yolo_conf >= 0.70 else 0.35
                    else:
                        score_need = 0.90 if yolo_conf >= 0.70 else 0.82
                        margin_need = 0.40 if yolo_conf >= 0.70 else 0.25
                    if code_override_mode == "yolo_only":
                        override = warning_confirmed
                    else:
                        override = warning_confirmed or (
                            cls_score >= score_need and cls_margin >= margin_need
                        )
            elif trusted_yolo:
                # A confident non-prohibitory YOLO class is usually right; only
                # a very strong QCVN257 result may override it.
                if code_override_mode == "yolo_only":
                    override = False
                elif code_override_mode == "yolo_first":
                    override = cls_score >= 0.95 and cls_margin >= 0.40
                elif code_override_mode == "conservative":
                    override = cls_score >= 0.92 and cls_margin >= 0.30
                else:
                    override = cls_score >= 0.85 and cls_margin >= 0.25
            elif code_override_mode == "yolo_only":
                # Generic cls257 override produced 1 TP / 83 detections on val.
                # Trust the detector code; value classes and specific
                # P.113/R.411 corrections are handled separately below.
                override = False
            elif code_override_mode == "yolo_first":
                # Keep the detector's code unless YOLO itself is uncertain.
                # Generic cls257 overrides were correct 0/34 times on val.
                if cls_score >= 0.90 and cls_margin >= 0.30 and yolo_conf < 0.65:
                    override = True
                elif yolo_conf < 0.50 and cls_score >= 0.65 and cls_margin >= 0.20:
                    override = True
                elif (
                    yolo_meta is not None
                    and yolo_meta["category"] == "prohibitory"
                    and yolo_conf < 0.60
                    and cls_score >= 0.80
                    and cls_margin >= 0.25
                ):
                    override = True
            elif code_override_mode == "conservative":
                if cls_score >= 0.80 and cls_margin >= 0.20:
                    override = True
                elif yolo_conf < 0.55 and cls_score >= 0.60 and cls_margin >= 0.15:
                    override = True
                elif (
                    yolo_meta is not None
                    and yolo_meta["category"] == "prohibitory"
                    and yolo_conf < 0.80
                    and cls_score >= 0.75
                    and cls_margin >= 0.20
                ):
                    override = True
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
            if r306_override:
                override = True
            if override and cls_best["code"] != code:
                code = cls_best["code"]
                bits.append("cls257")
        elif cls_best is not None and code is None:
            if cls_score >= 0.30 and cls_margin >= 0.03:
                code = cls_best["code"]
                bits.append("cls257")

        # Lớp giá trị rời rạc (P.127-20, P.115-10t, P.117-3.3m, R.306-60, …):
        # classifier đọc trực tiếp từng mức số, nhưng chỉ được ghi đè khi
        # YOLO đang ở cùng họ biển hoặc YOLO không chắc.  Crop quá nhỏ không
        # đủ pixel để phân biệt 40/50/60/80.
        value_from_classifier = False
        cls_value = VALUE_CLASSES.get(str(cls_best.get("code"))) if cls_best else None
        if cls_value is not None:
            yolo_code_s = str(yolo_code) if yolo_code else ""
            yolo_speed_codes = {
                c for c in self._detector_value_codes() if c.startswith("P.127-")
            }
            target_code = str(cls_best["code"])
            target_base = str(cls_value.get("base_code") or "")
            yolo_base = self._value_base(yolo_code_s) if yolo_code_s else ""
            yolo_value_family = bool(
                yolo_code is None
                or yolo_conf < 0.55
                or (yolo_base and target_base == yolo_base)
            )
            crop_side = int(source_min_side) if source_min_side > 0 else int(min(crop.shape[:2]))
            yolo_is_speed = yolo_code_s in yolo_speed_codes
            target_in_yolo82 = target_code in yolo_speed_codes
            allowed = False
            if yolo_value_family:
                if target_base == "P.127":
                    if yolo_is_speed and yolo_conf >= 0.60:
                        # A confident 82-class speed prediction may only move
                        # to another speed class actually present in the loaded
                        # detector and only on a sufficiently large source ROI.
                        if not target_in_yolo82 or crop_side < 28:
                            allowed = False
                        else:
                            allowed = (
                                cls_score >= 0.78
                                and cls_margin >= 0.25
                            )
                    else:
                        allowed = (
                            crop_side >= 22
                            and cls_score >= 0.50
                            and cls_margin >= 0.08
                        )
                else:
                    allowed = (
                        crop_side >= 22
                        and cls_score >= 0.50
                        and cls_margin >= 0.08
                    )
            if allowed:
                if code != target_code:
                    code = target_code
                if "cls257_value" not in bits:
                    bits.append("cls257_value")
                value_from_classifier = True

        # Guard hình học: classifier đôi khi bỏ qua chữ "t"/tam giác và nhầm
        # P.115/P.117/P.118 thành P.127-*. Chỉ sửa *họ biển*, không đụng mức số
        # mà classifier đã học (nếu top-5 có lớp con đúng họ thì dùng lớp đó).
        refiner_side = source_min_side if source_min_side > 0 else int(min(crop.shape[:2]))
        refiner_ok = bool(refiner_min_side <= 0 or refiner_side >= refiner_min_side)

        if value_from_classifier and cls_value is not None and refiner_ok:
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
                    verifier_score = float(railway["score"])

        # All-prohibitory template matcher (P.110a/P.111a/P.112/P.115/P.117/P.118 …)
        matcher_res = None
        skip_fast_matcher = bool(
            fast_mode
            and yolo_meta is not None
            and yolo_meta.get("category") != "prohibitory"
        )
        if not value_from_classifier and not skip_fast_matcher:
            try:
                matcher_res = self.prohibitory_matcher.match(crop)
            except Exception:
                matcher_res = None
        if debug is not None:
            debug["matcher"] = (
                {
                    "code": matcher_res.get("best_code"),
                    "score": round(float(matcher_res.get("best_score", 0.0)), 4),
                    "margin": round(float(matcher_res.get("margin", 0.0)), 4),
                    "scores": {
                        str(k): round(float(v), 4)
                        for k, v in sorted(
                            (matcher_res.get("scores") or {}).items(),
                            key=lambda kv: float(kv[1]),
                            reverse=True,
                        )[:5]
                    },
                }
                if matcher_res is not None
                else None
            )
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
                verifier_score = float(pv.get("score", 0.0) or 0.0)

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
        elif code and refiner_ok and (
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
                proposed_ref = str(number_ref["code"])
                if (
                    proposed_ref != code or number_ref.get("confirmed")
                ) and self._value_change_keeps_family(code, proposed_ref):
                    code = proposed_ref
                    bits.append("number_refiner")
                if number_ref.get("confirmed") and code == proposed_ref:
                    geometry_confirmed = proposed_ref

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
                    and self._value_change_keeps_family(code, suggested)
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
        if code in ("P.124c", "P.124d", "P.124e", "P.124f") and refiner_ok:
            try:
                variant = distinguish_124_variants(crop, code)
            except Exception:
                variant = None
            if variant and variant != code:
                code = variant
                bits.append("sign_symbol_refiner")
        elif code in ("P.124a", "P.137") and refiner_ok:
            try:
                variant = distinguish_uturn_split(crop)
            except Exception:
                variant = None
            if variant and variant != code:
                code = variant
                bits.append("sign_symbol_refiner")
        if code in ("P.124c", "P.124d") and refiner_ok:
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
                verifier_score = float(icon.get("score", 0.0) or 0.0)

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
                verifier_score = float(warning.get("score", 0.0) or 0.0)

        # STOP octagon
        if code is None:
            try:
                stop = self.stop_verifier.verify(crop)
            except Exception:
                stop = None
            if stop:
                code = "R.122"
                bits.append("stop_verifier")
                verifier_score = float(stop.get("score", 0.0) or 0.0)

        if code is None:
            return reject("no_code_after_verifiers")
        meta = resolve_yolo_label(code)
        if meta is None:
            return reject("unresolved_code")

        color_profile = self._sign_color_profile(crop)
        rule_score = 0.0
        if debug is not None:
            debug["color_profile"] = color_profile

        # Tilted STOP signs often include a barrier bar or painted post in the
        # YOLO box.  Retry the stop verifier on progressively tighter centre
        # crops; only accept strong octagon + red fill + white STOP blobs.
        stop_score = 0.0
        stop_probe = None
        if code not in ("R.122", "P.122") and color_profile["core_red"] >= 0.22:
            try:
                stop_probe = self.stop_verifier.verify(crop)
            except Exception:
                stop_probe = None
            if stop_probe is not None:
                stop_score = float(stop_probe.get("score", 0.0))
                if stop_score >= 0.70 and float(stop_probe.get("redfill", 0.0)) >= 0.55:
                    code = "R.122"
                    meta = resolve_yolo_label(code) or meta
                    bits.append("stop_verifier")
                    verifier_score = stop_score
                    if debug is not None:
                        debug["trace"].append({
                            "event": "stop_rescue", "score": stop_score,
                            "redfill": stop_probe.get("redfill"),
                            "white_blobs": stop_probe.get("white_blobs"),
                        })
        if debug is not None:
            debug["stop_probe"] = stop_probe

        # Fallback STOP needs a canonical octagon + classifier consensus; the
        # old fallback accepted red backgrounds and barriers as STOP.
        if fallback and "stop_verifier" in bits and code in ("R.122", "P.122"):
            ch, cw = crop.shape[:2]
            aspect = cw / float(max(1, ch))
            hsv_stop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            red_stop, _b, _y = self._hsv_masks(hsv_stop)
            red_stop = cv2.morphologyEx(
                red_stop, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
            )
            stop_metrics = self._contour_metrics(red_stop)
            stop_circularity = float((stop_metrics or {}).get("circularity", 0.0))
            cls_stop = str((cls_best or {}).get("code") or "")
            stop_cls_ok = bool(
                cls_best is not None
                and cls_stop in ("R.122", "P.122")
                and cls_score >= 0.60
            )
            if (
                not (0.80 <= aspect <= 1.25)
                or stop_metrics is None
                or stop_circularity < 0.65
                or not stop_cls_ok
            ):
                return reject("fallback_stop_unconfirmed")
            if debug is not None:
                debug["stop_fallback_check"] = {
                    "aspect": round(aspect, 3),
                    "circularity": round(stop_circularity, 3),
                    "cls_code": cls_stop,
                    "cls_score": round(float(cls_score), 4),
                }

        # A shape check can arbitrate conflicts without allowing the whole
        # classifier vocabulary to override every detector prediction.
        face = inspect_face(crop)
        face_crop_source = "padded"
        if face.shape == "blue_panel" and inner_crop is not None and inner_crop.size:
            # A saturated blue background around the 8% padding turns a blue
            # disc into a crop-filling "blue_panel".  The exact box crop keeps
            # the disc boundary separate from the padding background.
            inner_face = inspect_face(inner_crop)
            if inner_face.shape == "blue_disc":
                face = inner_face
                face_crop_source = "inner"
        cls_code = str((cls_best or {}).get("code") or "")
        face_code = ""
        if face.symbol == "W.208" and "W.208" in (code, cls_code, yolo_code):
            face_code = face.symbol
        elif face.symbol in ("P.138", "P.139") and (
            code in ("P.136", "P.138", "P.139") and
            cls_code in ("P.136", "P.138", "P.139") and cls_score >= 0.45
        ):
            face_code = face.symbol
        elif cls_score >= 0.60 and cls_margin >= 0.18 and face.supports(cls_code):
            # Geometry alone distinguishes a blue disc from a rectangular
            # panel. Two views of the same crop are not independent votes.
            same_view_label = bool(
                raw_cls and seg_cls and raw_cls["code"] == seg_cls["code"]
                and min(raw_cls["score"], seg_cls["score"]) >= 0.70
            )
            if face.symbol:
                if face.symbol == cls_code or code == cls_code:
                    face_code = cls_code
            elif face.shape in ("blue_disc", "blue_panel"):
                # Blue disc/panel is a strong, independent shape family.
                face_code = cls_code
            elif face.shape == "warning":
                if (cls_code in ("W.203a", "W.203b", "W.203c")
                        and code in ("W.203a", "W.203b", "W.203c")
                        and cls_score >= 0.95 and cls_margin >= 0.25):
                    face_code = cls_code
                elif (same_view_label and cls_score >= 0.94 and yolo_conf < 0.80):
                    face_code = cls_code
        if debug is not None:
            debug["face"] = {
                "shape": face.shape,
                "symbol": face.symbol,
                "supported": face_code,
                "crop": face_crop_source,
            }
        if face_code and (face_meta := resolve_yolo_label(face_code)):
            if code != face_code:
                code, meta = face_code, face_meta
                bits.append("face_check")
                number_value = None
            elif fallback:
                bits.append("face_check")

        # Tam giác vàng rỗng ruột: không đủ căn cứ gán bất kỳ biển cảnh báo nào.
        # Ngoại lệ: YOLO tầng 1 đã bắt được một biển cảnh báo cụ thể khác W.247
        # với conf đủ cao — giữ box đó thay vì xóa oan biển thật (nắng chói /
        # phai mực làm lõi tam giác trông rỗng), chỉ chặn gán thành W.247.
        core_ink = (
            self._triangle_core_ink(crop)
            if meta.get("category") == "warning" and face_code != "W.208"
            else 0.0
        )
        if meta.get("category") == "warning" and face_code != "W.208" and core_ink < 0.01:
            empty_shape_ok = bool(code == "W.208" and self._inverted_warning_triangle(crop))
            if empty_shape_ok:
                bits.append("inverted_triangle_geometry")
            yolo_specific_warning = bool(
                yolo_meta is not None
                and yolo_meta.get("category") == "warning"
                and yolo_code not in ("W.247", "W.208")
                and yolo_conf >= 0.55
            )
            concrete_visual = face.symbol in ("W.201a", "W.201b")
            if not empty_shape_ok and not yolo_specific_warning and not concrete_visual:
                # An upright, empty yellow triangle without specific YOLO
                # evidence is not a sign we can name (W.247 fake, blank plate).
                return reject("empty_warning_triangle")
            if yolo_specific_warning and code == "W.247":
                code = str(yolo_code)
                meta = resolve_yolo_label(code) or meta
                bits.append("warning_core_guard")
            elif concrete_visual and code != face.symbol:
                code = face.symbol
                meta = resolve_yolo_label(code) or meta
                bits.append("warning_core_guard")
            if (
                not empty_shape_ok
                and yolo_specific_warning
                and self._warning_core_really_empty(crop)
            ):
                bits.append("empty_core_review")

        # Quy tắc màu cho biển cao tốc / tiêu phản quang: classifier đôi khi
        # nhầm bảng xanh lá thành biển tốc độ, hoặc sọc vàng-đen thành DP.135.
        # Ratios are measured on the central sign face, never the padded
        # background (a blue R.303 circle with green trees must stay R.303).
        aspect_g = crop.shape[1] / float(max(1, crop.shape[0]))
        core_green = color_profile["core_green"]
        core_blue = color_profile["core_blue"]
        core_red = color_profile["core_red"]
        core_yellow = color_profile["core_yellow"]
        core_white = color_profile["core_white"]
        core_dark = color_profile["core_dark"]
        stripe_like = bool(
            code != "IE.465"
            and meta.get("category") != "warning"
            and core_yellow >= 0.24
            and core_dark >= 0.18
            and core_red < 0.05
            and core_blue < 0.05
            and aspect_g < 0.98
        )
        green_guide_like = bool(
            not str(code).startswith("IE.")
            and core_green >= 0.30
            and core_green >= max(core_blue, core_red) * 1.5
            and aspect_g >= 0.90
            and self._green_rect_closed(crop)
        )
        blue_guide_like = bool(
            core_blue >= 0.28
            and core_blue >= max(core_green, core_red) * 1.2
            and core_white >= 0.05
            and aspect_g >= 0.90
            and self._blue_rect_closed(crop)
        )
        if debug is not None:
            debug["guide_gate"] = {
                "stripe_like": stripe_like,
                "green_guide_like": green_guide_like,
                "blue_guide_like": blue_guide_like,
                "green_rect_closed": self._green_rect_closed(crop),
                "blue_rect_closed": self._blue_rect_closed(crop),
            }
        if stripe_like:
            code = "IE.465"
            meta = resolve_yolo_label(code) or meta
            bits.append("stripe_rule")
            rule_score = min(0.75, 0.45 + 0.5 * core_yellow)
        elif green_guide_like:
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
            cls_support = 0.0
            for item in (cls_best or {}).get("top", []):
                if str(item.get("code")) == code:
                    cls_support = float(item.get("score", 0.0))
                    break
            rule_score = max(cls_support, min(0.75, 0.45 + 0.5 * core_green))
        # Quy tắc nền xanh dương có chữ trắng: I.452/I.463a/I.440 dễ bị classifier
        # nhầm với I.419a/I.444. Dùng top-5 + OCR "CẦU" để chọn đúng mã.
        if (
            blue_guide_like
            and not str(code).startswith(("I.440", "I.452", "I.463a"))
        ):
            strong_guide_candidates = {
                str(item.get("code"))
                for item in (cls_best or {}).get("top", [])
                if str(item.get("code")) in ("I.440", "I.452", "I.463a")
                and float(item.get("score", 0.0)) >= 0.20
            }
            if strong_guide_candidates:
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
                cls_support = 0.0
                for item in (cls_best or {}).get("top", []):
                    if str(item.get("code")) == code:
                        cls_support = float(item.get("score", 0.0))
                        break
                rule_score = max(cls_support, min(0.75, 0.45 + 0.5 * core_blue))


        # Reject physically impossible colour/geometry (sky classed as a red sign,
        # red square borders that are not a QCVN prohibitory circle, …)
        guide_rule_hit = any(
            bit in bits for bit in ("green_guide_rule", "stripe_rule", "blue_guide_rule")
        )
        if debug is not None:
            debug["pre_gate_code"] = code
            debug["pre_gate_bits"] = list(bits)
            debug["pre_gate_cls_score"] = round(float(cls_score), 4)
            debug["pre_gate_yolo_conf"] = round(float(yolo_conf), 4)
        if not guide_rule_hit and not str(code).startswith("S.") and code not in ("P.122", "R.122"):
            if color_gate_mode == "strict":
                gate = {
                    "accepted": not self._color_is_hopeless(crop, meta),
                    "reason": "strict_gate",
                    "evidence": None,
                }
            else:
                gate = self._color_gate_decision(
                    crop,
                    meta,
                    yolo_code=yolo_code,
                    yolo_conf=yolo_conf,
                    cls_best=cls_best,
                    cls_score=cls_score,
                    cls_margin=cls_margin,
                    bits=bits,
                    touches_edge=bool(touches_edge and keep_edge_clipped),
                    fallback=fallback,
                    source_min_side=source_min_side,
                    inner_bgr=inner_crop,
                    dropped_background=dropped_background,
                )
            if debug is not None:
                debug["color_gate"] = gate
                debug["after_color_gate"] = {
                    "passed": bool(gate["accepted"]),
                    "code": code if gate["accepted"] else None,
                    "pre_gate_code": code,
                    "gate_applied": True,
                    "reason": gate.get("reason") or "",
                    "evidence": gate.get("evidence"),
                }
            if not gate["accepted"]:
                return reject("color_gate_hopeless")
            if gate.get("reason") == "small_sign_rescue":
                bits.append("small_sign_rescue")
            if gate.get("reason") == "prohibitory_red_cls_evidence":
                bits.append("color_gate_review")
        elif debug is not None:
            debug["color_gate"] = {
                "accepted": True,
                "reason": "gate_skipped",
                "evidence": None,
                "skipped_for": "guide_rule" if guide_rule_hit else "exempt_code",
            }
            debug["after_color_gate"] = {
                "passed": True,
                "code": code,
                "pre_gate_code": code,
                "gate_applied": False,
                "reason": "gate_skipped",
                "evidence": None,
            }
        if (
            meta["category"] == "prohibitory"
            and code not in ("P.122", "R.122")
            and self._red_square_corners(crop)
        ):
            return reject("red_square_not_qcvn_circle")

        # For a tiny, weak detector box require at least one view or a
        # structural check to support it when BOTH classifiers disagree.
        if (not fallback and not bits and min(crop.shape[:2]) < 28 and yolo_conf < 0.60
                and raw_cls and seg_cls and raw_cls["code"] != code and seg_cls["code"] != code
                and raw_cls["score"] >= 0.70 and seg_cls["score"] >= 0.40
                and not face.supports(code)):
            return reject("tiny_box_conflicting_views")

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
                return reject("fallback_aspect")
            matcher_ok = bool(matcher_res and matcher_res.get("best_code") == code
                              and matcher_res.get("best_score", 0.0) >= 0.50)
            if (
                "ocr_place" in bits
                and not guide_rule_hit
                and not matcher_ok
                and not str(code).startswith("S.508")
            ):
                return reject("fallback_ocr_only")
            verifier_ok = any(
                bit in bits
                for bit in (
                    "icon_verifier", "warning_verifier", "stop_verifier", "prohibitory_verifier",
                    "green_guide_rule", "stripe_rule", "blue_guide_rule", "ocr_place", "face_check",
                )
            )
            template_support = matcher_ok or verifier_ok
            if fallback_require_verifier and not template_support:
                # White auxiliary plates (S.508a/b time plates, I.449 name
                # plates) often have no red/blue template match.  Keep them
                # only when the classifier is strong; other fallback boxes
                # still require a template/verifier hit.
                auxiliary_plate = bool(
                    str(code).startswith("S.")
                    and cls_score >= 0.80
                    and cls_margin >= 0.20
                )
                if not auxiliary_plate:
                    return reject("fallback_no_verifier")
            only_cls_source = not template_support and not yolo_present
            if only_cls_source:
                # No YOLO box, no template matcher and no verifier: the box may
                # only survive if QCVN257 is overwhelmingly confident *and*
                # the strict colour/geometry gate above already passed.
                if cls_best is None or cls_score < 0.80 or cls_margin < 0.20:
                    return reject("fallback_only_cls_weak")
            else:
                need_score = 0.80 if yolo_present else 0.70
                need_margin = 0.20 if yolo_present else 0.15
                if template_support:
                    need_score = min(need_score, 0.68)
                    need_margin = min(need_margin, 0.12)
                strong = bool(
                    (cls_best is not None and cls_score >= need_score and cls_margin >= need_margin)
                    or (matcher_ok and matcher_res["best_score"] >= 0.66)
                    or verifier_ok
                )
                if not strong:
                    return reject("fallback_not_strong")
            if cls_best is not None and cls_score < 0.40 and matcher_res is None:
                return reject("fallback_cls_low")

        # Determine which branch supplied the final code and keep confidence
        # tied to that branch's own evidence.  Never lift a rule/verifier change
        # to a high score via a 0.60 floor.
        final_step = next(
            (b for b in reversed(bits) if b not in ("color_gate_review", "empty_core_review")),
            "",
        )
        cls_supports_final = bool(cls_best and cls_code == code)
        if final_step == "face_check":
            code_source = "face_check"
            evidence_score = float((matcher_res or {}).get("scores", {}).get(code, 0.0))
            if cls_supports_final:
                evidence_score = cls_score
        elif final_step == "small_sign_rescue":
            code_source = "small_sign_rescue"
            evidence_score = cls_score if cls_supports_final else yolo_conf
        elif final_step == "stop_verifier":
            code_source = "stop_verifier"
            evidence_score = verifier_score
        elif final_step in ("green_guide_rule", "stripe_rule", "blue_guide_rule"):
            code_source = "guide_rule"
            evidence_score = rule_score
        elif final_step in ("cls257", "cls257_value"):
            code_source = "cls257"
            evidence_score = cls_score
        elif final_step == "matcher":
            code_source = "matcher"
            evidence_score = float(matcher_res["best_score"]) if matcher_res else 0.0
        elif final_step in ("icon_verifier", "warning_verifier", "prohibitory_verifier"):
            code_source = "verifier"
            evidence_score = verifier_score
        elif bits:
            code_source = "postprocess"
            evidence_score = float((number_value or {}).get("confidence") or 0.0)
        else:
            code_source = "yolo" if yolo_code else "classifier"
            evidence_score = yolo_conf if yolo_code else cls_score

        confidence = max(evidence_score, yolo_conf if code == yolo_code else 0.0,
                         cls_score if cls_supports_final else 0.0)
        confidence = float(min(0.99, max(0.0, confidence)))

        unresolved_branch = branch_reason == "seg_not_decisive"
        conflict = bool(
            cls_code
            and not cls_supports_final
            and cls_score >= 0.70
            and cls_margin >= 0.20
        )
        shape_family_override = bool(
            final_step == "face_check" and not face.symbol
            and yolo_code and str(yolo_code) != str(code) and yolo_conf >= 0.80
        )
        rescue_review = "small_sign_rescue" in bits
        needs_review = bool(
            confidence < max(0.55, review_conf) or conflict or shape_family_override
            or rescue_review
            or "empty_core_review" in bits
            or "color_gate_review" in bits
            or unresolved_branch
            or (
                code_source == "guide_rule"
                and not (cls_supports_final and cls_score >= 0.75)
            )
            or (code_source == "verifier" and confidence < 0.70)
        )
        review_reason = ""
        if rescue_review:
            review_reason = "small_sign_rescue"
        elif conflict:
            review_reason = "classifier_disagrees"
        elif "empty_core_review" in bits:
            review_reason = "empty_warning_core"
        elif "color_gate_review" in bits:
            review_reason = "colour_gate_review"
        elif shape_family_override:
            review_reason = "source_disagreement"
        elif unresolved_branch:
            review_reason = "raw_and_segmentation_disagree"
        elif code_source == "guide_rule" and not cls_supports_final:
            review_reason = "colour_rule_without_classifier_support"
        elif code_source == "verifier" and confidence < 0.70:
            review_reason = "low_confidence"
        elif confidence < max(0.55, review_conf):
            review_reason = "low_confidence"
        verified = bool(confidence >= 0.55 and not needs_review)
        if debug is not None:
            debug.update({
                "code_source": code_source,
                "evidence_score": round(float(evidence_score), 4),
                "final_code": code,
                "confidence": round(float(confidence), 4),
                "needs_review": needs_review,
                "review_reason": review_reason,
                "bits": list(bits),
                "status": "accepted",
            })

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
            "cls_code": cls_code,
            "matcher_code": str(matcher_res.get("best_code") or "") if matcher_res else "",
            "matcher_score": float(matcher_res["best_score"]) if matcher_res else 0.0,
            "bits": bits,
            "top3": self._top3_entries(code, confidence, cls_best),
            "value": value,
            "yolo_label": yolo_label,
            "verified": verified,
            "needs_review": needs_review,
            "review_reason": review_reason,
            "code_source": code_source,
            "branch": branch,
            "face_shape": face.shape,
            "face_symbol": face.symbol,
            "score_source": round(float(evidence_score), 4),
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
        min_box_side: int = 20,
        color_gate_mode: str = "graded",
        keep_edge_clipped: bool = True,
        code_override_mode: str = "current",
        refiner_min_side: int = 0,
        fast_stream: bool = False,
        debug: list[dict[str, Any]] | None = None,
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
            frame_size=(w, h), tag="base", min_box_side=min_box_side, debug=debug,
        )

        if enable_multiscale:
            hi_imgsz = 960 if imgsz < 960 else (1280 if imgsz < 1280 else imgsz)
            if hi_imgsz > imgsz:
                self._add_uncovered_proposals(
                    proposals,
                    self._predict_yolo_boxes(
                        bgr_img, max(0.22, conf_thresh * 0.92), iou_thresh, hi_imgsz,
                        agnostic_nms, frame_size=(w, h), tag="multiscale",
                        min_box_side=min_box_side, debug=debug,
                    ),
                    coverage_thresh=0.55,
                    debug=debug,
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
                    min_box_side=min_box_side, debug=debug,
                ))
            self._add_uncovered_proposals(proposals, tile_props, coverage_thresh=0.45, debug=debug)

        proposals = self._dedup_proposals(
            proposals, iou_thresh=0.45, debug=debug
        )[:32]
        out: list[dict[str, Any]] = []
        for prop in proposals:
            x1, y1, x2, y2 = prop["bbox"]
            mapped = self._padded_box_from_source(source, prop["bbox"], (h, w), pad_ratio=0.08)
            source_h, source_w = source.shape[:2]
            sx, sy = source_w / float(max(1, w)), source_h / float(max(1, h))
            bx1, by1, bx2, by2 = prop["bbox"]
            source_side = int(min((bx2 - bx1) * sx, (by2 - by1) * sy))
            source_bbox_raw = [
                round(bx1 * sx, 2), round(by1 * sy, 2),
                round(bx2 * sx, 2), round(by2 * sy, 2),
            ]
            source_size_raw = [
                round((bx2 - bx1) * sx, 2), round((by2 - by1) * sy, 2),
            ]
            touches_edge = bool(
                bx1 * sx <= 2.0
                or by1 * sy <= 2.0
                or bx2 * sx >= source_w - 2.0
                or by2 * sy >= source_h - 2.0
            )
            label_meta = resolve_yolo_label(prop["label"])
            yolo_code = label_meta["code"] if label_meta else None
            entry: dict[str, Any] | None = None
            if debug is not None:
                entry = {
                    "source": "yolo",
                    "tag": prop.get("tag", "base"),
                    "proposal_id": prop.get("proposal_id"),
                    "analysis": True,
                    "det_bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "det_size_px": [int(bx2 - bx1), int(by2 - by1)],
                    "det_frame_shape": [int(h), int(w)],
                    "source_shape": [int(source_h), int(source_w)],
                    "source_scale": list(mapped[1]) if mapped else [round(sx, 6), round(sy, 6)],
                    "source_bbox_raw": source_bbox_raw,
                    "source_size_raw": source_size_raw,
                    "crop_box": list(mapped[0]) if mapped else None,
                    "yolo_code": yolo_code,
                    "label": prop["label"],
                    "yolo_label": prop["label"],
                    "yolo_conf": round(float(prop["conf"]), 4),
                    "source_min_side": source_side,
                    "touches_edge": touches_edge,
                    "status": "pending",
                }
                debug.append(entry)
            crop = self._crop_from_source(source, prop["bbox"], (h, w), pad_ratio=0.08)
            if crop is None or min(crop.shape[:2]) < 16:
                if entry is not None:
                    entry["status"] = "rejected"
                    entry["reject_reason"] = "crop_too_small"
                continue
            if entry is not None:
                entry["crop_shape"] = list(crop.shape[:2])
                entry["padding_diag"] = self._debug_padding_diag(
                    source, prop["bbox"], (h, w), crop,
                    mapped[0] if mapped else None,
                    mapped[1] if mapped else (sx, sy),
                    label_meta,
                )
                if self._debug_images:
                    entry["crop_data_url"] = encode_jpeg_data_url(crop, 80)
            if not self._crop_has_sign_structure(crop):
                if entry is not None:
                    entry["status"] = "rejected"
                    entry["reject_reason"] = "no_sign_structure"
                continue
            inner_crop = None
            exact = self._source_box_exact(source, prop["bbox"], (h, w))
            if exact is not None:
                ix1, iy1, ix2, iy2 = exact[0]
                if ix2 > ix1 and iy2 > iy1:
                    inner_crop = source[iy1:iy2, ix1:ix2].copy()
            analysis_debug = entry if entry is not None else None
            analysis = self._analyze_crop(
                crop, yolo_code=yolo_code, yolo_conf=prop["conf"],
                yolo_label=prop["label"], review_conf=review_conf,
                touches_edge=touches_edge,
                color_gate_mode=color_gate_mode,
                keep_edge_clipped=keep_edge_clipped,
                code_override_mode=code_override_mode,
                refiner_min_side=refiner_min_side,
                fast_mode=fast_stream,
                source_min_side=source_side,
                debug=analysis_debug,
                inner_crop=inner_crop,
            )
            if entry is not None and analysis_debug is not None:
                pre_code = entry.get("pre_gate_code")
                if pre_code and pre_code != yolo_code:
                    pre_meta = resolve_yolo_label(pre_code)
                    if (pre_meta or {}).get("code") != (label_meta or {}).get("code"):
                        entry["padding_diag"] = self._debug_padding_diag(
                            source, prop["bbox"], (h, w), crop,
                            mapped[0] if mapped else None,
                            mapped[1] if mapped else (sx, sy),
                            pre_meta,
                        )
            if analysis is None:
                continue
            if entry is not None:
                entry.update({
                    "final_code": analysis["code"],
                    "confidence": round(float(analysis["confidence"]), 4),
                    "bits": list(analysis["bits"]),
                    "verified": bool(analysis.get("verified", False)),
                    "needs_review": bool(analysis.get("needs_review", False)),
                    "code_source": analysis.get("code_source"),
                    "branch": analysis.get("branch"),
                })
            extras = {
                "verified": bool(analysis.get("verified", analysis["confidence"] >= 0.55)),
                "needs_review": bool(analysis.get("needs_review", analysis["confidence"] < review_conf)),
                "review_reason": analysis.get("review_reason", ""),
                "value_text": (analysis["value"] or {}).get("text", ""),
                "value": (analysis["value"] or {}).get("value", ""),
                "value_confidence": (analysis["value"] or {}).get("confidence"),
                "detection_reason": ",".join(analysis["bits"]),
                "classifier_score": round(float(analysis["cls_score"]), 3),
                "matcher_score": round(float(analysis["matcher_score"]), 3),
                "code_source": analysis.get("code_source", ""),
                "_proposal_id": prop.get("proposal_id"),
            }
            source_engine = "YOLO + postprocess" if analysis["bits"] else "YOLO"
            det = self._make_detection(
                analysis["code"], analysis["confidence"], prop["bbox"], (h, w),
                prop["cls_id"], source_engine, roi_bgr=crop,
                top3=analysis["top3"], extras=extras,
                source_min_side=source_side,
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

    @staticmethod
    def _plate_below_yolo(
        box: list[int] | tuple[int, ...],
        yolo_boxes: list[list[int] | tuple[int, ...]],
    ) -> bool:
        """True when an auxiliary S.508 plate sits directly under a YOLO sign."""
        bx1, by1, bx2, by2 = [float(v) for v in box]
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        for ybox in yolo_boxes:
            yx1, yy1, yx2, yy2 = [float(v) for v in ybox]
            yw, yh = max(1.0, yx2 - yx1), max(1.0, yy2 - yy1)
            inter_x = max(0.0, min(bx2, yx2) - max(bx1, yx1))
            if inter_x < 0.30 * min(bw, yw):
                continue
            gap = by1 - yy2
            if -0.15 * max(bh, yh) <= gap <= 1.5 * max(bh, yh):
                return True
        return False

    @staticmethod
    def _looks_like_board_layout(
        yolo_boxes: list[list[int] | tuple[int, ...]],
        frame_shape: tuple[int, int],
    ) -> bool:
        """True when existing boxes form at least a 2x3 regular sign board grid."""
        if len(yolo_boxes) < 6:
            return False
        fh, fw = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
        xs = sorted((float(b[0]) + float(b[2])) / 2.0 for b in yolo_boxes)
        ys = sorted((float(b[1]) + float(b[3])) / 2.0 for b in yolo_boxes)

        def clusters(values: list[float], tol: float) -> list[list[float]]:
            groups: list[list[float]] = []
            for value in values:
                if not groups or value - groups[-1][-1] > tol:
                    groups.append([value])
                else:
                    groups[-1].append(value)
            return groups

        row_groups = clusters(ys, 0.12 * fh)
        col_groups = clusters(xs, 0.10 * fw)
        if len(row_groups) < 2 or len(col_groups) < 3:
            return False
        row_centres = [sum(g) / len(g) for g in row_groups]
        row_counts = [
            sum(1 for v in ys if abs(v - centre) <= 0.12 * fh)
            for centre in row_centres
        ]
        return sum(1 for count in row_counts if count >= 2) >= 2

    def _fallback_context_decision(
        self,
        analysis: dict[str, Any],
        crop: np.ndarray,
        box: list[int] | tuple[int, ...],
        frame_shape: tuple[int, int],
        existing_detections: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """Keep fallback boxes on street scenes only with strong context support."""
        code = str(analysis.get("code") or "")
        bits = set(analysis.get("bits") or [])
        if code.startswith("S.508"):
            value = analysis.get("value") or {}
            plate_text = str(
                value.get("text") or analysis.get("value_text") or ""
            ).strip()
            valid_time = bool(re.search(r"\d{1,2}\s*[:hH]\s*\d{2}", plate_text))
            yolo_boxes = [
                det.get("bbox_px")
                for det in existing_detections
                if det.get("bbox_px")
            ]
            if not valid_time:
                return False, "fallback_plate_without_valid_time"
            if not yolo_boxes or self._plate_below_yolo(box, yolo_boxes):
                return True, ""
            return False, "fallback_plate_position"
        if not existing_detections:
            return True, ""
        yolo_boxes = [
            det.get("bbox_px")
            for det in existing_detections
            if det.get("bbox_px")
        ]
        if not yolo_boxes:
            return True, ""
        near = self._near_yolo_sign(box, yolo_boxes, frame_shape)
        board_like = self._looks_like_board_layout(yolo_boxes, frame_shape)
        if (
            code == "W.208"
            and self._inverted_warning_triangle(crop)
            and near
        ):
            return True, ""
        if code in ("R.122", "P.122") and "stop_verifier" in bits:
            stop_cls_code = str(analysis.get("cls_code") or "")
            stop_cls_score = float(analysis.get("cls_score") or 0.0)
            if stop_cls_code not in ("R.122", "P.122") or stop_cls_score < 0.60:
                return False, "fallback_stop_cls_missing"
            if near:
                return True, ""
            return False, "fallback_stop_outside_context"
        if bits & {"ocr_place", "green_guide_rule", "blue_guide_rule", "stripe_rule"}:
            return False, "fallback_guide_with_yolo"
        if (
            board_like
            and near
            and code in ("R.308a", "R.308b", "R.301f")
            and str(analysis.get("face_shape") or "") == "blue_disc"
        ):
            return True, ""
        meta = resolve_yolo_label(code)
        category = str((meta or {}).get("category") or "")
        if category not in ("prohibitory", "warning"):
            return False, "fallback_category_with_yolo"
        if not near:
            return False, "fallback_outside_context"
        matcher_score = float(analysis.get("matcher_score") or 0.0)
        cls_score = float(analysis.get("cls_score") or 0.0)
        matcher_code = str(analysis.get("matcher_code") or "")
        cls_code = str(analysis.get("cls_code") or "")
        if (
            matcher_code == code
            and cls_code == code
            and matcher_score >= 0.65
            and cls_score >= 0.75
        ):
            return True, ""
        return False, "fallback_consensus_missing"

    def _run_fallback_detections(
        self,
        detect_img: np.ndarray,
        masks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        classify_src: np.ndarray,
        existing_detections: list[dict[str, Any]],
        review_conf: float = 0.55,
        restrict_to_yolo_context: bool = False,
        color_gate_mode: str = "graded",
        keep_edge_clipped: bool = True,
        fallback_require_verifier: bool = False,
        code_override_mode: str = "current",
        refiner_min_side: int = 0,
        debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        h, w = detect_img.shape[:2]
        yolo_boxes = [det.get("bbox_px") for det in existing_detections if det.get("bbox_px")]
        restrict_context = bool(restrict_to_yolo_context and yolo_boxes)
        source_h, source_w = classify_src.shape[:2]
        sx, sy = source_w / float(max(1, w)), source_h / float(max(1, h))
        out: list[dict[str, Any]] = []
        for box in self._fallback_boxes(detect_img, masks):
            proposal_id = self._next_proposal_id()
            bx1, by1, bx2, by2 = box
            source_side = int(min((bx2 - bx1) * sx, (by2 - by1) * sy))
            source_bbox_raw = [
                round(bx1 * sx, 2), round(by1 * sy, 2),
                round(bx2 * sx, 2), round(by2 * sy, 2),
            ]
            source_size_raw = [
                round((bx2 - bx1) * sx, 2), round((by2 - by1) * sy, 2),
            ]
            touches_edge = bool(
                bx1 * sx <= 2.0
                or by1 * sy <= 2.0
                or bx2 * sx >= source_w - 2.0
                or by2 * sy >= source_h - 2.0
            )
            entry: dict[str, Any] | None = None
            if debug is not None:
                mapped = self._padded_box_from_source(classify_src, box, (h, w), pad_ratio=0.10)
                entry = {
                    "source": "fallback",
                    "tag": "fallback",
                    "proposal_id": proposal_id,
                    "analysis": True,
                    "det_bbox": [int(v) for v in box],
                    "det_size_px": [int(bx2 - bx1), int(by2 - by1)],
                    "det_frame_shape": [int(h), int(w)],
                    "source_shape": [int(source_h), int(source_w)],
                    "source_scale": list(mapped[1]) if mapped else [round(sx, 6), round(sy, 6)],
                    "source_bbox_raw": source_bbox_raw,
                    "source_size_raw": source_size_raw,
                    "crop_box": list(mapped[0]) if mapped else None,
                    "source_min_side": source_side,
                    "touches_edge": touches_edge,
                    "status": "pending",
                }
                debug.append(entry)
            if restrict_context and not self._near_yolo_sign(box, yolo_boxes, (h, w)):
                if entry is not None:
                    entry.update({"status": "rejected", "reject_reason": "outside_yolo_context"})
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
                if entry is not None:
                    entry.update({"status": "rejected", "reject_reason": "overlaps_existing"})
                continue
            crop = self._crop_from_source(classify_src, box, (h, w), pad_ratio=0.10)
            if crop is None or min(crop.shape[:2]) < 18:
                if entry is not None:
                    entry.update({"status": "rejected", "reject_reason": "crop_too_small"})
                continue
            if not self._crop_has_sign_structure(crop):
                if entry is not None:
                    entry.update({"status": "rejected", "reject_reason": "no_sign_structure"})
                continue
            inner_crop = None
            exact = self._source_box_exact(classify_src, box, (h, w))
            if exact is not None:
                ix1, iy1, ix2, iy2 = exact[0]
                if ix2 > ix1 and iy2 > iy1:
                    inner_crop = classify_src[iy1:iy2, ix1:ix2].copy()
            if entry is not None:
                entry["crop_shape"] = list(crop.shape[:2])
                mapped = self._padded_box_from_source(classify_src, box, (h, w), pad_ratio=0.10)
                entry["padding_diag"] = self._debug_padding_diag(
                    classify_src, box, (h, w), crop,
                    mapped[0] if mapped else None,
                    mapped[1] if mapped else (sx, sy),
                    None,
                )
                if self._debug_images:
                    entry["crop_data_url"] = encode_jpeg_data_url(crop, 80)
            analysis = self._analyze_crop(
                crop, yolo_code=None, yolo_conf=0.0, fallback=True,
                yolo_present=bool(existing_detections),
                review_conf=review_conf,
                touches_edge=touches_edge,
                color_gate_mode=color_gate_mode,
                keep_edge_clipped=keep_edge_clipped,
                fallback_require_verifier=fallback_require_verifier,
                code_override_mode=code_override_mode,
                refiner_min_side=refiner_min_side,
                source_min_side=source_side,
                debug=entry,
                inner_crop=inner_crop,
            )
            if analysis is None:
                continue
            fallback_allowed, fallback_reject = self._fallback_context_decision(
                analysis, crop, box, (h, w), existing_detections
            )
            if not fallback_allowed:
                if entry is not None:
                    entry.update({
                        "final_code": analysis["code"],
                        "status": "rejected",
                        "reject_reason": fallback_reject,
                        "cls_code": analysis.get("cls_code"),
                        "cls_score": analysis.get("cls_score"),
                        "matcher_code": analysis.get("matcher_code"),
                        "matcher_score": analysis.get("matcher_score"),
                        "bits": list(analysis.get("bits") or []),
                        "reject_context": {
                            "yolo_present": bool(existing_detections),
                            "cls_code": analysis.get("cls_code"),
                            "cls_score": analysis.get("cls_score"),
                            "matcher_code": analysis.get("matcher_code"),
                            "matcher_score": analysis.get("matcher_score"),
                            "face_shape": analysis.get("face_shape"),
                            "face_symbol": analysis.get("face_symbol"),
                        },
                    })
                continue
            if entry is not None:
                entry.update({
                    "final_code": analysis["code"],
                    "confidence": round(float(analysis["confidence"]), 4),
                    "bits": list(analysis["bits"]),
                    "verified": bool(analysis.get("verified", False)),
                    "needs_review": bool(analysis.get("needs_review", False)),
                    "code_source": analysis.get("code_source"),
                    "branch": analysis.get("branch"),
                })
            extras = {
                "verified": bool(analysis.get("verified", analysis["confidence"] >= 0.55)),
                "needs_review": bool(analysis.get("needs_review", analysis["confidence"] < review_conf)),
                "review_reason": analysis.get("review_reason", ""),
                "value_text": (analysis["value"] or {}).get("text", ""),
                "value": (analysis["value"] or {}).get("value", ""),
                "value_confidence": (analysis["value"] or {}).get("confidence"),
                "detection_reason": ",".join(analysis["bits"]),
                "classifier_score": round(float(analysis["cls_score"]), 3),
                "matcher_score": round(float(analysis["matcher_score"]), 3),
                "code_source": analysis.get("code_source", ""),
                "_proposal_id": proposal_id,
            }
            det = self._make_detection(
                analysis["code"], analysis["confidence"], box, (h, w),
                None, "QCVN fallback", roi_bgr=crop,
                top3=analysis["top3"], extras=extras,
                source_min_side=source_side,
            )
            if det is not None:
                out.append(det)
            if len(out) >= 8:
                break
        return out

    @staticmethod
    def _merge_detections(
        detections: list[dict[str, Any]],
        iou_thresh: float = 0.55,
        debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        ordered = sorted(
            detections,
            key=lambda d: (bool(d.get("verified", True)), float(d.get("confidence", 0.0))),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for det in ordered:
            box = det.get("bbox_px")
            if not box or len(box) != 4:
                if debug is not None:
                    debug.append({
                        "source": "merge",
                        "proposal_id": det.get("_proposal_id"),
                        "det_bbox": list(box or []),
                        "final_code": det.get("code"),
                        "status": "rejected",
                        "reject_reason": "invalid_bbox",
                    })
                continue
            area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            duplicate = False
            duplicate_reason = ""
            for other in kept:
                obox = other["bbox_px"]
                o_area = max(1.0, float((obox[2] - obox[0]) * (obox[3] - obox[1])))
                inter = max(0, min(box[2], obox[2]) - max(box[0], obox[0])) * max(
                    0, min(box[3], obox[3]) - max(box[1], obox[1])
                )
                if TrafficSignVisionEngine._iou_xyxy(box, obox) > iou_thresh:
                    duplicate = True
                    duplicate_reason = "iou"
                    break
                if inter / max(1.0, min(area, o_area)) > 0.82:
                    duplicate = True
                    duplicate_reason = "containment"
                    break
            if not duplicate:
                kept.append(det)
            elif debug is not None:
                debug.append({
                    "source": "merge",
                    "proposal_id": det.get("_proposal_id"),
                    "det_bbox": [int(v) for v in box],
                    "final_code": det.get("code"),
                    "confidence": det.get("confidence"),
                    "status": "rejected",
                    "reject_reason": f"merge_{duplicate_reason}",
                })
        kept.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        return kept

    @staticmethod
    def _board_detection_candidates(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep review-only small-sign rescues out of board grid inference.

        A rescue box is unconfirmed and tiny; letting it shift the median box
        size can change the board/review flags of existing detections.
        """
        return [
            det for det in detections
            if "small_sign_rescue" not in str(det.get("detection_reason") or "").split(",")
        ]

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
        inner_v = inner[:, :, 2]
        inner_s = inner[:, :, 1]
        # Nền vàng của chính biển dưới nắng có thể rất sáng (V≈200–245).
        # Dùng tương phản tương đối thay vì chỉ ngưỡng tuyệt đối V<95 để giữ
        # nét biểu tượng đã phai mực (V≈100–150) thay vì coi là tam giác rỗng.
        yellow_v = inner_v[yellow_core > 0]
        v_med = float(np.median(yellow_v)) if yellow_v.size else float(np.median(inner_v))
        v_thresh = max(95.0, v_med - 38.0)
        absolute_ink = (inner_v < 95.0) & (inner_s < 175)
        relative_ink = (inner_v < v_thresh) & (inner_s < 175)
        # Tam giác vàng rỗng đồng nhất không có biểu tượng: bỏ qua các dao động
        # sáng rất nhỏ của cảm biến khi lõi gần như phẳng.
        core_std = float(np.std(inner_v))
        dark = absolute_ink if core_std < 12.0 else (absolute_ink | relative_ink)
        return float(np.count_nonzero(dark)) / float(dark.size)

    @staticmethod
    def _warning_core_really_empty(roi_bgr: np.ndarray) -> bool:
        """True only for a large, genuinely flat/empty yellow warning core.

        Small crops (<36 px) lose the symbol after morphological closing, and a
        faded symbol can still be readable from relative contrast.  Require both
        near-zero ink and a flat V distribution compared with the yellow face.
        """
        if roi_bgr is None or roi_bgr.size == 0 or min(roi_bgr.shape[:2]) < 36:
            return False
        if TrafficSignVisionEngine._triangle_core_ink(roi_bgr) >= 0.006:
            return False
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        x, y, bw, bh = metrics["bbox"]
        cx1, cx2 = x + int(0.30 * bw), x + int(0.70 * bw)
        cy1, cy2 = y + int(0.32 * bh), y + int(0.80 * bh)
        inner = hsv[cy1:cy2, cx1:cx2]
        yellow_core = yellow[cy1:cy2, cx1:cx2]
        if inner.size == 0 or yellow_core.size == 0:
            return False
        yellow_ratio = float(np.count_nonzero(yellow_core)) / float(yellow_core.size)
        if yellow_ratio < 0.12:
            return False
        inner_v = inner[:, :, 2].astype(np.float32)
        v10 = float(np.percentile(inner_v, 10))
        v90 = float(np.percentile(inner_v, 90))
        contrast = (v90 - v10) / max(1.0, v90)
        return bool(contrast < 0.20)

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
    def _relaxed_color_metrics(roi_bgr: np.ndarray) -> dict[str, float]:
        """Colour coverage with tolerant HSV thresholds (haze/underexposure).

        The strict QCVN masks require saturated colours.  Real uploads include
        low-contrast or hazy photos where a red ring is dark maroon (S≈16).
        These ratios are only evidence, never a replacement for the strict
        gate or the negative controls.
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 35, 25]), np.array([16, 255, 255])),
            cv2.inRange(hsv, np.array([160, 35, 25]), np.array([180, 255, 255])),
        )
        blue = cv2.inRange(hsv, np.array([90, 35, 25]), np.array([142, 255, 255]))
        warm = cv2.inRange(hsv, np.array([5, 45, 35]), np.array([38, 255, 255]))
        green = cv2.inRange(hsv, np.array([35, 35, 25]), np.array([92, 255, 255]))
        white = cv2.inRange(hsv, np.array([0, 0, 120]), np.array([180, 80, 255]))
        h, w = roi_bgr.shape[:2]
        mx, my = int(0.18 * w), int(0.18 * h)
        core = (slice(my, h - my), slice(mx, w - mx))
        core_total = float(max(1, (h - 2 * my) * (w - 2 * mx)))
        total = float(max(1, h * w))
        return {
            "red_core": float(np.count_nonzero(red[core])) / core_total,
            "blue_core": float(np.count_nonzero(blue[core])) / core_total,
            "warm_core": float(np.count_nonzero(warm[core])) / core_total,
            "green_core": float(np.count_nonzero(green[core])) / core_total,
            "white_core": float(np.count_nonzero(white[core])) / core_total,
            "red": float(np.count_nonzero(red)) / total,
            "blue": float(np.count_nonzero(blue)) / total,
            "warm": float(np.count_nonzero(warm)) / total,
            "green": float(np.count_nonzero(green)) / total,
            "white": float(np.count_nonzero(white)) / total,
        }

    @staticmethod
    def _inverted_warning_triangle(roi_bgr: np.ndarray) -> bool:
        """True for the empty inverted triangle of W.208 (give-way shape).

        Requires a closed red border, a wide top edge, a narrow bottom apex and
        a yellow core.  It deliberately does not require black ink: W.208 is
        empty inside the yellow face.
        """
        if roi_bgr is None or roi_bgr.size == 0 or min(roi_bgr.shape[:2]) < 20:
            return False
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, _blue, yellow = TrafficSignVisionEngine._hsv_masks(hsv)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        x, y, bw, bh = metrics["bbox"]
        if bw < 16 or bh < 14 or not (0.70 <= bw / float(max(1, bh)) <= 1.45):
            return False
        if not (0.34 <= metrics["extent"] <= 0.72) or metrics["solidity"] < 0.72:
            return False
        if not (3 <= metrics["vertices"] <= 6):
            return False
        polygon = cv2.approxPolyDP(metrics["contour"], 0.05 * cv2.arcLength(metrics["contour"], True), True)
        pts = polygon[:, 0, :]
        if len(pts) != 3:
            return False
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        top = pts[pts[:, 1] <= ymin + 0.25 * bh]
        bottom = pts[pts[:, 1] >= ymax - 0.25 * bh]
        if len(top) != 2 or len(bottom) != 1:
            return False
        apex_x = float(bottom[0][0]) - x
        if abs(apex_x / float(max(1, bw)) - 0.5) > 0.24:
            return False
        core = yellow[y + int(0.28 * bh):y + int(0.62 * bh), x + int(0.22 * bw):x + int(0.78 * bw)]
        if core.size == 0 or float(np.count_nonzero(core)) / float(core.size) < 0.20:
            return False
        inner = hsv[y + int(0.30 * bh):y + int(0.62 * bh), x + int(0.24 * bw):x + int(0.76 * bw)]
        if inner.size == 0:
            return False
        dark_ratio = float(np.count_nonzero(inner[:, :, 2] < 100)) / float(inner.shape[0] * inner.shape[1])
        return dark_ratio < 0.06

    @staticmethod
    def _relaxed_red_ring_closed(roi_bgr: np.ndarray) -> bool:
        """Like ``_red_ring_closed`` but tolerant of haze/underexposure.

        A solid red blob (car body, tail-light, painted logo) has a red centre
        and is rejected; a QCVN red ring has a non-red core.
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 35, 25]), np.array([16, 255, 255])),
            cv2.inRange(hsv, np.array([160, 35, 25]), np.array([180, 255, 255])),
        )
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        if metrics["extent"] < 0.40 or metrics["circularity"] < 0.30 or metrics["solidity"] < 0.60:
            return False
        x, y, bw, bh = metrics["bbox"]
        center = red[y + int(0.30 * bh):y + int(0.70 * bh), x + int(0.30 * bw):x + int(0.70 * bw)]
        if center.size == 0:
            return False
        center_red = float(np.count_nonzero(center)) / float(center.size)
        return center_red < 0.70

    @staticmethod
    def _relaxed_red_sign_shape(roi_bgr: np.ndarray) -> bool:
        """Sign-like red shape for hazy photos, without accepting car bodies.

        Requires either a closed ring (non-red centre) or a roughly square
        round/octagonal contour.  A wide red rectangle (car body/billboard)
        fails the aspect test, and a solid red square is rejected later by
        ``_red_square_corners``.
        """
        if TrafficSignVisionEngine._relaxed_red_ring_closed(roi_bgr):
            return True
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 35, 25]), np.array([16, 255, 255])),
            cv2.inRange(hsv, np.array([160, 35, 25]), np.array([180, 255, 255])),
        )
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        metrics = TrafficSignVisionEngine._contour_metrics(red)
        if metrics is None:
            return False
        _x, _y, bw, bh = metrics["bbox"]
        aspect = bw / float(max(1, bh))
        if not (0.65 <= aspect <= 1.45):
            return False
        if metrics["extent"] < 0.45 or metrics["solidity"] < 0.65:
            return False
        return metrics["vertices"] >= 5 or metrics["circularity"] >= 0.35

    @staticmethod
    def _small_sign_rescue_evidence(
        *,
        code: str,
        category: str,
        cls_best: dict[str, Any] | None,
        cls_score: float,
        cls_margin: float,
        inner_bgr: np.ndarray | None,
        source_min_side: int,
        yolo_code: str | None,
        fallback: bool,
        dropped_background: bool,
    ) -> dict[str, Any] | None:
        """Extra evidence for tiny YOLO proposals rejected only by the colour gate.

        This never disables the gate and never turns a candidate into a
        verified detection: every rescued candidate is returned for review.
        Colour is measured on the exact (unpadded) source box so background
        dilution from the padded crop cannot manufacture evidence.
        """
        if fallback or not yolo_code or cls_best is None or dropped_background:
            return None
        if source_min_side <= 0 or source_min_side >= 20:
            return None
        if inner_bgr is None or inner_bgr.size == 0 or min(inner_bgr.shape[:2]) < 2:
            return None
        cls_code = str(cls_best.get("code") or "")
        if not cls_code or cls_code.lower() == "background":
            return None
        inner = TrafficSignVisionEngine._relaxed_color_metrics(inner_bgr)
        red = float(inner.get("red_core", 0.0))
        blue = float(inner.get("blue_core", 0.0))
        warm = float(inner.get("warm_core", 0.0))
        green = float(inner.get("green_core", 0.0))
        white = float(inner.get("white_core", 0.0))
        if category == "prohibitory":
            if code.startswith(("P.130", "P.131")):
                colour_ok = blue >= 0.15 or red >= 0.08
            elif code.startswith("P.127-"):
                colour_ok = (
                    red >= 0.05 or blue >= 0.15
                    or (white >= 0.50 and cls_score >= 0.85 and cls_margin >= 0.30)
                )
            else:
                colour_ok = (red >= 0.05 and white >= 0.10) or (
                    blue >= 0.15 and white >= 0.10
                )
        elif category == "warning":
            colour_ok = red >= 0.06 and warm >= 0.10
        elif category == "mandatory":
            colour_ok = blue >= 0.08
        elif category == "informatory":
            colour_ok = blue >= 0.10 or green >= 0.10
        else:
            colour_ok = False
        relaxed_round = {k: round(float(v), 4) for k, v in inner.items()}
        # Path A: the classifier independently confirms the exact code with a
        # trustworthy score/margin and the exact-box colour matches the family.
        if (
            cls_code == code
            and cls_score >= 0.55
            and cls_margin >= 0.05
            and colour_ok
        ):
            return {
                "path": "classifier_colour",
                "colour_ok": True,
                "inner_relaxed": relaxed_round,
                "cls_code": cls_code,
                "cls_score": round(float(cls_score), 4),
                "cls_margin": round(float(cls_margin), 4),
            }
        # Path B: mandatory blue disc.  A classifier that reads another
        # direction (or family) must not lend its score to the detector code;
        # only direct face colour/shape evidence is used here, and the crop
        # must still be non-background for the classifier.
        if category == "mandatory" and code.startswith(("R.30", "R.31")):
            h, w = inner_bgr.shape[:2]
            aspect = w / float(max(1, h))
            if (
                blue >= 0.80
                and 0.02 <= white <= 0.45
                and red <= 0.10
                and warm <= 0.15
                and 0.65 <= aspect <= 1.50
            ):
                return {
                    "path": "blue_disc_colour",
                    "colour_ok": True,
                    "inner_relaxed": relaxed_round,
                    "cls_code": cls_code,
                    "cls_score": round(float(cls_score), 4),
                    "cls_margin": round(float(cls_margin), 4),
                    "note": "classifier code/score not used for verification",
                }
        return None

    def _color_gate_decision(
        self,
        roi_bgr: np.ndarray,
        meta: dict[str, Any],
        *,
        yolo_code: str | None,
        yolo_conf: float,
        cls_best: dict[str, Any] | None,
        cls_score: float,
        cls_margin: float,
        bits: list[str],
        touches_edge: bool,
        fallback: bool,
        source_min_side: int = 0,
        inner_bgr: np.ndarray | None = None,
        dropped_background: bool = False,
    ) -> dict[str, Any]:
        """Evidence-aware colour/geometry gate.

        The strict gate is still evaluated first.  A proposal that fails it can
        only survive when independent evidence (YOLO + QCVN257 agreement, a
        template/verifier hit, or a high-confidence YOLO sign with consistent
        colour) supports it.  This avoids a blanket disable of the gate.
        """
        strict_hopeless = TrafficSignVisionEngine._color_is_hopeless(roi_bgr, meta)
        if not strict_hopeless:
            return {"accepted": True, "reason": "strict_gate_passed", "evidence": 3}
        relaxed = TrafficSignVisionEngine._relaxed_color_metrics(roi_bgr)
        category = str(meta.get("category") or "")
        code = str(meta.get("code") or "")
        cls_code = str((cls_best or {}).get("code") or "")
        cls_agrees = bool(cls_best is not None and cls_code == code)
        verifier_hit = any(
            bit in bits
            for bit in (
                "matcher", "icon_verifier", "warning_verifier", "stop_verifier", "face_check",
                "prohibitory_verifier",
            )
        )
        if fallback:
            # Fallback has no YOLO box; a confident classifier alone is not
            # enough to override the strict colour gate (tail-lights, red
            # plastic, painted logos).  Only a QCVN template/verifier may.
            evidence = 3 if verifier_hit else 0
        elif verifier_hit:
            evidence = 3
        elif (
            yolo_conf >= 0.60
            and cls_best is not None
            and cls_agrees
            and cls_score >= 0.55
            and cls_margin >= 0.05
        ):
            evidence = 2
        elif (
            yolo_conf >= 0.75
            and cls_score >= 0.30
            and max(relaxed["red_core"], relaxed["blue_core"], relaxed["warm_core"]) >= 0.15
        ):
            evidence = 1
        elif (
            touches_edge
            and yolo_conf >= 0.60
            and cls_agrees
            and cls_score >= 0.50
        ):
            evidence = 1
        else:
            evidence = 0

        accepted = False
        reason = "no_independent_evidence"
        if evidence > 0:
            crop_side = min(roi_bgr.shape[:2])
            colour_signal = max(
                relaxed["red_core"], relaxed["blue_core"], relaxed["warm_core"],
                relaxed["green_core"], relaxed["white_core"],
            )
            # Tiny crops (<26 px) rarely preserve a closed ring/triangle.
            # With YOLO + QCVN257 agreement, keep the candidate if any sign
            # colour is present; it is still marked needs_review by area.
            if crop_side < 26 and evidence >= 2 and colour_signal >= 0.05:
                accepted = True
                reason = "small_crop_colour_evidence"
            elif category == "warning":
                warm = relaxed["warm_core"]
                red = relaxed["red_core"]
                if warm >= 0.10 and red >= 0.06:
                    if evidence >= 2 or (evidence >= 1 and warm >= 0.30):
                        accepted = True
                        reason = "warning_warm_core"
            elif category == "prohibitory":
                red = relaxed["red_core"]
                blue = relaxed["blue_core"]
                red_ring = TrafficSignVisionEngine._relaxed_red_sign_shape(roi_bgr)
                red_cls_ok = bool(
                    red >= 0.18
                    and cls_agrees
                    and cls_score >= 0.60
                    and evidence >= 2
                    and relaxed["white_core"] >= 0.08
                    and not TrafficSignVisionEngine._red_square_corners(roi_bgr)
                )
                if (
                    red >= 0.08
                    and (red_ring or touches_edge)
                    and (evidence >= 2 or (evidence >= 1 and red >= 0.20))
                ):
                    accepted = True
                    reason = "prohibitory_red_core"
                elif red_cls_ok:
                    accepted = True
                    reason = "prohibitory_red_cls_evidence"
                elif blue >= 0.15 and red >= 0.01 and evidence >= 1:
                    # P.130/P.131a: blue disc with red ring/slash.
                    accepted = True
                    reason = "prohibitory_blue_red_core"
                elif touches_edge and red >= 0.05 and evidence >= 1:
                    accepted = True
                    reason = "prohibitory_edge_clipped"
            elif category == "mandatory":
                blue = relaxed["blue_core"]
                if blue >= 0.08 and evidence >= 1:
                    accepted = True
                    reason = "mandatory_blue_core"
            elif code.startswith("IE.") or category == "informatory":
                green = relaxed["green_core"]
                blue = relaxed["blue_core"]
                if (green >= 0.10 or blue >= 0.10) and evidence >= 1:
                    accepted = True
                    reason = "informatory_colour_core"
            elif code.startswith("S."):
                if relaxed["white_core"] >= 0.08 and evidence >= 2:
                    accepted = True
                    reason = "auxiliary_white_core"
        if not accepted and evidence > 0:
            reason = "colour_evidence_insufficient"
        rescue = None
        if not accepted:
            rescue = TrafficSignVisionEngine._small_sign_rescue_evidence(
                code=code,
                category=category,
                cls_best=cls_best,
                cls_score=cls_score,
                cls_margin=cls_margin,
                inner_bgr=inner_bgr,
                source_min_side=source_min_side,
                yolo_code=yolo_code,
                fallback=fallback,
                dropped_background=dropped_background,
            )
            if rescue is not None:
                accepted = True
                reason = "small_sign_rescue"
                evidence = 2 if rescue["path"] == "classifier_colour" else 1
        return {
            "accepted": bool(accepted),
            "reason": reason,
            "evidence": evidence,
            "strict_hopeless": bool(strict_hopeless),
            "cls_agrees": cls_agrees,
            "touches_edge": bool(touches_edge),
            "rescue": rescue,
            **{f"relaxed_{key}": round(float(value), 4) for key, value in relaxed.items()},
        }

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
    def _sign_color_profile(cls, roi_bgr: np.ndarray) -> dict[str, float]:
        """Colour ratios on the sign face, excluding padding/background border.

        Whole-crop ratios are kept for compatibility, but guide/stripe rules
        must use ``core_*`` values: a tiny blue circle with green foliage around
        it is not a green expressway board.
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        red, blue, yellow = cls._hsv_masks(hsv)
        green = cv2.inRange(hsv, np.array([35, 55, 35]), np.array([92, 255, 255]))
        white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        dark = (gray < 80).astype(np.uint8) * 255
        h, w = roi_bgr.shape[:2]
        mx, my = int(0.18 * w), int(0.18 * h)
        core_slice = (slice(my, h - my), slice(mx, w - mx))
        core_total = float(max(1, (h - 2 * my) * (w - 2 * mx)))
        total = float(max(1, h * w))

        def ratio(mask: np.ndarray, area: float, region: tuple[slice, slice] | None = None) -> float:
            view = mask[region] if region is not None else mask
            return float(np.count_nonzero(view)) / area

        return {
            "core_red": ratio(red, core_total, core_slice),
            "core_blue": ratio(blue, core_total, core_slice),
            "core_yellow": ratio(yellow, core_total, core_slice),
            "core_green": ratio(green, core_total, core_slice),
            "core_white": ratio(white, core_total, core_slice),
            "core_dark": ratio(dark, core_total, core_slice),
            "red": ratio(red, total),
            "blue": ratio(blue, total),
            "yellow": ratio(yellow, total),
            "green": ratio(green, total),
            "white": ratio(white, total),
            "dark": ratio(dark, total),
        }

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

            roi_thumb = TrafficSignVisionEngine._letterbox_square(roi_bgr, 96)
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

            pct = math.floor(det["confidence"] * 100 + 0.5)
            mark = "?" if det.get("needs_review") else ""
            label = f"#{idx} {det['code']}{mark}" + (f" · {pct}%" if pct else "")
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
        with self._frame_lock:
            return self._process_frame(bgr_raw, params)

    def _process_frame(self, bgr_raw: np.ndarray, params: dict[str, Any] | None) -> dict[str, Any]:
        p = params or {}
        fast_stream = bool(p.get("fast_stream", False))
        t_start = time.perf_counter()
        debug_enabled = bool(p.get("debug", False))
        debug_payload: dict[str, Any] = {
            "enabled": True,
            "params": dict(p),
            "stages": {},
            "yolo_proposals": [],
            "fallback_proposals": [],
            "merge_dropped": [],
        } if debug_enabled else {}
        self._ocr_calls = 0
        self._ocr_max_calls = (
            1 if fast_stream else max(0, min(4, int(p.get("ocr_max_calls", 2))))
        )
        self._proposal_seq = 0
        self._debug_images = bool(p.get("debug_images", True)) and not fast_stream
        self._inference_errors = []
        self._inference_fallback_events = []

        # Preserve higher detail for static images (up to 1280px max side by default)
        h0, w0 = bgr_raw.shape[:2]
        max_side = max(640, min(1920, int(p.get("max_side", self.MAX_WORKING_SIDE))))
        if fast_stream:
            max_side = min(max_side, 960)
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
        if fast_stream:
            yolo_imgsz = min(yolo_imgsz, 640)
            enable_tiling = False
            enable_multiscale = False
            # The QCVN fallback scans/matches every template and is the single
            # most expensive stage.  Live frames use YOLO + QCVN classifier;
            # the full static pipeline keeps the fallback enabled.
            enable_fallback = False
        review_conf = max(0.10, min(0.95, float(p.get("review_conf", 0.55))))
        color_gate_mode = str(p.get("color_gate_mode", "graded")).lower()
        if color_gate_mode not in ("strict", "graded"):
            color_gate_mode = "graded"
        keep_edge_clipped = bool(p.get("keep_edge_clipped", True))
        fallback_require_verifier = bool(p.get("fallback_require_verifier", True))
        code_override_mode = str(p.get("code_override_mode", "yolo_only")).lower()
        if code_override_mode not in ("current", "conservative", "yolo_first", "yolo_only"):
            code_override_mode = "yolo_only"
        refiner_min_side = max(0, min(128, int(p.get("refiner_min_side", 48))))
        min_box_side = max(6, min(64, int(p.get("min_box_side", 8))))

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
        stats_in = compute_image_stats(stage0_img)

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
        # Xanh lá biển chỉ dẫn cao tốc (IE.*): H 38–88, S ≥ 65, V ≥ 40.
        mask_green = cv2.inRange(
            hsv, np.array([38, 65, 40]), np.array([88, 255, 255])
        )

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        m_red = cv2.morphologyEx(cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        m_blue = cv2.morphologyEx(cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        m_yellow = cv2.morphologyEx(cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        m_green = cv2.morphologyEx(cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel_open), cv2.MORPH_CLOSE, kernel_close)
        # Keep the OpenCV fallback masks limited to the QCVN red/blue/yellow
        # families: green foliage is too common in street scenes and would
        # swallow real sign boxes.  Green is still shown/measured in S3 and
        # used by sign_segmentation for IE.* crops.
        union_mask = cv2.bitwise_or(cv2.bitwise_or(m_red, m_blue), m_yellow)
        union_closed = cv2.morphologyEx(union_mask, cv2.MORPH_CLOSE, kernel_close)
        segmentation_mask = cv2.bitwise_or(union_closed, m_green)

        stage3_vis = None
        if not fast_stream:
            gray_enh = cv2.cvtColor(stage2_img, cv2.COLOR_BGR2GRAY)
            # Auto-Canny theo trung vị độ sáng: ổn định trên cả ảnh tối lẫn nắng gắt.
            v_med = float(np.median(gray_enh))
            canny_low = int(max(30, 0.66 * v_med))
            canny_high = int(min(220, 1.33 * v_med))
            if canny_high <= canny_low:
                canny_high = min(255, canny_low + 20)
            edges = cv2.Canny(gray_enh, canny_low, canny_high)

            stage3_vis = (stage2_img.astype(np.float32) * 0.22).astype(np.uint8)
            stage3_vis[m_red > 0] = (46, 46, 232)
            stage3_vis[m_blue > 0] = (224, 112, 24)
            stage3_vis[m_yellow > 0] = (24, 198, 248)
            stage3_vis[m_green > 0] = (56, 190, 64)
            stage3_vis[edges > 0] = (170, 245, 208)
        t_stage3 = (time.perf_counter() - t3) * 1000.0

        # Stage 4: Static-Image Detection & Classification
        t4 = time.perf_counter()
        h, w = stage2_img.shape[:2]
        detections: list[dict[str, Any]] = []
        warnings: list[str] = []
        classify_src = stage0_img if applied_deg else bgr_raw

        # Adaptive preprocessing for the detector: denoised/CLAHE images help
        # low-light, glare or low-contrast inputs, but on a naturally bright
        # image they smooth small distant signs and shift the colour
        # distribution away from the YOLO training data.  In that case feed
        # stage0 (the original working image) directly to YOLO.
        poor_input_quality = bool(
            stats_in["mean_luminance"] < 85.0
            or stats_in["mean_luminance"] > 205.0
            or stats_in["rms_contrast"] < 38.0
        )
        noise_only_degradation = bool(
            applied_deg
            and noise_sigma >= 0.5
            and blur_kernel <= 1
            and abs(brightness_shift) < 1.0
            and abs(rotate_deg) < 0.5
        )
        if applied_deg:
            yolo_input = stage1_img if noise_only_degradation else stage2_img
            yolo_input_stage = "S1" if noise_only_degradation else "S2"
        elif poor_input_quality:
            yolo_input = stage2_img
            yolo_input_stage = "S2"
        else:
            yolo_input = stage0_img
            yolo_input_stage = "S0"

        if debug_enabled:
            debug_payload["stages"] = {
                "S0": {"shape": list(stage0_img.shape[:2]), "stats": stats_in},
                "S1": {"shape": list(stage1_img.shape[:2])},
                "S2": {"shape": list(stage2_img.shape[:2])},
                "S3": {
                    "shape": list(stage2_img.shape[:2]),
                    "mask_coverage_pct": round(
                        100.0 * float(np.count_nonzero(segmentation_mask)) / float(h * w), 2
                    ),
                },
                "classify_src": list(classify_src.shape[:2]),
                "yolo_input": {
                    "stage": yolo_input_stage,
                    "shape": list(yolo_input.shape[:2]),
                    "reason": (
                        "degradation_noise_only" if noise_only_degradation
                        else "degradation_applied" if applied_deg
                        else "poor_input_quality" if poor_input_quality
                        else "clear_input"
                    ),
                },
            }
            debug_payload["applied_degradations"] = applied_deg

        if self.yolo_model is not None and detector_mode in ("yolo", "hybrid"):
            detections.extend(
                self._run_yolo_detections(
                    yolo_input,
                    conf_thresh=yolo_conf,
                    iou_thresh=yolo_iou,
                    imgsz=yolo_imgsz,
                    agnostic_nms=agnostic_nms,
                    classify_src=classify_src,
                    enable_tiling=enable_tiling,
                    enable_multiscale=enable_multiscale,
                    review_conf=review_conf,
                    min_box_side=min_box_side,
                    color_gate_mode=color_gate_mode,
                    keep_edge_clipped=keep_edge_clipped,
                    code_override_mode=code_override_mode,
                    refiner_min_side=refiner_min_side,
                    fast_stream=fast_stream,
                    debug=debug_payload.get("yolo_proposals") if debug_enabled else None,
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
                    color_gate_mode=color_gate_mode,
                    keep_edge_clipped=keep_edge_clipped,
                    fallback_require_verifier=fallback_require_verifier,
                    code_override_mode=code_override_mode,
                    refiner_min_side=refiner_min_side,
                    debug=debug_payload.get("fallback_proposals") if debug_enabled else None,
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

        detections = self._merge_detections(
            detections,
            debug=debug_payload.get("merge_dropped") if debug_enabled else None,
        )
        board = self._detect_sign_board(
            self._board_detection_candidates(detections), stage2_img
        )
        if board:
            bx1, by1, bx2, by2 = board["bbox_px"]
            for det in detections:
                dx1, dy1, dx2, dy2 = det["bbox_px"]
                cx, cy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    det["board"] = True
                    det["verified"] = False
                    det["needs_review"] = True
                    if not det.get("review_reason"):
                        det["review_reason"] = "sign_board"
            warnings.append(
                f"Phát hiện bảng thông tin {board['rows']}×{board['cols']} "
                f"({board['count']} biểu tượng): đây là biểu tượng trên bảng, "
                "không phải biển báo thực địa."
            )
        if self.cls_model is None:
            warnings.append(
                "Chưa nạp best_cls257.pt: chỉ dùng YOLO + bộ xác minh QCVN."
            )

        inference_errors = list(self._inference_errors)
        inference_fallbacks = list(self._inference_fallback_events)
        if inference_errors:
            warnings.append(
                "Lỗi suy luận: " + " | ".join(inference_errors[:3])
                + (" · đã chuyển CPU" if inference_fallbacks else "")
            )
        if inference_errors and len(inference_errors) == len(inference_fallbacks):
            inference_status = "fallback_cpu"
        elif inference_errors:
            inference_status = "error"
        elif detections:
            inference_status = "ok"
        else:
            inference_status = "no_sign"
        inference = {
            "status": inference_status,
            "requested_device": self._device_requested,
            "detector_device": self._yolo_device,
            "classifier_device": self._cls_device,
            "fallback_used": bool(inference_fallbacks),
            "fallback_events": inference_fallbacks,
            "errors": inference_errors,
            "detections": len(detections),
        }

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        if not debug_enabled:
            for det in detections:
                det.pop("_proposal_id", None)
        stage4_img = (
            None if fast_stream else self._draw_annotated_output(stage2_img, detections)
        )
        t_stage4 = (time.perf_counter() - t4) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        stats_enh = compute_image_stats(stage2_img)
        psnr_bilateral = compute_psnr(stage0_img, stage1_img)
        psnr_clahe = compute_psnr(stage0_img, stage2_img)
        mask_coverage = round(100.0 * float(np.count_nonzero(segmentation_mask)) / float(h * w), 2)

        if detector_mode == "yolo":
            active_engine_label = (
                f"Ultralytics YOLO ({self.yolo_model_path or 'chưa nạp .pt'})"
                + (f" + QCVN ({self.get_classifier_num_classes()} lớp)" if self.cls_model is not None else "")
            )
        elif detector_mode == "opencv":
            active_engine_label = "OpenCV HSV + Mẫu QCVN 41:2019"
        else:
            active_engine_label = (
                f"Hybrid: YOLO ({self.yolo_model_path}) + OpenCV lọc chặt"
                if self.yolo_model
                else "Hybrid: OpenCV + QCVN (Chưa nạp .pt)"
            )

        s4_imgsz = min(yolo_imgsz, 640) if max(h, w) < 1000 else yolo_imgsz
        tiling_active = enable_tiling and max(h, w) >= 1000
        cls_label = f" · cls{self.get_classifier_num_classes()}" if self.cls_model is not None else ""
        s4_tech = (
            f"YOLO {s4_imgsz}px"
            + (" + tiling" if tiling_active else "")
            + (" + multi-scale" if enable_multiscale else "")
            + cls_label
            + f" · conf≥{yolo_conf:.2f}"
            if detector_mode == "yolo"
            else ("OpenCV NCC + QCVN" if detector_mode == "opencv" else f"Hybrid {s4_imgsz}px{cls_label} · conf≥{yolo_conf:.2f}")
        )

        return {
            "engine_mode": active_engine_label,
            "detector_mode": detector_mode,
            "fast_stream": fast_stream,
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
                "yolo_input_stage": yolo_input_stage,
            },
            "histograms": (
                {} if fast_stream
                else compute_histogram_series(stage0_img, stage2_img, bins=64)
            ),
            **({"debug": {**debug_payload, "final_detections": detections}} if debug_enabled else {}),
            "stages": [] if fast_stream else [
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
                    "tech_label": "HSV Mask + Morph + Auto-Canny",
                    "time_ms": round(t_stage3, 2),
                    "metric_badge": f"Mask {mask_coverage}%",
                    "rationale": "Tách vùng màu đặc trưng biển báo (Đỏ, Xanh lam, Vàng, Xanh lá cao tốc) trong không gian HSV, đóng/mở hình thái học khử nhiễu hạt và trích biên Canny với ngưỡng thích nghi theo trung vị độ sáng.",
                    "image_url": encode_jpeg_data_url(stage3_vis, 92),
                },
                {
                    "id": "recognition",
                    "step_code": "S4",
                    "name": "Nhận dạng biển báo",
                    "tech_label": s4_tech,
                    "time_ms": round(t_stage4, 2),
                    "metric_badge": f"{len(detections)} biển",
                    "rationale": "Phát hiện đa tỉ lệ (YOLO + tiling), cắt ROI từ ảnh gốc và phân loại lại bằng bộ phân loại QCVN; hậu xử lý mẫu cấm, biển số, cảnh báo, STOP và biểu tượng trước khi lọc chồng lấn.",
                    "image_url": encode_jpeg_data_url(stage4_img, 94),
                },
            ],
            "inference": inference,
            "detections": detections,
        }
