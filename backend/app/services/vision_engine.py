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
    SIGN_BY_CODE,
    SIGN_CATEGORIES,
    TRAFFIC_SIGNS,
    resolve_yolo_label,
)
from app.services.sample_scenes import render_sign_template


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

    def list_available_models(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        return [p.name for p in sorted(self.models_dir.glob("*.pt"))]

    def get_yolo_num_classes(self) -> int:
        if self.yolo_model is None:
            return 0
        names = getattr(self.yolo_model, "names", None)
        return len(names) if names else 0

    def load_yolo_weights(self, target: Path | str) -> tuple[bool, str]:
        try:
            from ultralytics import YOLO  # type: ignore

            path_obj = Path(target)
            if not path_obj.is_absolute():
                candidate = self.models_dir / path_obj
                if candidate.exists():
                    path_obj = candidate
            model = YOLO(str(path_obj))
            self.yolo_model = model
            try:
                self.yolo_model_path = str(path_obj.resolve().relative_to(self.project_root.resolve()))
            except ValueError:
                self.yolo_model_path = path_obj.name
            return True, f"Đã nạp mô hình YOLO: {self.yolo_model_path} ({len(model.names)} lớp)"
        except Exception as exc:
            return False, f"Không nạp được mô hình YOLO: {exc}"

    def _run_yolo_detections(
        self,
        bgr_img: np.ndarray,
        conf_thresh: float,
        iou_thresh: float,
        imgsz: int = 640,
        agnostic_nms: bool = True,
    ) -> list[dict[str, Any]]:
        if self.yolo_model is None:
            return []
        h, w = bgr_img.shape[:2]
        results = self.yolo_model.predict(
            source=bgr_img,
            conf=conf_thresh,
            iou=iou_thresh,
            imgsz=imgsz,
            agnostic_nms=agnostic_nms,
            verbose=False,
        )
        if not results:
            return []
        res0 = results[0]
        names_map = res0.names or getattr(self.yolo_model, "names", {})
        if res0.boxes is None:
            return []

        out: list[dict[str, Any]] = []
        for box in res0.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 10:
                continue
            # Reject physically implausible non-sign slivers
            aspect = bw / float(bh)
            if not (0.28 <= aspect <= 3.5):
                continue

            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(names_map.get(cls_id, f"Class {cls_id}"))

            # Exact 1-to-1 QCVN lookup (no collision-prone substring heuristics)
            matched_meta = resolve_yolo_label(raw_label)

            roi_bgr = bgr_img[y1:y2, x1:x2]
            roi_thumb = (
                cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
                if roi_bgr.size
                else bgr_img[:1, :1]
            )

            yc_x = ((x1 + x2) / 2.0) / float(w)
            yc_y = ((y1 + y2) / 2.0) / float(h)
            yc_w = bw / float(w)
            yc_h = bh / float(h)

            if matched_meta is not None:
                cat_key = matched_meta["category"]
                cat_info = SIGN_CATEGORIES[cat_key]
                code = matched_meta["code"]
                tpl_code = matched_meta.get("template_code")
                tpl_url = self.templates[tpl_code]["thumb_url"] if tpl_code in self.templates else ""

                out.append({
                    "code": code,
                    "class_id": cls_id,
                    "name_vi": matched_meta["name_vi"],
                    "name_en": matched_meta["name_en"],
                    "category": cat_key,
                    "category_vi": cat_info["name_vi"],
                    "action_vi": matched_meta["action_vi"],
                    "visual_cue": matched_meta["visual_cue"],
                    "confidence": round(conf, 3),
                    "detected_geometry": f"YOLO ({matched_meta['geometry']})",
                    "circularity": 0.0,
                    "vertices": 0,
                    "bbox_px": [x1, y1, x2, y2],
                    "bbox_yolo": [round(yc_x, 4), round(yc_y, 4), round(yc_w, 4), round(yc_h, 4)],
                    "roi_data_url": encode_jpeg_data_url(roi_thumb, 92),
                    "template_data_url": tpl_url,
                    "has_template": bool(tpl_url),
                    "top3": [{"code": code, "name_vi": matched_meta["name_vi"], "score": round(conf, 3)}],
                    "source_engine": "YOLO",
                })
            else:
                out.append({
                    "code": f"CLS-{cls_id:02d}",
                    "class_id": cls_id,
                    "name_vi": raw_label,
                    "name_en": f"YOLO Class #{cls_id}",
                    "category": "informatory",
                    "category_vi": "Nhãn mô hình YOLO",
                    "action_vi": f"Đối tượng được phát hiện trực tiếp bởi mô hình YOLO ({self.yolo_model_path}).",
                    "visual_cue": "Trích xuất đặc trưng tích chập đa tỉ lệ (PANet/FPN)",
                    "confidence": round(conf, 3),
                    "detected_geometry": "YOLO Box",
                    "circularity": 0.0,
                    "vertices": 0,
                    "bbox_px": [x1, y1, x2, y2],
                    "bbox_yolo": [round(yc_x, 4), round(yc_y, 4), round(yc_w, 4), round(yc_h, 4)],
                    "roi_data_url": encode_jpeg_data_url(roi_thumb, 92),
                    "template_data_url": "",
                    "has_template": False,
                    "top3": [{"code": f"CLS-{cls_id:02d}", "name_vi": raw_label, "score": round(conf, 3)}],
                    "source_engine": "YOLO",
                })

        return out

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
            overlapped = False
            for ydet in existing_detections:
                yx1, yy1, yx2, yy2 = ydet["bbox_px"]
                ix1, iy1 = max(x1, yx1), max(y1, yy1)
                ix2, iy2 = min(x2, yx2), min(y2, yy2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = max(1, (x2 - x1) * (y2 - y1) + (yx2 - yx1) * (yy2 - yy1) - inter)
                if inter / union > 0.25:
                    overlapped = True
                    break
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

        # Preserve higher detail for static images (up to 1280px max side)
        h0, w0 = bgr_raw.shape[:2]
        if max(h0, w0) > self.MAX_WORKING_SIDE:
            scale = float(self.MAX_WORKING_SIDE) / float(max(h0, w0))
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
        if yolo_imgsz not in (640, 800, 960):
            yolo_imgsz = 640
        agnostic_nms = bool(p.get("agnostic_nms", True))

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

        if self.yolo_model is not None and detector_mode in ("yolo", "hybrid"):
            detections.extend(
                self._run_yolo_detections(
                    stage2_img,
                    conf_thresh=yolo_conf,
                    iou_thresh=yolo_iou,
                    imgsz=yolo_imgsz,
                    agnostic_nms=agnostic_nms,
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
            active_engine_label = f"Ultralytics YOLO ({self.yolo_model_path or 'chưa nạp .pt'})"
        elif detector_mode == "opencv":
            active_engine_label = "OpenCV HSV + Mẫu QCVN 41:2019"
        else:
            active_engine_label = (
                f"Hybrid: YOLO ({self.yolo_model_path}) + OpenCV lọc chặt"
                if self.yolo_model
                else "Hybrid: OpenCV + QCVN (Chưa nạp .pt)"
            )

        s4_tech = (
            f"YOLO {yolo_imgsz}px · conf≥{yolo_conf:.2f}"
            if detector_mode == "yolo"
            else ("OpenCV NCC + QCVN" if detector_mode == "opencv" else f"Hybrid {yolo_imgsz}px · conf≥{yolo_conf:.2f}")
        )

        return {
            "engine_mode": active_engine_label,
            "detector_mode": detector_mode,
            "yolo_loaded": self.yolo_model is not None,
            "yolo_model_path": self.yolo_model_path,
            "yolo_num_classes": self.get_yolo_num_classes(),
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
                    "rationale": "Phát hiện và phân loại biển báo theo chuẩn QCVN 41:2019/BGTVT với ánh xạ chính xác 52 lớp và lọc chồng lấn đa lớp (Agnostic NMS).",
                    "image_url": encode_jpeg_data_url(stage4_img, 94),
                },
            ],
            "detections": detections,
        }
