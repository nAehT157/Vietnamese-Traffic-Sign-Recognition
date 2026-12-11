"""
Đọc giá trị số/chữ trên biển: "10t", "3,3m", "100", khung giờ S.508*.

Hai tầng, ưu tiên offline & nhẹ:
  1. Digit-template reader (CPU, không cần model) đọc chữ số trên biển tròn.
  2. RapidOCR ONNX (CPU, offline) đọc thêm hậu tố "t"/"m" và nội dung biển phụ.

Quy tắc:
  - P.115/P.116: hậu tố "t" → tải trọng.
  - P.117/P.118/P.119: hậu tố "m" → chiều cao/ngang/dài.
  - P.127-*: giá trị tốc độ; OCR chỉ dùng khi cần xác minh.
  - S.508*: trả text khung giờ/nội dung OCR để gắn kèm kết quả.

Trả ``None`` nếu không đủ tự tin — không đoán bừa.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.domain.catalog import SPEED_LIMIT_VALUES
from app.services.sign_number_refiner import _normalize

FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
)
SIZE = 160
DIGIT_W, DIGIT_H = 40, 60
MIN_DIGIT_SCORE = 0.52
MIN_SEQUENCE_SCORE = 0.55

NUMBER_CODES = {"P.115", "P.116", "P.117", "P.118", "P.119"}
AUX_PREFIX = "S.508"
OCR_MIN_CONF = 0.28
PLACE_TEXT_CODES = frozenset({
    "IE.450", "IE.451", "IE.452", "IE.463a",
    "I.414a", "I.414b", "I.414c", "I.414d",
    "I.419a", "I.419b", "I.440", "I.452", "I.463a", "S.509",
})

_OCR_ENGINE = None
_OCR_FAILED = False


def _get_ocr():
    """Lazy CPU RapidOCR; models are bundled in the wheel (100% offline)."""
    global _OCR_ENGINE, _OCR_FAILED
    if _OCR_ENGINE is not None or _OCR_FAILED:
        return _OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _OCR_ENGINE = RapidOCR()
    except Exception:
        _OCR_FAILED = True
        _OCR_ENGINE = None
    return _OCR_ENGINE


def _ocr_roi(roi_bgr: np.ndarray, code: str | None = None) -> dict | None:
    """Runs OCR on an upscaled ROI and returns joined text + confidence."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    engine = _get_ocr()
    if engine is None:
        return None
    work = roi_bgr
    if code and (code.startswith("P.127-") or code in NUMBER_CODES):
        work = _normalize(roi_bgr)
    h, w = work.shape[:2]
    if min(h, w) < 240:
        scale = min(4.0, 320.0 / max(1.0, float(min(h, w))))
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        result, _elapse = engine(work)
    except Exception:
        return None
    if not result:
        return None
    texts: list[str] = []
    confs: list[float] = []
    for item in result:
        if len(item) < 3:
            continue
        text = str(item[1]).strip()
        try:
            conf = float(item[2])
        except (TypeError, ValueError):
            conf = 0.0
        if text and conf >= OCR_MIN_CONF:
            texts.append(text)
            confs.append(conf)
    if not texts:
        return None
    return {
        "text": " ".join(texts),
        "confidence": round(float(min(confs)), 3),
        "items": texts,
    }


def _parse_ocr_text(text: str) -> dict | None:
    if not text:
        return None
    norm = text.replace("–", "-").replace("—", "-").replace(",", ".")
    norm = re.sub(r"\s+", " ", norm).strip()
    speed = re.fullmatch(r"(\d{2,3})\s*(?:km/?h)?", norm, flags=re.IGNORECASE)
    if speed:
        value = int(speed.group(1))
        if value in SPEED_LIMIT_VALUES:
            return {"kind": "speed", "value": str(value), "text": f"{value} km/h"}
    value = re.search(r"(\d{1,2}(?:\.\d)?)\s*([tm])\b", norm, flags=re.IGNORECASE)
    if value:
        number = value.group(1)
        suffix = value.group(2).lower()
        display = number.replace(".", ",") if "." in number else number
        return {
            "kind": "value",
            "value": number,
            "suffix": suffix,
            "text": f"{display}{suffix}",
        }
    clock = re.search(
        r"(\d{1,2}\s*[:h]\s*\d{2})\s*-\s*(\d{1,2}\s*[:h]\s*\d{2})",
        norm,
    )
    if clock:
        start = re.sub(r"\s+", "", clock.group(1)).replace("h", ":")
        end = re.sub(r"\s+", "", clock.group(2)).replace("h", ":")
        return {"kind": "time", "text": f"{start}-{end}"}
    return {"kind": "text", "text": text}


def _render_digit(ch: str) -> np.ndarray | None:
    best = None
    for path in FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            font = ImageFont.truetype(path, 130)
        except OSError:
            continue
        img = Image.new("L", (140, 180), 255)
        draw = ImageDraw.Draw(img)
        bb = draw.textbbox((0, 0), ch, font=font)
        draw.text(
            (70 - (bb[2] - bb[0]) // 2 - bb[0], 90 - (bb[3] - bb[1]) // 2 - bb[1]),
            ch, font=font, fill=0,
        )
        arr = np.array(img)
        _, th = cv2.threshold(arr, 128, 255, cv2.THRESH_BINARY_INV)
        ys, xs = np.where(th > 0)
        if len(xs) == 0:
            continue
        th = th[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = th.shape
        scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        th = cv2.resize(th, (nw, nh), interpolation=cv2.INTER_AREA)
        pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
        ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
        pad[oy:oy + nh, ox:ox + nw] = th
        best = pad if best is None else np.maximum(best, pad)
    return best


_DIGIT_TEMPLATES: dict[str, np.ndarray] = {}
for _d in "0123456789":
    _tpl = _render_digit(_d)
    if _tpl is not None:
        _DIGIT_TEMPLATES[_d] = _tpl


def _core_black(roi_bgr: np.ndarray, code: str) -> np.ndarray | None:
    img = _normalize(roi_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 20 or h < 20:
        return None
    mx, my = int(0.17 * w), int(0.17 * h)
    core = img[y + my:y + h - my, x + mx:x + w - mx]
    if core.size == 0:
        return None
    core = cv2.resize(core, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    # Che vòng ngoài bằng mask tròn để loại sạch viền đỏ và 4 góc trắng.
    circle_mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(circle_mask, (SIZE // 2, SIZE // 2), int(0.47 * SIZE), 255, -1)
    core[circle_mask == 0] = 255
    if code in ("P.117",):
        core[:int(0.20 * SIZE), :] = 255
        core[int(0.80 * SIZE):, :] = 255
    elif code in ("P.118",):
        core[:, :int(0.20 * SIZE)] = 255
        core[:, int(0.80 * SIZE):] = 255
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return th


def _digit_score(crop: np.ndarray, tpl: np.ndarray) -> float:
    inter = float(np.count_nonzero((crop > 0) & (tpl > 0)))
    total = float(np.count_nonzero(crop > 0) + np.count_nonzero(tpl > 0))
    return 2.0 * inter / max(1.0, total)


def _classify_digit(crop: np.ndarray) -> tuple[str, float]:
    h, w = crop.shape
    scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
    ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
    pad[oy:oy + nh, ox:ox + nw] = crop
    candidates = [
        (digit, tpl) for digit, tpl in _DIGIT_TEMPLATES.items()
    ]
    for digit, templates in _DIGIT_BANK.items():
        for tpl in templates:
            candidates.append((digit, tpl))
    scores = [(_digit_score(pad, tpl), digit) for digit, tpl in candidates]
    scores.sort(reverse=True)
    if not scores:
        return "", 0.0
    return scores[0][1], float(scores[0][0])


def _load_digit_bank() -> dict[str, list[np.ndarray]]:
    """Lấy glyph số từ chính các mẫu QCVN đã biết giá trị.

    Cùng font với biển thật nên khớp tốt hơn font hệ thống. Các mẫu P.127
    phủ đủ chữ số 0–9; P.115/P.117/P.118 bổ sung glyph 1,0,3,5,2.
    """
    index_path = Path(__file__).resolve().parents[1] / "assets" / "qcvn" / "index.json"
    if not index_path.exists():
        return {}
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    known: dict[str, str] = {}
    for value in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        known[f"P.127-{value}"] = str(value)
    known.update({
        "P.127-100": "100", "P.127-110": "110", "P.127-120": "120",
        "P.115": "10", "P.117": "35", "P.118": "32",
    })
    bank: dict[str, list[np.ndarray]] = {}
    for code, digits in known.items():
        entry = index.get(code)
        if not entry:
            continue
        path = index_path.parent / str(entry.get("file", ""))
        if not path.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        th = _core_black(img, code)
        if th is None:
            continue
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(th)
        comps = []
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            comps.append((x, y, w, h, area))
        if not comps:
            continue
        max_h = max(c[3] for c in comps)
        comps = [
            c for c in comps
            if c[3] >= 0.55 * max_h and c[3] >= 0.20 * SIZE and c[4] >= 0.01 * np.count_nonzero(th)
        ]
        comps.sort(key=lambda c: c[0])
        if len(comps) != len(digits):
            continue
        for (x, y, w, h, _area), digit in zip(comps, digits):
            crop = th[y:y + h, x:x + w]
            scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            pad = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
            ox, oy = (DIGIT_W - nw) // 2, (DIGIT_H - nh) // 2
            pad[oy:oy + nh, ox:ox + nw] = crop
            bank.setdefault(digit, []).append(pad)
    return bank


_DIGIT_BANK: dict[str, list[np.ndarray]] = _load_digit_bank()


def _read_digit_value(roi_bgr: np.ndarray, code: str) -> dict | None:
    """Digit-template reader (no model): returns raw numeric string + confidence."""
    th = _core_black(roi_bgr, code)
    if th is None:
        return None
    total = float(np.count_nonzero(th))
    if total < 60:
        return None

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(th)
    comps = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        comps.append((x, y, w, h, area))
    if not comps:
        return None
    max_h = max(c[3] for c in comps)
    # Chữ số chính cao gần bằng nhau; "t"/"m"/dấu phẩy thấp hơn nhiều.
    digits = [
        c for c in comps
        if c[3] >= 0.55 * max_h and c[3] >= 0.20 * SIZE and c[4] >= 0.01 * total
    ]
    digits.sort(key=lambda c: c[0])
    if not digits:
        return None

    # Dấu phẩy: cụm nhỏ nằm giữa các chữ số, sát đáy.
    commas = [
        c for c in comps
        if 0.06 * SIZE <= c[3] <= 0.22 * SIZE
        and c[1] + c[3] >= 0.55 * SIZE
        and c[4] >= 0.002 * total
    ]

    chars: list[str] = []
    scores: list[float] = []
    for x, y, w, h, _area in digits:
        crop = th[y:y + h, x:x + w]
        digit, score = _classify_digit(crop)
        if not digit or score < MIN_DIGIT_SCORE:
            return None
        chars.append(digit)
        scores.append(score)
        # Chèn dấu phẩy nếu có cụm phẩy nằm ngay sau chữ số này.
        for cx, cy, cw, ch, _ca in commas:
            if x < cx < x + w + 0.5 * w and abs((cy + ch) - (y + h)) < 0.25 * SIZE:
                chars.append(".")
                commas.remove((cx, cy, cw, ch, _ca))
                break

    text = "".join(chars).strip(".")
    if not text or not text.replace(".", "").isdigit():
        return None
    return {
        "value": text,
        "confidence": round(min(scores) if scores else 0.0, 3),
        "source": "digit_template",
    }


def read_place_text(roi_bgr: np.ndarray) -> dict | None:
    """OCR tóm tắt dòng chữ địa danh trên biển chỉ dẫn (IE.*, I.414*, I.440…)."""
    result = _ocr_roi(roi_bgr)
    if not result:
        return None
    items: list[str] = []
    for raw in result.get("items", []):
        text = re.sub(r"\s+", " ", str(raw)).strip()
        if len(text) < 2:
            continue
        if not re.search(r"[0-9A-Za-zÀ-ỹ]", text):
            continue
        items.append(text)
    if not items:
        return None
    summary = " · ".join(items[:5])[:180]
    return {
        "text": summary,
        "value": "",
        "code": "",
        "suffix": "",
        "source": "rapidocr_place",
        "confidence": result.get("confidence", 0.0),
    }


def read_sign_value(
    roi_bgr: np.ndarray,
    code: str,
    use_ocr: bool = True,
) -> dict | None:
    """Đọc giá trị số/chữ; OCR là tầng phụ, digit-template là tầng chính.

    Trả thêm ``code`` (gợi ý mã sau khi đọc hậu tố) và ``ocr_text`` để tầng
    vision_engine quyết định ghi đè hay không.
    """
    if roi_bgr is None or roi_bgr.size == 0 or not code:
        return None

    if code.startswith(AUX_PREFIX):
        ocr = _ocr_roi(roi_bgr, code) if use_ocr else None
        parsed = _parse_ocr_text(ocr["text"]) if ocr else None
        text = str((parsed or {}).get("text") or (ocr or {}).get("text") or "").strip()
        if not text:
            return None
        return {
            "text": text,
            "value": "",
            "confidence": round(float((ocr or {}).get("confidence", 0.0)), 3),
            "code": code,
            "suffix": "",
            "ocr_suffix": "",
            "ocr_text": text,
            "source": "ocr",
        }

    is_speed = code.startswith("P.127-")
    if not is_speed and code not in NUMBER_CODES:
        return None
    if is_speed and not use_ocr:
        value = code.split("-", 1)[1]
        return {
            "text": f"{value} km/h",
            "value": value,
            "confidence": 1.0,
            "code": code,
            "suffix": "",
            "ocr_suffix": "",
            "ocr_text": "",
            "source": "code",
        }

    ocr = _ocr_roi(roi_bgr, code) if use_ocr else None
    parsed = _parse_ocr_text(ocr["text"]) if ocr else None
    digits = _read_digit_value(roi_bgr, code)
    ocr_kind = str((parsed or {}).get("kind") or "")
    ocr_value = str((parsed or {}).get("value") or "").strip()
    ocr_suffix = str((parsed or {}).get("suffix") or "").strip().lower()
    ocr_conf = float((ocr or {}).get("confidence", 0.0))
    digit_value = str((digits or {}).get("value") or "").strip()
    digit_conf = float((digits or {}).get("confidence", 0.0))

    if is_speed:
        static_value = code.split("-", 1)[1]
        candidates: list[tuple[str, float, str]] = []
        if ocr_kind == "speed" and ocr_value.isdigit() and int(ocr_value) in SPEED_LIMIT_VALUES:
            candidates.append((ocr_value, ocr_conf, "ocr"))
        if digit_value.isdigit() and int(digit_value) in SPEED_LIMIT_VALUES:
            candidates.append((digit_value, digit_conf, "digit_template"))
        best_value, best_conf, best_source = static_value, 0.0, "code"
        if (
            ocr_kind == "speed"
            and ocr_value.isdigit()
            and int(ocr_value) in SPEED_LIMIT_VALUES
            and ocr_value != static_value
            and ocr_conf >= 0.70
        ):
            best_value, best_conf, best_source = ocr_value, ocr_conf, "ocr"
        else:
            for value, conf, source in candidates:
                if conf >= 0.55 and conf > best_conf:
                    best_value, best_conf, best_source = value, conf, source
        if best_source == "code":
            best_conf = 1.0
        if ocr_suffix == "t":
            display = best_value.replace(".", ",")
            return {
                "text": f"{display}t",
                "value": best_value,
                "confidence": round(max(best_conf, ocr_conf), 3),
                "code": "P.115",
                "suffix": "t",
                "ocr_suffix": ocr_suffix,
                "ocr_text": str((ocr or {}).get("text", "")),
                "source": best_source,
            }
        if ocr_suffix == "m":
            display = best_value.replace(".", ",")
            return {
                "text": f"{display}m",
                "value": best_value,
                "confidence": round(max(best_conf, ocr_conf), 3),
                "code": "P.117",
                "suffix": "m",
                "ocr_suffix": ocr_suffix,
                "ocr_text": str((ocr or {}).get("text", "")),
                "source": best_source,
            }
        return {
            "text": f"{best_value} km/h",
            "value": best_value,
            "confidence": round(best_conf, 3),
            "code": f"P.127-{best_value}",
            "suffix": "",
            "ocr_suffix": ocr_suffix,
            "ocr_text": str((ocr or {}).get("text", "")),
            "source": best_source,
        }

    # P.115/P.116/P.117/P.118/P.119
    value = ""
    confidence = 0.0
    source = ""
    if digit_value and ocr_value:
        if digit_value == ocr_value:
            value, confidence, source = digit_value, max(digit_conf, ocr_conf), "ocr+digit"
        elif digit_conf >= 0.60 and digit_conf >= ocr_conf:
            value, confidence, source = digit_value, digit_conf, "digit_template"
        else:
            value, confidence, source = ocr_value, ocr_conf, "ocr"
    elif digit_value:
        value, confidence, source = digit_value, digit_conf, "digit_template"
    elif ocr_value:
        value, confidence, source = ocr_value, ocr_conf, "ocr"
    if not value:
        return None

    suffix = "t" if code in ("P.115", "P.116") else "m"
    suggested = code
    if ocr_suffix in ("t", "m"):
        suffix = ocr_suffix
        if suffix == "t":
            suggested = "P.115"
        elif code in ("P.117", "P.118", "P.119"):
            suggested = code
        else:
            suggested = "P.117"
    elif ocr_kind == "speed" and code in ("P.115", "P.116"):
        # OCR sees a plain speed number; vision_engine only applies this if the
        # geometry refiner does NOT confirm the small "t".
        if ocr_value.isdigit() and int(ocr_value) in SPEED_LIMIT_VALUES:
            suggested = f"P.127-{ocr_value}"

    display = value.replace(".", ",") if suffix in ("t", "m") else value
    return {
        "text": f"{display}{suffix}",
        "value": value,
        "confidence": round(float(confidence), 3),
        "code": suggested,
        "suffix": suffix,
        "ocr_suffix": ocr_suffix,
        "ocr_text": str((ocr or {}).get("text", "")),
        "source": source,
    }
