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

Mọi kết quả đều kèm ``votes`` tách riêng từng nguồn (OCR, digit_template,
mã tĩnh) và cờ ``conflict``.  Số suy ra từ chính mã (source="code") KHÔNG
phải một phép đọc độc lập và luôn có confidence 0.0, không bao giờ 1.0.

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
from app.domain.value_classes import R306_VALUES
from app.services.sign_number_refiner import _has_t_crossbar, _normalize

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
VALUE_ACCEPT_CONF = 0.55
VALUE_CONFLICT_MIN_CONF = 0.30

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
        import os

        import rapidocr_onnxruntime.utils as ro_utils  # type: ignore
        from onnxruntime import SessionOptions as _OrtSessionOptions  # type: ignore
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        # Stage 3.3 latency fix: RapidOCR's ONNX sessions default to an
        # oversubscribed thread pool on small cropped ROIs, which made a single
        # OCR call take ~1-3 s on CPU.  Bounding intra-op threads (and using a
        # single inter-op thread) keeps the same models/outputs while cutting
        # OCR latency ~3x and bringing full-pipeline E2E under the Hard Gate
        # latency budget.  Override with VN_TSR_OCR_THREADS if needed.
        try:
            requested_threads = int(os.environ.get("VN_TSR_OCR_THREADS", "4"))
        except (TypeError, ValueError):
            requested_threads = 4
        ocr_threads = max(1, min(requested_threads, os.cpu_count() or 1))

        def _bounded_session_options():
            opts = _OrtSessionOptions()
            opts.intra_op_num_threads = ocr_threads
            opts.inter_op_num_threads = 1
            # Worker threads should sleep instead of busy-spinning between tiny
            # OCR calls; spinning stole CPU from the rest of the frame pipeline.
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass
            return opts

        ro_utils.SessionOptions = _bounded_session_options
        # The bundled RapidOCR config uses det_limit_type='min' with
        # limit_side_len=736, which force-upscales every small cropped ROI to
        # ~0.5-0.8 MP before text detection (~0.5-1.5 s/ROI on CPU).  The ROI
        # was already pre-scaled in _ocr_roi; switching the detector limit to
        # 'max' keeps its natural scale, cuts OCR latency by ~5-9x with the
        # same bundled models, and preserves/improves short text like "10t".
        _OCR_ENGINE = RapidOCR(
            det_limit_type="max",
            det_limit_side_len=736,
            det_model_path=None,
        )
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


def _classify_digit(crop: np.ndarray, *, check_zero: bool = False) -> tuple[str, float]:
    h, w = crop.shape
    scale = min((DIGIT_W - 4) / max(1, w), (DIGIT_H - 4) / max(1, h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    # A condensed zero on a weight plate can score nearly the same as 5
    # or 8. Only break close ties when the glyph has a single tall hole.
    tall_hole = False
    if check_zero:
        stats = cv2.connectedComponentsWithStats(cv2.bitwise_not(crop))[2]
        holes = [(x, y, cw, ch) for x, y, cw, ch, area in stats[1:]
                 if x > 0 and y > 0 and x + cw < w and y + ch < h
                 and area >= 0.04 * w * h]
        if len(holes) == 1:
            x, y, cw, ch = holes[0]
            tall_hole = ch >= 0.55 * h and x < w / 2 < x + cw and y < h / 2 < y + ch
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
    if tall_hole:
        zero = next((s for s, digit in scores if digit == "0"), 0.0)
        if zero >= MIN_SEQUENCE_SCORE and zero >= scores[0][0] - 0.08:
            return "0", float(zero)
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

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(th)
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
    # Chữ số chính cao gần nhau; "t" cao ngang tâm vẫn có nét ngang đặc trưng
    # nên loại khỏi danh sách chữ số; "m"/dấu phẩy thấp hơn nhiều.
    digits = []
    suffixes = []
    for x, y, w, h, area in comps:
        if not (h >= 0.55 * max_h and h >= 0.20 * SIZE and area >= 0.01 * total):
            continue
        matched_t = False
        if h <= 0.82 * max_h:
            for i in range(1, count):
                if (
                    int(stats[i, cv2.CC_STAT_LEFT]) == x
                    and int(stats[i, cv2.CC_STAT_TOP]) == y
                    and int(stats[i, cv2.CC_STAT_WIDTH]) == w
                    and int(stats[i, cv2.CC_STAT_HEIGHT]) == h
                ):
                    glyph = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                    if _has_t_crossbar(glyph):
                        _d, score = _classify_digit(th[y:y + h, x:x + w])
                        if score < 0.82:
                            matched_t = True
                    break
        if matched_t:
            suffixes.append((x, y, w, h))
            continue
        digits.append((x, y, w, h, area))
    digits.sort(key=lambda c: c[0])
    if not digits:
        return None

    # A raised, narrow unit after the full-height digits is not another 1.
    # Require the suffix to end well above the baseline, unlike a decimal.
    weight = code in ("P.115", "P.116")
    dx, dy, dw, dh, _ = digits[-1]
    raised_unit = weight and any(
        x >= dx + dw and y + h <= dy + 0.80 * dh for x, y, _, h in suffixes
    )
    if weight and len(digits) >= 2:
        x, y, w, h, _ = digits[-1]
        px, py, pw, ph, _ = digits[-2]
        if (x >= px + pw and h <= 0.70 * ph and w <= 0.45 * h
                and y <= py + 0.15 * ph and y + h <= py + 0.72 * ph):
            digits.pop()
            raised_unit = True

    # Dấu phẩy: cụm nhỏ nằm giữa các chữ số, sát đáy.
    commas = [
        c for c in comps
        if 0.06 * SIZE <= c[3] <= 0.22 * SIZE
        and c[1] + c[3] >= 0.55 * SIZE
        and c[4] >= 0.002 * total
    ]

    chars: list[str] = []
    scores: list[float] = []
    for idx, (x, y, w, h, _area) in enumerate(digits):
        crop = th[y:y + h, x:x + w]
        digit, score = _classify_digit(crop, check_zero=weight)
        if not digit or score < MIN_DIGIT_SCORE:
            return None
        chars.append(digit)
        scores.append(score)
        # On metre signs the fractional digit may be smaller and separated
        # by a long comma descending below both digits.
        if code in ("P.117", "P.118", "P.119") and idx + 1 < len(digits):
            nx, ny, _, nh, _ = digits[idx + 1]
            if any(x + w <= cx and cx + cw <= nx and cw <= 0.55 * w
                   and cy >= y + 0.60 * h and cy + ch >= max(y + h, ny + nh)
                   and 0.08 * h <= ch <= 0.55 * h and area >= 0.002 * total
                   for cx, cy, cw, ch, area in comps):
                chars.append(".")
                continue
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
        "raised_unit": raised_unit,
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


def _canon_value(value: str) -> str:
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return ""
    try:
        num = float(text)
        if num.is_integer():
            return str(int(num))
        return f"{num:.3f}".rstrip("0").rstrip(".")
    except ValueError:
        return text


def _make_vote(
    source: str,
    value: str,
    suffix: str,
    confidence: float,
    *,
    usable: bool | None = None,
    reason: str = "",
    raw_text: str = "",
) -> dict:
    conf = round(float(confidence or 0.0), 3)
    if usable is None:
        usable = bool(conf >= VALUE_ACCEPT_CONF)
    return {
        "source": source,
        "value": str(value or ""),
        "suffix": str(suffix or ""),
        "confidence": conf,
        "usable": bool(usable),
        "accepted": bool(usable),
        "reason": reason,
        "raw_text": raw_text,
    }


def _vote_key(vote: dict) -> tuple[str, str]:
    return _canon_value(str(vote.get("value") or "")), str(vote.get("suffix") or "")


def _resolve_votes(
    votes: list[dict],
    *,
    static_value: str,
    static_suffix: str,
    source_kind: str,
) -> dict:
    """Combine independent OCR/digit votes and return selection + conflict info."""
    invalid_reasons = {"value_not_in_family", "malformed_number"}
    valid = [
        dict(v) for v in votes
        if v.get("value")
        and float(v.get("confidence") or 0.0) >= VALUE_CONFLICT_MIN_CONF
        and str(v.get("reason") or "") not in invalid_reasons
    ]
    invalid_votes = [dict(v) for v in votes if v not in valid]
    keys = {_vote_key(v) for v in valid}
    conflict = len(keys) > 1
    selected: dict | None = None
    if valid:
        usable = [v for v in valid if v.get("usable")]
        pool = usable or valid
        # Highest confidence wins; never hard-force OCR over digit_template.
        selected = max(pool, key=lambda v: (float(v["confidence"]), v["source"] == "digit_template"))
        agree_sources = sorted({v["source"] for v in valid if _vote_key(v) == _vote_key(selected) and v.get("usable")})
        if conflict:
            selected["reason"] = "conflicts_with_other_reader"
        elif len(agree_sources) > 1:
            selected["source"] = "ocr+digit"
            selected["reason"] = "ocr_and_digit_agree"
        for v in valid:
            if v is selected:
                continue
            if _vote_key(v) != _vote_key(selected):
                v["accepted"] = False
                v["reason"] = "conflicts_with_selected_value"
            elif not v.get("usable"):
                v["accepted"] = False
                v["reason"] = "below_value_threshold"
    static_note = None
    if static_value:
        static_note = {
            "source": "code",
            "value": str(static_value),
            "suffix": str(static_suffix),
            "confidence": 0.0,
            "usable": False,
            "accepted": False,
            "reason": "derived_from_code_not_independent",
            "raw_text": "",
        }
        if selected is not None:
            if _canon_value(selected["value"]) != _canon_value(static_value):
                conflict = True
                selected["reason"] = "conflicts_with_code_prior"
                if static_note["reason"] == "derived_from_code_not_independent":
                    static_note["reason"] = "code_prior_differs_from_reader"
    usable_selected = bool(selected and selected.get("usable") and not conflict and selected.get("source") != "code")
    if selected is None:
        if static_value:
            selected = {
                "source": "code",
                "value": str(static_value),
                "suffix": str(static_suffix),
                "confidence": 0.0,
                "usable": False,
                "accepted": False,
                "reason": "no_independent_readers",
                "raw_text": "",
            }
        else:
            return {
                "votes": valid + invalid_votes + ([static_note] if static_note else []),
                "conflict": False,
                "selected": None,
                "independent": False,
                "usable": False,
                "source_kind": source_kind,
            }
    independent = bool(
        selected.get("source") in ("ocr", "digit_template", "ocr+digit")
        and selected.get("usable")
        and not conflict
    )
    return {
        "votes": valid + invalid_votes + ([static_note] if static_note else []),
        "conflict": bool(conflict),
        "selected": selected,
        "independent": independent,
        "usable": bool(usable_selected),
        "source_kind": source_kind,
    }


def read_sign_value(
    roi_bgr: np.ndarray,
    code: str,
    use_ocr: bool = True,
) -> dict | None:
    """Đọc giá trị số/chữ; OCR là tầng phụ, digit-template là tầng chính.

    Trả thêm ``code`` (gợi ý mã sau khi đọc hậu tố), ``ocr_text``, ``votes``
    (từng nguồn riêng), ``conflict`` và ``independent`` để tầng vision_engine
    quyết định ghi đè/xác minh hay hạ về cần duyệt.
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
            "unit": "",
            "ocr_suffix": "",
            "ocr_text": text,
            "source": "ocr",
            "votes": [],
            "conflict": False,
            "independent": bool(ocr),
            "ocr_confidence": round(float((ocr or {}).get("confidence", 0.0)), 3),
            "digit_template": None,
            "static_value": "",
            "rejection_reasons": [],
        }

    is_speed_like = code.startswith("P.127") or code == "R.306" or code.startswith("R.306-")
    is_p127 = code.startswith("P.127")
    is_number = code in NUMBER_CODES
    if not is_speed_like and not is_number:
        return None

    # Always run the cheap digit-template reader.  Only OCR is optional; the
    # static code value is a prior, never an independent 1.0-confidence vote.
    ocr = _ocr_roi(roi_bgr, code) if use_ocr else None
    parsed = _parse_ocr_text(ocr["text"]) if ocr else None
    digits = _read_digit_value(roi_bgr, code)
    ocr_kind = str((parsed or {}).get("kind") or "")
    ocr_value = str((parsed or {}).get("value") or "").strip()
    ocr_suffix = str((parsed or {}).get("suffix") or "").strip().lower()
    ocr_conf = float((ocr or {}).get("confidence", 0.0))
    digit_value = str((digits or {}).get("value") or "").strip()
    digit_conf = float((digits or {}).get("confidence", 0.0))

    if is_speed_like:
        static_value = ""
        if is_p127 and code.startswith("P.127-"):
            static_value = code.split("-", 1)[1]
        elif code.startswith("R.306-"):
            static_value = code.split("-", 1)[1]
        allowed_values = R306_VALUES if not is_p127 else SPEED_LIMIT_VALUES
        unit = "km/h"
        # OCR seeing a number with a t/m suffix on a speed prediction is the
        # load/height family misclassified by the detector.
        if ocr_kind == "value" and ocr_value and ocr_suffix in ("t", "m"):
            suggested_code = "P.115" if ocr_suffix == "t" else "P.117"
            display = ocr_value.replace(".", ",")
            return {
                "text": f"{display}{ocr_suffix}",
                "value": ocr_value,
                "confidence": round(max(ocr_conf, 0.0), 3),
                "code": suggested_code,
                "suffix": ocr_suffix,
                "unit": "t" if ocr_suffix == "t" else "m",
                "ocr_suffix": ocr_suffix,
                "ocr_text": str((ocr or {}).get("text", "")),
                "source": "ocr",
                "votes": [
                    _make_vote("ocr", ocr_value, ocr_suffix, ocr_conf, usable=ocr_conf >= VALUE_ACCEPT_CONF,
                               reason="suffix_switch_from_speed", raw_text=str((ocr or {}).get("text", "")))
                ],
                "conflict": False,
                "independent": bool(ocr_conf >= VALUE_ACCEPT_CONF),
                "ocr_confidence": round(ocr_conf, 3),
                "digit_template": digits,
                "static_value": static_value,
                "rejection_reasons": [],
            }
        votes: list[dict] = []
        if ocr_kind == "speed" and ocr_value.isdigit():
            if int(ocr_value) in allowed_values:
                votes.append(_make_vote("ocr", ocr_value, "", ocr_conf, usable=ocr_conf >= VALUE_ACCEPT_CONF,
                                        raw_text=str((ocr or {}).get("text", ""))))
            else:
                votes.append(_make_vote("ocr", ocr_value, "", ocr_conf, usable=False,
                                        reason="value_not_in_family", raw_text=str((ocr or {}).get("text", ""))))
        if digit_value:
            norm_digit = digit_value.replace(",", ".")
            if norm_digit.isdigit() and int(norm_digit) in allowed_values:
                votes.append(_make_vote("digit_template", norm_digit, "", digit_conf,
                                        usable=digit_conf >= MIN_SEQUENCE_SCORE,
                                        reason="" if digit_conf >= MIN_SEQUENCE_SCORE else "below_value_threshold"))
            else:
                votes.append(_make_vote("digit_template", norm_digit, "", digit_conf, usable=False,
                                        reason="value_not_in_family"))
        resolved = _resolve_votes(
            votes, static_value=static_value, static_suffix="", source_kind="speed"
        )
        selected = resolved.get("selected")
        if selected is None:
            return None
        value = str(selected["value"])
        source = str(selected["source"])
        confidence = float(selected["confidence"]) if source != "code" else 0.0
        suffix = ""
        if ocr_suffix == "t":
            suggested_code = "P.115"
            suffix = "t"
            unit = "t"
            text = f"{value.replace('.', ',')}t"
        elif ocr_suffix == "m":
            suggested_code = "P.117"
            suffix = "m"
            unit = "m"
            text = f"{value.replace('.', ',')}m"
        else:
            suggested_code = f"{'P.127' if is_p127 else 'R.306'}-{value}"
            text = f"{value} km/h"
        rejection_reasons = [
            f"{v['source']}:{v.get('reason')}"
            for v in resolved.get("votes", [])
            if not v.get("accepted") and v.get("reason")
        ]
        if resolved.get("conflict"):
            rejection_reasons.append("vote_conflict")
        return {
            "text": text,
            "value": value,
            "confidence": round(float(confidence), 3),
            "code": suggested_code,
            "suffix": suffix,
            "unit": unit,
            "ocr_suffix": ocr_suffix,
            "ocr_text": str((ocr or {}).get("text", "")),
            "source": source,
            "votes": resolved.get("votes", []),
            "conflict": bool(resolved.get("conflict")),
            "independent": bool(resolved.get("independent")),
            "usable": bool(resolved.get("usable")),
            "ocr_confidence": round(ocr_conf, 3),
            "digit_template": digits,
            "static_value": static_value,
            "rejection_reasons": rejection_reasons,
        }

    # P.115/P.116/P.117/P.118/P.119
    expected_suffix = "t" if code in ("P.115", "P.116") else "m"
    static_value = ""
    if "-" in code:
        tail = code.split("-", 1)[1]
        match = re.match(r"(\d+(?:\.\d+)?)([tm])", tail)
        if match:
            static_value = match.group(1)
    suffix = expected_suffix
    suggested = code
    votes: list[dict] = []
    if digit_value and re.fullmatch(r"\d+(?:\.\d+)?", digit_value.replace(",", ".")):
        votes.append(_make_vote(
            "digit_template", digit_value, expected_suffix, digit_conf,
            usable=digit_conf >= VALUE_ACCEPT_CONF,
            reason="" if digit_conf >= VALUE_ACCEPT_CONF else "below_value_threshold",
        ))
    elif digit_value:
        votes.append(_make_vote("digit_template", digit_value, expected_suffix, digit_conf, usable=False,
                                reason="malformed_number"))
    if ocr_value and re.fullmatch(r"\d+(?:\.\d+)?", ocr_value.replace(",", ".")):
        ocr_vote_suffix = ocr_suffix if ocr_suffix in ("t", "m") else expected_suffix
        votes.append(_make_vote(
            "ocr", ocr_value, ocr_vote_suffix, ocr_conf,
            usable=ocr_conf >= VALUE_ACCEPT_CONF,
            reason="" if ocr_conf >= VALUE_ACCEPT_CONF else "below_value_threshold",
            raw_text=str((ocr or {}).get("text", "")),
        ))
    resolved = _resolve_votes(
        votes, static_value=static_value, static_suffix=expected_suffix, source_kind="number"
    )
    selected = resolved.get("selected")
    if selected is None:
        # OCR may see a plain speed number on a load/height prediction; keep
        # the legacy speed-value rescue result shape when OCR text exists.
        if ocr_kind == "speed" and ocr_value.isdigit() and int(ocr_value) in SPEED_LIMIT_VALUES:
            suggested = f"P.127-{ocr_value}"
            return {
                "text": f"{ocr_value}{expected_suffix}",
                "value": ocr_value,
                "confidence": round(ocr_conf, 3),
                "code": suggested,
                "suffix": expected_suffix,
                "unit": expected_suffix,
                "ocr_suffix": ocr_suffix,
                "ocr_text": str((ocr or {}).get("text", "")),
                "source": "ocr",
                "votes": votes,
                "conflict": bool(resolved.get("conflict")),
                "independent": False,
                "usable": False,
                "ocr_confidence": round(ocr_conf, 3),
                "digit_template": digits,
                "static_value": static_value,
                "rejection_reasons": [f"{v['source']}:{v.get('reason')}" for v in votes if v.get("reason")],
            }
        return None
    value = str(selected["value"])
    source = str(selected["source"])
    confidence = float(selected["confidence"]) if source != "code" else 0.0
    if ocr_suffix in ("t", "m"):
        suffix = ocr_suffix
        if suffix == "t":
            suggested = "P.115"
        elif code in ("P.117", "P.118", "P.119"):
            suggested = code
        else:
            suggested = "P.117"
    elif ocr_kind == "speed" and code in ("P.115", "P.116"):
        if ocr_value.isdigit() and int(ocr_value) in SPEED_LIMIT_VALUES:
            suggested = f"P.127-{ocr_value}"
    display = value.replace(".", ",") if suffix in ("t", "m") else value
    rejection_reasons = [
        f"{v['source']}:{v.get('reason')}"
        for v in resolved.get("votes", [])
        if not v.get("accepted") and v.get("reason")
    ]
    if resolved.get("conflict"):
        rejection_reasons.append("vote_conflict")
    return {
        "text": f"{display}{suffix}",
        "value": value,
        "confidence": round(float(confidence), 3),
        "code": suggested,
        "suffix": suffix,
        "unit": suffix,
        "ocr_suffix": ocr_suffix,
        "ocr_text": str((ocr or {}).get("text", "")),
        "source": source,
        "votes": resolved.get("votes", []),
        "conflict": bool(resolved.get("conflict")),
        "independent": bool(resolved.get("independent")),
        "usable": bool(resolved.get("usable")),
        "ocr_confidence": round(ocr_conf, 3),
        "digit_template": digits,
        "static_value": static_value,
        "rejection_reasons": rejection_reasons,
    }
