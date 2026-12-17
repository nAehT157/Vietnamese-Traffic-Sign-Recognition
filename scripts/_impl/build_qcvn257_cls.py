"""
Dựng dataset phân loại QCVN mở rộng cho classifier tầng 2.

Thành phần:
  - 257 mã trong backend/app/assets/qcvn/index.json
  - 6 mã có thật trong bộ 82 lớp nhưng ngoài index:
      P.122, I.434a, I.426, R.301i, P.123c, W.239b
  - 1 lớp `background` (~2.000 crop nền đường/cây/xe/cột, không giao GT box)

Mỗi lớp biển:
  - crop thật từ official82/{train,val} + hard_cases_84 (nếu khớp mã)
  - ảnh synthetic từ template, có nhiều biến thể số cho P.115/P.117
  - background thật làm nền

Kết quả: preprocessing_output/qcvn257_cls/{train,val}/<code>/*.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from app.domain.sign_registry import resolve_class  # noqa: E402
from app.domain.value_classes import VALUE_CLASSES, VALUE_CLASS_CODES  # noqa: E402
from scripts._impl.data_cleaning_common import analyze_image_hashes_v3, detect_letterbox_content, dhash_from_gray  # noqa: E402

ASSET = PROJECT / "backend" / "app" / "assets" / "qcvn"
ASSET_VALUES = PROJECT / "backend" / "app" / "assets" / "qcvn_values"
INDEX = ASSET / "index.json"
INDEX_CODES = set(json.loads(INDEX.read_text(encoding="utf-8")))
EXTRA_CODES = ("P.122", "I.434a", "I.426", "R.301i", "P.123c", "W.239b")
CLASS_CODES = sorted(INDEX_CODES | set(EXTRA_CODES) | set(VALUE_CLASS_CODES))
BACKGROUND = "background"
OFFICIAL = PROJECT / "preprocessing_output" / "official82"
EXTERNAL = PROJECT / "dataset" / "external_train" / "dataset"
HARD = PROJECT / "dataset" / "hard_cases_84"
OUT = PROJECT / "preprocessing_output" / "qcvn257_cls"
CLEAN_DET_DEFAULT = PROJECT / "preprocessing_output" / "clean_det_v2"
NEG_EVAL_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls" / "val" / "background"
NEG_EVAL_MANIFEST = PROJECT / "preprocessing_output" / "recognition_fixes_2026-12-15" / "negatives100_after.json"
HARD_NEG_NAMES = ("bg_00136.jpg", "bg_00311.jpg", "bg_00044.jpg", "bg_00214.jpg")
WEAK_SMALL_CLASSES = (
    "P.130", "P.127-40", "P.127-50", "P.127-60", "P.127-80",
    "P.102", "R.302a", "P.123b", "P.124a", "W.201a",
)
RARE_REAL_MIN_TRAIN = 30
WEAK_SMALL_VARIANTS = 2
SIZE = 224
SYN_TRAIN = 25
SYN_VAL = 6
REAL_TRAIN_CAP = 150
REAL_VAL_CAP = 60
EXTERNAL_TRAIN_CAP = 70
EXTERNAL_CAPS = {
    "W.201b": 130,
    "W.201a": 110,
    "P.124a": 110,
    "P.124b": 80,
    "P.124d": 110,
}
BG_TRAIN = 1600
BG_VAL = 400
BG_SIZE = 256
_REUSE_EXISTING_OUTPUT = False
DEGRADE_RATIO = 0.55
SYN_OVERRIDES = {"W.201b": 70, "W.201a": 40, "P.124b": 50}
for _value_code in VALUE_CLASS_CODES:
    SYN_OVERRIDES[_value_code] = 45
SYN_OVERRIDES.update({
    "IE.451": 60,
    "IE.465": 80,
    "I.452": 60,
    "I.463a": 60,
    "I.440": 50,
    "IE.450": 40,
    "IE.454": 40,
})

DATA_82_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"


def _detector82_codes() -> set[str]:
    """Các mã QCVN thực sự có trong bộ phát hiện 82 lớp (Kaggle 82)."""
    try:
        names = yaml.safe_load(DATA_82_YAML.read_text(encoding="utf-8"))["names"]
    except Exception:
        return set()
    codes: set[str] = set()
    for idx, name in enumerate(names):
        try:
            meta = resolve_class(str(name), int(idx))
        except Exception:
            continue
        code = str((meta or {}).get("code") or "")
        if code and not code.startswith("CLS-"):
            codes.add(code)
    return codes


DETECTOR82_CODES = _detector82_codes()
ABSENT_FROM_DETECTOR_SYN = 130
for _code in CLASS_CODES:
    if _code != BACKGROUND and _code not in DETECTOR82_CODES:
        SYN_OVERRIDES[_code] = max(
            SYN_OVERRIDES.get(_code, SYN_TRAIN), ABSENT_FROM_DETECTOR_SYN
        )

TEMPLATE_ALIASES = {
    "P.122": "R.122.png",
    "P.123c": "P.137.png",
}

# Next-build convention: exact duplicate template images must not be split
# across two independent classifier classes.  Alias classes are recorded in
# the build manifest (never removed from the runtime catalog/checkpoint 346).
TEMPLATE_DUPLICATE_GROUPS = (
    ("P.122", "R.122"),
    ("P.123c", "P.137"),
    ("I.452", "I.463a"),
)
TEMPLATE_DUPLICATE_CANONICAL = {
    "R.122": "P.122",
    "P.123c": "P.137",
}

VALUE_VARIANTS = {
    "P.115": ("5t", "8t", "10t", "12t", "15t"),
    "P.117": ("2,8m", "3,2m", "3,3m", "3,5m", "4,2m"),
}

FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_extra_template(code: str) -> np.ndarray | None:
    """Vẽ template đơn giản cho 4 mã không có PNG trong thư viện."""
    canvas = np.full((128, 128, 3), 255, np.uint8)
    if code == "I.434a":
        cv2.rectangle(canvas, (6, 6), (121, 121), (180, 80, 20), -1)
        cv2.putText(canvas, "BUS", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.rectangle(canvas, (34, 82), (94, 108), (255, 255, 255), 3)
    elif code == "I.426":
        cv2.rectangle(canvas, (6, 6), (121, 121), (180, 80, 20), -1)
        cv2.rectangle(canvas, (56, 20), (72, 108), (255, 255, 255), -1)
        cv2.rectangle(canvas, (24, 52), (104, 68), (255, 255, 255), -1)
    elif code == "R.301i":
        cv2.circle(canvas, (64, 64), 60, (180, 80, 20), -1)
        pts = np.array([[92, 40], [92, 58], [52, 58], [52, 88], [92, 88], [92, 106], [30, 73]], np.int32)
        cv2.fillPoly(canvas, [pts], (255, 255, 255))
    elif code == "W.239b":
        pts = np.array([[64, 8], [8, 116], [120, 116]], np.int32)
        cv2.fillPoly(canvas, [pts], (0, 215, 245))
        cv2.polylines(canvas, [pts], True, (30, 30, 210), 8)
        cv2.putText(canvas, "4,5m", (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        return None
    return canvas


def _load_png(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def load_template(code: str) -> np.ndarray | None:
    for candidate in (ASSET / f"{code}.png", ASSET_VALUES / f"{code}.png"):
        img = _load_png(candidate)
        if img is not None:
            return img
    if code in TEMPLATE_ALIASES:
        img = _load_png(ASSET / TEMPLATE_ALIASES[code])
        if img is not None:
            return img
    return draw_extra_template(code)


def _draw_p115_value(img: np.ndarray, number: str, style: str) -> np.ndarray:
    """Vẽ P.115 với hai kiểu chữ 't': nhỏ trên-phải và cao ngang tâm cạnh số."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    if style == "small_upper":
        number_size = 76 if len(number) == 1 else 66
        suffix_size = 38
        gap = 10
        number_cy, suffix_cy = 136, 108
    else:
        number_size = 70 if len(number) == 1 else 64
        suffix_size = 54
        gap = 10
        number_cy, suffix_cy = 136, 132
    f_num = _font(number_size)
    f_suf = _font(suffix_size)
    b1 = draw.textbbox((0, 0), number, font=f_num)
    b2 = draw.textbbox((0, 0), "t", font=f_suf)
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
    total = w1 + gap + w2
    start_x = (256 - total) // 2
    num_cx = start_x + w1 // 2
    suf_cx = start_x + w1 + gap + w2 // 2
    draw.text((num_cx - w1 // 2 - b1[0], number_cy - h1 // 2 - b1[1]), number, font=f_num, fill=(0, 0, 0))
    draw.text((suf_cx - w2 // 2 - b2[0], suffix_cy - h2 // 2 - b2[1]), "t", font=f_suf, fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _red_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
        cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)),
    )


def _clear_inner_disc(img: np.ndarray, radius: int = 92) -> None:
    """Xóa lõi trắng/chữ cũ trong vòng đỏ nhưng giữ nguyên pixel viền đỏ."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (img.shape[1] // 2, img.shape[0] // 2), radius, 255, -1)
    clear = (mask > 0) & (_red_mask(img) == 0)
    img[clear] = (255, 255, 255)


def make_p115_variant(template: np.ndarray, number: str, style: str) -> np.ndarray:
    img = cv2.resize(template, (256, 256), interpolation=cv2.INTER_CUBIC)
    _clear_inner_disc(img, 92)
    return _draw_p115_value(img, number, style)


def make_value_variant(template: np.ndarray, code: str, value: str) -> np.ndarray:
    """Xoá số cũ trong lõi và vẽ giá trị mới, giữ viền/tam giác."""
    img = cv2.resize(template, (256, 256), interpolation=cv2.INTER_CUBIC)
    if code == "P.115":
        _clear_inner_disc(img, 92)
        return _draw_p115_value(img, value.rstrip("t"), "small_upper")
    # P.117: chỉ xóa vùng chữ giữa hai tam giác, giữ pixel đỏ của vòng.
    clear = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(clear, (48, 82), (208, 174), 255, -1)
    clear_mask = (clear > 0) & (_red_mask(img) == 0)
    img[clear_mask] = (255, 255, 255)
    center_y = 132
    font_size = 70
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(font_size)
    bbox = draw.textbbox((0, 0), value, font=font)
    x = (256 - (bbox[2] - bbox[0])) // 2 - bbox[0]
    y = center_y - (bbox[3] - bbox[1]) // 2 - bbox[1]
    draw.text((x, y), value, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def value_variants(code: str) -> list[np.ndarray]:
    if code == "P.115":
        template = load_template("P.115")
        if template is None:
            return []
        variants: list[np.ndarray] = []
        for value in VALUE_VARIANTS["P.115"]:
            number = value.rstrip("t")
            variants.append(make_p115_variant(template, number, "small_upper"))
            variants.append(make_p115_variant(template, number, "tall_center"))
        return variants
    if code in VALUE_CLASSES:
        base = load_template(code)
        if base is None:
            return []
        variants = [base]
        if code.startswith("P.115-"):
            number = code.split("-", 1)[1].rstrip("t")
            variants.append(make_p115_variant(base, number, "small_upper"))
            variants.append(make_p115_variant(base, number, "tall_center"))
        names: list[str] = []
        if code.startswith(("P.127-", "R.306-")):
            names.append(f"{code}-kmh.png")
        if code.startswith("P.115-") and "." in code:
            names.append(f"{code}-dot.png")
        if code == "R.411":
            names += ["R.411-straight_left.png", "R.411-two_lanes.png", "R.411-three_lanes.png"]
        if code == "P.113":
            names += ["P.113-combo1.png", "P.113-combo2.png"]
        for name in names:
            extra = _load_png(ASSET_VALUES / name)
            if extra is not None:
                variants.append(extra)
        return variants

    template = load_template(code)
    if template is None:
        return []
    variants = [template]
    if code in ("IE.451", "IE.465", "I.440", "I.452", "I.463a"):
        for path in sorted(ASSET.glob(f"{code}-var*.png")):
            extra = _load_png(path)
            if extra is not None:
                variants.append(extra)
    values = VALUE_VARIANTS.get(code)
    if values:
        return [make_value_variant(template, code, value) for value in values]
    return variants


# ---------------------------------------------------------------------------
# Fix 08: content-conflict guard for family vs value classes and next-build
# sampling by cluster/size/condition with full provenance.
# ---------------------------------------------------------------------------
VALUE_FAMILY_BASES = ("P.127", "P.115", "P.116", "P.117", "P.118", "R.306")
HORIZONTAL_FLIP_SENSITIVE = frozenset({
    "W.201a", "W.201b", "W.202a", "W.202b", "W.203a", "W.203b", "W.203c",
    "P.123a", "P.123b", "P.124a", "P.124b", "P.124c", "P.124d", "P.124e", "P.124f",
    "R.301a", "R.301b", "R.301c", "R.301d", "R.301e", "R.301f", "R.301g", "R.301h",
    "R.302a", "R.302b", "R.302c", "R.308a", "R.308b", "R.411",
})
_OCR_READER = None
_OCR_READER_FAILED = False
_TEMPLATE_OCR_CACHE: dict[str, str] = {}


def _get_optional_ocr():
    global _OCR_READER, _OCR_READER_FAILED
    if _OCR_READER is not None or _OCR_READER_FAILED:
        return _OCR_READER
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        _OCR_READER = RapidOCR()
    except Exception:
        _OCR_READER_FAILED = True
        _OCR_READER = None
    return _OCR_READER


def template_ocr_text(img: np.ndarray) -> str:
    """Best-effort OCR text of a template image (cached; offline CPU)."""
    if img is None or img.size == 0:
        return ""
    key = _variant_hash(np.ascontiguousarray(img))
    if key in _TEMPLATE_OCR_CACHE:
        return _TEMPLATE_OCR_CACHE[key]
    reader = _get_optional_ocr()
    text = ""
    if reader is not None:
        try:
            work = cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)
            result, _ = reader(work)
            parts = []
            for item in result or []:
                if len(item) >= 3 and float(item[2]) >= 0.30:
                    parts.append(str(item[1]).strip())
            text = " ".join(p for p in parts if p)
        except Exception:
            text = ""
    _TEMPLATE_OCR_CACHE[key] = text
    return text


def template_content_numbers(text: str) -> set[str]:
    if not text:
        return set()
    norm = text.replace(",", ".").replace(" ", "")
    return {m.lstrip("0") or "0" for m in re.findall(r"\d+(?:\.\d+)?", norm)}


def template_dhash(img: np.ndarray, size: int = 16) -> int:
    """Simple perceptual dHash to detect same-content images with different SHA."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def _hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def _value_number_signature(code: str) -> str:
    meta = VALUE_CLASSES.get(code)
    if meta is None:
        tail = code.split("-", 1)[1] if "-" in code else ""
        return tail.replace(",", ".").rstrip("tm")
    value_text = str(meta.get("value_text") or "").replace(",", ".")
    match = re.search(r"\d+(?:\.\d+)?", value_text)
    return (match.group(0).lstrip("0") or "0") if match else ""


def neutral_family_variant(code: str, template: np.ndarray) -> np.ndarray:
    """Neutralize a generic family template so it carries no concrete number.

    Used only by the next-build planner; existing checkpoint/class mapping is
    unchanged.  The red ring / triangles / blue disc are preserved.
    """
    img = cv2.resize(template, (256, 256), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = _red_mask(img)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if code == "R.306":
        blue = cv2.inRange(hsv, (90, 50, 30), (140, 255, 255))
        ys, xs = np.where(blue > 0)
        color = (int(np.median(img[ys, xs, 0])), int(np.median(img[ys, xs, 1])), int(np.median(img[ys, xs, 2]))) if len(xs) else (190, 90, 20)
        cv2.circle(mask, (w // 2, h // 2), int(0.42 * min(h, w)), 255, -1)
        img[mask > 0] = color
    elif code == "P.117":
        mask[82:174, 48:208] = 255
        mask[red > 0] = 0
        img[mask > 0] = (255, 255, 255)
    elif code == "P.118":
        mask[56:200, 64:192] = 255
        mask[red > 0] = 0
        img[mask > 0] = (255, 255, 255)
    else:
        cv2.circle(mask, (w // 2, h // 2), int(0.42 * min(h, w)), 255, -1)
        mask[red > 0] = 0
        img[mask > 0] = (255, 255, 255)
    return img


def detect_template_conflicts(
    templates: dict[str, list[np.ndarray]],
    *,
    ocr_fn=template_ocr_text,
) -> dict:
    """Detect semantic/visual conflicts between family and value templates.

    Works even when file SHA differs: compares OCR-rendered numeric content for
    generic family vs value classes of the same family, plus a perceptual dHash
    duplicate check across different class codes.
    """
    content_conflicts: list[dict] = []
    blocked_family_variants: dict[str, list[int]] = defaultdict(list)
    duplicate_content_groups: list[dict] = []
    signatures: dict[str, list[dict]] = {}
    for code, variants in templates.items():
        entries = []
        is_family = code in VALUE_FAMILY_BASES
        for idx, img in enumerate(variants):
            if img is None or img.size == 0:
                continue
            # OCR numbers are only consumed for generic value-family bases
            # (checked below for family-vs-value conflicts); skipping OCR on
            # the other ~430 templates preserves exact conflict decisions and
            # avoids dozens of minutes of redundant CPU OCR.
            ocr_text = ocr_fn(img) if (ocr_fn is not None and is_family) else ""
            entries.append({
                "idx": idx,
                "sha256": _variant_hash(img),
                "dhash": template_dhash(img),
                "ocr_text": ocr_text,
                "numbers": sorted(template_content_numbers(ocr_text)),
            })
        signatures[code] = entries

    for family in VALUE_FAMILY_BASES:
        if family not in signatures:
            continue
        family_entries = signatures[family]
        value_codes = [
            c for c in signatures
            if c != family and str(c).startswith(family + "-") and VALUE_CLASSES.get(c)
        ]
        for entry in family_entries:
            for number in entry["numbers"]:
                for value_code in value_codes:
                    sig = _value_number_signature(value_code)
                    if sig and sig == number:
                        content_conflicts.append({
                            "type": "family_vs_value_ocr_content",
                            "family_code": family,
                            "value_code": value_code,
                            "family_variant_index": entry["idx"],
                            "family_variant_sha256": entry["sha256"],
                            "ocr_text": entry["ocr_text"],
                            "number": number,
                            "reason": "generic_family_template_shows_specific_value",
                        })
                        blocked_family_variants[family].append(entry["idx"])
            # Perceptual near-duplicate with a specific value class even when
            # OCR is empty and file hashes differ.
            for value_code in value_codes:
                for other in signatures.get(value_code, []):
                    if _hamming(entry["dhash"], other["dhash"]) <= 2:
                        content_conflicts.append({
                            "type": "family_vs_value_visual_content",
                            "family_code": family,
                            "value_code": value_code,
                            "family_variant_index": entry["idx"],
                            "family_variant_sha256": entry["sha256"],
                            "value_variant_sha256": other["sha256"],
                            "hamming_dhash": _hamming(entry["dhash"], other["dhash"]),
                            "reason": "near_duplicate_family_and_value_template",
                        })
                        blocked_family_variants[family].append(entry["idx"])

    # Cross-class near-duplicate content groups (even with different SHA).
    all_entries = [
        (code, entry)
        for code, entries in signatures.items()
        for entry in entries
    ]
    seen_pairs: set[tuple[str, str, int, int]] = set()
    for i in range(len(all_entries)):
        code_a, entry_a = all_entries[i]
        for j in range(i + 1, len(all_entries)):
            code_b, entry_b = all_entries[j]
            if code_a == code_b:
                continue
            pair = tuple(sorted((code_a, code_b)))
            if _hamming(entry_a["dhash"], entry_b["dhash"]) <= 2:
                key = (pair[0], pair[1], entry_a["idx"], entry_b["idx"])
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                known_alias = (
                    pair in {tuple(sorted(g[:2])) for g in TEMPLATE_DUPLICATE_GROUPS}
                )
                duplicate_content_groups.append({
                    "codes": list(pair),
                    "variant_indices": {code_a: entry_a["idx"], code_b: entry_b["idx"]},
                    "variant_sha256": {code_a: entry_a["sha256"], code_b: entry_b["sha256"]},
                    "hamming_dhash": _hamming(entry_a["dhash"], entry_b["dhash"]),
                    "known_alias": bool(known_alias),
                })
                # Block conflict from a generic family side if not already listed.
                for fam in (code_a, code_b):
                    if fam in VALUE_FAMILY_BASES:
                        other = code_b if fam == code_a else code_a
                        if other != fam and other not in blocked_family_variants.get(fam, []):
                            idx = entry_a["idx"] if fam == code_a else entry_b["idx"]
                            blocked_family_variants.setdefault(fam, []).append(idx)
    # Deduplicate blocked variant indices.
    blocked = {code: sorted(set(indices)) for code, indices in blocked_family_variants.items()}
    return {
        "content_conflicts": content_conflicts,
        "blocked_family_variants": blocked,
        "duplicate_content_groups": duplicate_content_groups,
    }


def sign_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Tách biển khỏi nền trắng của mẫu: mask đặc từ contour màu/tối lớn nhất."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    dark = (hsv[:, :, 2] < 90).astype(np.uint8) * 255
    mask = cv2.bitwise_or(colored, dark)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.04 * img.shape[0] * img.shape[1]:
        return None
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, -1)
    x, y, w, h = cv2.boundingRect(contour)
    pad = int(0.04 * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return img[y1:y2, x1:x2], filled[y1:y2, x1:x2]


def _read_detect_rows(
    label_path: Path, w: int, h: int
) -> list[tuple[int, float, float, float, float]] | None:
    """Strict 5-field YOLO labels; returns None if any line is invalid."""
    if not label_path.exists():
        return None
    rows: list[tuple[int, float, float, float, float]] = []
    tol_x, tol_y = max(1.0 / max(1, w), 0.002), max(1.0 / max(1, h), 0.002)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            return None
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            return None
        if not (0 <= cid <= 81 and bw > 0 and bh > 0):
            return None
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            return None
        if (
            cx - bw / 2 < -tol_x
            or cy - bh / 2 < -tol_y
            or cx + bw / 2 > 1 + tol_x
            or cy + bh / 2 > 1 + tol_y
        ):
            return None
        rows.append((cid, cx, cy, bw, bh))
    return rows


def _read_boxes(label_path: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    rows = _read_detect_rows(label_path, w, h)
    if rows is None:
        return []
    return [
        (
            int((cx - bw / 2) * w), int((cy - bh / 2) * h),
            int((cx + bw / 2) * w), int((cy + bh / 2) * h),
        )
        for _cid, cx, cy, bw, bh in rows
    ]


def _intersects(box: tuple[int, int, int, int], boxes: list[tuple[int, int, int, int]]) -> bool:
    x1, y1, x2, y2 = box
    for bx1, by1, bx2, by2 in boxes:
        if min(x2, bx2) - max(x1, bx1) > 0 and min(y2, by2) - max(y1, by1) > 0:
            return True
    return False


def load_backgrounds(split: str, target: int) -> list[np.ndarray]:
    """Cắt background 256×256 không giao bất kỳ GT box nào."""
    rng = random.Random(17 if split == "train" else 23)
    img_dir = OFFICIAL / split / "images"
    lbl_dir = OFFICIAL / split / "labels"
    images = [p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    rng.shuffle(images)
    out: list[np.ndarray] = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < BG_SIZE:
            continue
        boxes_rows = _read_detect_rows(lbl_dir / f"{path.stem}.txt", w, h)
        if boxes_rows is None:
            continue
        boxes = _read_boxes(lbl_dir / f"{path.stem}.txt", w, h)
        for _ in range(4):
            x = rng.randint(0, w - BG_SIZE)
            y = rng.randint(0, h - BG_SIZE)
            box = (x, y, x + BG_SIZE, y + BG_SIZE)
            if _intersects(box, boxes):
                continue
            crop = img[y:y + BG_SIZE, x:x + BG_SIZE]
            if float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) < 4.0:
                continue
            out.append(crop.copy())
            if len(out) >= target:
                return out
    return out


def _crop_from_box(
    img: np.ndarray,
    box: list[float],
    pad_ratio: float = 0.12,
    min_side: int = 8,
) -> np.ndarray | None:
    """Crop normalized YOLO box -> square letterboxed SIZE image (no distortion)."""
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
    x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
    pad_x, pad_y = int(pad_ratio * (x2 - x1)), int(pad_ratio * (y2 - y1))
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    if x2 - x1 < max(1, int(min_side)) or y2 - y1 < max(1, int(min_side)):
        return None
    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    scale = min(SIZE / float(cw), SIZE / float(ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    top, bottom = (SIZE - nh) // 2, SIZE - nh - (SIZE - nh) // 2
    left, right = (SIZE - nw) // 2, SIZE - nw - (SIZE - nw) // 2
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REPLICATE
    )


def real_crops(
    split: str,
    names: list[str],
    root: Path = OFFICIAL,
    exclude_stems: set[str] | None = None,
    cap: int | None = None,
    min_crop_side: int = 8,
) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    if cap is None:
        cap = REAL_TRAIN_CAP if split == "train" else REAL_VAL_CAP
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    for label_path in sorted(lbl_dir.glob("*.txt")):
        if exclude_stems and label_path.stem in exclude_stems:
            continue
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = img_dir / (label_path.stem + ext)
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            continue
        for cls_id, cx, cy, bw, bh in rows:
            if cls_id >= len(names):
                continue
            meta = resolve_class(names[cls_id], cls_id)
            if meta.get("non_sign") or meta.get("unconfirmed_mapping"):
                continue
            code = meta["code"]
            if code not in CLASS_CODES or code == BACKGROUND:
                continue
            if len(out[code]) >= cap:
                continue
            crop = _crop_from_box(img, [cx, cy, bw, bh], min_side=min_crop_side)
            if crop is not None:
                out[code].append(crop)
    return out


def real_crops_from_clean_root(
    clean_root: Path,
    split: str,
    names: list[str],
    min_crop_side: int = 8,
    cap: int | None = None,
) -> dict[str, list[np.ndarray]]:
    """Real crops only from the deduplicated Fix 04 clean split (train or val)."""
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    if cap is None:
        cap = REAL_TRAIN_CAP if split == "train" else REAL_VAL_CAP
    img_dir = clean_root / split / "images"
    lbl_dir = clean_root / split / "labels"
    for img_path in sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    ):
        label_path = lbl_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            continue
        for cls_id, cx, cy, bw, bh in rows:
            if cls_id >= len(names):
                continue
            meta = resolve_class(names[cls_id], cls_id)
            if meta.get("non_sign") or meta.get("unconfirmed_mapping"):
                continue
            code = meta["code"]
            if code not in CLASS_CODES or code == BACKGROUND:
                continue
            if len(out[code]) >= cap:
                continue
            crop = _crop_from_box(img, [cx, cy, bw, bh], min_side=min_crop_side)
            if crop is not None:
                out[code].append(crop)
    return out


def load_backgrounds_from_clean_root(
    clean_root: Path,
    split: str,
    target: int,
) -> list[np.ndarray]:
    """Sample GT-free background crops from the clean split only."""
    rng = random.Random(1701 if split == "train" else 2301)
    img_dir = clean_root / split / "images"
    lbl_dir = clean_root / split / "labels"
    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    rng.shuffle(images)
    out: list[np.ndarray] = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < BG_SIZE:
            continue
        rows = _read_detect_rows(lbl_dir / f"{path.stem}.txt", w, h)
        if rows is None:
            continue
        boxes = _read_boxes(lbl_dir / f"{path.stem}.txt", w, h)
        for _ in range(4):
            x = rng.randint(0, w - BG_SIZE)
            y = rng.randint(0, h - BG_SIZE)
            box = (x, y, x + BG_SIZE, y + BG_SIZE)
            if _intersects(box, boxes):
                continue
            crop = img[y:y + BG_SIZE, x:x + BG_SIZE]
            if float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) < 4.0:
                continue
            out.append(crop.copy())
            if len(out) >= target:
                return out
    return out


def _load_forbidden_negative_hashes() -> tuple[set[str], list[dict]]:
    """SHA256 of the evaluation hard negatives/negatives100 (old val/background)."""
    names: list[str] = []
    if NEG_EVAL_MANIFEST.is_file():
        try:
            data = json.loads(NEG_EVAL_MANIFEST.read_text(encoding="utf-8"))
            names = [
                str(r.get("image")) for r in
                ((data.get("negatives") or {}).get("per_image") or [])
            ]
        except Exception:
            names = []
    for name in HARD_NEG_NAMES:
        if name not in names:
            names.append(name)
    hashes: set[str] = set()
    records: list[dict] = []
    for name in sorted(set(names)):
        path = NEG_EVAL_DIR / name
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes.add(digest)
        records.append({"name": name, "path": str(path), "sha256": digest})
    return hashes, records


# ---------------------------------------------------------------------------
# Fix 08: deterministic stratified sampling (source/cluster/size/condition)
# and per-crop provenance for next-build datasets.
# ---------------------------------------------------------------------------
DEFAULT_CLEAN_SPLIT_MANIFEST = (
    PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split"
    / "proposal" / "clean_split_manifest.json"
)
CLEAN_SOURCE_PRIORITY = {
    "external_train/train": 0,
    "external_train/val": 1,
    "external_train/test": 2,
    "official82/train": 3,
    "official82/val": 4,
    "official82/test": 5,
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SIZE_BIN_EDGES = (
    (12.0, "lt12"),
    (20.0, "12_20"),
    (32.0, "20_32"),
    (64.0, "32_64"),
    (float("inf"), "ge64"),
)
PROVENANCE_SCHEMA = "fix08.builder_crop_provenance.v1"


def horizontal_flip_sensitive_codes() -> list[str]:
    """Classes whose meaning changes when horizontally mirrored.

    Explicit directional codes plus conservative suffix-variant families
    (e.g. W.201a / W.201b, P.124a..f).  All augmentations in this builder are
    flip-free; this list is recorded in provenance/manifest for auditing.
    """
    sensitive = set(HORIZONTAL_FLIP_SENSITIVE)
    groups: dict[str, list[str]] = defaultdict(list)
    for code in CLASS_CODES:
        match = re.match(r"^(.+?)([a-z])$", str(code))
        if match:
            groups[match.group(1)].append(str(code))
    for codes in groups.values():
        if len(codes) > 1:
            sensitive.update(codes)
    return sorted(c for c in sensitive if c in CLASS_CODES)


def _size_bin(min_side: float) -> str:
    for edge, label in SIZE_BIN_EDGES:
        if float(min_side) < edge:
            return label
    return SIZE_BIN_EDGES[-1][1]


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _deterministic_seed(seed: int, *parts: str) -> int:
    payload = "|".join([str(seed), *[str(p) for p in parts]]).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _image_condition_stats(img: np.ndarray) -> dict:
    """Image/crop condition tags used for stratified sampling."""
    if img is None or img.size == 0:
        return {"light": "unknown", "contrast": "unknown", "sharpness": "unknown", "condition": "unknown"}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())
    lap = float(cv2.Laplacian(gray, cv2.CV_32F).var()) if min(gray.shape[:2]) >= 8 else 0.0
    light = "dark" if mean < 70.0 else ("bright" if mean > 185.0 else "normal")
    contrast = "low" if std < 28.0 else ("high" if std > 80.0 else "normal")
    sharpness = "blurry" if lap < 25.0 else ("sharp" if lap > 800.0 else "normal")
    return {
        "light": light,
        "contrast": contrast,
        "sharpness": sharpness,
        "condition": f"{light}|{contrast}|{sharpness}",
    }


def _load_clean_manifest_row_index(manifest_path: Path) -> dict[str, dict[str, dict]]:
    """Reconstruct clean_det_v2 <-> clean_split_manifest row mapping.

    Reproduces build_clean_det_v2 canonical choice: group rows by SHA256 per
    split, choose canonical by (SOURCE_PRIORITY, path), assign clean filenames
    in sorted canonical order with `__<source>` collision suffixing.  Also
    keeps a SHA index so any suffixed/unexpected filename can still resolve
    safely and be SHA-verified.
    """
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict]] = {}
    for split in ("train", "val", "test"):
        rows = list((payload.get("splits") or {}).get(split, {}).get("images_list") or [])
        if not rows:
            continue
        by_sha: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_sha[str(row.get("sha256"))].append(row)
        chosen: list[dict] = []
        by_sha_index: dict[str, dict] = {}
        for sha, group in by_sha.items():
            group_sorted = sorted(
                group,
                key=lambda r: (
                    CLEAN_SOURCE_PRIORITY.get(str(r.get("source")), 99),
                    str(r.get("path", "")),
                ),
            )
            canon = group_sorted[0]
            chosen.append(canon)
            by_sha_index[sha] = canon
        chosen.sort(
            key=lambda r: (
                CLEAN_SOURCE_PRIORITY.get(str(r.get("source")), 99),
                str(r.get("path", "")),
            )
        )
        used_names: set[str] = set()
        by_name: dict[str, dict] = {}
        for row in chosen:
            src_img = Path(str(row.get("path") or row.get("image") or ""))
            stem = src_img.stem
            if stem in used_names:
                source_tag = str(row.get("source") or "src").replace("/", "_")
                stem = f"{stem}__{source_tag}"
                suffix = 0
                while stem in used_names:
                    suffix += 1
                    stem = f"{src_img.stem}__{source_tag}_{suffix}"
            used_names.add(stem)
            ext = src_img.suffix.lower() or ".jpg"
            clean_name = f"{stem}{ext}"
            by_name[clean_name] = row
        out[split] = {"by_name": by_name, "by_sha": by_sha_index}
    return out





# ---------------------------------------------------------------------------
# clean_det_v3 compatibility helpers (Bước 1.2 DATA FREEZE V3)
# ---------------------------------------------------------------------------



def _analyze_bgr_hashes_local(bgr: np.ndarray) -> dict:
    """Same hash definitions as data_cleaning_common.analyze_image_hashes_v3
    on an in-memory BGR array (for post-JPEG final background crop checks)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = int(gray.shape[0]), int(gray.shape[1])
    lb = detect_letterbox_content(gray)
    x, y, cw, ch = lb["content_bbox"]
    content = gray[y:y + ch, x:x + cw] if (0 <= x < w and 0 <= y < h) else gray
    if content is None or content.size == 0:
        content = gray
        cw, ch = w, h
    dh_orig = dhash_from_gray(gray)
    gray8 = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    dh_red8 = dhash_from_gray(gray8)
    cdh_orig = dhash_from_gray(content)
    content8 = cv2.resize(content, (max(1, cw // 8), max(1, ch // 8)), interpolation=cv2.INTER_AREA)
    cdh_red8 = dhash_from_gray(content8)
    return {
        "width": w,
        "height": h,
        "dhash_original": int(dh_orig),
        "dhash_reduced8": int(dh_red8),
        "content_dhash_original": int(cdh_orig),
        "content_dhash_reduced8": int(cdh_red8),
        "letterbox": lb,
    }



def _load_cleaning_manifest_index(cleaning_manifest_path: Path) -> dict[str, dict[str, dict]]:
    """Map clean_det_v3 output filename -> original source metadata per split.

    clean_det_v3 crops letterbox images to lossless PNG, so the clean output
    SHA differs from the original source SHA.  ``_cleaning_manifest.json``
    records both and the reviewed content-split cluster id; use it instead of
    matching clean files by source SHA.
    """
    payload = json.loads(Path(cleaning_manifest_path).read_text(encoding="utf-8"))
    images = payload.get("images") or {}
    by_split_records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    if isinstance(images, dict):
        for split in ("train", "val", "test"):
            by_split_records[split] = [r for r in (images.get(split) or []) if isinstance(r, dict)]
    elif isinstance(images, list):
        for rec in images:
            if not isinstance(rec, dict):
                continue
            split = str(rec.get("output_image", "")).split("/", 1)[0]
            if split in by_split_records:
                by_split_records[split].append(rec)
    out: dict[str, dict[str, dict]] = {"train": {}, "val": {}, "test": {}}
    for split, recs in by_split_records.items():
        for rec in recs:
            rel = str(rec.get("output_image") or "")
            if not rel:
                continue
            fname = Path(rel).name
            w, h = rec.get("width"), rec.get("height")
            image_size = [int(w), int(h)] if w and h else None
            src_sha = rec.get("sha256_source")
            cluster = rec.get("cluster_id") or (f"sha:{src_sha}" if src_sha else f"file:{fname}")
            out[split][fname] = {
                "image": fname,
                "path": rec.get("source_image") or "",
                "source": rec.get("source"),
                "sha256": src_sha,
                "cluster_id": str(cluster),
                "image_size": image_size,
                "source_image_size_original": (
                    [int(rec.get("orig_width")), int(rec.get("orig_height"))]
                    if rec.get("orig_width") and rec.get("orig_height") else None
                ),
                "box_count": rec.get("box_count_output"),
                "classes": rec.get("classes"),
                "clean_output_sha256": rec.get("sha256_output"),
                "output_image": rel,
                "is_existing_background": bool(rec.get("is_existing_background", False)),
                "clean_det_record": True,
            }
    return out


_BG_HSV_BLUE = ((95, 110, 55), (130, 255, 255))
_BG_HSV_RED_1 = ((0, 120, 55), (10, 255, 255))
_BG_HSV_RED_2 = ((170, 120, 55), (179, 255, 255))
_BG_HSV_YELLOW = ((15, 140, 95), (34, 255, 255))


def _bg_sign_color_reject(crop_bgr: np.ndarray) -> bool:
    """Reject a background candidate containing compact VN sign-colour blobs
    (same HSV/morphology/connectedComponents rules as build_clean_det_v3)."""
    h, w = crop_bgr.shape[:2]
    crop_area = float(max(1, h * w))
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    masks = {
        "blue": cv2.inRange(hsv, _BG_HSV_BLUE[0], _BG_HSV_BLUE[1]),
        "red": cv2.bitwise_or(
            cv2.inRange(hsv, _BG_HSV_RED_1[0], _BG_HSV_RED_1[1]),
            cv2.inRange(hsv, _BG_HSV_RED_2[0], _BG_HSV_RED_2[1]),
        ),
        "yellow": cv2.inRange(hsv, _BG_HSV_YELLOW[0], _BG_HSV_YELLOW[1]),
    }
    kernel = np.ones((3, 3), np.uint8)
    total_color = 0
    for mask in masks.values():
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        total_color += int(np.count_nonzero(m))
        n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, int(n)):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 180 and float(area) < 0.003 * crop_area:
                continue
            fill_ratio = area / float(max(1, bw * bh))
            aspect = bw / float(max(1, bh))
            if fill_ratio >= 0.42 and 0.35 <= aspect <= 3.0:
                return True
    if total_color / crop_area >= 0.04:
        return True
    return False


def _bg_crop_quality_ok(crop_bgr: np.ndarray) -> tuple[bool, dict]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    std = float(gray.std())
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 100, 200)
    edge_frac = float(np.count_nonzero(edges)) / float(max(1, h * w))
    ok = bool(std >= 14.0 and lap >= 25.0 and edge_frac >= 0.015)
    return ok, {
        "gray_std": round(std, 3),
        "laplacian_var": round(lap, 3),
        "canny_edge_fraction": round(edge_frac, 6),
        "light": "dark" if float(gray.mean()) < 70.0 else ("bright" if float(gray.mean()) > 185.0 else "normal"),
    }


def _expand_boxes_px(boxes_px: list[tuple[int, int, int, int]], w: int, h: int) -> list[tuple[float, float, float, float]]:
    out = []
    for x1, y1, x2, y2 in boxes_px:
        bw, bh = max(0, x2 - x1), max(0, y2 - y1)
        margin = max(16.0, 0.25 * max(bw, bh))
        out.append((x1 - margin, y1 - margin, x2 + margin, y2 + margin))
    return out


def _intersects_expanded(box: tuple[int, int, int, int], expanded: list[tuple[float, float, float, float]]) -> bool:
    x1, y1, x2, y2 = box
    for bx1, by1, bx2, by2 in expanded:
        if min(float(x2), bx2) - max(float(x1), bx1) > 0 and min(float(y2), by2) - max(float(y1), by1) > 0:
            return True
    return False


_LSH_SIZES = (10, 9, 9, 9, 9, 9, 9)
_LSH_BOUNDS: list[tuple[int, int]] = []
_pos = 0
for _sz in _LSH_SIZES:
    _LSH_BOUNDS.append((_pos, _pos + _sz))
    _pos += _sz


def _build_lsh_for_hash_key(hash_pairs: list[tuple[str, int]]) -> list[dict[int, list[tuple[str, int]]]]:
    buckets: list[dict[int, list[tuple[str, int]]]] = [defaultdict(list) for _ in _LSH_BOUNDS]
    for ident, hv in hash_pairs:
        for bi, (lo, hi) in enumerate(_LSH_BOUNDS):
            buckets[bi][(int(hv) >> lo) & ((1 << (hi - lo)) - 1)].append((ident, int(hv)))
    return buckets


def _query_lsh(hv: int, buckets: list[dict[int, list[tuple[str, int]]]], threshold: int = 6) -> str | None:
    for bi, (lo, hi) in enumerate(_LSH_BOUNDS):
        key = (int(hv) >> lo) & ((1 << (hi - lo)) - 1)
        for ident, hb in buckets[bi].get(key, ()):
            if (int(hv) ^ int(hb)).bit_count() <= threshold:
                return ident
    return None


_BG_HASH_KEYS = ("dhash_original", "dhash_reduced8", "content_dhash_original", "content_dhash_reduced8")


def _load_classifier_bg_forbidden_refs() -> tuple[dict[str, list[Path]], list[dict]]:
    """Reference negative sets required by DATA FREEZE V3 cls_v9 validation."""
    sets: dict[str, list[Path]] = {}
    v8_manifest = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "_build_manifest.json"
    neg100_names: list[str] = []
    if v8_manifest.is_file():
        try:
            m = json.loads(v8_manifest.read_text(encoding="utf-8"))
            neg100_names = [str(x) for x in (m.get("forbidden_negative_eval_names") or [])]
        except Exception:
            neg100_names = []
    sets["negatives100"] = [NEG_EVAL_DIR / n for n in neg100_names if (NEG_EVAL_DIR / n).is_file()]
    extra_paths: list[Path] = []
    extra_manifest = PROJECT / "preprocessing_output" / "fix_06" / "20261216_current_audit" / "negatives_extra_50.json"
    if extra_manifest.is_file():
        try:
            ex = json.loads(extra_manifest.read_text(encoding="utf-8"))
            for it in ex.get("items") or []:
                p = Path(str(it.get("path") or ""))
                if p.is_file():
                    extra_paths.append(p)
                else:
                    alt = NEG_EVAL_DIR / str(it.get("image") or "")
                    if alt.is_file():
                        extra_paths.append(alt)
        except Exception:
            extra_paths = []
    sets["negatives_extra_50"] = sorted(set(extra_paths))
    sets["qcvn257_cls_val_background"] = sorted(
        p for p in NEG_EVAL_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ) if NEG_EVAL_DIR.is_dir() else []
    all_refs = sorted({p for paths in sets.values() for p in paths})
    rows: list[dict] = []
    for p in all_refs:
        try:
            info = analyze_image_hashes_v3(p)
            if not info:
                continue
            rows.append({
                "path": str(p),
                "name": p.name,
                "sha256": _file_sha256(p),
                **{k: int(info[k]) for k in _BG_HASH_KEYS},
            })
        except Exception:
            continue
    return sets, rows


def _build_forbidden_lsh(rows: list[dict]) -> tuple[set[str], dict[str, list[dict[int, list[tuple[str, int]]]]]]:
    shas = {str(r["sha256"]) for r in rows if r.get("sha256")}
    index: dict[str, list[dict[int, list[tuple[str, int]]]]] = {}
    for key in _BG_HASH_KEYS:
        pairs = [(str(r.get("name") or r.get("path")), int(r[key])) for r in rows if r.get(key) is not None]
        index[key] = _build_lsh_for_hash_key(pairs)
    return shas, index


def _near_forbidden(sha: str, fp: dict, forbidden_shas: set[str], forbidden_index: dict) -> bool:
    if sha and sha in forbidden_shas:
        return True
    for key in _BG_HASH_KEYS:
        if fp.get(key) is not None and _query_lsh(int(fp[key]), forbidden_index[key], 6) is not None:
            return True
    return False


def _reuse_train_backgrounds_from_clean_det_v3(
    clean_root: Path,
    *,
    target: int = BG_TRAIN,
) -> tuple[list[dict], dict]:
    """Reuse the already HSV/GT/leak-filtered bg_v3_*.jpg train backgrounds
    from clean_det_v3/train directly as classifier v9 train/background."""
    sel_path = clean_root / "background_selection.json"
    if not sel_path.is_file():
        raise SystemExit(f"background_selection.json not found in {clean_root}")
    payload = json.loads(sel_path.read_text(encoding="utf-8"))
    selected = [r for r in (payload.get("selected") or []) if isinstance(r, dict)]
    out: list[dict] = []
    for rec in selected:
        if len(out) >= int(target):
            break
        rel = str(rec.get("output_image") or "")
        path = clean_root / rel
        if not rel or not path.is_file():
            raise SystemExit(f"clean train background file missing: {path}")
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if rec.get("sha256") and sha != rec.get("sha256"):
            raise RuntimeError(f"clean train background SHA mismatch: {path}")
        arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise RuntimeError(f"clean train background decode failed: {path}")
        w, h = int(arr.shape[1]), int(arr.shape[0])
        cond = _image_condition_stats(cv2.resize(arr, (max(1, w // 2), max(1, h // 2))))
        prov = {
            "schema": PROVENANCE_SCHEMA,
            "kind": "background",
            "real_or_synthetic": "real",
            "transformation": "none",
            "split": "train",
            "code": BACKGROUND,
            "source": rec.get("source") or "clean_det_v3/train_gt_free_crop",
            "source_sha256": rec.get("parent_sha256"),
            "cluster_id": rec.get("parent_cluster_id"),
            "clean_image": rel,
            "source_image": rec.get("parent_source_image") or rec.get("parent_image"),
            "source_image_size": [w, h],
            "box_norm": None,
            "box_px": rec.get("crop_bbox_xyxy"),
            "size_bin": _size_bin(float(min(w, h))),
            "condition": cond["condition"],
            "image_condition": cond,
            "crop_pixel_sha256": _array_sha256(arr),
            "crop_shape_hw": [h, w],
            "background_source": {
                "type": "clean_det_v3_clean_bg_v3",
                "split": "train",
                "clean_image": rel,
                "source_sha256": rec.get("parent_sha256"),
                "parent_source_image": rec.get("parent_source_image"),
                "parent_image": rec.get("parent_image"),
                "parent_cluster_id": rec.get("parent_cluster_id"),
                "box_px": rec.get("crop_bbox_xyxy"),
                "crop_pixel_sha256": _array_sha256(arr),
            },
            "flip_h": False,
            "parent_image": rec.get("parent_image"),
            "parent_split": "train",
            "parent_sha256": rec.get("parent_sha256"),
            "parent_output_sha256": rec.get("parent_output_sha256"),
            "parent_cluster_id": rec.get("parent_cluster_id"),
            "clean_output_sha256": sha,
            "dhash_original": rec.get("dhash_original"),
            "dhash_reduced8": rec.get("dhash_reduced8"),
            "content_dhash_original": rec.get("content_dhash_original"),
            "content_dhash_reduced8": rec.get("content_dhash_reduced8"),
        }
        out.append({
            "crop": arr,
            "provenance": prov,
            "encoded_bytes": data,
            "quality": 95,
        })
    stats = {
        "split": "train",
        "method": "reuse_clean_det_v3_bg_v3_hsv_gt_free_leak_filtered",
        "target": int(target),
        "selected": len(out),
        "source_selection_manifest": str(sel_path),
        "source_selected_total": len(selected),
        "sources_selected": ["clean_det_v3/train_gt_free_crop"],
        "unique_parent_clusters": len({r.get("parent_cluster_id") for r in selected[:len(out)]}),
    }
    return out, stats


def _sample_val_backgrounds_from_clean_det_v3(
    clean_root: Path,
    target: int,
    *,
    seed: int = 13,
    clean_det_index: dict[str, dict[str, dict]],
    forbidden_rows: list[dict],
    train_bg_records: list[dict],
) -> tuple[list[dict], dict]:
    """Sample GT-free 256x256 backgrounds ONLY from clean_det_v3/val images.

    Skips bg_v3_* files, avoids all (expanded) GT boxes, rejects sign-colour
    blobs + low-quality crops, and enforces 0 SHA / dHash<=6 overlap against
    negatives100, negatives_extra_50, qcvn257_cls/val/background and all train
    backgrounds (and internal val-background dedupe)."""
    scan = Counter()
    rows = list(forbidden_rows)
    for rec in train_bg_records:
        prov = rec.get("provenance") or {}
        if prov.get("dhash_original") is None:
            continue
        rows.append({
            "path": "cls_v9_train_background",
            "name": str(prov.get("clean_image") or "train_background"),
            "sha256": prov.get("clean_output_sha256") or "",
            **{k: int(prov[k]) for k in _BG_HASH_KEYS if prov.get(k) is not None},
        })
    forbidden_shas, forbidden_index = _build_forbidden_lsh(rows)
    img_dir = clean_root / "val" / "images"
    lbl_dir = clean_root / "val" / "labels"
    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("bg_v3_")
    )
    rng = random.Random(_deterministic_seed(seed, "bg_val_clean_det_v3"))
    rng.shuffle(images)
    out: list[dict] = []
    val_index = clean_det_index.get("val") or {}
    selected_lsh: dict[str, list[dict[int, list[tuple[str, int]]]]] = {
        key: [defaultdict(list) for _ in _LSH_BOUNDS] for key in _BG_HASH_KEYS
    }
    for path in images:
        if len(out) >= int(target):
            break
        row = val_index.get(path.name)
        if row is None:
            scan["rows_unmapped_in_clean_det_manifest"] += 1
            continue
        label_path = lbl_dir / f"{path.stem}.txt"
        if not label_path.is_file():
            scan["missing_label"] += 1
            continue
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            scan["image_unreadable"] += 1
            continue
        h, w = img.shape[:2]
        if min(h, w) < BG_SIZE:
            scan["too_small"] += 1
            continue
        rows_px = _read_detect_rows(label_path, w, h)
        if rows_px is None:
            scan["invalid_label"] += 1
            continue
        boxes_px = [
            (
                int((cx - bw / 2.0) * w), int((cy - bh / 2.0) * h),
                int((cx + bw / 2.0) * w), int((cy + bh / 2.0) * h),
            )
            for _cid, cx, cy, bw, bh in rows_px
        ]
        expanded = _expand_boxes_px(boxes_px, w, h)
        scan["images_scanned"] += 1
        rng_img = random.Random(_deterministic_seed(seed, "bg_val_candidates", path.name))
        for _attempt in range(8):
            if len(out) >= int(target):
                break
            x = rng_img.randint(0, w - BG_SIZE)
            y = rng_img.randint(0, h - BG_SIZE)
            box = (x, y, x + BG_SIZE, y + BG_SIZE)
            if _intersects_expanded(box, expanded):
                scan["candidates_blocked_by_gt_expanded"] += 1
                continue
            crop = img[y:y + BG_SIZE, x:x + BG_SIZE].copy()
            if _bg_sign_color_reject(crop):
                scan["candidates_sign_color_rejected"] += 1
                continue
            q_ok, q_stats = _bg_crop_quality_ok(crop)
            if not q_ok:
                scan["candidates_low_quality"] += 1
                continue
            ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                scan["candidates_encode_fail"] += 1
                continue
            enc = buf.tobytes()
            decoded = cv2.imdecode(np.frombuffer(enc, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                scan["candidates_decode_after_encode_fail"] += 1
                continue
            if _bg_sign_color_reject(decoded):
                scan["candidates_sign_color_after_jpeg"] += 1
                continue
            q_ok2, q_stats2 = _bg_crop_quality_ok(decoded)
            if not q_ok2:
                scan["candidates_low_quality_after_jpeg"] += 1
                continue
            fp = _analyze_bgr_hashes_local(decoded)
            if not fp:
                scan["candidates_hash_fail"] += 1
                continue
            sha = hashlib.sha256(enc).hexdigest()
            if sha in forbidden_shas:
                scan["candidates_forbidden_sha"] += 1
                continue
            if any(_query_lsh(int(fp[k]), forbidden_index[k], 6) is not None for k in _BG_HASH_KEYS):
                scan["candidates_forbidden_dhash_le6"] += 1
                continue
            if any(_query_lsh(int(fp[k]), selected_lsh[k], 6) is not None for k in _BG_HASH_KEYS):
                scan["candidates_internal_duplicate"] += 1
                continue
            for k in _BG_HASH_KEYS:
                hv = int(fp[k])
                for bi, (lo, hi) in enumerate(_LSH_BOUNDS):
                    selected_lsh[k][bi][(hv >> lo) & ((1 << (hi - lo)) - 1)].append((f"{path.name}:{x},{y}", hv))
            rel = f"val/images/{path.name}"
            src_sha = row.get("sha256")
            out_sha = row.get("clean_output_sha256")
            cluster = row.get("cluster_id") or f"sha:{src_sha}"
            cond = {
                "light": q_stats2.get("light"),
                "contrast": "low" if float(q_stats2.get("gray_std", 0)) < 28.0 else "normal",
                "sharpness": "normal",
                "condition": f"{q_stats2.get('light')}|normal|normal",
            }
            prov = {
                "schema": PROVENANCE_SCHEMA,
                "kind": "background",
                "real_or_synthetic": "real",
                "transformation": "none",
                "split": "val",
                "code": BACKGROUND,
                "source": row.get("source") or "clean_det_v3::val",
                "source_sha256": src_sha,
                "cluster_id": cluster,
                "clean_image": rel,
                "source_image": row.get("path"),
                "source_image_size": [w, h],
                "box_norm": [
                    (x + BG_SIZE / 2.0) / w,
                    (y + BG_SIZE / 2.0) / h,
                    BG_SIZE / w,
                    BG_SIZE / h,
                ],
                "box_px": [int(x), int(y), int(x + BG_SIZE), int(y + BG_SIZE)],
                "size_bin": _size_bin(float(min(w, h))),
                "condition": cond["condition"],
                "image_condition": cond,
                "crop_pixel_sha256": _array_sha256(decoded),
                "crop_shape_hw": [int(decoded.shape[0]), int(decoded.shape[1])],
                "background_source": {
                    "type": "clean_det_v3_val_gt_free_crop",
                    "split": "val",
                    "clean_image": rel,
                    "source_sha256": src_sha,
                    "parent_source_image": row.get("path"),
                    "parent_image": rel,
                    "parent_cluster_id": cluster,
                    "box_px": [int(x), int(y), int(x + BG_SIZE), int(y + BG_SIZE)],
                    "crop_pixel_sha256": _array_sha256(decoded),
                },
                "flip_h": False,
                "parent_image": rel,
                "parent_split": "val",
                "parent_sha256": src_sha,
                "parent_output_sha256": out_sha,
                "parent_cluster_id": cluster,
                "clean_output_sha256": sha,
                "dhash_original": int(fp["dhash_original"]),
                "dhash_reduced8": int(fp["dhash_reduced8"]),
                "content_dhash_original": int(fp["content_dhash_original"]),
                "content_dhash_reduced8": int(fp["content_dhash_reduced8"]),
            }
            out.append({
                "crop": decoded,
                "provenance": prov,
                "encoded_bytes": enc,
                "quality": 95,
            })
            break
    stats = {
        "split": "val",
        "method": "gt_free_hsv_quality_leak_filtered_clean_det_v3_val",
        "seed": int(seed),
        "target": int(target),
        "images_scanned": int(scan.get("images_scanned", 0)),
        "scan_counts": dict(sorted(scan.items())),
        "selected": len(out),
        "sources_selected": ["clean_det_v3/val"],
        "unique_parent_clusters": len({r["provenance"].get("parent_cluster_id") for r in out}),
    }
    return out, stats



def _resolve_clean_row(
    clean_path: Path,
    split: str,
    manifest_index: dict[str, dict[str, dict]] | None,
) -> dict | None:
    entry = (manifest_index or {}).get(split) or {}
    row = (entry.get("by_name") or {}).get(clean_path.name)
    if row is not None:
        return row
    # Fallback for `__source` suffixed files or unexpected names: hash lookup.
    by_sha = entry.get("by_sha") or {}
    if by_sha and clean_path.is_file():
        row = by_sha.get(_file_sha256(clean_path))
        if row is not None:
            return row
    return None


def _fallback_clean_row(clean_path: Path) -> dict:
    sha = _file_sha256(clean_path) if clean_path.is_file() else ""
    return {
        "image": clean_path.name,
        "path": str(clean_path),
        "source": "unmapped_clean",
        "sha256": sha,
        "cluster_id": f"sha:{sha[:16]}" if sha else f"file:{clean_path.name}",
        "image_size": None,
        "box_count": None,
        "boxes": None,
    }


def _cluster_round_robin(
    items: list[dict],
    quota: int,
    rng: random.Random,
    cluster_key=lambda c: str(c.get("cluster_id") or ""),
) -> list[dict]:
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_cluster[cluster_key(item)].append(item)
    cluster_ids = sorted(by_cluster)
    rng.shuffle(cluster_ids)
    for cid in cluster_ids:
        rng.shuffle(by_cluster[cid])
    out: list[dict] = []
    while len(out) < quota and any(by_cluster.values()):
        for cid in cluster_ids:
            if by_cluster[cid] and len(out) < quota:
                out.append(by_cluster[cid].pop(0))
    return out


def _stratified_select(
    candidates: list[dict],
    cap: int | None,
    seed: int,
    key_fn,
) -> list[dict]:
    """Fixed-seed stratified selection by key_fn + cluster round-robin.

    Quota is allocated across all non-empty strata (Hamilton/largest
    remainder, at least one per stratum when cap >= #strata), then each
    stratum picks round-robin across clusters so near-duplicate clusters do
    not dominate and filename order does not fill the quota.
    """
    if not candidates:
        return []
    if cap is None or cap >= len(candidates):
        return sorted(
            candidates,
            key=lambda c: (
                str(c.get("source") or ""),
                str(c.get("cluster_id") or ""),
                str(c.get("image") or c.get("clean_image") or ""),
                str(c.get("box_px") or ""),
                str(c.get("source_sha256") or ""),
            ),
        )
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for cand in candidates:
        strata[tuple(key_fn(cand))].append(cand)
    keys = sorted(strata, key=lambda k: tuple(str(v) for v in k))
    rng = random.Random(seed)
    n = len(keys)
    total = len(candidates)
    quotas: dict[tuple, int] = {}
    if cap < n:
        order = sorted(keys, key=lambda k: (-len(strata[k]), tuple(str(v) for v in k)))
        holders = set(order[:cap])
        for key in keys:
            quotas[key] = 1 if key in holders else 0
    elif total == n:
        for key in keys:
            quotas[key] = 1
    else:
        extra = cap - n
        weights = {k: max(0, len(strata[k]) - 1) for k in keys}
        weight_total = sum(weights.values()) or 1
        ideal = {k: extra * weights[k] / weight_total for k in keys}
        quotas = {k: 1 + int(math.floor(ideal[k])) for k in keys}
        # Do not exceed available candidates.
        for key in keys:
            quotas[key] = min(quotas[key], len(strata[key]))
        leftover = cap - sum(quotas.values())
        if leftover > 0:
            ranked = sorted(
                [k for k in keys if quotas[k] < len(strata[k])],
                key=lambda k: (-(ideal[k] - math.floor(ideal[k])), tuple(str(v) for v in k)),
            )
            idx = 0
            while leftover > 0 and ranked:
                key = ranked[idx % len(ranked)]
                if quotas[key] < len(strata[key]):
                    quotas[key] += 1
                    leftover -= 1
                idx += 1
                if idx > len(ranked) * 4 and leftover > 0:
                    # Fallback fill remaining slots deterministically.
                    for k in keys:
                        while leftover > 0 and quotas[k] < len(strata[k]):
                            quotas[k] += 1
                            leftover -= 1
                    break
    selected: list[dict] = []
    for key in keys:
        quota = quotas.get(key, 0)
        if quota <= 0:
            continue
        stratum_rng = random.Random(_deterministic_seed(seed, *[str(v) for v in key]))
        selected.extend(_cluster_round_robin(strata[key], quota, stratum_rng))
    selected.sort(
        key=lambda c: (
            str(c.get("source") or ""),
            str(c.get("cluster_id") or ""),
            str(c.get("image") or c.get("clean_image") or ""),
            str(c.get("box_px") or ""),
            str(c.get("source_sha256") or ""),
        )
    )
    return selected


def sample_real_crops_from_clean_root(
    clean_root: Path,
    split: str,
    names: list[str],
    *,
    min_crop_side: int = 8,
    cap: int | None = None,
    seed: int = 13,
    manifest_index: dict[str, dict[str, dict]] | None = None,
    clean_det_index: dict[str, dict[str, dict]] | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Stratified real-crop sampling from clean_det_v2 with provenance.

    Replaces quota-by-filename-order with fixed-seed sampling across source,
    box-size bin, image condition and cluster (round-robin) and returns one
    provenance record per selected crop.  Actual source image SHA256 is
    verified before a crop is accepted.
    """
    if cap is None:
        cap = REAL_TRAIN_CAP if split == "train" else REAL_VAL_CAP
    img_dir = clean_root / split / "images"
    lbl_dir = clean_root / split / "labels"
    candidates: dict[str, list[dict]] = defaultdict(list)
    scan = Counter()
    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for img_path in images:
        if clean_det_index is not None and img_path.name.startswith("bg_v3_"):
            scan["skipped_bg_v3_background_files"] += 1
            continue
        label_path = lbl_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            scan["missing_label"] += 1
            continue
        if clean_det_index is not None:
            row = (clean_det_index.get(split) or {}).get(img_path.name)
            if row is None:
                row = _fallback_clean_row(img_path)
                scan["rows_unmapped"] += 1
        else:
            row = _resolve_clean_row(img_path, split, manifest_index)
            if row is None:
                row = _fallback_clean_row(img_path)
                scan["rows_unmapped"] += 1
        image_size = row.get("image_size")
        if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            w, h = int(image_size[0]), int(image_size[1])
        else:
            full = cv2.imread(str(img_path))
            if full is None:
                scan["image_unreadable"] += 1
                continue
            h, w = full.shape[:2]
            scan["dims_from_full_read"] += 1
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            scan["invalid_label"] += 1
            continue
        if row.get("box_count") is not None and int(row["box_count"]) != len(rows):
            scan["manifest_box_count_mismatch"] += 1
        manifest_boxes = row.get("boxes")
        if isinstance(manifest_boxes, list) and manifest_boxes:
            m_classes = sorted(int(b[0]) for b in manifest_boxes if isinstance(b, (list, tuple)) and b)
            l_classes = sorted(cid for cid, *_ in rows)
            if m_classes != l_classes:
                scan["manifest_box_class_mismatch"] += 1
        scan["images_scanned"] += 1
        condition: dict | None = None
        reduced = None
        for box_index, (cls_id, cx, cy, bw, bh) in enumerate(rows):
            if cls_id >= len(names):
                scan["class_id_out_of_range"] += 1
                continue
            meta = resolve_class(names[cls_id], cls_id)
            if meta.get("non_sign") or meta.get("unconfirmed_mapping"):
                scan["boxes_non_sign_or_unconfirmed"] += 1
                continue
            code = meta["code"]
            if code not in CLASS_CODES or code == BACKGROUND:
                scan["boxes_not_in_classifier"] += 1
                continue
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            pad_x, pad_y = int(0.12 * (x2 - x1)), int(0.12 * (y2 - y1))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            if (
                cx2 - cx1 < max(1, int(min_crop_side))
                or cy2 - cy1 < max(1, int(min_crop_side))
            ):
                scan["boxes_too_small"] += 1
                continue
            if condition is None:
                if clean_det_index is not None:
                    # Fast path for clean_det_v3: avoid reading every image during
                    # candidate scan; the real crop condition is measured from the
                    # selected crop after full decode.
                    condition = {
                        "light": "normal",
                        "contrast": "normal",
                        "sharpness": "normal",
                        "condition": "normal|normal|normal",
                    }
                else:
                    reduced = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_COLOR_4)
                    if reduced is None:
                        reduced = cv2.imread(str(img_path))
                    if reduced is None:
                        scan["image_unreadable"] += 1
                        break
                    condition = _image_condition_stats(reduced)
            raw_side = min(bw * w, bh * h)
            candidates[code].append({
                "code": code,
                "class_id": int(cls_id),
                "image": img_path.name,
                "clean_image": f"{split}/images/{img_path.name}",
                "clean_image_path": str(img_path),
                "source": row.get("source"),
                "source_sha256": row.get("sha256"),
                "clean_output_sha256": row.get("clean_output_sha256"),
                "source_image": row.get("path"),
                "cluster_id": row.get("cluster_id") or f"sha:{row.get('sha256')}",
                "image_size_hw": [int(h), int(w)],
                "source_image_size": [int(w), int(h)],
                "box_index": int(box_index),
                "box_norm": [float(cx), float(cy), float(bw), float(bh)],
                "box_px": [int(x1), int(y1), int(x2), int(y2)],
                "crop_box_px": [int(cx1), int(cy1), int(cx2), int(cy2)],
                "raw_min_side": float(raw_side),
                "size_bin": _size_bin(raw_side),
                "condition": condition["condition"],
                "image_condition": condition,
            })
    results: dict[str, list[dict]] = defaultdict(list)
    per_code: dict[str, dict] = {}
    sha_cache: dict[str, str] = {}
    sensitive_codes = set(horizontal_flip_sensitive_codes())
    for code, cands in sorted(candidates.items()):
        selected = _stratified_select(
            cands,
            cap,
            seed=_deterministic_seed(seed, "real", split, code),
            key_fn=lambda c: (
                str(c.get("source") or ""),
                str(c.get("size_bin") or ""),
                str(c.get("condition") or ""),
            ),
        )
        img_cache: dict[str, np.ndarray | None] = {}
        kept = 0
        for cand in selected:
            path_key = cand["clean_image_path"]
            if path_key not in img_cache:
                img_cache[path_key] = cv2.imread(path_key)
            full = img_cache[path_key]
            if full is None:
                scan["selected_image_unreadable"] += 1
                continue
            expected_sha = cand.get("clean_output_sha256") or cand.get("source_sha256")
            if expected_sha:
                actual = sha_cache.get(path_key)
                if actual is None:
                    actual = _file_sha256(Path(path_key))
                    sha_cache[path_key] = actual
                if actual != expected_sha:
                    raise RuntimeError(
                        f"clean image SHA mismatch for {path_key}: expected {expected_sha}, got {actual}"
                    )
            crop = _crop_from_box(
                full, cand["box_norm"], min_side=min_crop_side
            )
            if crop is None:
                scan["selected_crop_none"] += 1
                continue
            if clean_det_index is not None:
                _cc = cv2.resize(
                    crop,
                    (max(1, crop.shape[1] // 2), max(1, crop.shape[0] // 2)),
                )
                cand = dict(cand)
                cand["image_condition"] = _image_condition_stats(_cc)
                cand["condition"] = cand["image_condition"]["condition"]
            prov = {
                "schema": PROVENANCE_SCHEMA,
                "kind": "real",
                "real_or_synthetic": "real",
                "transformation": "none",
                "split": split,
                "code": code,
                "source": cand.get("source"),
                "source_sha256": cand.get("source_sha256"),
                "clean_output_sha256": cand.get("clean_output_sha256"),
                "cluster_id": cand.get("cluster_id"),
                "clean_image": cand.get("clean_image"),
                "source_image": cand.get("source_image"),
                "source_image_size": cand.get("source_image_size"),
                "parent_image": cand.get("clean_image"),
                "parent_split": split,
                "parent_sha256": cand.get("source_sha256"),
                "parent_output_sha256": cand.get("clean_output_sha256"),
                "parent_cluster_id": cand.get("cluster_id"),
                "box_norm": cand.get("box_norm"),
                "box_px": cand.get("box_px"),
                "crop_box_px": cand.get("crop_box_px"),
                "class_id": cand.get("class_id"),
                "size_bin": cand.get("size_bin"),
                "raw_min_side": round(float(cand.get("raw_min_side") or 0.0), 3),
                "condition": cand.get("condition"),
                "image_condition": cand.get("image_condition"),
                "crop_pixel_sha256": _array_sha256(crop),
                "crop_shape_hw": list(crop.shape[:2]),
                "background_source": None,
                "flip_h": False,
                "flip_sensitive_code": code in sensitive_codes,
            }
            results[code].append({"crop": crop, "provenance": prov})
            kept += 1
        clusters_available = Counter(str(c.get("cluster_id")) for c in cands)
        clusters_selected = Counter(
            str(rec["provenance"].get("cluster_id")) for rec in results[code]
        )
        strata_available = {
            (str(c.get("source") or ""), str(c.get("size_bin") or ""), str(c.get("condition") or ""))
            for c in cands
        }
        strata_selected = {
            (
                str(rec["provenance"].get("source") or ""),
                str(rec["provenance"].get("size_bin") or ""),
                str(rec["provenance"].get("condition") or ""),
            )
            for rec in results[code]
        }
        per_code[code] = {
            "candidates": len(cands),
            "selected": kept,
            "available_clusters": len(clusters_available),
            "selected_clusters": len(clusters_selected),
            "max_candidates_per_cluster": max(clusters_available.values(), default=0),
            "max_selected_per_cluster": max(clusters_selected.values(), default=0),
            "candidates_in_multi_crop_clusters": sum(
                v for v in clusters_available.values() if v > 1
            ),
            "strata_available": len(strata_available),
            "strata_selected": len(strata_selected),
            "sources_selected": sorted({
                str(rec["provenance"].get("source") or "")
                for rec in results[code]
            }),
            "size_bins_selected": sorted({
                str(rec["provenance"].get("size_bin") or "")
                for rec in results[code]
            }),
            "conditions_selected": sorted({
                str(rec["provenance"].get("condition") or "")
                for rec in results[code]
            }),
        }
    stats = {
        "split": split,
        "method": "deterministic_stratified_by_source_size_condition_cluster_round_robin",
        "seed": int(seed),
        "strata": ["source", "size_bin", "condition"],
        "cap_per_code": int(cap),
        "min_crop_side": int(min_crop_side),
        "images_scanned": int(scan.get("images_scanned", 0)),
        "scan_counts": dict(sorted(scan.items())),
        "total_candidates": int(sum(len(v) for v in candidates.values())),
        "total_selected": int(sum(len(v) for v in results.values())),
        "per_code": per_code,
    }
    return dict(results), stats


def real_crops_from_clean_root(
    clean_root: Path,
    split: str,
    names: list[str],
    min_crop_side: int = 8,
    cap: int | None = None,
    *,
    seed: int = 13,
    manifest_index: dict[str, dict[str, dict]] | None = None,
    clean_det_index: dict[str, dict[str, dict]] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Backward-compatible wrapper returning only crop arrays."""
    records, _stats = sample_real_crops_from_clean_root(
        clean_root,
        split,
        names,
        min_crop_side=min_crop_side,
        cap=cap,
        seed=seed,
        manifest_index=manifest_index,
        clean_det_index=clean_det_index,
    )
    return {code: [rec["crop"] for rec in recs] for code, recs in records.items() if recs}


def sample_backgrounds_from_clean_root(
    clean_root: Path,
    split: str,
    target: int,
    *,
    seed: int = 13,
    manifest_index: dict[str, dict[str, dict]] | None = None,
) -> tuple[list[dict], dict]:
    """Stratified GT-free background crop sampling with provenance."""
    img_dir = clean_root / split / "images"
    lbl_dir = clean_root / split / "labels"
    candidates: list[dict] = []
    scan = Counter()
    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for path in images:
        label_path = lbl_dir / f"{path.stem}.txt"
        if not label_path.is_file():
            scan["missing_label"] += 1
            continue
        row = _resolve_clean_row(path, split, manifest_index)
        if row is None:
            row = _fallback_clean_row(path)
            scan["rows_unmapped"] += 1
        image_size = row.get("image_size")
        if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            w, h = int(image_size[0]), int(image_size[1])
        else:
            full = cv2.imread(str(path))
            if full is None:
                scan["image_unreadable"] += 1
                continue
            h, w = full.shape[:2]
            scan["dims_from_full_read"] += 1
        if min(h, w) < BG_SIZE:
            scan["too_small"] += 1
            continue
        rows = _read_detect_rows(label_path, w, h)
        if rows is None:
            scan["invalid_label"] += 1
            continue
        if row.get("box_count") is not None and int(row["box_count"]) != len(rows):
            scan["manifest_box_count_mismatch"] += 1
        boxes = _read_boxes(label_path, w, h)
        reduced = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
        if reduced is None:
            scan["image_unreadable"] += 1
            continue
        scan["images_scanned"] += 1
        rng_img = random.Random(_deterministic_seed(seed, "bg_candidates", split, path.name))
        scale_x = reduced.shape[1] / float(w)
        scale_y = reduced.shape[0] / float(h)
        for _ in range(4):
            x = rng_img.randint(0, w - BG_SIZE)
            y = rng_img.randint(0, h - BG_SIZE)
            box = (x, y, x + BG_SIZE, y + BG_SIZE)
            if _intersects(box, boxes):
                scan["candidates_blocked_by_gt_box"] += 1
                continue
            rx1 = max(0, min(reduced.shape[1] - 1, int(x * scale_x)))
            ry1 = max(0, min(reduced.shape[0] - 1, int(y * scale_y)))
            rx2 = max(rx1 + 1, min(reduced.shape[1], int((x + BG_SIZE) * scale_x)))
            ry2 = max(ry1 + 1, min(reduced.shape[0], int((y + BG_SIZE) * scale_y)))
            rcrop = reduced[ry1:ry2, rx1:rx2]
            if rcrop.size == 0:
                scan["candidates_empty_crop"] += 1
                continue
            gray = cv2.cvtColor(rcrop, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 4.0:
                scan["candidates_flat_crop"] += 1
                continue
            cond = _image_condition_stats(rcrop)
            candidates.append({
                "image": path.name,
                "clean_image": f"{split}/images/{path.name}",
                "clean_image_path": str(path),
                "source": row.get("source"),
                "source_sha256": row.get("sha256"),
                "source_image": row.get("path"),
                "cluster_id": row.get("cluster_id") or f"sha:{row.get('sha256')}",
                "image_size_hw": [int(h), int(w)],
                "source_image_size": [int(w), int(h)],
                "box_px": [int(x), int(y), int(x + BG_SIZE), int(y + BG_SIZE)],
                "box_norm": [
                    (x + BG_SIZE / 2.0) / w,
                    (y + BG_SIZE / 2.0) / h,
                    BG_SIZE / w,
                    BG_SIZE / h,
                ],
                "size_bin": _size_bin(min(w, h)),
                "condition": cond["condition"],
                "image_condition": cond,
            })
    selected = _stratified_select(
        candidates,
        target,
        seed=_deterministic_seed(seed, "bg", split),
        key_fn=lambda c: (
            str(c.get("source") or ""),
            str(c.get("size_bin") or ""),
            str(c.get("condition") or ""),
        ),
    )
    out: list[dict] = []
    img_cache: dict[str, np.ndarray | None] = {}
    sha_cache: dict[str, str] = {}
    for cand in selected:
        path_key = cand["clean_image_path"]
        if path_key not in img_cache:
            img_cache[path_key] = cv2.imread(path_key)
        full = img_cache[path_key]
        if full is None:
            scan["selected_image_unreadable"] += 1
            continue
        expected_sha = cand.get("source_sha256")
        if expected_sha:
            actual = sha_cache.get(path_key)
            if actual is None:
                actual = _file_sha256(Path(path_key))
                sha_cache[path_key] = actual
            if actual != expected_sha:
                raise RuntimeError(
                    f"clean image SHA mismatch for {path_key}: expected {expected_sha}, got {actual}"
                )
        h, w = full.shape[:2]
        x1, y1, x2, y2 = cand["box_px"]
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 - x1 != BG_SIZE or y2 - y1 != BG_SIZE:
            continue
        crop = full[y1:y2, x1:x2].copy()
        prov = {
            "schema": PROVENANCE_SCHEMA,
            "kind": "background",
            "real_or_synthetic": "real",
            "transformation": "none",
            "split": split,
            "code": BACKGROUND,
            "source": cand.get("source"),
            "source_sha256": cand.get("source_sha256"),
            "cluster_id": cand.get("cluster_id"),
            "clean_image": cand.get("clean_image"),
            "source_image": cand.get("source_image"),
            "source_image_size": cand.get("source_image_size"),
            "box_norm": cand.get("box_norm"),
            "box_px": cand.get("box_px"),
            "size_bin": cand.get("size_bin"),
            "condition": cand.get("condition"),
            "image_condition": cand.get("image_condition"),
            "crop_pixel_sha256": _array_sha256(crop),
            "crop_shape_hw": list(crop.shape[:2]),
            "background_source": {
                "type": "clean_split_image",
                "split": split,
                "clean_image": cand.get("clean_image"),
                "source_sha256": cand.get("source_sha256"),
                "box_px": cand.get("box_px"),
                "crop_pixel_sha256": _array_sha256(crop),
            },
            "flip_h": False,
        }
        out.append({"crop": crop, "provenance": prov})
    selected_clusters = Counter(str(rec["provenance"].get("cluster_id")) for rec in out)
    clusters_avail = Counter(str(c.get("cluster_id")) for c in candidates)
    stats = {
        "split": split,
        "method": "deterministic_stratified_by_source_size_condition_cluster_round_robin",
        "seed": int(seed),
        "strata": ["source", "image_size_bin", "condition"],
        "target": int(target),
        "images_scanned": int(scan.get("images_scanned", 0)),
        "scan_counts": dict(sorted(scan.items())),
        "total_candidates": len(candidates),
        "selected": len(out),
        "available_clusters": len(clusters_avail),
        "selected_clusters": len(selected_clusters),
        "max_candidates_per_cluster": max(clusters_avail.values(), default=0),
        "max_selected_per_cluster": max(selected_clusters.values(), default=0),
        "candidates_in_multi_crop_clusters": sum(v for v in clusters_avail.values() if v > 1),
        "sources_selected": sorted({str(rec["provenance"].get("source") or "") for rec in out}),
        "size_bins_selected": sorted({str(rec["provenance"].get("size_bin") or "") for rec in out}),
        "conditions_selected": sorted({str(rec["provenance"].get("condition") or "") for rec in out}),
    }
    return out, stats


def load_backgrounds_from_clean_root(
    clean_root: Path,
    split: str,
    target: int,
) -> list[np.ndarray]:
    """Legacy array-only wrapper (stratified sampling, provenance dropped)."""
    records, _stats = sample_backgrounds_from_clean_root(clean_root, split, target)
    return [rec["crop"] for rec in records]


def deduplicate_crop_records(
    train_records: dict[str, list[dict]],
    val_records: dict[str, list[dict]],
) -> dict[str, int]:
    """Record-level equivalent of deduplicate_crops keeping provenance."""
    groups: dict[tuple, list[tuple[str, str, dict]]] = defaultdict(list)
    for split, by_class in (("val", val_records), ("train", train_records)):
        for code, records in by_class.items():
            for rec in records:
                crop = rec["crop"]
                key = (crop.shape, hashlib.sha256(crop.tobytes()).digest())
                groups[key].append((split, code, rec))
            records.clear()
    counts = {"conflicts": 0, "duplicates": 0}
    for entries in groups.values():
        if len({item[1] for item in entries}) > 1:
            counts["conflicts"] += len(entries)
            continue
        split, code, rec = entries[0]
        (val_records if split == "val" else train_records)[code].append(rec)
        counts["duplicates"] += len(entries) - 1
    return counts


def _legacy_crop_records(
    crops_by_code: dict[str, list[np.ndarray]],
    split: str,
    *,
    kind: str = "real",
) -> dict[str, list[dict]]:
    """Wrap legacy non-clean-mode arrays with minimal provenance."""
    out: dict[str, list[dict]] = {}
    sensitive = set(horizontal_flip_sensitive_codes())
    for code, crops in crops_by_code.items():
        records = []
        for idx, crop in enumerate(crops):
            prov = {
                "schema": PROVENANCE_SCHEMA,
                "kind": kind,
                "real_or_synthetic": "real" if kind != "background" else "real",
                "transformation": "none",
                "split": split,
                "code": code,
                "source": "legacy_non_clean_mode",
                "source_sha256": None,
                "cluster_id": None,
                "clean_image": None,
                "source_image": None,
                "source_image_size": None,
                "box_norm": None,
                "box_px": None,
                "legacy_index": idx,
                "crop_pixel_sha256": _array_sha256(crop),
                "crop_shape_hw": list(crop.shape[:2]),
                "background_source": None,
                "flip_h": False,
                "flip_sensitive_code": code in sensitive,
            }
            records.append({"crop": crop, "provenance": prov})
        out[code] = records
    return out


def _cluster_check_summary(
    real_train: dict[str, list[dict]],
    real_val: dict[str, list[dict]],
    bg_train: list[dict],
    bg_val: list[dict],
    dedup_stats: dict[str, int],
) -> dict:
    def collect(records_by_code):
        clusters: set[str] = set()
        per_cluster: Counter[str] = Counter()
        for recs in records_by_code.values():
            for rec in recs:
                cid = rec["provenance"].get("cluster_id")
                if cid:
                    clusters.add(str(cid))
                    per_cluster[str(cid)] += 1
        return clusters, per_cluster

    def collect_list(records):
        clusters: set[str] = set()
        per_cluster: Counter[str] = Counter()
        for rec in records:
            cid = rec["provenance"].get("cluster_id")
            if cid:
                clusters.add(str(cid))
                per_cluster[str(cid)] += 1
        return clusters, per_cluster

    tr_c, tr_per = collect(real_train)
    va_c, va_per = collect(real_val)
    bg_tr_c, bg_tr_per = collect_list(bg_train)
    bg_va_c, bg_va_per = collect_list(bg_val)
    overlap = sorted(tr_c & va_c)
    return {
        "duplicate_crop_stats": dict(dedup_stats),
        "train_unique_clusters": len(tr_c),
        "val_unique_clusters": len(va_c),
        "train_val_cluster_overlap_count": len(overlap),
        "train_val_cluster_overlap_sample": overlap[:50],
        "train_max_crops_per_cluster": max(tr_per.values(), default=0),
        "val_max_crops_per_cluster": max(va_per.values(), default=0),
        "train_crops_in_multi_crop_clusters": sum(
            v for v in tr_per.values() if v > 1
        ),
        "val_crops_in_multi_crop_clusters": sum(
            v for v in va_per.values() if v > 1
        ),
        "background_train_unique_clusters": len(bg_tr_c),
        "background_val_unique_clusters": len(bg_va_c),
        "background_train_val_cluster_overlap_count": len(bg_tr_c & bg_va_c),
        "background_train_max_crops_per_cluster": max(bg_tr_per.values(), default=0),
        "background_val_max_crops_per_cluster": max(bg_va_per.values(), default=0),
    }


def oversample_crop(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mild controlled oversampling augmentation; never flips horizontally/vertically."""
    out = crop.copy()
    alpha = rng.uniform(0.90, 1.10)
    beta = rng.uniform(-12.0, 12.0)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.8))
    if rng.random() < 0.5:
        noise = np.random.normal(0, rng.uniform(1.5, 5.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 88)])
    if ok:
        out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return out


def degrade_small_weak(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """8–20 px real-resolution degradation for weak small-sign classes."""
    side = rng.randint(8, 20)
    out = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.35, 1.0))
    if rng.random() < 0.4:
        noise = np.random.normal(0, rng.uniform(2.0, 6.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(45, 80)])
    if ok:
        out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return out


def add_hard_case_crops(
    out: dict[str, list[np.ndarray]],
    names: list[str],
    min_crop_side: int = 8,
) -> None:
    """Bổ sung crop thật từ hard_cases_84 nếu khớp mã."""
    labeled_img = HARD / "labeled" / "images" / "pole_4signs.jpg"
    labeled_lbl = HARD / "labeled" / "labels" / "pole_4signs.txt"
    if labeled_img.exists() and labeled_lbl.exists():
        img = cv2.imread(str(labeled_img))
        if img is not None:
            id_to_code = {82: "P.110a", 83: "P.111a", 84: "P.112"}
            for line in labeled_lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                code = id_to_code.get(cls_id)
                if code is None and cls_id < len(names):
                    code = resolve_class(names[cls_id], cls_id)["code"]
                if not code or code not in CLASS_CODES:
                    continue
                crop = _crop_from_box(
                    img, [float(v) for v in parts[1:5]], min_side=min_crop_side
                )
                if crop is not None:
                    out[code].append(crop)

    mapping = {"w202b": "W.202b", "w211a": "W.211a"}
    for path in sorted((HARD / "real_crops").glob("*.jpg")):
        code = None
        low = path.stem.lower()
        for key, value in mapping.items():
            if key in low:
                code = value
                break
        if code is None:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        side = min(h, w)
        x = max(0, (w - side) // 2)
        y = max(0, (h - side) // 2)
        crop = cv2.resize(img[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out[code].append(crop)


def synthetic_sky(rng: random.Random, width: int = SIZE, height: int = SIZE) -> np.ndarray:
    """Nền trời xám/trời âm u có gradient nhẹ và mây loang."""
    tone = rng.uniform(120.0, 205.0)
    blue_tint = rng.uniform(0.0, 10.0)
    top = np.array([tone + blue_tint + 6.0, tone + blue_tint + 2.0, tone], np.float32)
    bottom = np.array([tone - rng.uniform(8.0, 35.0) + 4.0, tone - rng.uniform(8.0, 35.0), tone - rng.uniform(8.0, 35.0)], np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1.0 - ys) + bottom[None, None, :] * ys
    canvas = np.repeat(grad, width, axis=1)
    # Mây loang tần số thấp.
    small_w, small_h = 12, 12
    clouds = np.random.normal(0.0, 18.0, (small_h, small_w)).astype(np.float32)
    clouds = cv2.resize(clouds, (width, height), interpolation=cv2.INTER_CUBIC)
    canvas = np.clip(canvas + clouds[:, :, None], 0, 255).astype(np.uint8)
    return canvas


def _draw_gantry_frame(canvas: np.ndarray, rng: random.Random) -> None:
    """Khung sắt ngang/dọc kiểu giá long môn phía sau biển."""
    h, w = canvas.shape[:2]
    if rng.random() < 0.75:
        y = rng.randint(int(0.12 * h), int(0.88 * h))
        thick = rng.randint(4, 10)
        shade = rng.randint(35, 95)
        color = (shade, shade + rng.randint(0, 8), shade + rng.randint(0, 12))
        cv2.line(canvas, (0, y), (w, y), color, thick, cv2.LINE_AA)
    if rng.random() < 0.65:
        x = rng.randint(int(0.08 * w), int(0.92 * w))
        thick = rng.randint(4, 9)
        shade = rng.randint(35, 100)
        color = (shade, shade + rng.randint(0, 8), shade + rng.randint(0, 12))
        cv2.line(canvas, (x, 0), (x, h), color, thick, cv2.LINE_AA)
    if rng.random() < 0.35:
        y2 = rng.randint(int(0.10 * h), int(0.90 * h))
        shade = rng.randint(45, 110)
        cv2.line(canvas, (0, y2), (w, y2), (shade, shade, shade + 4), rng.randint(2, 5), cv2.LINE_AA)


def compose(
    sign: np.ndarray,
    mask: np.ndarray,
    bg: np.ndarray,
    rng: random.Random,
    numeric: bool = False,
    return_meta: bool = False,
):
    canvas = bg.copy()
    background_kind = "background_crop"
    if rng.random() < 0.32:
        canvas = synthetic_sky(rng, canvas.shape[1], canvas.shape[0])
        background_kind = "synthetic_sky"
    if rng.random() < (0.30 if numeric else 0.42):
        _draw_gantry_frame(canvas, rng)
    sh, sw = sign.shape[:2]
    scale = rng.uniform(0.45, 0.88) * SIZE / max(sh, sw)
    nw, nh = max(8, int(sw * scale)), max(8, int(sh * scale))
    sign_r = cv2.resize(sign, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    perspective_applied = False

    if rng.random() < 0.5:
        perspective_applied = True
        j = rng.uniform(0.02, 0.08)
        src = np.float32([[0, 0], [nw, 0], [nw, nh], [0, nh]])
        dst = np.float32([
            [nw * rng.uniform(0, j), nh * rng.uniform(0, j)],
            [nw * (1 - rng.uniform(0, j)), nh * rng.uniform(0, j)],
            [nw * (1 - rng.uniform(0, j)), nh * (1 - rng.uniform(0, j))],
            [nw * rng.uniform(0, j), nh * (1 - rng.uniform(0, j))],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        sign_r = cv2.warpPerspective(sign_r, M, (nw, nh), borderValue=(0, 0, 0))
        mask_r = cv2.warpPerspective(mask_r, M, (nw, nh), borderValue=0)

    angle = rng.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    bw, bh = int(nh * sin + nw * cos), int(nh * cos + nw * sin)
    M[0, 2] += bw / 2 - nw / 2
    M[1, 2] += bh / 2 - nh / 2
    sign_r = cv2.warpAffine(sign_r, M, (bw, bh), borderValue=(0, 0, 0))
    mask_r = cv2.warpAffine(mask_r, M, (bw, bh), borderValue=0)

    if bw >= SIZE or bh >= SIZE:
        s = 0.92 * SIZE / max(bw, bh)
        bw, bh = int(bw * s), int(bh * s)
        sign_r = cv2.resize(sign_r, (bw, bh), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask_r, (bw, bh), interpolation=cv2.INTER_NEAREST)

    ox = rng.randint(0, canvas.shape[1] - bw)
    oy = rng.randint(0, canvas.shape[0] - bh)
    if rng.random() < 0.40:
        dx = rng.randint(2, max(3, bw // 10))
        dy = rng.randint(2, max(3, bh // 10))
        shadow = np.zeros(canvas.shape[:2], np.float32)
        x1 = min(canvas.shape[1], ox + dx)
        y1 = min(canvas.shape[0], oy + dy)
        x2 = min(canvas.shape[1], x1 + bw)
        y2 = min(canvas.shape[0], y1 + bh)
        if x2 > x1 and y2 > y1:
            shadow[y1:y2, x1:x2] = mask_r[: y2 - y1, : x2 - x1].astype(np.float32) / 255.0
            shadow = cv2.GaussianBlur(shadow, (7, 7), 0)
            factor = rng.uniform(0.68, 0.86)
            canvas = np.clip(
                canvas.astype(np.float32) * (1.0 - shadow[:, :, None] * (1.0 - factor)),
                0, 255,
            ).astype(np.uint8)
    roi = canvas[oy:oy + bh, ox:ox + bw]
    roi[mask_r > 0] = sign_r[mask_r > 0]

    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-35, 35)
    canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < (0.70 if numeric else 0.45):
        k = 5 if numeric and rng.random() < 0.5 else 3
        canvas = cv2.GaussianBlur(canvas, (k, k), 0)
    if numeric and rng.random() < 0.45:
        k = rng.choice((5, 7, 9))
        kernel = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        canvas = cv2.filter2D(canvas, -1, kernel)
    if rng.random() < (0.45 if numeric else 0.25):
        noise = np.random.normal(0, rng.uniform(3, 14), canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < (0.85 if numeric else 0.45):
        # Mô phỏng biển nhỏ/xa: hạ độ phân giải rồi phóng lại 224.
        small = rng.randint(24, 44) if numeric else rng.randint(28, 96)
        canvas = cv2.resize(canvas, (small, small), interpolation=cv2.INTER_AREA)
        canvas = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.45:
        quality = rng.randint(45, 88)
        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            canvas = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if not return_meta:
        return canvas
    meta = {
        "background_source_kind": background_kind,
        "sign_box_px": [int(ox), int(oy), int(ox + bw), int(oy + bh)],
        "perspective": bool(perspective_applied),
        "rotation_deg": round(float(angle), 4),
        "horizontal_flip": False,
        "vertical_flip": False,
    }
    return canvas, meta


def degrade(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Bản mờ/giảm độ phân giải của crop thật để học domain biển nhỏ."""
    small = rng.randint(24, 72)
    out = cv2.resize(crop, (small, small), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.7:
        sigma = rng.uniform(0.4, 1.4)
        out = cv2.GaussianBlur(out, (3, 3), sigma)
    if rng.random() < 0.5:
        noise = np.random.normal(0, rng.uniform(2, 8), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def save(path: Path, img: np.ndarray, quality: int = 92) -> None:
    if _REUSE_EXISTING_OUTPUT and path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def deduplicate_crops(train, val) -> dict[str, int]:
    """Keep validation separate and discard label conflicts before augmentation."""
    groups = defaultdict(list)
    for split, by_class in (("val", val), ("train", train)):
        for code, crops in by_class.items():
            for crop in crops:
                key = (crop.shape, hashlib.sha256(crop.tobytes()).digest())
                groups[key].append((split, code, crop))
            crops.clear()
    counts = {"conflicts": 0, "duplicates": 0}
    for entries in groups.values():
        if len({item[1] for item in entries}) > 1:
            counts["conflicts"] += len(entries)
            continue
        split, code, crop = entries[0]
        (val if split == "val" else train)[code].append(crop)
        counts["duplicates"] += len(entries) - 1
    return counts


def _variant_hash(variant: np.ndarray) -> str:
    return hashlib.sha256(variant.tobytes()).hexdigest()


def apply_content_conflict_guard(
    templates: dict[str, list[np.ndarray]],
    *,
    ocr_fn=template_ocr_text,
) -> tuple[dict[str, list[np.ndarray]], dict, dict[str, int]]:
    """Pure conflict-guard stage used by build_class_plan and fixtures.

    Blocks generic-family templates that render a concrete number/symbol of a
    competing value class (OCR-signature match and dHash near-duplicate even
    when SHA differs) and replaces blocked variants with a neutral variant
    that carries no concrete value.  Runtime class mapping is untouched.
    """
    guarded: dict[str, list[np.ndarray]] = {
        code: list(variants) for code, variants in templates.items()
    }
    conflict_info = detect_template_conflicts(guarded, ocr_fn=ocr_fn)
    neutralized_families: dict[str, int] = {}
    for family, blocked_indices in conflict_info.get("blocked_family_variants", {}).items():
        if family not in guarded or not blocked_indices:
            continue
        blocked_set = set(int(i) for i in blocked_indices)
        blocked_arrays = [
            guarded[family][i] for i in blocked_set
            if 0 <= i < len(guarded[family])
        ]
        kept_arrays = [
            v for i, v in enumerate(guarded[family])
            if i not in blocked_set
        ]
        if blocked_arrays:
            source_template = blocked_arrays[0]
            neutral = neutral_family_variant(family, source_template)
            neutral_hash = _variant_hash(neutral)
            if all(_variant_hash(v) != neutral_hash for v in kept_arrays):
                kept_arrays.append(neutral)
            neutralized_families[family] = len(blocked_arrays)
        guarded[family] = kept_arrays
    return guarded, conflict_info, neutralized_families


def build_class_plan(
    codes: list[str] | tuple[str, ...] | None = None,
    *,
    keep_duplicate_template_classes: bool = False,
    keep_alias_classes: bool = False,
) -> dict:
    """Plan classifier classes/variants for the next build without splitting duplicates.

    - R.122 -> P.122 and P.123c -> P.137 are exact-template aliases; by default
      they are recorded in the manifest instead of generating duplicate classes.
    - Remaining classes (e.g. I.452/I.463a variants) share unique template
      hashes disjointly between classes so the same image is never emitted into
      two class folders.
    - Runtime catalog/checkpoint 346-class mapping is untouched.
    """
    requested = list(codes or CLASS_CODES)
    if keep_duplicate_template_classes or keep_alias_classes:
        aliases: dict[str, str] = {}
    else:
        aliases = {
            alias: canonical
            for alias, canonical in TEMPLATE_DUPLICATE_CANONICAL.items()
            if alias in requested and canonical in requested
        }
    active = [code for code in requested if code not in aliases]
    raw = {code: value_variants(code) for code in active}
    raw_counts_before_conflict = {code: len(v) for code, v in raw.items()}
    # Fix 08: block a generic family template that renders the same concrete
    # number/symbol as a competing value class (even when file SHA differs).
    raw, conflict_info, neutralized_families = apply_content_conflict_guard(raw)
    by_hash: dict[str, list[str]] = defaultdict(list)
    for code, variants in raw.items():
        for variant in variants:
            by_hash[_variant_hash(variant)].append(code)
    duplicate_hash_groups = sorted(
        {
            tuple(sorted(set(owners)))
            for owners in by_hash.values()
            if len(set(owners)) > 1
        }
    )
    duplicate_shared_hash_count = sum(
        1 for owners in by_hash.values() if len(set(owners)) > 1
    )
    if keep_duplicate_template_classes:
        variants = raw
        split_hash_groups: list[list[str]] = []
        kept_alias_duplicate_groups: list[list[str]] = []
    else:
        # When alias classes are kept for 346-class runtime compatibility
        # (R.122/P.122 and P.123c/P.137 each share a single template), do not
        # drop one side to zero variants.  Multi-variant duplicate groups such
        # as I.452/I.463a (8 shared template hashes) are still split disjointly.
        split_groups = [list(group) for group in duplicate_hash_groups]
        if keep_alias_classes:
            split_groups = [
                list(group) for group in duplicate_hash_groups
                if all(len(raw[owner]) > 1 for owner in group)
            ]
            kept_alias_duplicate_groups = [
                list(group) for group in duplicate_hash_groups
                if not all(len(raw[owner]) > 1 for owner in group)
            ]
        else:
            kept_alias_duplicate_groups = []
        split_group_set = {tuple(group) for group in split_groups}
        hash_owner: dict[str, str] = {}
        rr: dict[tuple[str, ...], int] = defaultdict(int)
        for h in sorted(by_hash):
            owners = sorted(set(by_hash[h]))
            if len(owners) > 1:
                key = tuple(owners)
                if key in split_group_set:
                    hash_owner[h] = owners[rr[key] % len(owners)]
                    rr[key] += 1
                else:
                    # Alias duplicate (e.g. P.122/R.122): keep for all owners.
                    hash_owner[h] = ""
            else:
                hash_owner[h] = owners[0]
        variants = {}
        for code in active:
            kept: list[np.ndarray] = []
            seen: set[str] = set()
            for variant in raw[code]:
                h = _variant_hash(variant)
                owner = hash_owner.get(h)
                if owner:  # split group: only assigned owner keeps it
                    if owner != code or h in seen:
                        continue
                elif h in seen:
                    continue
                seen.add(h)
                kept.append(variant)
            variants[code] = kept
        split_hash_groups = split_groups
    return {
        "active_codes": active,
        "aliases": aliases,
        "variants": variants,
        "duplicate_hash_groups": [list(group) for group in duplicate_hash_groups],
        "duplicate_hash_count": duplicate_shared_hash_count,
        "disjoint_hash_groups": [list(group) for group in split_hash_groups],
        "kept_alias_duplicate_groups": [list(group) for group in kept_alias_duplicate_groups],
        "raw_variant_counts": raw_counts_before_conflict,
        "raw_variant_counts_after_conflict": {code: len(v) for code, v in raw.items()},
        "planned_variant_counts": {code: len(v) for code, v in variants.items()},
        "content_conflicts": conflict_info.get("content_conflicts", []),
        "blocked_family_variants": conflict_info.get("blocked_family_variants", {}),
        "duplicate_content_groups": conflict_info.get("duplicate_content_groups", []),
        "neutralized_families": neutralized_families,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", "--out", dest="out_dir", default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-crop-side", type=int, default=8,
                        help="Giữ crop thật có cạnh tối thiểu (mặc định 8 px thay vì bỏ <12 px)")
    parser.add_argument("--allow-overwrite", action="store_true",
                        help="Cho phép ghi đè thư mục output đã có (mặc định từ chối)")
    parser.add_argument("--keep-duplicate-template-classes", action="store_true",
                        help="Giữ class alias trùng mẫu (mặc định gộp alias trong build kế tiếp)")
    parser.add_argument("--clean-split-manifest", default="",
                        help="Fix 04 clean_split_manifest.json (bật chế độ chỉ lấy crop thật từ clean train/val)")
    parser.add_argument("--clean-det-dir", default="",
                        help="Thư mục clean detector dataset đã khử trùng SHA (mặc định preprocessing_output/clean_det_v2)")
    parser.add_argument("--keep-alias-classes", action="store_true",
                        help="Giữ đủ 345 lớp biển + background (346 lớp) tương thích runtime; vẫn tách rời I.452/I.463a")
    parser.add_argument("--background-prefix", default="",
                        help="Tiền tố file background (mặc định bg_; clean mode dùng bg_clean_)")
    parser.add_argument("--reuse-existing-output", action="store_true", help=argparse.SUPPRESS)
    return parser


def resolve_output_dir(out_dir: str | None, allow_overwrite: bool = False) -> Path:
    if out_dir:
        out = Path(out_dir)
    else:
        out = OUT.with_name(OUT.name + "_next")
        if out.exists():
            out = OUT.with_name(f"{OUT.name}_next_{datetime.now():%Y%m%d_%H%M%S}")
    if out.exists():
        if not allow_overwrite:
            if out.resolve() == OUT.resolve():
                raise SystemExit(
                    f"Từ chối ghi đè thư mục dữ liệu thật {OUT}; dùng --out-dir mới hoặc truyền rõ --allow-overwrite."
                )
            raise SystemExit(
                f"Từ chối ghi đè thư mục đã có {out}; dùng --out-dir mới hoặc truyền rõ --allow-overwrite."
            )
        if _REUSE_EXISTING_OUTPUT:
            return out
        shutil.rmtree(out)
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    global _REUSE_EXISTING_OUTPUT
    _REUSE_EXISTING_OUTPUT = bool(getattr(args, "reuse_existing_output", False))
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = resolve_output_dir(args.out_dir, allow_overwrite=args.allow_overwrite)

    names = yaml.safe_load((PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8"))["names"]

    clean_mode = bool(args.clean_split_manifest or args.clean_det_dir)
    clean_root = Path(args.clean_det_dir) if args.clean_det_dir else CLEAN_DET_DEFAULT
    if clean_mode and not clean_root.is_dir():
        raise SystemExit(f"Kh?ng t?m th?y clean detector dataset: {clean_root}")
    clean_manifest_path: Path | None = None
    clean_manifest_index: dict[str, dict[str, dict]] | None = None
    if clean_mode:
        if args.clean_split_manifest:
            clean_manifest_path = Path(args.clean_split_manifest)
            if not clean_manifest_path.is_file():
                raise SystemExit(f"Kh?ng t?m th?y clean_split_manifest: {clean_manifest_path}")
        elif DEFAULT_CLEAN_SPLIT_MANIFEST.is_file():
            clean_manifest_path = DEFAULT_CLEAN_SPLIT_MANIFEST
        if clean_manifest_path is not None:
            clean_manifest_index = _load_clean_manifest_row_index(clean_manifest_path)

    real_sampling_stats: dict = {}
    bg_sampling_stats: dict = {}
    clean_det_index: dict[str, dict[str, dict]] | None = None
    clean_det_manifest_path: Path = clean_root / "_build_manifest.json"
    clean_det_manifest_type = "build_manifest"
    if clean_mode and not clean_det_manifest_path.is_file():
        cleaning_candidate = clean_root / "_cleaning_manifest.json"
        if cleaning_candidate.is_file():
            clean_det_manifest_path = cleaning_candidate
            clean_det_manifest_type = "cleaning_manifest_v3"
            clean_det_index = _load_cleaning_manifest_index(clean_det_manifest_path)
    print(f"[INFO] {len(CLASS_CODES)} l?p bi?n + 1 background = {len(CLASS_CODES) + 1} l?p")
    if clean_mode:
        if clean_det_index is not None:
            bg_train, bg_train_stats = _reuse_train_backgrounds_from_clean_det_v3(
                clean_root, target=BG_TRAIN,
            )
            forbidden_sets_map, forbidden_rows = _load_classifier_bg_forbidden_refs()
            bg_val, bg_val_stats = _sample_val_backgrounds_from_clean_det_v3(
                clean_root, BG_VAL, seed=args.seed,
                clean_det_index=clean_det_index,
                forbidden_rows=forbidden_rows,
                train_bg_records=bg_train,
            )
            bg_train_stats["forbidden_reference_sets"] = {
                k: len(v) for k, v in forbidden_sets_map.items()
            }
            bg_train_stats["forbidden_reference_images_total"] = len(forbidden_rows)
            bg_sampling_stats = {"train": bg_train_stats, "val": bg_val_stats}
            print(f"[MODE] clean_det_v3 root={clean_root} (train bg reused bg_v3={len(bg_train)}, val bg={len(bg_val)})")
        else:
            bg_train, bg_train_stats = sample_backgrounds_from_clean_root(
                clean_root, "train", BG_TRAIN, seed=args.seed,
                manifest_index=clean_manifest_index,
            )
            bg_val, bg_val_stats = sample_backgrounds_from_clean_root(
                clean_root, "val", BG_VAL, seed=args.seed,
                manifest_index=clean_manifest_index,
            )
            bg_sampling_stats = {"train": bg_train_stats, "val": bg_val_stats}
            print(f"[MODE] clean_split_fix04 root={clean_root}")
    else:
        bg_train = _legacy_crop_records(
            {BACKGROUND: load_backgrounds("train", BG_TRAIN)}, "train", kind="background"
        )[BACKGROUND]
        bg_val = _legacy_crop_records(
            {BACKGROUND: load_backgrounds("val", BG_VAL)}, "val", kind="background"
        )[BACKGROUND]
    print(f"[BG] train {len(bg_train)} ? val {len(bg_val)} crop kh?ng giao GT")

    added = 0
    holdout: set[str] = set()
    if clean_mode:
        # Real crops ONLY from the deduplicated Fix 04 clean split, stratified
        # by source/size/condition/cluster with fixed seed and provenance.
        real_train, train_sampling = sample_real_crops_from_clean_root(
            clean_root, "train", names,
            min_crop_side=args.min_crop_side,
            seed=args.seed,
            manifest_index=clean_manifest_index,
            clean_det_index=clean_det_index,
        )
        real_val, val_sampling = sample_real_crops_from_clean_root(
            clean_root, "val", names,
            min_crop_side=args.min_crop_side,
            seed=args.seed,
            manifest_index=clean_manifest_index,
            clean_det_index=clean_det_index,
        )
        real_sampling_stats = {"train": train_sampling, "val": val_sampling}
        if clean_det_index is not None:
            print("[CLEAN] real crops sourced only from clean_det_v3/{train,val} (reviewed split, stratified, SHA verified)")
        else:
            print("[CLEAN] real crops sourced only from clean_det_v2/{train,val} (SHA deduped, stratified)")
    else:
        legacy_real_train = real_crops("train", names, min_crop_side=args.min_crop_side)
        legacy_real_val = real_crops("val", names, min_crop_side=args.min_crop_side)
        add_hard_case_crops(legacy_real_train, names, min_crop_side=args.min_crop_side)
        # B? sung crop th?t t? external_train (?? 82 l?p nh?n ? 78 m? QCVN).
        holdout = {p.stem for p in (OFFICIAL / "val" / "images").glob("*") if p.is_file()}
        holdout |= {p.stem for p in (OFFICIAL / "test" / "images").glob("*") if p.is_file()}
        ext_train = real_crops(
            "train",
            names,
            root=EXTERNAL,
            exclude_stems=holdout,
            cap=max(EXTERNAL_CAPS.values(), default=EXTERNAL_TRAIN_CAP),
            min_crop_side=args.min_crop_side,
        )
        for code, crops in ext_train.items():
            room = max(0, REAL_TRAIN_CAP - len(legacy_real_train.get(code, [])))
            limit = min(room, EXTERNAL_CAPS.get(code, EXTERNAL_TRAIN_CAP))
            take = crops[:limit]
            if take:
                legacy_real_train.setdefault(code, []).extend(take)
                added += len(take)
        print(f"[EXT] +{added} crop th?t t? external_train (?? lo?i {len(holdout)} stem holdout)")
        real_train = _legacy_crop_records(legacy_real_train, "train", kind="real")
        real_val = _legacy_crop_records(legacy_real_val, "val", kind="real")

    dedup_stats = deduplicate_crop_records(real_train, real_val)
    print("[REAL] Removed before augmentation:", dedup_stats)
    real_codes = {code for group in (real_train, real_val) for code, crops in group.items() if crops}
    print(f"[REAL] train {sum(len(v) for v in real_train.values())} crop ? "
          f"val {sum(len(v) for v in real_val.values())} crop ? "
          f"{len(real_codes)} m? c? ?nh th?t")

    out.mkdir(parents=True, exist_ok=True)
    keep_alias_classes = bool(args.keep_alias_classes or clean_mode)
    plan = build_class_plan(
        keep_duplicate_template_classes=args.keep_duplicate_template_classes,
        keep_alias_classes=keep_alias_classes,
    )
    background_prefix = args.background_prefix or ("bg_clean_" if clean_mode else "bg_")
    active_codes = plan["active_codes"]
    planned_variants = plan["variants"]
    missing_templates = []
    for _code in active_codes:
        if not any(sign_mask(_tpl) is not None for _tpl in planned_variants.get(_code, [])):
            missing_templates.append(_code)
    _weak_counts_reuse: Counter[str] = Counter()
    _oversample_counts_reuse: Counter[str] = Counter()

    # Fix 08: one provenance row per emitted image (real/synthetic/augmented),
    # including source SHA/box/crop hash and the exact transformations applied.
    provenance_path = out / "_crop_provenance.jsonl"
    prov_counts: Counter[str] = Counter()
    provenance_fh = None
    if _REUSE_EXISTING_OUTPUT and provenance_path.is_file() and provenance_path.stat().st_size > 0:
        with provenance_path.open("r", encoding="utf-8") as _pf:
            for _line in _pf:
                if not _line.strip():
                    continue
                try:
                    _r = json.loads(_line)
                except Exception:
                    continue
                prov_counts["rows"] += 1
                prov_counts[f"kind:{_r.get('kind', 'unknown')}"] += 1
                prov_counts[f"origin:{_r.get('real_or_synthetic', 'unknown')}"] += 1
                prov_counts[f"split:{_r.get('split', '')}"] += 1
                if bool(_r.get("flip_h")):
                    prov_counts["flip_h_true"] += 1
                if _r.get("kind") == "augmented_weak_small":
                    _weak_counts_reuse[str(_r.get("code") or "")] += 1
                elif _r.get("kind") == "augmented_oversample":
                    _oversample_counts_reuse[str(_r.get("code") or "")] += 1
    else:
        provenance_fh = provenance_path.open("w", encoding="utf-8", newline="\n")

    def emit_provenance(
        base: dict | None,
        *,
        split: str,
        code: str,
        rel_path: str,
        image: np.ndarray,
        quality: int,
        kind: str | None = None,
        origin: str | None = None,
        transformation: str | None = None,
        extra: dict | None = None,
    ) -> None:
        if provenance_fh is None:
            return
        record = dict(base or {})
        record.update({
            "schema": PROVENANCE_SCHEMA,
            "split": split,
            "code": code,
            "output_file": rel_path,
            "output_split": split,
            "output_code": code,
            "kind": kind or record.get("kind") or "unknown",
            "real_or_synthetic": origin or record.get("real_or_synthetic") or "unknown",
            "transformation": transformation or record.get("transformation") or "none",
            "output_pixel_sha256": _array_sha256(image),
            "output_shape_hw": [int(image.shape[0]), int(image.shape[1])],
            "jpeg_quality": int(quality),
        })
        if extra:
            record.update(extra)
        record.setdefault("flip_h", False)
        record.setdefault("vertical_flip", False)
        provenance_fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        prov_counts["rows"] += 1
        prov_counts[f"kind:{record['kind']}"] += 1
        prov_counts[f"origin:{record['real_or_synthetic']}"] += 1
        prov_counts[f"split:{split}"] += 1
        if bool(record.get("flip_h")):
            prov_counts["flip_h_true"] += 1

    def real_extra(source_prov: dict, transformation: str, **fields) -> dict:
        out_extra = {
            "source_crop_pixel_sha256": source_prov.get("crop_pixel_sha256"),
            "source_kind": source_prov.get("kind"),
        }
        out_extra.update(fields)
        return out_extra

    rng = random.Random(args.seed)
    oversample_train: dict[str, list[dict]] = defaultdict(list)
    if clean_mode:
        for code, records in sorted(real_train.items()):
            if 0 < len(records) < RARE_REAL_MIN_TRAIN:
                deficit = RARE_REAL_MIN_TRAIN - len(records)
                for j in range(deficit):
                    source = records[j % len(records)]
                    oversample_train[code].append({
                        "crop": oversample_crop(source["crop"], rng),
                        "provenance": source["provenance"],
                    })

    if not _REUSE_EXISTING_OUTPUT:
        for split, bg_records in (("train", bg_train), ("val", bg_val)):
            for i, item in enumerate(bg_records):
                crop = item["crop"]
                rel_path = f"{split}/{BACKGROUND}/{background_prefix}{i:05d}.jpg"
                quality = int(item.get("quality", 88))
                encoded = item.get("encoded_bytes")
                dst = out / rel_path
                if _REUSE_EXISTING_OUTPUT and dst.is_file() and dst.stat().st_size > 0:
                    file_sha = _file_sha256(dst)
                elif encoded is not None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(encoded)
                    file_sha = hashlib.sha256(encoded).hexdigest()
                else:
                    save(dst, crop, quality)
                    file_sha = _file_sha256(dst)
                emit_provenance(
                    item["provenance"],
                    split=split,
                    code=BACKGROUND,
                    rel_path=rel_path,
                    image=crop,
                    quality=quality,
                    kind="background",
                    origin="real",
                    transformation="none",
                    extra={
                        "crop_pixel_sha256": item["provenance"].get("crop_pixel_sha256"),
                        "output_file_sha256": file_sha,
                    },
                )

        made = Counter()
        weak_counts: Counter[str] = Counter()
        oversample_counts: Counter[str] = Counter()
        sensitive_codes = set(horizontal_flip_sensitive_codes())
        flat_bg_train = np.full((BG_SIZE, BG_SIZE, 3), 180, np.uint8)

        def synthetic_base(
            *,
            split: str,
            code: str,
            variant_index: int,
            sign: np.ndarray,
            mask: np.ndarray,
            bg_item: dict | None,
            compose_meta: dict,
        ) -> dict:
            base = {
                "kind": "synthetic_compose",
                "real_or_synthetic": "synthetic",
                "source": "template_compose",
                "source_sha256": None,
                "cluster_id": None,
                "clean_image": None,
                "source_image": None,
                "source_image_size": None,
                "box_norm": None,
                "box_px": None,
                "background_source": {
                    "type": "flat_gray" if bg_item is None else bg_item["provenance"].get("kind"),
                    "source": None if bg_item is None else bg_item["provenance"].get("source"),
                    "source_sha256": None if bg_item is None else bg_item["provenance"].get("source_sha256"),
                    "cluster_id": None if bg_item is None else bg_item["provenance"].get("cluster_id"),
                    "clean_image": None if bg_item is None else bg_item["provenance"].get("clean_image"),
                    "box_px": None if bg_item is None else bg_item["provenance"].get("box_px"),
                    "crop_pixel_sha256": None if bg_item is None else bg_item["provenance"].get("crop_pixel_sha256"),
                },
                "background_provenance": None if bg_item is None else bg_item["provenance"],
                "template_variant_index": int(variant_index),
                "template_pixel_sha256": _array_sha256(sign),
                "template_mask_sha256": _array_sha256(mask),
                "compose": compose_meta,
                "flip_h": False,
                "vertical_flip": False,
                "flip_sensitive_code": code in sensitive_codes,
            }
            return base

        for code in active_codes:
            variants = []
            for template in planned_variants.get(code, []):
                extracted = sign_mask(template)
                if extracted is not None:
                    variants.append(extracted)
            if not variants:
                continue

            train_dir = out / "train" / code
            val_dir = out / "val" / code
            train_dir.mkdir(parents=True, exist_ok=True)
            val_dir.mkdir(parents=True, exist_ok=True)

            syn_train = SYN_OVERRIDES.get(code, SYN_TRAIN)
            numeric_group = code in VALUE_CLASSES or code in ("P.115", "P.116", "P.117", "P.118", "R.306")
            for i in range(syn_train):
                variant_index = rng.randrange(len(variants))
                sign, mask = variants[variant_index]
                bg_item = bg_train[rng.randrange(len(bg_train))] if bg_train else None
                bg = bg_item["crop"] if bg_item is not None else flat_bg_train
                canvas, compose_meta = compose(
                    sign, mask, bg, rng, numeric=numeric_group, return_meta=True
                )
                quality = rng.randint(70, 95)
                rel_path = f"train/{code}/{code}_s{i:03d}.jpg"
                save(out / rel_path, canvas, quality)
                emit_provenance(
                    synthetic_base(
                        split="train", code=code, variant_index=variant_index,
                        sign=sign, mask=mask, bg_item=bg_item, compose_meta=compose_meta,
                    ),
                    split="train", code=code, rel_path=rel_path, image=canvas,
                    quality=quality, kind="synthetic_compose", origin="synthetic",
                    transformation="compose_sign_on_background",
                )
                made["train"] += 1
            for i in range(SYN_VAL):
                variant_index = rng.randrange(len(variants))
                sign, mask = variants[variant_index]
                bg_item = bg_val[rng.randrange(len(bg_val))] if bg_val else None
                bg = bg_item["crop"] if bg_item is not None else flat_bg_train
                canvas, compose_meta = compose(
                    sign, mask, bg, rng, numeric=numeric_group, return_meta=True
                )
                quality = rng.randint(70, 95)
                rel_path = f"val/{code}/{code}_s{i:03d}.jpg"
                save(out / rel_path, canvas, quality)
                emit_provenance(
                    synthetic_base(
                        split="val", code=code, variant_index=variant_index,
                        sign=sign, mask=mask, bg_item=bg_item, compose_meta=compose_meta,
                    ),
                    split="val", code=code, rel_path=rel_path, image=canvas,
                    quality=quality, kind="synthetic_compose", origin="synthetic",
                    transformation="compose_sign_on_background",
                )
                made["val"] += 1

            for i, item in enumerate(real_train.get(code, [])):
                crop = item["crop"]
                base = item["provenance"]
                rel_path = f"train/{code}/{code}_r{i:03d}.jpg"
                save(out / rel_path, crop, 92)
                emit_provenance(
                    base, split="train", code=code, rel_path=rel_path, image=crop,
                    quality=92, kind="real", origin="real", transformation="none",
                )
                made["train"] += 1
                if rng.random() < DEGRADE_RATIO:
                    degraded = degrade(crop, rng)
                    quality = rng.randint(60, 88)
                    rel_path = f"train/{code}/{code}_d{i:03d}.jpg"
                    save(out / rel_path, degraded, quality)
                    emit_provenance(
                        base, split="train", code=code, rel_path=rel_path, image=degraded,
                        quality=quality, kind="augmented_degrade",
                        origin="augmented_from_real", transformation="degrade_resize_blur_noise",
                        extra=real_extra(base, "degrade_resize_blur_noise"),
                    )
                    made["train"] += 1
            if clean_mode and code in WEAK_SMALL_CLASSES:
                for i, item in enumerate(real_train.get(code, [])):
                    base = item["provenance"]
                    for k in range(WEAK_SMALL_VARIANTS):
                        weak = degrade_small_weak(item["crop"], rng)
                        quality = rng.randint(45, 80)
                        rel_path = (
                            f"train/{code}/"
                            f"{code}_d{900 + i * WEAK_SMALL_VARIANTS + k:03d}.jpg"
                        )
                        save(out / rel_path, weak, quality)
                        emit_provenance(
                            base, split="train", code=code, rel_path=rel_path,
                            image=weak, quality=quality, kind="augmented_weak_small",
                            origin="augmented_from_real",
                            transformation="degrade_small_weak_8_20px",
                            extra=real_extra(
                                base, "degrade_small_weak_8_20px",
                                weak_variant=int(k),
                            ),
                        )
                        made["train"] += 1
                        weak_counts[code] += 1
            for j, item in enumerate(oversample_train.get(code, [])):
                crop = item["crop"]
                base = item["provenance"]
                rel_path = f"train/{code}/{code}_d{800 + j:03d}.jpg"
                save(out / rel_path, crop, 82)
                emit_provenance(
                    base, split="train", code=code, rel_path=rel_path, image=crop,
                    quality=82, kind="augmented_oversample",
                    origin="augmented_from_real", transformation="oversample_crop",
                    extra=real_extra(base, "oversample_crop"),
                )
                made["train"] += 1
                oversample_counts[code] += 1
            for i, item in enumerate(real_val.get(code, [])):
                crop = item["crop"]
                base = item["provenance"]
                rel_path = f"val/{code}/{code}_r{i:03d}.jpg"
                save(out / rel_path, crop, 92)
                emit_provenance(
                    base, split="val", code=code, rel_path=rel_path, image=crop,
                    quality=92, kind="real", origin="real", transformation="none",
                )
                made["val"] += 1

        pass
    if _REUSE_EXISTING_OUTPUT:
        made = Counter({
            "train": int(prov_counts.get("split:train", 0)),
            "val": int(prov_counts.get("split:val", 0)),
        })
        weak_counts = Counter(_weak_counts_reuse)
        oversample_counts = Counter(_oversample_counts_reuse)
    if provenance_fh is not None:
        provenance_fh.close()
    provenance_sha = _file_sha256(provenance_path)
    useful_real_counts = {
        "train": {code: len(real_train.get(code, [])) for code in active_codes},
        "val": {code: len(real_val.get(code, [])) for code in active_codes},
        "train_total": int(sum(len(v) for v in real_train.values())),
        "val_total": int(sum(len(v) for v in real_val.values())),
        "background_train": len(bg_train),
        "background_val": len(bg_val),
    }
    classes_missing_data = {
        "active_classes": len(active_codes),
        "train_no_real_crop": [c for c in active_codes if not real_train.get(c)],
        "val_no_real_crop": [c for c in active_codes if not real_val.get(c)],
        "train_and_val_no_real_crop": [
            c for c in active_codes if not real_train.get(c) and not real_val.get(c)
        ],
        "train_lt_5_real_crops": [
            c for c in active_codes if 0 < len(real_train.get(c, [])) < 5
        ],
    }
    cluster_checks = _cluster_check_summary(real_train, real_val, bg_train, bg_val, dedup_stats)
    sensitive_codes_final = horizontal_flip_sensitive_codes()
    provenance_by_kind = {
        key.split(":", 1)[1]: int(value)
        for key, value in sorted(prov_counts.items()) if key.startswith("kind:")
    }
    provenance_by_origin = {
        key.split(":", 1)[1]: int(value)
        for key, value in sorted(prov_counts.items()) if key.startswith("origin:")
    }
    provenance_by_split = {
        key.split(":", 1)[1]: int(value)
        for key, value in sorted(prov_counts.items()) if key.startswith("split:")
    }

    # ---- Manifest (written after files so it records verified hashes/counts) ----
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "min_crop_side": args.min_crop_side,
        "allow_overwrite": bool(args.allow_overwrite),
        "template_duplicate_groups": [list(g) for g in TEMPLATE_DUPLICATE_GROUPS],
        "alias_classes": dict(plan["aliases"]),
        "runtime_alias_classes_documented": dict(TEMPLATE_DUPLICATE_CANONICAL),
        "active_codes": len(plan["active_codes"]),
        "duplicate_hash_groups": plan["duplicate_hash_groups"],
        "duplicate_hash_count": plan["duplicate_hash_count"],
        "disjoint_hash_groups": plan.get("disjoint_hash_groups", []),
        "kept_alias_duplicate_groups": plan.get("kept_alias_duplicate_groups", []),
        "raw_variant_counts": plan["raw_variant_counts"],
        "planned_variant_counts": plan["planned_variant_counts"],
        "convention": (
            "Kh?ng t?ch ??i ?nh m?u tr?ng nguy?n gi?a 2 class: alias P.122/R.122 v? "
            "P.137/P.123c ghi v?o alias_classes; c?c bi?n th? I.452*/I.463a* tr?ng hash "
            "???c chia r?i nhau. Catalog/checkpoint 346 l?p hi?n t?i kh?ng ??i khi suy lu?n."
        ),
        "missing_templates": missing_templates,
        "made": dict(made),
        "sampling": {
            "real": real_sampling_stats,
            "background": bg_sampling_stats,
            "note": (
                "Fix 08 clean mode: fixed-seed stratified selection by source, "
                "box/image size bin, image condition and cluster round-robin; "
                "filename order is not used to fill quotas."
            ),
        },
        "useful_real_counts": useful_real_counts,
        "classes_missing_data": classes_missing_data,
        "cluster_checks": cluster_checks,
        "horizontal_flip_sensitivity": {
            "sensitive_class_count": len(sensitive_codes_final),
            "sensitive_classes": sensitive_codes_final,
            "augmentations_flip_free": True,
            "flip_h_true_rows": int(prov_counts.get("flip_h_true", 0)),
            "note": (
                "Builder never applies horizontal/vertical flips; directional "
                "suffix-variant classes are listed so future augmentations keep "
                "this invariant and provenance rows record flip_h=false."
            ),
        },
        "provenance": {
            "schema": PROVENANCE_SCHEMA,
            "path": str(provenance_path),
            "sha256": provenance_sha,
            "rows": int(prov_counts.get("rows", 0)),
            "by_kind": provenance_by_kind,
            "by_origin": provenance_by_origin,
            "by_split": provenance_by_split,
            "flip_h_true_rows": int(prov_counts.get("flip_h_true", 0)),
            "fields": [
                "source", "source_sha256", "source_image", "source_image_size",
                "cluster_id", "clean_image", "box_norm", "box_px", "crop_box_px",
                "size_bin", "condition", "crop_pixel_sha256", "output_pixel_sha256",
                "template_pixel_sha256", "background_source", "transformation",
                "real_or_synthetic", "flip_h",
            ],
        },
    }

    if clean_mode:
        forbidden_hashes, forbidden_records = _load_forbidden_negative_hashes()
        train_files = [p for p in (out / "train").rglob("*") if p.is_file()]
        val_files = [p for p in (out / "val").rglob("*") if p.is_file()]
        with ThreadPoolExecutor(max_workers=16) as _pool:
            train_hash_list = list(_pool.map(_file_sha256, train_files))
            val_hash_list = list(_pool.map(_file_sha256, val_files))
        train_hashes = set(train_hash_list)
        val_hashes = set(val_hash_list)
        forbidden_overlap = sorted(train_hashes & forbidden_hashes)
        clean_val_test_paths = []
        for split in ("val", "test"):
            for p in (clean_root / split / "images").iterdir():
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    clean_val_test_paths.append(p)
        with ThreadPoolExecutor(max_workers=16) as _pool:
            clean_val_test_shas = set(_pool.map(_file_sha256, clean_val_test_paths))
        clean_val_test_overlap = sorted(train_hashes & clean_val_test_shas)
        if forbidden_overlap:
            raise RuntimeError(f"Hard-negative/negatives100 SHA leaked into train: {forbidden_overlap[:5]}")
        if clean_val_test_overlap:
            raise RuntimeError(f"Clean val/test source SHA leaked into train: {clean_val_test_overlap[:5]}")
        va = [x for x in value_variants("I.452")]
        vb = [x for x in value_variants("I.463a")]
        ha = {_variant_hash(x) for x in va}
        hb = {_variant_hash(x) for x in vb}
        pa = {_variant_hash(x) for x in plan["variants"].get("I.452", [])}
        pb = {_variant_hash(x) for x in plan["variants"].get("I.463a", [])}
        class_names = sorted(list(plan["active_codes"]) + [BACKGROUND])
        manifest.update({
            "mode": "clean_det_v3_freeze_v3" if clean_det_index is not None else "clean_split_fix04",
            "clean_split_manifest": str(clean_manifest_path) if clean_manifest_path else "",
            "clean_split_manifest_sha256": (
                _file_sha256(clean_manifest_path)
                if clean_manifest_path is not None and clean_manifest_path.is_file()
                else None
            ),
            "clean_manifest_mapping": {
                split: {
                    "by_name": len((clean_manifest_index or {}).get(split, {}).get("by_name") or {}),
                    "by_sha": len((clean_manifest_index or {}).get(split, {}).get("by_sha") or {}),
                    "real_scan_unmapped_files": int(
                        (real_sampling_stats.get(split, {}).get("scan_counts") or {}).get("rows_unmapped", 0)
                    ),
                    "background_scan_unmapped_files": int(
                        (bg_sampling_stats.get(split, {}).get("scan_counts") or {}).get("rows_unmapped", 0)
                    ),
                    "real_sha_verified": True,
                }
                for split in ("train", "val")
            },
            "clean_det_dir": str(clean_root),
            "clean_det_manifest_type": clean_det_manifest_type,
            "clean_det_manifest": str(clean_det_manifest_path),
            "clean_det_manifest_sha256": (
                _file_sha256(clean_det_manifest_path)
                if clean_det_manifest_path.is_file() else None
            ),
            "clean_det_manifest_index_counts": (
                {split: len((clean_det_index or {}).get(split) or {}) for split in ("train", "val", "test")}
                if clean_det_index is not None else None
            ),
            "background_source_policy": (
                "clean_det_v3 mode: train backgrounds reused directly from clean_det_v3/train bg_v3_*.jpg "
                "(GT-free, HSV sign-colour filtered, leak-filtered); val backgrounds cut GT-free only from "
                "clean_det_v3/val with expanded GT margins, HSV sign-colour rejection, quality and anti-leak "
                "filters against negatives100/negatives_extra_50/qcvn257_cls val background/train backgrounds; "
                "clean_det_v3/test is never used."
            ),
            "real_source": {
                "train": str(clean_root / "train"),
                "val": str(clean_root / "val"),
                "note": "Real crops and backgrounds only from reviewed clean detector split; hard_cases_84/external fallback not used in clean mode.",
            },
            "real_crops_train": int(sum(len(v) for v in real_train.values())),
            "real_crops_val": int(sum(len(v) for v in real_val.values())),
            "real_crops_by_code_train": {c: len(v) for c, v in sorted(real_train.items()) if v},
            "real_crops_by_code_val": {c: len(v) for c, v in sorted(real_val.items()) if v},
            "dedup_crops": dedup_stats,
            "forbidden_negative_eval_count": len(forbidden_records),
            "forbidden_negative_eval_names": [r["name"] for r in forbidden_records],
            "forbidden_negative_eval_sha256_overlap_in_train": len(forbidden_overlap),
            "clean_val_test_source_sha256_overlap_in_train": len(clean_val_test_overlap),
            "oversampling": {
                "rare_real_min_train": RARE_REAL_MIN_TRAIN,
                "by_code": dict(sorted(oversample_counts.items())),
                "total": int(sum(oversample_counts.values())),
            },
            "weak_small_variants": {
                "classes": list(WEAK_SMALL_CLASSES),
                "variants_per_real_crop": WEAK_SMALL_VARIANTS,
                "downscale_side_px": [8, 20],
                "by_code": dict(sorted(weak_counts.items())),
                "total": int(sum(weak_counts.values())),
            },
            "background_prefix": background_prefix,
            "taxonomy": {
                "num_classes": len(class_names),
                "sign_classes": len(plan["active_codes"]),
                "background": 1,
                "class_names": class_names,
                "compatible_346_runtime": len(class_names) == 346 and len(plan["active_codes"]) == 345,
            },
            "i452_i463a": {
                "raw_raw_shared_hash_count": len(ha & hb),
                "planned_disjoint": bool(pa and pb and not (pa & pb)),
                "planned_variants": {
                    "I.452": len(plan["variants"].get("I.452", [])),
                    "I.463a": len(plan["variants"].get("I.463a", [])),
                },
                "planned_unique_hash_overlap": len(pa & pb),
            },
            "generated_files": {
                "train": len(train_files),
                "val": len(val_files),
                "train_sha256_manifest": hashlib.sha256(
                    "\n".join(sorted(train_hash_list)).encode("utf-8")
                ).hexdigest(),
                "val_sha256_manifest": hashlib.sha256(
                    "\n".join(sorted(val_hash_list)).encode("utf-8")
                ).hexdigest(),
            },
        })

    (out / "_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] train {made['train']} ? val {made['val']} ? "
          f"{len(active_codes) - len(missing_templates)} l?p bi?n + background ? "
          f"alias excluded={len(plan['aliases'])}")
    if missing_templates:
        print(f"[WARN] kh?ng t?o ???c template: {missing_templates}")


if __name__ == "__main__":
    main()
