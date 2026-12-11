"""
Định nghĩa 4 siêu nhóm biển báo QCVN 41:2019/BGTVT cho Tầng 1 (YOLO 4-Supergroup Detector)
và ràng buộc ngữ nghĩa cho Tầng 2 (CNN Fine-Grained Classifier).

4 siêu nhóm:
  0: prohibitory  — Biển báo cấm (tròn viền đỏ, P.*, DP.*, hết cấm)
  1: warning      — Biển cảnh báo nguy hiểm (tam giác vàng viền đỏ, W.*)
  2: mandatory    — Biển hiệu lệnh (tròn xanh lam, R.*, R.122 STOP)
  3: informatory  — Biển chỉ dẫn & biển phụ (vuông/chữ nhật xanh/trắng, I.*, IE.*, S.*)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.domain.catalog import QCVN_INDEX, resolve_yolo_label

SUPERGROUP_ID_TO_KEY: dict[int, str] = {
    0: "prohibitory",
    1: "warning",
    2: "mandatory",
    3: "informatory",
}

SUPERGROUP_KEY_TO_ID: dict[str, int] = {v: k for k, v in SUPERGROUP_ID_TO_KEY.items()}

SUPERGROUP_META: dict[str, dict[str, Any]] = {
    "prohibitory": {
        "id": 0,
        "key": "prohibitory",
        "name_vi": "Nhóm Biển báo cấm",
        "shape_hint": "Hình tròn viền đỏ (P.*, DP.*)",
    },
    "warning": {
        "id": 1,
        "key": "warning",
        "name_vi": "Nhóm Biển cảnh báo nguy hiểm",
        "shape_hint": "Hình tam giác vàng viền đỏ (W.*)",
    },
    "mandatory": {
        "id": 2,
        "key": "mandatory",
        "name_vi": "Nhóm Biển hiệu lệnh",
        "shape_hint": "Hình tròn xanh lam / bát giác STOP (R.*)",
    },
    "informatory": {
        "id": 3,
        "key": "informatory",
        "name_vi": "Nhóm Biển chỉ dẫn & biển phụ",
        "shape_hint": "Hình vuông/chữ nhật xanh lam hoặc trắng (I.*, S.*)",
    },
}

# Aliases accepted when detecting whether a loaded YOLO model is a 4-supergroup detector
_SUPERGROUP_LABEL_ALIASES: dict[str, str] = {
    "prohibitory": "prohibitory",
    "bien_cam": "prohibitory",
    "biển cấm": "prohibitory",
    "biển báo cấm": "prohibitory",
    "cam": "prohibitory",
    "warning": "warning",
    "bien_canh_bao": "warning",
    "biển cảnh báo": "warning",
    "biển nguy hiểm": "warning",
    "nguy_hiem": "warning",
    "mandatory": "mandatory",
    "bien_hieu_lenh": "mandatory",
    "biển hiệu lệnh": "mandatory",
    "hieu_lenh": "mandatory",
    "informatory": "informatory",
    "indication": "informatory",
    "auxiliary": "informatory",
    "bien_chi_dan": "informatory",
    "biển chỉ dẫn": "informatory",
    "chi_dan": "informatory",
}

# Non-sign labels sometimes present in external datasets (e.g. traffic lights) to exclude from 4-group training
NON_SIGN_LABELS: set[str] = {
    "đèn xanh",
    "đèn đỏ",
    "đèn vàng",
    "green light",
    "red light",
    "yellow light",
    "traffic light",
}


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s)


def normalize_supergroup_key(category: str | None) -> str | None:
    """Maps any QCVN category (including 'auxiliary') to one of the 4 canonical supergroups."""
    if not category:
        return None
    key = _norm(category)
    return _SUPERGROUP_LABEL_ALIASES.get(key)


def is_supergroup_detector(names_map: dict[int, str] | list[str] | None) -> bool:
    """
    Returns True if a YOLO model's class map is a 4-supergroup detector
    (i.e. 4 classes whose labels all resolve to the 4 canonical supergroups).
    """
    if not names_map:
        return False
    values = list(names_map.values()) if isinstance(names_map, dict) else list(names_map)
    if len(values) != 4:
        return False
    resolved = {normalize_supergroup_key(str(v)) for v in values}
    return resolved == set(SUPERGROUP_KEY_TO_ID.keys())


def resolve_supergroup_from_detector_label(raw_label: str) -> str | None:
    """Resolves a 4-supergroup detector's raw class label directly to its supergroup key."""
    return normalize_supergroup_key(raw_label)


def code_to_supergroup(code: str | None) -> str | None:
    """Maps a QCVN code (e.g., P.102, DP.135, W.201a, R.303, I.408, S.508a) to its supergroup key."""
    if not code:
        return None
    c = str(code).strip().upper()
    if c in QCVN_INDEX:
        cat = QCVN_INDEX[c].get("category")
        sg = normalize_supergroup_key(cat)
        if sg:
            return sg
    if c.startswith(("P.", "DP.")):
        return "prohibitory"
    if c.startswith("W."):
        return "warning"
    if c.startswith("R."):
        return "mandatory"
    if c.startswith(("I.", "IE.", "S.")):
        return "informatory"
    return None


def label_to_supergroup(raw_label: str) -> tuple[int, str] | None:
    """
    Maps any dataset class label (52-class, 82-class, QCVN code, or Vietnamese/English name)
    to `(supergroup_id, supergroup_key)`. Returns None for non-sign labels like traffic lights.
    """
    normed = _norm(raw_label)
    if not normed or normed in NON_SIGN_LABELS:
        return None

    # 1. Direct supergroup label
    direct = normalize_supergroup_key(normed)
    if direct is not None:
        return SUPERGROUP_KEY_TO_ID[direct], direct

    # 2. Direct QCVN code or prefix
    by_code = code_to_supergroup(raw_label)
    if by_code is not None:
        return SUPERGROUP_KEY_TO_ID[by_code], by_code

    # 3. Catalog resolver (exact 52/82/257 mapping)
    meta = resolve_yolo_label(raw_label)
    if meta is not None:
        sg = normalize_supergroup_key(meta.get("category"))
        if sg is not None:
            return SUPERGROUP_KEY_TO_ID[sg], sg

    # 4. Sign registry fallback (covers all 82 external_train labels)
    try:
        from app.domain.sign_registry import SIGN_CLASS_MAP

        reg = SIGN_CLASS_MAP.get(normed)
        if reg is not None:
            sg = normalize_supergroup_key(reg.get("category"))
            if sg is not None:
                return SUPERGROUP_KEY_TO_ID[sg], sg
    except Exception:
        pass

    # 5. Keyword heuristic fallback for arbitrary external Vietnamese/English datasets
    if any(k in normed for k in ("cấm", "giới hạn tốc độ", "hết tốc độ", "hết tất cả", "no entry", "no parking", "speed limit", "prohibit")):
        return 0, "prohibitory"
    if any(k in normed for k in ("cảnh báo", "nguy hiểm", "giao nhau", "cua gấp", "ngoặt", "đường hẹp", "gồ giảm tốc", "trẻ em", "công trường", "đường trơn", "dốc", "cầu hẹp", "đi chậm", "giảm tốc", "tai nạn", "chướng ngại", "warning", "danger", "curve")):
        return 1, "warning"
    if any(k in normed for k in ("rẽ trái", "rẽ phải", "vòng xuyến", "đi về bên", "phải đi vòng", "dừng lại", "stop", "chỉ dành cho", "hiệu lệnh", "mandatory", "turn left", "turn right", "roundabout")):
        return 2, "mandatory"
    if any(k in normed for k in ("chỗ đỗ", "bến xe", "bệnh viện", "đường một chiều", "khu dân cư", "camera", "quay đầu xe", "phân làn", "gộp làn", "chỉ dẫn", "parking", "bus stop", "hospital", "one way")):
        return 3, "informatory"

    return None
