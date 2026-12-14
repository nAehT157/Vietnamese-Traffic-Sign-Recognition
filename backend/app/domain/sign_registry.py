"""
Ánh xạ tên lớp của các mô hình YOLO (52 lớp / 82 lớp) sang metadata QCVN 41:2019.

Mục tiêu:
  - Không đoán bừa: lớp nào chưa có trong bộ mẫu QCVN của hệ thống thì đánh dấu
    verified=False và giữ nguyên nhãn gốc của mô hình.
  - Hiển thị đúng nhóm biển (cấm / nguy hiểm / hiệu lệnh / chỉ dẫn) dựa trên tên lớp.
  - Chỉ gán mã QCVN khi chắc chắn; các lớp còn lại dùng mã CLS-<id> để tra cứu.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from app.domain.catalog import SIGN_BY_CODE, resolve_yolo_label

# (tên lớp trong mô hình, mã QCVN, nhóm) — mã None nghĩa là chưa đủ chắc chắn.
_CLASS_ROWS: list[tuple[str, str | None, str]] = [
    # ---------- 82 lớp external_train ----------
    ("Cấm đi ngược chiều", "P.102", "prohibitory"),
    ("Đi về bên phải", "R.302a", "mandatory"),
    ("Giới hạn tốc độ 40km/h", "P.127-40", "prohibitory"),
    ("Cấm xe tải và buýt", None, "prohibitory"),
    ("Cấm xe tải", "P.106a", "prohibitory"),
    ("Cảnh báo giới hạn chiều cao", None, "warning"),
    ("Cấm ô tô", "P.103a", "prohibitory"),
    ("Cảnh báo nguy hiểm", None, "warning"),
    ("Giảm tốc độ", None, "warning"),
    ("Nhiều chỗ ngoặc liên tiếp", "W.202b", "warning"),
    ("Cảnh báo chướng ngại vật phía trước", None, "warning"),
    ("Đường có camera giám sát", None, "informatory"),
    ("Giới hạn tốc độ 60km/h", "P.127-60", "prohibitory"),
    ("Cấm mô tô xe máy", "P.104", "prohibitory"),
    ("Biển phân làn", None, "informatory"),
    ("Biển Cấm Hạn chế chiều cao", "P.117", "prohibitory"),
    ("Cấm còi", "P.128", "prohibitory"),
    ("Cấm rẽ trái", "P.123a", "prohibitory"),
    ("Cấm rẽ phải", "P.123b", "prohibitory"),
    ("Cấm quay đầu", "P.124a", "prohibitory"),
    ("Cấm quay đầu và rẽ trái", None, "prohibitory"),
    ("Cấm quay đầu và rẽ phải", None, "prohibitory"),
    ("Giao nhau với đèn giao thông", "W.209", "warning"),
    ("Cấm dừng, đỗ xe", "P.130", "prohibitory"),
    ("Cấm đỗ xe", "P.131a", "prohibitory"),
    ("Cấm đi thẳng và rẽ phải", None, "prohibitory"),
    ("Cấm rẽ trái và phải", None, "prohibitory"),
    ("Cua gấp trái", "W.201a", "warning"),
    ("Cua gấp phải", "W.201b", "warning"),
    ("Giao nhau với đường không ưu tiên", None, "warning"),
    ("Giao nhau cùng cấp", "W.205a", "warning"),
    ("Cấm xe máy rẻ phải", None, "prohibitory"),
    ("Giao nhau với đường ưu tiên", None, "warning"),
    ("Đường dành cho người đi bộ", None, "mandatory"),
    ("Đường hẹp bên trái", "W.203b", "warning"),
    ("Đường hẹp bên phải", "W.203c", "warning"),
    ("Đường hẹp hai bên", "W.203a", "warning"),
    ("Cấm xe hai và ba bánh", None, "prohibitory"),
    ("Đoạn đường có gờ giảm tốc", None, "warning"),
    ("Giới hạn tốc độ 50km/h", "P.127-50", "prohibitory"),
    ("Giới hạn tốc độ 70km/h", "P.127-70", "prohibitory"),
    ("Giới hạn tốc độ 80km/h", "P.127-80", "prohibitory"),
    ("Giao nhau với đường sắt có rào chắn", "W.210", "warning"),
    ("Cấm ô tô quay đầu", "P.124b", "prohibitory"),
    ("Cấm xe buýt", None, "prohibitory"),
    ("Cấm vượt", "P.125", "prohibitory"),
    ("Cảnh báo Khu vực có trẻ em", "W.225", "warning"),
    ("Cảnh báo Người đi bộ cắt ngang", "W.224", "warning"),
    ("Hết tất cả các lệnh cấm", "DP.135", "prohibitory"),
    ("Đi về bên trái", "R.302b", "mandatory"),
    ("Công trường đang thi công", "W.227", "warning"),
    ("Đường một chiều", None, "informatory"),
    ("Rẽ trái", "R.301e", "mandatory"),
    ("Rẽ phải", "R.301d", "mandatory"),
    ("Đèn xanh", None, "informatory"),
    ("Đèn đỏ", None, "informatory"),
    ("Đi theo vòng xuyến", "R.303", "mandatory"),
    ("Giới hạn tốc độ 10km/h", "P.127-10", "prohibitory"),
    ("Giới hạn tốc độ 100km/h", "P.127-100", "prohibitory"),
    ("Giới hạn tốc độ 110km/h", "P.127-110", "prohibitory"),
    ("Giới hạn tốc độ 120km/h", "P.127-120", "prohibitory"),
    ("Giới hạn tốc độ 20km/h", "P.127-20", "prohibitory"),
    ("Giới hạn tốc độ 30km/h", "P.127-30", "prohibitory"),
    ("Giới hạn tốc độ 90km/h", "P.127-90", "prohibitory"),
    ("Dừng lại", "R.122", "mandatory"),
    ("Nơi quay đầu xe", None, "informatory"),
    ("Cấm đỗ xe vào ngày lẽ", "P.131b", "prohibitory"),
    ("Cấm đỗ xe vào ngày chẵn", "P.131c", "prohibitory"),
    ("Chỗ đỗ xe", "I.408", "informatory"),
    ("Bến xe buýt", None, "informatory"),
    ("Bệnh Viện", None, "informatory"),
    ("Cấm ô tô quay đầu và rẽ trái", None, "prohibitory"),
    ("Đoạn đường hay xảy ra tai nạn", None, "warning"),
    ("Đường đôi", None, "warning"),
    ("Cấm ô tô rẻ trái", "P.103c", "prohibitory"),
    ("lên dốc nguy hiểm", None, "warning"),
    ("Cầu hẹp", None, "warning"),
    ("đường không bằng phẳng", None, "warning"),
    ("hết giới hạn tốc độ 50km/h", None, "prohibitory"),
    ("Khu dân cư", None, "informatory"),
    ("Khu ít dân cư", None, "informatory"),
    ("Đường trơn", None, "warning"),
    # ---------- 52 lớp Kaggle + external ----------
    ("Đường người đi bộ cắt ngang", "W.224", "warning"),
    ("Đường giao nhau (ngã ba bên phải)", None, "warning"),
    ("Phải đi vòng sang bên phải", "R.302a", "mandatory"),
    ("Giao nhau với đường đồng cấp", "W.205a", "warning"),
    ("Chỗ ngoặt nguy hiểm vòng bên trái", "W.202a", "warning"),
    ("Bến xe buýt", None, "informatory"),
    ("Nơi giao nhau chạy theo vòng xuyến", "R.303", "mandatory"),
    ("Cấm dừng và đỗ xe", "P.130", "prohibitory"),
    ("Chỗ quay xe", None, "informatory"),
    ("Biển gộp làn đường theo phương tiện", None, "informatory"),
    ("Đi chậm", None, "warning"),
    ("Đường bị thu hẹp về phía phải", "W.203c", "warning"),
    ("Giới hạn chiều cao", "P.117", "prohibitory"),
    ("Cấm quay đầu", "P.124a", "prohibitory"),
    ("Cấm ô tô khách và ô tô tải", "P.105", "prohibitory"),
    ("Cấm rẽ phải và quay đầu", None, "prohibitory"),
    ("Cấm ô tô", "P.103a", "prohibitory"),
    ("Đường bị thu hẹp về phía trái", "W.203b", "warning"),
    ("Gồ giảm tốc phía trước", None, "warning"),
    ("Cấm xe hai và ba bánh", None, "prohibitory"),
    ("Kiểm tra", None, "informatory"),
    ("Chỉ dành cho xe máy*", None, "mandatory"),
    ("Chướng ngoại vật phía trước", None, "warning"),
    ("Trẻ em", "W.225", "warning"),
    ("Xe tải và xe công*", None, "prohibitory"),
    ("Cấm mô tô và xe máy", "P.104", "prohibitory"),
    ("Chỉ dành cho xe tải*", None, "mandatory"),
    ("Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải", "W.202b", "warning"),
    ("Cấm xe sơ-mi rơ-moóc", None, "prohibitory"),
    ("Cấm rẽ trái và phải", None, "prohibitory"),
    ("Cấm đi thẳng và rẽ phải", None, "prohibitory"),
    ("Đường giao nhau (ngã ba bên trái)", None, "warning"),
    ("Giới hạn tốc độ (50km/h)", "P.127-50", "prohibitory"),
    ("Giới hạn tốc độ (60km/h)", "P.127-60", "prohibitory"),
    ("Giới hạn tốc độ (80km/h)", "P.127-80", "prohibitory"),
    ("Giới hạn tốc độ (40km/h)", "P.127-40", "prohibitory"),
    ("Các xe chỉ được rẽ trái", "R.301e", "mandatory"),
    ("Chiều cao tĩnh không thực tế", None, "warning"),
    ("Nguy hiểm khác", None, "warning"),
    ("Đường một chiều", None, "informatory"),
    ("Cấm đỗ xe", "P.131a", "prohibitory"),
    ("Cấm ô tô quay đầu xe (được rẽ trái)", "P.124b", "prohibitory"),
    ("Giao nhau với đường sắt có rào chắn", "W.210", "warning"),
    ("Cấm rẽ trái và quay đầu xe", None, "prohibitory"),
    ("Chỗ ngoặt nguy hiểm vòng bên phải", "W.202b", "warning"),
    ("Chú ý chướng ngại vật – vòng tránh sang bên phải", None, "warning"),
    # ---------- Lớp mở rộng 85 ----------
    ("P.110a - Cấm đi xe đạp", "P.110a", "prohibitory"),
    ("P.111a - Cấm xe gắn máy", "P.111a", "prohibitory"),
    ("P.112 - Cấm người đi bộ", "P.112", "prohibitory"),
    ("W.202a - Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang trái", "W.202a", "warning"),
    ("W.202b - Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải", "W.202b", "warning"),
    ("W.210 - Giao nhau với đường sắt có rào chắn", "W.210", "warning"),
    ("W.211a - Giao nhau với đường sắt không có rào chắn", "W.211a", "warning"),
    ("W.211b - Giao nhau với đường tàu điện", "W.211b", "warning"),
]

CATEGORY_DEFAULT_ACTION = {
    "prohibitory": "Biển báo cấm: người tham gia giao thông không được thực hiện hành vi mà biển thể hiện.",
    "warning": "Biển cảnh báo: giảm tốc độ, quan sát và phòng ngừa tình huống nguy hiểm phía trước.",
    "mandatory": "Biển hiệu lệnh: người tham gia giao thông bắt buộc thực hiện theo chỉ dẫn của biển.",
    "informatory": "Biển chỉ dẫn: cung cấp thông tin định hướng, vị trí hoặc tiện ích trên tuyến.",
}


def normalize_name(name: str) -> str:
    """Chuẩn hoá tên lớp: NFC, chữ thường, gộp khoảng trắng, bỏ ký tự trang trí."""
    text = unicodedata.normalize("NFC", str(name or ""))
    text = text.replace("–", "-").replace("—", "-").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


SIGN_CLASS_MAP: dict[str, dict] = {}
for _name, _code, _category in _CLASS_ROWS:
    SIGN_CLASS_MAP.setdefault(
        normalize_name(_name),
        {"name_vi": _name, "code": _code, "category": _category},
    )

# ---------------------------------------------------------------------------
# Thư viện QCVN 257 mẫu (backend/app/assets/qcvn/index.json)
#
# Trước đây resolve_class chỉ công nhận mã nằm trong catalog 18 biển, nên các
# lớp đã có mã đúng (P.128, P.117, W.212, …) vẫn bị trả về CLS-xx. Phần dưới
# nối registry với thư viện 257 mẫu và tự điền các lớp còn trống khi tên lớp
# trùng khớp DUY NHẤT với một mẫu (tránh nhập nhằng W.202a/W.202b).
# ---------------------------------------------------------------------------
_QCVN_INDEX_PATH = Path(__file__).resolve().parents[1] / "assets" / "qcvn" / "index.json"


def _load_qcvn_index() -> dict[str, dict]:
    try:
        data = json.loads(_QCVN_INDEX_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


QCVN_INDEX: dict[str, dict] = _load_qcvn_index()


def _unique_codes_by_name(index: dict[str, dict]) -> dict[str, str]:
    buckets: dict[str, list[str]] = {}
    for code, meta in index.items():
        key = normalize_name(meta.get("name", ""))
        if key:
            buckets.setdefault(key, []).append(code)
    return {key: codes[0] for key, codes in buckets.items() if len(codes) == 1}


_UNIQUE_QCVN_BY_NAME = _unique_codes_by_name(QCVN_INDEX)

for _entry in SIGN_CLASS_MAP.values():
    if not _entry["code"]:
        _hit = _UNIQUE_QCVN_BY_NAME.get(normalize_name(_entry["name_vi"]))
        if _hit:
            _entry["code"] = _hit
            _entry["category"] = QCVN_INDEX[_hit].get("category", _entry["category"])

# ---------------------------------------------------------------------------
# Map thủ công cho các lớp còn trống sau bước tự động.
#
# Chỉ gán khi đã đối chiếu mẫu thật của lớp với mẫu QCVN. Vài lớp có nhiều biến
# thể (W.207a–l, I.407a–c, W.245a/b) nên chọn biến thể cơ sở "a" và ghi rõ;
# các lớp không có trong QCVN 41:2019 (đèn giao thông, bến xe, bệnh viện,
# camera, biển chữ) được để nguyên CLS-xx thay vì gán bừa.
# ---------------------------------------------------------------------------
_MANUAL_CLASS_CODES: list[tuple[str, str]] = [
    ("Biển phân làn", "R.415a"),
    ("Biển gộp làn đường theo phương tiện", "R.415a"),
    ("Đoạn đường có gờ giảm tốc", "W.221b"),
    ("Gồ giảm tốc phía trước", "W.221b"),
    ("lên dốc nguy hiểm", "W.220"),
    ("đường không bằng phẳng", "W.221a"),
    ("Khu dân cư", "R.420"),
    ("Khu ít dân cư", "R.421"),
    ("Nơi quay đầu xe", "I.409"),
    ("Giao nhau với đường ưu tiên", "W.208"),
    ("Giao nhau với đường không ưu tiên", "W.207a"),  # biến thể cơ sở của W.207a–l
    ("Cấm quay đầu và rẽ trái", "P.124c"),
    ("Cấm quay đầu và rẽ phải", "P.124d"),
    ("Cấm rẽ phải và quay đầu", "P.124d"),
    ("Cấm ô tô quay đầu và rẽ trái", "P.124e"),
    ("Cấm rẽ trái và phải", "P.137"),
    ("Cấm đi thẳng và rẽ phải", "P.139"),
    ("Cấm xe tải và buýt", "P.107"),
    ("Cảnh báo nguy hiểm", "W.233"),
    ("Giảm tốc độ", "W.245a"),  # biến thể "Đi chậm"; W.245b cùng tên
    ("Đi chậm", "W.245b"),
    ("hết giới hạn tốc độ 50km/h", "DP.134"),
    ("Đường một chiều", "I.407a"),  # biến thể cơ sở của I.407a–c
    ("Chỉ dành cho xe máy*", "R.403e"),
    ("Chướng ngoại vật phía trước", "W.246a"),
]

for _name, _code in _MANUAL_CLASS_CODES:
    _entry = SIGN_CLASS_MAP.get(normalize_name(_name))
    if _entry and not _entry["code"]:
        _entry["code"] = _code
        _entry["category"] = QCVN_INDEX.get(_code, {}).get("category", _entry["category"])

# Alias bổ sung cho các tên tiếng Anh / COCO có thể gặp khi nạp yolov8n.pt.
_ALIASES = {
    "stop sign": "R.122",
    "no entry": "P.102",
    "speed limit 50": "P.127-50",
}


def infer_category(name: str) -> str:
    low = normalize_name(name)
    if low.startswith(("cấm", "giới hạn tốc độ", "hết giới hạn tốc độ", "biển cấm")):
        return "prohibitory"
    if low.startswith(("cảnh báo", "giao nhau", "cua gấp", "chỗ ngoặt", "đường hẹp", "cầu hẹp",
                       "đường trơn", "lên dốc", "đường không bằng phẳng", "nhiều chỗ ngoặc",
                       "đoạn đường", "gồ giảm tốc", "chướng ngoại vật", "nguy hiểm khác")):
        return "warning"
    if low.startswith(("rẽ ", "đi về", "đi theo vòng xuyến", "đường dành cho", "chỉ dành cho",
                       "phải đi vòng", "các xe chỉ được")):
        return "mandatory"
    return "informatory"


def infer_geometry(name: str, category: str) -> str:
    low = normalize_name(name)
    if "stop" in low or "dừng lại" in low:
        return "octagon"
    if category == "warning":
        return "triangle"
    if category in ("prohibitory", "mandatory"):
        return "circle"
    return "square"


def resolve_class(raw_name: str, class_id: int) -> dict:
    """
    Trả metadata hiển thị cho một lớp của mô hình.

    verified=True  : lớp có trong bộ mẫu QCVN của hệ thống (catalog 18 biển).
    verified=False : chỉ là nhãn mô hình, giao diện phải ghi rõ "nhãn mô hình".
    """
    key = normalize_name(raw_name)
    resolved = resolve_yolo_label(raw_name)
    if resolved is not None:
        mapped = not (resolved.get("unconfirmed_mapping") or resolved.get("non_sign"))
        return {
            **resolved,
            "verified": mapped,
            "mapped": mapped,
            "model_name": raw_name,
            "model_class_id": class_id,
            "note": "",
        }
    entry = SIGN_CLASS_MAP.get(key)
    code = entry["code"] if entry else _ALIASES.get(key)
    category = entry["category"] if entry else infer_category(raw_name)

    if code and code in SIGN_BY_CODE:
        meta = SIGN_BY_CODE[code]
        return {
            "code": code,
            "name_vi": meta["name_vi"],
            "name_en": meta["name_en"],
            "category": meta["category"],
            "action_vi": meta["action_vi"],
            "visual_cue": meta["visual_cue"],
            "geometry": meta["geometry"],
            "verified": True,
            "mapped": True,
            "model_name": raw_name,
            "model_class_id": class_id,
            "note": "",
        }

    if code and code in QCVN_INDEX:
        meta = QCVN_INDEX[code]
        category = str(meta.get("category") or infer_category(raw_name))
        if category not in CATEGORY_DEFAULT_ACTION:
            category = "informatory"
        name_vi = str(meta.get("name") or raw_name)
        return {
            "code": code,
            "name_vi": name_vi,
            "name_en": f"QCVN {code}",
            "category": category,
            "action_vi": CATEGORY_DEFAULT_ACTION.get(category, CATEGORY_DEFAULT_ACTION["informatory"]),
            "visual_cue": "Mẫu trong thư viện QCVN 41:2019 của hệ thống.",
            "geometry": infer_geometry(name_vi, category),
            "verified": True,
            "mapped": True,
            "model_name": raw_name,
            "model_class_id": class_id,
            "note": "",
        }

    return {
        "code": code or f"CLS-{class_id:02d}",
        "name_vi": raw_name,
        "name_en": f"YOLO class #{class_id}",
        "category": category,
        "action_vi": CATEGORY_DEFAULT_ACTION.get(category, CATEGORY_DEFAULT_ACTION["informatory"]),
        "visual_cue": "Nhãn do mô hình YOLO học từ dữ liệu huấn luyện.",
        "geometry": infer_geometry(raw_name, category),
        "verified": False,
        "mapped": bool(code),
        "model_name": raw_name,
        "model_class_id": class_id,
        "note": (
            "Lớp này chưa có trong bộ mẫu QCVN 41:2019 của hệ thống; "
            "tên hiển thị là nhãn gốc của mô hình, không phải kết luận đã kiểm chứng."
        ),
    }
