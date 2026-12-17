"""
Catalog of Vietnamese Traffic Signs (QCVN 41:2019/BGTVT) with 52/82-class mapping
aligned with Vietnamese Traffic Signs Dataset (Kaggle: maitam/vietnamese-traffic-signs v8).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from app.domain.value_classes import VALUE_CLASSES

SIGN_CATEGORIES: dict[str, dict[str, str]] = {
    "prohibitory": {
        "id": "prohibitory",
        "name_vi": "Biển báo cấm",
        "name_en": "Prohibitory Signs",
        "code_prefix": "P",
        "shape_vi": "Hình tròn (riêng P.122 hình bát giác), viền đỏ, nền trắng hoặc xanh lam",
        "color_signature": "Viền đỏ (#D62828), nền trắng/xanh",
        "meaning_vi": "Biểu thị các điều cấm mà người tham gia giao thông không được vi phạm.",
    },
    "warning": {
        "id": "warning",
        "name_vi": "Biển báo nguy hiểm & cảnh báo",
        "name_en": "Warning Signs",
        "code_prefix": "W",
        "shape_vi": "Hình tam giác đều, viền đỏ, nền màu vàng, hình vẽ màu đen",
        "color_signature": "Nền vàng (#F59E0B), viền đỏ (#D62828)",
        "meaning_vi": "Cảnh báo trước tính chất nguy hiểm hoặc các tình huống cần phòng ngừa trên tuyến đường.",
    },
    "mandatory": {
        "id": "mandatory",
        "name_vi": "Biển hiệu lệnh",
        "name_en": "Mandatory Signs",
        "code_prefix": "R",
        "shape_vi": "Hình tròn, nền xanh lam, hình vẽ màu trắng",
        "color_signature": "Nền xanh lam (#0057B8), ký hiệu trắng",
        "meaning_vi": "Báo các hiệu lệnh phải thi hành (hướng đi bắt buộc, vòng xuyến, làn đường dành riêng).",
    },
    "informatory": {
        "id": "informatory",
        "name_vi": "Biển chỉ dẫn",
        "name_en": "Informatory Signs",
        "code_prefix": "I",
        "shape_vi": "Hình vuông hoặc chữ nhật, nền xanh lam, ký hiệu trắng/đỏ",
        "color_signature": "Nền xanh lam (#0057B8), khung vuông/chữ nhật",
        "meaning_vi": "Chỉ dẫn hướng đi, vị trí sang đường, bãi đỗ xe và các tiện ích giao thông.",
    },
}


# 18 reference signs with programmatic QCVN 41:2019 templates (used by OpenCV baseline & catalog UI)
TRAFFIC_SIGNS: list[dict[str, Any]] = [
    {
        "code": "P.102",
        "class_id": 0,
        "name_vi": "Cấm đi ngược chiều",
        "name_en": "No Entry",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red",
        "action_vi": "Cấm tất cả các loại xe đi vào theo chiều đặt biển (trừ xe ưu tiên theo luật định).",
        "visual_cue": "Tròn nền đỏ đặc, thanh ngang chữ nhật trắng ở tâm",
    },
    {
        "code": "P.122",
        "class_id": 1,
        "name_vi": "Dừng lại (STOP)",
        "name_en": "Stop",
        "category": "prohibitory",
        "geometry": "octagon",
        "dominant_color": "red",
        "action_vi": "Buộc các xe cơ giới và thô sơ phải dừng lại trước biển hoặc trước vạch dừng ngang đường.",
        "visual_cue": "Bát giác đều 8 cạnh nền đỏ viền trắng, chữ STOP trắng ở giữa",
    },
    {
        "code": "P.123a",
        "class_id": 2,
        "name_vi": "Cấm rẽ trái",
        "name_en": "No Left Turn",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_ring",
        "action_vi": "Cấm các loại xe rẽ sang phía trái tại nơi đường giao nhau.",
        "visual_cue": "Tròn nền trắng viền đỏ, mũi tên đen rẽ trái bị gạch chéo đỏ",
    },
    {
        "code": "P.123b",
        "class_id": 3,
        "name_vi": "Cấm rẽ phải",
        "name_en": "No Right Turn",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_ring",
        "action_vi": "Cấm các loại xe rẽ sang phía phải tại nơi đường giao nhau.",
        "visual_cue": "Tròn nền trắng viền đỏ, mũi tên đen rẽ phải bị gạch chéo đỏ",
    },
    {
        "code": "P.124a",
        "class_id": 4,
        "name_vi": "Cấm quay đầu xe",
        "name_en": "No U-Turn",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_ring",
        "action_vi": "Cấm các loại xe quay đầu (theo kiểu chữ U) tại khu vực đặt biển.",
        "visual_cue": "Tròn nền trắng viền đỏ, mũi tên chữ U ngược màu đen có gạch chéo đỏ",
    },
    {
        "code": "P.127-50",
        "class_id": 5,
        "name_vi": "Tốc độ tối đa cho phép (50 km/h)",
        "name_en": "Maximum Speed Limit 50 km/h",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_ring",
        "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 50\u00a0km/h trên đoạn đường này.",
        "visual_cue": "Tròn nền trắng viền đỏ dày, chữ số 50 màu đen đậm ở trung tâm",
    },
    {
        "code": "P.127-60",
        "class_id": 6,
        "name_vi": "Tốc độ tối đa cho phép (60 km/h)",
        "name_en": "Maximum Speed Limit 60 km/h",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_ring",
        "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 60\u00a0km/h trên đoạn đường này.",
        "visual_cue": "Tròn nền trắng viền đỏ dày, chữ số 60 màu đen đậm ở trung tâm",
    },
    {
        "code": "P.130",
        "class_id": 7,
        "name_vi": "Cấm dừng xe và đỗ xe",
        "name_en": "No Stopping and Parking",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_blue",
        "action_vi": "Cấm các loại xe cơ giới dừng và đỗ ở phía đường có đặt biển.",
        "visual_cue": "Tròn nền xanh lam viền đỏ, hai vạch đỏ gạch chéo chữ X",
    },
    {
        "code": "P.131a",
        "class_id": 8,
        "name_vi": "Cấm đỗ xe",
        "name_en": "No Parking",
        "category": "prohibitory",
        "geometry": "circle",
        "dominant_color": "red_blue",
        "action_vi": "Cấm các loại xe cơ giới đỗ ở phía đường có đặt biển (cho phép dừng tạm thời).",
        "visual_cue": "Tròn nền xanh lam viền đỏ, một vạch chéo đỏ từ trái trên xuống phải dưới",
    },
    {
        "code": "W.201a",
        "class_id": 9,
        "name_vi": "Chỗ ngoặt nguy hiểm vòng bên trái",
        "name_en": "Dangerous Left Curve",
        "category": "warning",
        "geometry": "triangle",
        "dominant_color": "yellow_red",
        "action_vi": "Giảm tốc độ, quan sát kỹ khúc cua gấp sang bên trái phía trước.",
        "visual_cue": "Tam giác đều nền vàng viền đỏ, nét gấp khúc đen hướng sang trái",
    },
    {
        "code": "W.205a",
        "class_id": 10,
        "name_vi": "Đường giao nhau cùng cấp",
        "name_en": "Crossroads Ahead",
        "category": "warning",
        "geometry": "triangle",
        "dominant_color": "yellow_red",
        "action_vi": "Chú ý quan sát và nhường đường đúng quy tắc tại nút giao đồng mức.",
        "visual_cue": "Tam giác đều nền vàng viền đỏ, dấu cộng chữ thập đen ở tâm",
    },
    {
        "code": "W.224",
        "class_id": 11,
        "name_vi": "Đường người đi bộ cắt ngang",
        "name_en": "Pedestrian Crossing Ahead",
        "category": "warning",
        "geometry": "triangle",
        "dominant_color": "yellow_red",
        "action_vi": "Giảm tốc độ, nhường đường cho người đi bộ trên phần vạch kẻ sang đường.",
        "visual_cue": "Tam giác đều nền vàng viền đỏ, hình người bước qua vạch sọc đen",
    },
    {
        "code": "W.225",
        "class_id": 12,
        "name_vi": "Trẻ em / Khu vực trường học",
        "name_en": "Children / School Zone",
        "category": "warning",
        "geometry": "triangle",
        "dominant_color": "yellow_red",
        "action_vi": "Đi chậm và đặc biệt thận trọng qua đoạn đường gần trường học, công viên.",
        "visual_cue": "Tam giác đều nền vàng viền đỏ, hình hai trẻ em chạy sang đường",
    },
    {
        "code": "R.301d",
        "class_id": 13,
        "name_vi": "Các xe chỉ được rẽ phải",
        "name_en": "Turn Right Only",
        "category": "mandatory",
        "geometry": "circle",
        "dominant_color": "blue",
        "action_vi": "Các phương tiện bắt buộc phải rẽ phải (không được đi thẳng hay rẽ trái).",
        "visual_cue": "Tròn nền xanh lam đặc, mũi tên trắng rẽ sang phải",
    },
    {
        "code": "R.301e",
        "class_id": 14,
        "name_vi": "Các xe chỉ được rẽ trái",
        "name_en": "Turn Left Only",
        "category": "mandatory",
        "geometry": "circle",
        "dominant_color": "blue",
        "action_vi": "Các phương tiện bắt buộc phải rẽ trái tại khu vực đặt biển.",
        "visual_cue": "Tròn nền xanh lam đặc, mũi tên trắng rẽ sang trái",
    },
    {
        "code": "R.303",
        "class_id": 15,
        "name_vi": "Nơi giao nhau chạy theo vòng xuyến",
        "name_en": "Roundabout Mandatory",
        "category": "mandatory",
        "geometry": "circle",
        "dominant_color": "blue",
        "action_vi": "Các loại xe phải chạy vòng theo đảo an toàn ở nơi đường giao nhau.",
        "visual_cue": "Tròn nền xanh lam đặc, ba mũi tên trắng cong tạo thành vòng tròn",
    },
    {
        "code": "I.423a",
        "class_id": 16,
        "name_vi": "Vị trí người đi bộ sang ngang",
        "name_en": "Pedestrian Crossing",
        "category": "informatory",
        "geometry": "square",
        "dominant_color": "blue",
        "action_vi": "Chỉ dẫn vị trí dành cho người đi bộ sang ngang, lái xe cần giảm tốc nhường đường.",
        "visual_cue": "Hình vuông nền xanh lam, tam giác trắng ở giữa chứa hình người qua vạch kẻ",
    },
    {
        "code": "I.408",
        "class_id": 17,
        "name_vi": "Chỗ đỗ xe (Parking)",
        "name_en": "Parking Area",
        "category": "informatory",
        "geometry": "square",
        "dominant_color": "blue",
        "action_vi": "Chỉ dẫn khu vực được phép đỗ các loại phương tiện giao thông.",
        "visual_cue": "Hình vuông nền xanh lam viền trắng, chữ cái P lớn màu trắng ở giữa",
    },
]

SIGN_BY_CODE: dict[str, dict[str, Any]] = {item["code"]: item for item in TRAFFIC_SIGNS}


def _norm(text: str) -> str:
    """Normalize Vietnamese/English labels for exact, collision-free lookup."""
    s = unicodedata.normalize("NFC", text or "").strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s


# ---------------------------------------------------------------------------
# Complete QCVN 41:2019 template library (257 codes).  This is the single
# source of truth for the second-stage 344-class classifier (QCVN257 family
# + background) and for every raw QCVN code it emits (P.104, I.408, W.246c, …).
# ---------------------------------------------------------------------------
_QCVN_INDEX_PATH = Path(__file__).resolve().parents[1] / "assets" / "qcvn" / "index.json"


def _load_qcvn_index() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_QCVN_INDEX_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


QCVN_INDEX: dict[str, dict[str, Any]] = _load_qcvn_index()

# Codes that exist in QCVN 41:2019 but are not part of the 257-template
# library.  They are used by the 82-class detector labels, so metadata is
# supplied here instead of leaving the class unresolved.
_SUPPLEMENTAL_QCVN_META: dict[str, dict[str, Any]] = {
    "W.239a": {"name": "Chiều cao tĩnh không thực tế", "category": "warning", "geometry": "triangle"},
    "W.239b": {"name": "Chiều cao tĩnh không thực tế", "category": "warning", "geometry": "triangle"},
    "I.426": {"name": "Bệnh viện", "category": "informatory", "geometry": "square"},
    "I.434a": {"name": "Bến xe buýt", "category": "informatory", "geometry": "square"},
    "R.301i": {"name": "Hướng đi phải theo", "category": "mandatory", "geometry": "circle"},
    "P.123c": {"name": "Cấm rẽ trái và phải", "category": "prohibitory", "geometry": "circle"},
}

_DEFAULT_CATEGORY_ACTION: dict[str, str] = {
    "prohibitory": "Biển báo cấm: không được thực hiện hành vi ghi trên biển.",
    "warning": "Biển cảnh báo: giảm tốc độ, quan sát và phòng ngừa nguy hiểm phía trước.",
    "mandatory": "Biển hiệu lệnh: bắt buộc thực hiện theo chỉ dẫn của biển.",
    "informatory": "Biển chỉ dẫn: cung cấp thông tin định hướng, vị trí hoặc tiện ích trên tuyến.",
}


def _qcvn_geometry(code: str, category: str) -> str:
    if code in ("P.122", "R.122"):
        return "octagon"
    if category == "warning":
        return "triangle"
    if category in ("prohibitory", "mandatory"):
        return "circle"
    return "square"


def _qcvn_record(code: str, meta: dict[str, Any]) -> dict[str, Any]:
    category = str(meta.get("category") or "informatory")
    if category == "auxiliary":
        # The UI only knows the four main groups.  Auxiliary plates are shown
        # as informational metadata instead of raising a KeyError later.
        category = "informatory"
    if category not in _DEFAULT_CATEGORY_ACTION:
        category = "informatory"
    name_vi = str(meta.get("name") or code)
    record = {
        "code": code,
        "template_code": str(meta.get("template_code") or code),
        "name_vi": name_vi,
        "name_en": f"QCVN {code}",
        "category": category,
        "geometry": str(meta.get("geometry") or _qcvn_geometry(code, category)),
        "action_vi": _DEFAULT_CATEGORY_ACTION[category],
        "visual_cue": SIGN_CATEGORIES[category]["shape_vi"],
    }
    value = VALUE_CLASSES.get(code)
    if value:
        record["base_code"] = value["base_code"]
        record["value_text"] = value["value_text"]
        record["name_en"] = value.get("name_en", record["name_en"])
        record["action_vi"] = value.get("action_vi", record["action_vi"])
        record["visual_cue"] = value.get("visual_cue", record["visual_cue"])
    if code == "R.411":
        record["name_en"] = "Lane Direction"
        record["visual_cue"] = "Hình vuông nền xanh, mũi tên trắng chỉ hướng đi trên từng làn"
    return record


# Exact 1-to-1 QCVN 41:2019 catalog for all 52 classes in maitam/vietnamese-traffic-signs v8 (best.pt).
# Each entry maps the exact dataset label -> accurate QCVN code, category, guidance, and optional template_code.
_DATASET_52_DEFINITIONS: list[dict[str, Any]] = [
    {"label": "Đường người đi bộ cắt ngang", "code": "W.224", "template_code": "W.224", "category": "warning", "geometry": "triangle", "name_en": "Pedestrian Crossing Ahead", "action_vi": "Giảm tốc độ, nhường đường cho người đi bộ trên phần vạch kẻ sang đường."},
    {"label": "Đường giao nhau (ngã ba bên phải)", "code": "W.207b", "category": "warning", "geometry": "triangle", "name_en": "Side Road Right Ahead", "action_vi": "Chú ý quan sát phương tiện từ nhánh đường không ưu tiên bên phải nhập vào."},
    {"label": "Cấm đi ngược chiều", "code": "P.102", "template_code": "P.102", "category": "prohibitory", "geometry": "circle", "name_en": "No Entry", "action_vi": "Cấm tất cả các loại xe đi vào theo chiều đặt biển (trừ xe ưu tiên theo luật định)."},
    {"label": "Phải đi vòng sang bên phải", "code": "R.302a", "category": "mandatory", "geometry": "circle", "name_en": "Keep Right", "action_vi": "Các loại xe phải đi vòng sang phía bên phải chướng ngại vật hoặc đảo an toàn."},
    {"label": "Giao nhau với đường đồng cấp", "code": "W.205a", "template_code": "W.205a", "category": "warning", "geometry": "triangle", "name_en": "Crossroads Ahead", "action_vi": "Chú ý quan sát và nhường đường đúng quy tắc tại nút giao đồng mức."},
    {"label": "Giao nhau với đường không ưu tiên", "code": "W.207a", "category": "warning", "geometry": "triangle", "name_en": "Intersection with Minor Road", "action_vi": "Xe đang đi trên đường ưu tiên, chú ý phương tiện từ đường nhánh hai bên."},
    {"label": "Chỗ ngoặt nguy hiểm vòng bên trái", "code": "W.201a", "template_code": "W.201a", "category": "warning", "geometry": "triangle", "name_en": "Dangerous Left Curve", "action_vi": "Giảm tốc độ, quan sát kỹ khúc cua gấp sang bên trái phía trước."},
    {"label": "Cấm rẽ trái", "code": "P.123a", "template_code": "P.123a", "category": "prohibitory", "geometry": "circle", "name_en": "No Left Turn", "action_vi": "Cấm các loại xe rẽ sang phía trái tại nơi đường giao nhau."},
    {"label": "Bến xe buýt", "code": "I.434a", "category": "informatory", "geometry": "square", "name_en": "Bus Stop", "action_vi": "Chỉ dẫn điểm dừng đỗ xe buýt đón trả khách; chú ý xe buýt ra vào làn."},
    {"label": "Nơi giao nhau chạy theo vòng xuyến", "code": "R.303", "template_code": "R.303", "category": "mandatory", "geometry": "circle", "name_en": "Roundabout Mandatory", "action_vi": "Các loại xe phải chạy vòng theo đảo an toàn tại nơi đường giao nhau."},
    {"label": "Cấm dừng và đỗ xe", "code": "P.130", "template_code": "P.130", "category": "prohibitory", "geometry": "circle", "name_en": "No Stopping and Parking", "action_vi": "Cấm các loại xe cơ giới dừng và đỗ ở phía đường có đặt biển."},
    {"label": "Chỗ quay xe", "code": "I.409", "category": "informatory", "geometry": "square", "name_en": "U-Turn Area", "action_vi": "Chỉ dẫn vị trí được phép quay đầu xe theo kiểu chữ U."},
    {"label": "Biển gộp làn đường theo phương tiện", "code": "R.415", "category": "informatory", "geometry": "square", "name_en": "Combined Vehicle Lane Sign", "action_vi": "Đi đúng làn đường quy định cho từng loại phương tiện trên phần đường xe chạy."},
    {"label": "Đi chậm", "code": "W.245a", "category": "warning", "geometry": "triangle", "name_en": "Slow Down", "action_vi": "Giảm tốc độ, chú ý quan sát đảm bảo an toàn khi qua khu vực cảnh báo."},
    {"label": "Cấm xe tải", "code": "P.106a", "category": "prohibitory", "geometry": "circle", "name_en": "No Trucks", "action_vi": "Cấm các loại xe ô tô tải đi qua (trừ các xe ưu tiên theo quy định)."},
    {"label": "Đường bị thu hẹp về phía phải", "code": "W.203c", "category": "warning", "geometry": "triangle", "name_en": "Road Narrows on Right", "action_vi": "Đoạn đường phía trước thu hẹp về bên phải; giảm tốc độ và giữ khoảng cách an toàn."},
    {"label": "Giới hạn chiều cao", "code": "P.117", "category": "prohibitory", "geometry": "circle", "name_en": "Height Limit", "action_vi": "Cấm các xe có chiều cao toàn bộ (kể cả hàng hóa) vượt quá trị số ghi trên biển."},
    {"label": "Cấm quay đầu", "code": "P.124a", "template_code": "P.124a", "category": "prohibitory", "geometry": "circle", "name_en": "No U-Turn", "action_vi": "Cấm các loại xe quay đầu (theo kiểu chữ U) tại khu vực đặt biển."},
    {"label": "Cấm ô tô khách và ô tô tải", "code": "P.107", "category": "prohibitory", "geometry": "circle", "name_en": "No Buses and Trucks", "action_vi": "Cấm xe ô tô chở khách và các loại xe ô tô tải lưu thông qua đoạn đường này."},
    {"label": "Cấm rẽ phải và quay đầu", "code": "P.124d", "category": "prohibitory", "geometry": "circle", "name_en": "No Right Turn and No U-Turn", "action_vi": "Cấm các loại xe vừa rẽ phải vừa quay đầu xe tại nút giao."},
    {"label": "Cấm ô tô", "code": "P.103a", "category": "prohibitory", "geometry": "circle", "name_en": "No Cars", "action_vi": "Cấm tất cả các loại xe cơ giới kể cả mô tô 3 bánh có thùng đi qua."},
    {"label": "Đường bị thu hẹp về phía trái", "code": "W.203b", "category": "warning", "geometry": "triangle", "name_en": "Road Narrows on Left", "action_vi": "Đoạn đường phía trước thu hẹp về bên trái; giảm tốc độ, chú ý tránh xe ngược chiều."},
    {"label": "Gồ giảm tốc phía trước", "code": "W.221b", "category": "warning", "geometry": "triangle", "name_en": "Speed Bump Ahead", "action_vi": "Cảnh báo có gồ giảm tốc phía trước; giảm tốc độ để đảm bảo an toàn."},
    {"label": "Cấm xe hai và ba bánh", "code": "P.104", "category": "prohibitory", "geometry": "circle", "name_en": "No Motorcycles", "action_vi": "Cấm tất cả các loại xe mô tô hai bánh và ba bánh lưu thông qua đoạn đường này."},
    {"label": "Kiểm tra", "code": "P.129", "category": "prohibitory", "geometry": "circle", "name_en": "Checkpoint / Inspection", "action_vi": "Báo nơi đặt trạm kiểm tra; các phương tiện phải dừng lại làm thủ tục kiểm tra."},
    {"label": "Chỉ dành cho xe máy*", "code": "R.412d", "category": "mandatory", "geometry": "square", "name_en": "Motorcycles Lane Only", "action_vi": "Làn đường dành riêng cho xe mô tô và xe gắn máy; các xe khác không đi vào."},
    {"label": "Chướng ngoại vật phía trước", "code": "W.246c", "category": "warning", "geometry": "triangle", "name_en": "Obstacle Ahead", "action_vi": "Cảnh báo có chướng ngại vật phía trước; giảm tốc độ và chủ động vòng tránh."},
    {"label": "Trẻ em", "code": "W.225", "template_code": "W.225", "category": "warning", "geometry": "triangle", "name_en": "Children / School Zone", "action_vi": "Đi chậm và đặc biệt thận trọng qua đoạn đường gần trường học, khu vui chơi."},
    {"label": "Xe tải và xe công*", "code": "R.412b", "category": "mandatory", "geometry": "square", "name_en": "Trucks and Container Lane", "action_vi": "Làn đường quy định cho xe tải và xe container lưu thông."},
    {"label": "Cấm mô tô và xe máy", "code": "P.111a", "category": "prohibitory", "geometry": "circle", "name_en": "No Mopeds and Motorcycles", "action_vi": "Cấm xe gắn máy và mô tô đi qua đoạn đường đặt biển."},
    {"label": "Chỉ dành cho xe tải*", "code": "R.412f", "category": "mandatory", "geometry": "square", "name_en": "Trucks Lane Only", "action_vi": "Làn đường dành riêng cho xe ô tô tải; các phương tiện khác không đi vào."},
    {"label": "Đường có camera giám sát", "code": "CLS-11", "category": "informatory", "geometry": "square", "name_en": "Traffic Camera Surveillance", "action_vi": "Tuyến đường có hệ thống camera giám sát giao thông và phạt nguội tự động."},
    {"label": "Cấm rẽ phải", "code": "P.123b", "template_code": "P.123b", "category": "prohibitory", "geometry": "circle", "name_en": "No Right Turn", "action_vi": "Cấm các loại xe rẽ sang phía phải tại nơi đường giao nhau."},
    {"label": "Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải", "code": "W.202b", "category": "warning", "geometry": "triangle", "name_en": "Double Dangerous Curve (First Right)", "action_vi": "Đoạn đường có nhiều khúc cua gấp liên tiếp, khúc đầu vòng sang phải; giảm tốc độ."},
    {"label": "Cấm xe sơ-mi rơ-moóc", "code": "P.106c", "category": "prohibitory", "geometry": "circle", "name_en": "No Semi-Trailers", "action_vi": "Cấm xe ô tô đầu kéo kéo sơ-mi rơ-moóc lưu thông qua đoạn đường này."},
    {"label": "Cấm rẽ trái và phải", "code": "P.137", "category": "prohibitory", "geometry": "circle", "name_en": "No Left or Right Turn", "action_vi": "Cấm các loại xe rẽ trái và rẽ phải tại nút giao (chỉ được đi thẳng nếu không có biển khác)."},
    {"label": "Cấm đi thẳng và rẽ phải", "code": "P.139", "category": "prohibitory", "geometry": "circle", "name_en": "No Straight Ahead or Right Turn", "action_vi": "Cấm các loại xe đi thẳng và rẽ phải tại vị trí đặt biển."},
    {"label": "Đường giao nhau (ngã ba bên trái)", "code": "W.207c", "category": "warning", "geometry": "triangle", "name_en": "Side Road Left Ahead", "action_vi": "Chú ý quan sát phương tiện từ nhánh đường không ưu tiên bên trái nhập vào."},
    {"label": "Giới hạn tốc độ (50km/h)", "code": "P.127-50", "template_code": "P.127-50", "category": "prohibitory", "geometry": "circle", "name_en": "Maximum Speed Limit 50 km/h", "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 50\u00a0km/h trên đoạn đường này."},
    {"label": "Giới hạn tốc độ (60km/h)", "code": "P.127-60", "template_code": "P.127-60", "category": "prohibitory", "geometry": "circle", "name_en": "Maximum Speed Limit 60 km/h", "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 60\u00a0km/h trên đoạn đường này."},
    {"label": "Giới hạn tốc độ (80km/h)", "code": "P.127-80", "category": "prohibitory", "geometry": "circle", "name_en": "Maximum Speed Limit 80 km/h", "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 80\u00a0km/h trên đoạn đường này."},
    {"label": "Giới hạn tốc độ (40km/h)", "code": "P.127-40", "category": "prohibitory", "geometry": "circle", "name_en": "Maximum Speed Limit 40 km/h", "action_vi": "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 40\u00a0km/h trên đoạn đường này."},
    {"label": "Các xe chỉ được rẽ trái", "code": "R.301e", "template_code": "R.301e", "category": "mandatory", "geometry": "circle", "name_en": "Turn Left Only", "action_vi": "Các phương tiện bắt buộc phải rẽ trái tại khu vực đặt biển."},
    {"label": "Chiều cao tĩnh không thực tế", "code": "W.239b", "category": "warning", "geometry": "triangle", "name_en": "Actual Vertical Clearance", "action_vi": "Cảnh báo chiều cao tĩnh không thực tế của cầu/hầm chui phía trước."},
    {"label": "Nguy hiểm khác", "code": "W.244", "category": "warning", "geometry": "triangle", "name_en": "Other Danger Ahead", "action_vi": "Cảnh báo đoạn đường có nguy hiểm đặc biệt phía trước; giảm tốc độ, chú ý quan sát."},
    {"label": "Đường một chiều", "code": "I.407a", "category": "informatory", "geometry": "square", "name_en": "One-Way Road", "action_vi": "Chỉ dẫn đoạn đường chỉ cho phép các phương tiện đi theo một chiều mũi tên."},
    {"label": "Cấm đỗ xe", "code": "P.131a", "template_code": "P.131a", "category": "prohibitory", "geometry": "circle", "name_en": "No Parking", "action_vi": "Cấm các loại xe cơ giới đỗ ở phía đường có đặt biển (cho phép dừng tạm thời)."},
    {"label": "Cấm ô tô quay đầu xe (được rẽ trái)", "code": "P.124b", "category": "prohibitory", "geometry": "circle", "name_en": "No U-Turn for Cars (Left Turn Allowed)", "action_vi": "Cấm xe ô tô quay đầu kiểu chữ U nhưng vẫn được phép rẽ trái."},
    {"label": "Giao nhau với đường sắt có rào chắn", "code": "W.210", "category": "warning", "geometry": "triangle", "name_en": "Railway Crossing with Barrier", "action_vi": "Giảm tốc độ, quan sát tín hiệu và dừng lại khi có rào chắn đường sắt phía trước."},
    {"label": "Cấm rẽ trái và quay đầu xe", "code": "P.124c", "category": "prohibitory", "geometry": "circle", "name_en": "No Left Turn and No U-Turn", "action_vi": "Cấm các loại xe rẽ trái và cấm quay đầu xe tại nơi đường giao nhau."},
    {"label": "Chỗ ngoặt nguy hiểm vòng bên phải", "code": "W.201b", "category": "warning", "geometry": "triangle", "name_en": "Dangerous Right Curve", "action_vi": "Giảm tốc độ, quan sát kỹ khúc cua gấp sang bên phải phía trước."},
    {"label": "Chú ý chướng ngại vật – vòng tránh sang bên phải", "code": "W.246a", "category": "warning", "geometry": "triangle", "name_en": "Obstacle — Keep Right", "action_vi": "Cảnh báo chướng ngại vật phía trước, các xe cần vòng tránh sang phía bên phải."},
]

YOLO_LABEL_LOOKUP: dict[str, dict[str, Any]] = {}
for _entry in _DATASET_52_DEFINITIONS:
    _record = {
        "code": _entry["code"],
        "template_code": _entry.get("template_code"),
        "name_vi": _entry["label"],
        "name_en": _entry["name_en"],
        "category": _entry["category"],
        "geometry": _entry["geometry"],
        "action_vi": _entry["action_vi"],
        "visual_cue": SIGN_CATEGORIES[_entry["category"]]["shape_vi"],
    }
    YOLO_LABEL_LOOKUP[_norm(_entry["label"])] = _record
    # Also register cleaned alias without trailing asterisk
    if _entry["label"].endswith("*"):
        YOLO_LABEL_LOOKUP[_norm(_entry["label"].rstrip("*"))] = _record

# Complete mapping of the remaining 82-class detector labels (best.pt).
# `setdefault` keeps the curated 52-class definitions above authoritative.
_BEST82_EXTRA_ROWS: list[tuple[str, str, str, str, str]] = [
    ("Đi về bên phải", "R.302a", "mandatory", "circle", "Keep Right"),
    ("Giới hạn tốc độ 40km/h", "P.127-40", "prohibitory", "circle", "Speed Limit 40"),
    ("Cấm xe tải và buýt", "P.107", "prohibitory", "circle", "No Buses and Trucks"),
    ("Cảnh báo giới hạn chiều cao", "W.239b", "warning", "triangle", "Height Restriction Ahead"),
    ("Cảnh báo nguy hiểm", "W.233", "warning", "triangle", "Other Danger Ahead"),
    ("Giảm tốc độ", "W.245a", "warning", "triangle", "Slow Down"),
    ("Nhiều chỗ ngoặc liên tiếp", "W.202b", "warning", "triangle", "Series of Curves"),
    ("Cảnh báo chướng ngại vật phía trước", "W.246a", "warning", "triangle", "Obstacle Ahead"),
    ("Giới hạn tốc độ 60km/h", "P.127-60", "prohibitory", "circle", "Speed Limit 60"),
    ("Cấm mô tô xe máy", "P.104", "prohibitory", "circle", "No Motorcycles"),
    ("Biển phân làn", "R.415a", "mandatory", "square", "Lane Assignment"),
    ("Biển Cấm Hạn chế chiều cao", "P.117", "prohibitory", "circle", "Height Limit"),
    ("Cấm còi", "P.128", "prohibitory", "circle", "No Honking"),
    ("Cấm quay đầu và rẽ trái", "P.124c", "prohibitory", "circle", "No U-Turn and Left Turn"),
    ("Cấm quay đầu và rẽ phải", "P.124d", "prohibitory", "circle", "No U-Turn and Right Turn"),
    ("Giao nhau với đèn giao thông", "W.209", "warning", "triangle", "Traffic Signals Ahead"),
    ("Cấm dừng, đỗ xe", "P.130", "prohibitory", "circle", "No Stopping and Parking"),
    ("Cua gấp trái", "W.201a", "warning", "triangle", "Dangerous Left Curve"),
    ("Cua gấp phải", "W.201b", "warning", "triangle", "Dangerous Right Curve"),
    ("Giao nhau cùng cấp", "W.205a", "warning", "triangle", "Crossroads Ahead"),
    ("Cấm xe máy rẻ phải", "P.123b", "prohibitory", "circle", "No Motorcycle Right Turn"),
    ("Giao nhau với đường ưu tiên", "W.208", "warning", "triangle", "Priority Road Junction"),
    ("Đường dành cho người đi bộ", "R.305", "mandatory", "circle", "Pedestrian Path"),
    ("Đường hẹp bên trái", "W.203b", "warning", "triangle", "Road Narrows on Left"),
    ("Đường hẹp bên phải", "W.203c", "warning", "triangle", "Road Narrows on Right"),
    ("Đường hẹp hai bên", "W.203a", "warning", "triangle", "Road Narrows Both Sides"),
    ("Đoạn đường có gờ giảm tốc", "W.221b", "warning", "triangle", "Speed Bump Ahead"),
    ("Giới hạn tốc độ 50km/h", "P.127-50", "prohibitory", "circle", "Speed Limit 50"),
    ("Giới hạn tốc độ 70km/h", "P.127-70", "prohibitory", "circle", "Speed Limit 70"),
    ("Giới hạn tốc độ 80km/h", "P.127-80", "prohibitory", "circle", "Speed Limit 80"),
    ("Cấm ô tô quay đầu", "P.124b", "prohibitory", "circle", "No Car U-Turn"),
    ("Cấm xe buýt", "P.107a", "prohibitory", "circle", "No Buses"),
    ("Cấm vượt", "P.125", "prohibitory", "circle", "No Overtaking"),
    ("Cảnh báo Khu vực có trẻ em", "W.225", "warning", "triangle", "Children Ahead"),
    ("Cảnh báo Người đi bộ cắt ngang", "W.224", "warning", "triangle", "Pedestrian Crossing Ahead"),
    ("Hết tất cả các lệnh cấm", "DP.135", "prohibitory", "circle", "End of All Prohibitions"),
    ("Đi về bên trái", "R.302b", "mandatory", "circle", "Keep Left"),
    ("Công trường đang thi công", "W.227", "warning", "triangle", "Roadworks Ahead"),
    ("Rẽ trái", "R.301e", "mandatory", "circle", "Turn Left Only"),
    ("Rẽ phải", "R.301d", "mandatory", "circle", "Turn Right Only"),
    ("Đèn xanh", "W.209", "warning", "triangle", "Green Traffic Light"),
    ("Đèn đỏ", "W.209", "warning", "triangle", "Red Traffic Light"),
    ("Đi theo vòng xuyến", "R.303", "mandatory", "circle", "Roundabout"),
    ("Giới hạn tốc độ 10km/h", "P.127-10", "prohibitory", "circle", "Speed Limit 10"),
    ("Giới hạn tốc độ 100km/h", "P.127-100", "prohibitory", "circle", "Speed Limit 100"),
    ("Giới hạn tốc độ 110km/h", "P.127-110", "prohibitory", "circle", "Speed Limit 110"),
    ("Giới hạn tốc độ 120km/h", "P.127-120", "prohibitory", "circle", "Speed Limit 120"),
    ("Giới hạn tốc độ 20km/h", "P.127-20", "prohibitory", "circle", "Speed Limit 20"),
    ("Giới hạn tốc độ 30km/h", "P.127-30", "prohibitory", "circle", "Speed Limit 30"),
    ("Giới hạn tốc độ 90km/h", "P.127-90", "prohibitory", "circle", "Speed Limit 90"),
    ("Nơi quay đầu xe", "I.409", "informatory", "square", "U-Turn Area"),
    ("Cấm đỗ xe vào ngày lẽ", "P.131b", "prohibitory", "circle", "No Parking on Odd Days"),
    ("Cấm đỗ xe vào ngày chẵn", "P.131c", "prohibitory", "circle", "No Parking on Even Days"),
    ("Chỗ đỗ xe", "I.408", "informatory", "square", "Parking Area"),
    ("Bệnh Viện", "I.426", "informatory", "square", "Hospital"),
    ("Cấm ô tô quay đầu và rẽ trái", "P.124e", "prohibitory", "circle", "No Car U-Turn and Left Turn"),
    ("Đoạn đường hay xảy ra tai nạn", "W.244", "warning", "triangle", "Accident Prone Section"),
    ("Đường đôi", "W.235", "warning", "triangle", "Dual Carriageway"),
    ("Cấm ô tô rẻ trái", "P.103c", "prohibitory", "circle", "No Car Left Turn"),
    ("lên dốc nguy hiểm", "W.220", "warning", "triangle", "Steep Hill Upwards"),
    ("Cầu hẹp", "W.212", "warning", "triangle", "Narrow Bridge"),
    ("đường không bằng phẳng", "W.221a", "warning", "triangle", "Uneven Road"),
    ("hết giới hạn tốc độ 50km/h", "DP.134", "prohibitory", "circle", "End Speed Limit 50"),
    ("Khu dân cư", "R.420", "mandatory", "square", "Built-up Area"),
    ("Khu ít dân cư", "R.421", "mandatory", "square", "End Built-up Area"),
    ("Đường trơn", "W.222a", "warning", "triangle", "Slippery Road"),
]

for _label, _code, _category, _geometry, _name_en in _BEST82_EXTRA_ROWS:
    _key = _norm(_label)
    if _key in YOLO_LABEL_LOOKUP:
        continue
    YOLO_LABEL_LOOKUP[_key] = {
        "code": _code,
        "template_code": _code,
        "name_vi": _label,
        "name_en": _name_en,
        "category": _category,
        "geometry": _geometry,
        "action_vi": _DEFAULT_CATEGORY_ACTION[_category],
        "visual_cue": SIGN_CATEGORIES[_category]["shape_vi"],
    }

# The 82-class Kaggle dataset contains real traffic-light heads ("Đèn xanh",
# "Đèn đỏ"), not QCVN warning signs.  Keep the labels resolvable (the mapping
# coverage test needs all 82 classes) but mark them so the detector silently
# drops their boxes instead of drawing W.209 around street lights.
for _non_sign_label, _non_sign_code in (("Đèn xanh", "CLS-54"), ("Đèn đỏ", "CLS-55")):
    _non_sign_rec = YOLO_LABEL_LOOKUP.get(_norm(_non_sign_label))
    if _non_sign_rec is not None:
        # Keep the raw label resolvable for the 82-class coverage check, but
        # never point it at W.209 / the W.209 warning-sign template: IDs 54/55
        # are real traffic-light heads, not QCVN W.209 ("Giao nhau với đèn
        # giao thông", ID 22).  The distinct CLS-54/CLS-55 code plus the
        # non_sign flag keeps them separate even in metadata-only consumers.
        _non_sign_rec["non_sign"] = True
        _non_sign_rec["code"] = _non_sign_code
        _non_sign_rec["template_code"] = ""
        _non_sign_rec["category"] = "informatory"
        _non_sign_rec["geometry"] = "square"
        # Allow text lookup by the distinct non-sign code without changing the
        # 82-class label lookup used by the detector.
        YOLO_LABEL_LOOKUP[_norm(_non_sign_code)] = _non_sign_rec

# Explicit speed-limit catalog: every P.127-XX value used by the 82-class
# detector and the 344-class classifier must resolve by code and by the common
# Vietnamese label variants ("Giới hạn tốc độ 100km/h", "... (100km/h)", ...).
SPEED_LIMIT_VALUES: tuple[int, ...] = (
    10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 110, 120,
)
SPEED_LIMIT_CODES: frozenset[str] = frozenset(f"P.127-{v}" for v in SPEED_LIMIT_VALUES)
for _value in SPEED_LIMIT_VALUES:
    _speed_code = f"P.127-{_value}"
    _speed_rec = {
        "code": _speed_code,
        "template_code": _speed_code,
        "name_vi": f"Tốc độ tối đa cho phép ({_value} km/h)",
        "name_en": f"Maximum Speed Limit {_value} km/h",
        "category": "prohibitory",
        "geometry": "circle",
        "action_vi": (
            f"Cấm các xe cơ giới chạy vượt quá tốc độ tối đa {_value}\u00a0km/h "
            "trên đoạn đường này."
        ),
        "visual_cue": "Tròn nền trắng viền đỏ dày, chữ số tốc độ màu đen ở trung tâm",
    }
    for _alias in (
        _speed_code,
        f"Giới hạn tốc độ {_value}km/h",
        f"Giới hạn tốc độ {_value} km/h",
        f"Giới hạn tốc độ ({_value}km/h)",
        f"Giới hạn tốc độ ({_value} km/h)",
    ):
        YOLO_LABEL_LOOKUP.setdefault(_norm(_alias), _speed_rec)

# Also index exact QCVN codes & exact Vietnamese/English names from the 18-sign catalog
for _sign in TRAFFIC_SIGNS:
    _rec = {
        "code": _sign["code"],
        "template_code": _sign["code"],
        "name_vi": _sign["name_vi"],
        "name_en": _sign["name_en"],
        "category": _sign["category"],
        "geometry": _sign["geometry"],
        "action_vi": _sign["action_vi"],
        "visual_cue": _sign["visual_cue"],
    }
    YOLO_LABEL_LOOKUP.setdefault(_norm(_sign["code"]), _rec)
    YOLO_LABEL_LOOKUP.setdefault(_norm(_sign["name_vi"]), _rec)
    YOLO_LABEL_LOOKUP.setdefault(_norm(_sign["name_en"]), _rec)

# Index every code in the 257-template QCVN library.  The second-stage
# classifier returns raw codes (P.104, I.408, W.246c, …) so this lookup is what
# guarantees that no prediction falls back to a synthetic CLS-xx label.
for _code, _meta in QCVN_INDEX.items():
    _rec = _qcvn_record(str(_code), _meta)
    YOLO_LABEL_LOOKUP.setdefault(_norm(str(_code)), _rec)
    _name = str(_meta.get("name") or "")
    if _name:
        YOLO_LABEL_LOOKUP.setdefault(_norm(_name), _rec)

# Discrete value classes (P.127-20, P.115-10t, P.117-3.3m, R.306-60, …).
# Existing P.127-XX codes come from QCVN_INDEX; the rest are supplemental.
for _code, _meta in VALUE_CLASSES.items():
    _existing = YOLO_LABEL_LOOKUP.get(_norm(_code))
    if _existing is not None:
        _existing["base_code"] = _meta["base_code"]
        _existing["value_text"] = _meta["value_text"]
        continue
    _rec = _qcvn_record(_code, _meta)
    YOLO_LABEL_LOOKUP[_norm(_code)] = _rec
    YOLO_LABEL_LOOKUP.setdefault(_norm(str(_meta.get("name") or _code)), _rec)

for _code, _meta in _SUPPLEMENTAL_QCVN_META.items():
    _rec = _qcvn_record(_code, _meta)
    YOLO_LABEL_LOOKUP.setdefault(_norm(_code), _rec)
    YOLO_LABEL_LOOKUP.setdefault(_norm(str(_meta["name"])), _rec)

# A detector label with no equivalent in the local reference library must
# never show the unrelated I.448 escape-lane pictogram.
_camera = YOLO_LABEL_LOOKUP[_norm("Đường có camera giám sát")]
_camera.update(template_code="", unconfirmed_mapping=True)
YOLO_LABEL_LOOKUP[_norm("CLS-11")] = _camera

# Fix 04/06: two different detector IDs must not be collapsed into one QCVN
# code/template/verified state merely because the legacy catalog mapped them
# together.  ID 13 ("Cấm mô tô xe máy") keeps P.104 and ID 18 ("Cấm rẽ phải")
# keeps P.123b.  The semantically different classes ID 37 (motorbike + three-
# wheeler) and ID 31 (motorbike + right-turn arrow) have no user-approved QCVN
# code yet, so they keep their original model names with their own unresolved
# CLS-37 / CLS-31 codes: template_code="", unconfirmed_mapping=True and
# verified=False.  The detector class order (82 IDs) is unchanged.
for _label, _cls_code, _category, _name_en, _action_vi, _legacy_cls_codes in (
    (
        "Cấm xe hai và ba bánh", "CLS-37", "prohibitory",
        "No Two- and Three-Wheeled Vehicles (unconfirmed QCVN code)",
        "Nhãn mô hình ID 37 (hình mô tô và xe ba bánh); chưa có mã QCVN được duyệt, cần kiểm tra thủ công.",
        ("P.104",),
    ),
    (
        "Cấm xe máy rẻ phải", "CLS-31", "prohibitory",
        "No Motorcycle Right Turn (unconfirmed QCVN code)",
        "Nhãn mô hình ID 31 (hình mô tô kèm mũi tên rẽ phải); chưa có mã QCVN được duyệt, cần kiểm tra thủ công.",
        ("P.123b",),
    ),
):
    _rec = YOLO_LABEL_LOOKUP.get(_norm(_label))
    if _rec is not None:
        _rec.update(
            code=_cls_code,
            template_code="",
            unconfirmed_mapping=True,
            # Legacy classifier v7/v8 still predicts the old merged QCVN
            # code for tiny crops.  This metadata only lets that prediction
            # support review-only tiny rescue for the same detector ID; it
            # never changes the output code, template or verified state.
            classifier_legacy_codes=_legacy_cls_codes,
            name_vi=_label,
            name_en=_name_en,
            category=_category,
            geometry="circle",
            action_vi=_action_vi,
        )
        YOLO_LABEL_LOOKUP[_norm(_cls_code)] = _rec
for _direction, _sign_code in (("trái", "P.138"), ("phải", "P.139")):
    _name = f"Cấm đi thẳng và rẽ {_direction}"
    _record = YOLO_LABEL_LOOKUP[_norm(_sign_code)]
    _record.update(name_vi=_name, action_vi=_name + ".")
    YOLO_LABEL_LOOKUP[_norm(_name)] = _record

# Exact aliases for COCO stop sign (never triggers on "Cấm dừng và đỗ xe")
for _stop_alias in ("stop sign", "dừng lại", "dừng lại (stop)"):
    YOLO_LABEL_LOOKUP[_norm(_stop_alias)] = YOLO_LABEL_LOOKUP[_norm("P.122")]

# Fix 08: generic value families must not be presented as a verified concrete
# value or paired with a template that shows one specific number.
for _family_code in ("P.127", "P.115", "P.116", "P.117", "P.118", "P.119", "R.306"):
    _family_rec = YOLO_LABEL_LOOKUP.get(_norm(_family_code))
    if _family_rec is not None:
        _family_rec["requires_value"] = True
        _family_rec["value_family_only"] = True


def resolve_yolo_label(raw_label: str) -> dict[str, Any] | None:
    """
    Resolves a raw YOLO class label to its exact QCVN 41:2019 metadata.
    Uses exact normalized lookup only — never substring heuristics that cause cross-class mismapping.
    """
    key = _norm(raw_label)
    if key in YOLO_LABEL_LOOKUP:
        return YOLO_LABEL_LOOKUP[key]
    return None


DATASET_METADATA: dict[str, Any] = {
    "name": "Vietnamese Traffic Signs Dataset",
    "source": "Kaggle: maitam/vietnamese-traffic-signs (v8)",
    "source_url": "https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs",
    "total_images": 3216,
    "num_classes": 52,
    "format": "JPEG (.jpg) — Chỉ xử lý ảnh tĩnh",
    "color_space": "RGB (xử lý nội bộ BGR / CIE LAB / HSV trong OpenCV)",
    "resolutions": ["960 × 540 (phổ biến)", "1920 × 1080", "540 × 960"],
    "annotation_format": "YOLO (class_id x_center y_center width height — tọa độ chuẩn hóa [0, 1])",
    "preprocessing_config": {
        "img_size": "800 × 800 (khuyến nghị retrain; best.pt hiện tại 640 × 640, LongestMaxSize + PadIfNeeded viền RGB 114)",
        "bilateral": "d = 5, sigmaColor = 40, sigmaSpace = 40 (khử nhiễu bảo toàn biên biển báo)",
        "clahe": "clipLimit = 2.0, tileGridSize = (8, 8) trên kênh L của không gian CIE LAB",
        "val_ratio": 0.15,
        "augment_copies": 0,
        "random_seed": 42,
        "augmentations": [
            "Tắt tuyệt đối lật ngang/dọc (fliplr = 0.0, flipud = 0.0) để bảo toàn hướng mũi tên & chữ số",
            "Tắt Random Erasing (erasing = 0.0) để không xóa mất ký hiệu lõi biển báo nhỏ",
            "Xoay nhẹ ±8°, dịch chuyển 10%, tỷ lệ ±40%, biến đổi HSV nhẹ (h=0.01, s=0.3, v=0.3)",
            "Cosine LR Schedule (cos_lr = True) + tắt Mosaic 15 epoch cuối",
        ],
    },
    "evaluation_protocol": [
        {
            "stage": "Mô hình đề xuất — Ultralytics YOLOv8 + Tiền xử lý Bilateral-CLAHE + Agnostic NMS",
            "method": "Suy luận trực tiếp 82 lớp biển báo Việt Nam, ánh xạ chính xác 1-1 mã QCVN 41:2019, lọc chồng lấn đa lớp",
            "metrics_scope": "mAP@0.5, mAP@0.5:0.95, Precision, Recall (nạp từ backend/models/metrics.json) & độ trễ thực thi trên ảnh tĩnh",
            "status": "active",
        },
        {
            "stage": "Baseline 1 — Xử lý ảnh cổ điển (OpenCV HSV + Mẫu QCVN 41:2019)",
            "method": "Bilateral + LAB-CLAHE + Phân đoạn HSV + Hình thái học + Tương quan NCC chuẩn (đã siết ngưỡng chống báo giả)",
            "metrics_scope": "Đo trực tiếp PSNR, RMS Contrast, Entropy, độ phủ mặt nạ HSV và tỷ lệ nhận diện 12/12 cảnh mẫu QCVN",
            "status": "active",
        },
        {
            "stage": "Chế độ Hybrid — YOLO chính + Bổ sung OpenCV lọc chặt",
            "method": "Ưu tiên kết quả YOLO 82 lớp; chỉ bổ sung vùng chưa phủ khi khớp mẫu QCVN rất cao (chống báo giả nền đường)",
            "metrics_scope": "So sánh đối chứng trực tiếp giữa YOLO thuần, OpenCV cổ điển và Hybrid ngay trên từng ảnh tĩnh",
            "status": "active",
        },
    ],
}
