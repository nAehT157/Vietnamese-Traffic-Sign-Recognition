"""Registry các lớp con giá trị rời rạc cho classifier tầng 2.

Mỗi lớp con có:
  - code: tên lớp (trùng tên thư mục dataset, vd P.117-3.3m)
  - base_code: mã QCVN gốc (P.117)
  - value_text: chuỗi hiển thị chuẩn Việt Nam (3,3m / 20 km/h / 10t)
  - file: PNG template trong backend/app/assets/qcvn_values/
"""

from __future__ import annotations

from typing import Any

SPEED_VALUES: tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 110, 120)
R306_VALUES: tuple[int, ...] = (30, 40, 50, 60, 70, 80)
P115_VALUES: tuple[str, ...] = (
    "1.5", "2", "2.5", "3", "3.5", "4", "5", "6", "7", "8", "10", "12", "15", "18", "20", "25", "30",
)
P116_VALUES: tuple[str, ...] = ("4", "5", "6", "7", "8", "10", "12")
P117_VALUES: tuple[str, ...] = (
    "2.0", "2.2", "2.5", "2.8", "3.0", "3.2", "3.3", "3.5", "3.8", "4.0", "4.2", "4.5", "4.7", "5.0",
)
P118_VALUES: tuple[str, ...] = ("2.0", "2.2", "2.5", "2.8", "3.0", "3.2", "3.5")

VALUE_CLASSES: dict[str, dict[str, Any]] = {}


def _action_vi(base_code: str, value_text: str) -> str:
    if base_code == "P.115":
        return f"Cấm các xe có tổng trọng lượng (kể cả hàng hóa) vượt quá {value_text}."
    if base_code == "P.116":
        return f"Cấm các xe có tải trọng trên một trục vượt quá {value_text}."
    if base_code == "P.117":
        return f"Cấm các xe có chiều cao toàn bộ (kể cả hàng hóa) vượt quá {value_text}."
    if base_code == "P.118":
        return f"Hạn chế các xe có chiều ngang toàn bộ vượt quá {value_text}."
    if base_code == "R.306":
        return f"Bắt buộc các xe cơ giới chạy với tốc độ tối thiểu {value_text}."
    return f"Biển báo cấm/hiệu lệnh theo trị số {value_text} ghi trên biển."


def _add(
    code: str,
    base_code: str,
    value_text: str,
    name: str,
    category: str,
    geometry: str = "circle",
) -> None:
    VALUE_CLASSES[code] = {
        "code": code,
        "base_code": base_code,
        "value_text": value_text,
        "name": name,
        "category": category,
        "geometry": geometry,
        "file": f"{code}.png",
        "template_code": code,
        "name_en": f"QCVN {code}",
        "action_vi": _action_vi(base_code, value_text),
        "visual_cue": "Hình tròn viền đỏ, chữ số đen ở trung tâm" if base_code != "R.306"
        else "Hình tròn nền xanh lam, chữ số trắng ở trung tâm",
    }


def _comma(value: str) -> str:
    return value.replace(".", ",")


for _v in SPEED_VALUES:
    _add(
        f"P.127-{_v}",
        "P.127",
        f"{_v} km/h",
        f"Tốc độ tối đa cho phép ({_v} km/h)",
        "prohibitory",
    )

for _v in R306_VALUES:
    _add(
        f"R.306-{_v}",
        "R.306",
        f"{_v} km/h",
        f"Tốc độ tối thiểu cho phép ({_v} km/h)",
        "mandatory",
    )

for _v in P115_VALUES:
    _add(
        f"P.115-{_v}t",
        "P.115",
        f"{_comma(_v)}t",
        f"Hạn chế trọng tải toàn bộ xe ({_comma(_v)} tấn)",
        "prohibitory",
    )

for _v in P116_VALUES:
    _add(
        f"P.116-{_v}t",
        "P.116",
        f"{_comma(_v)}t",
        f"Hạn chế tải trọng trên trục xe ({_comma(_v)} tấn)",
        "prohibitory",
    )

for _v in P117_VALUES:
    _add(
        f"P.117-{_v}m",
        "P.117",
        f"{_comma(_v)}m",
        f"Hạn chế chiều cao ({_comma(_v)} mét)",
        "prohibitory",
    )

for _v in P118_VALUES:
    _add(
        f"P.118-{_v}m",
        "P.118",
        f"{_comma(_v)}m",
        f"Hạn chế chiều ngang xe ({_comma(_v)} mét)",
        "prohibitory",
    )

VALUE_CLASS_CODES: tuple[str, ...] = tuple(VALUE_CLASSES)


def value_meta(code: str) -> dict[str, Any] | None:
    return VALUE_CLASSES.get(code)
