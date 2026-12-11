"""Sinh 25 mẫu QCVN còn thiếu + cập nhật index.json."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
ASSET = PROJECT / "backend" / "app" / "assets" / "qcvn"
INDEX = ASSET / "index.json"
FONTS = ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/tahomabd.ttf")


def font(size: int):
    for path in FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def text(img, s, size, center, fill=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f = font(size)
    b = draw.textbbox((0, 0), s, font=f)
    x = center[0] - (b[2] - b[0]) // 2 - b[0]
    y = center[1] - (b[3] - b[1]) // 2 - b[1]
    draw.text((x, y), s, font=f, fill=fill)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def blue_square(w=256, h=256):
    img = np.full((h, w, 3), (170, 80, 0), np.uint8)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (255, 255, 255), 7, cv2.LINE_AA)
    return img


def green_rect(w=256, h=160):
    img = np.full((h, w, 3), (40, 125, 20), np.uint8)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (255, 255, 255), 6, cv2.LINE_AA)
    return img


def white_rect(w=256, h=160):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, (3, 3), (w - 4, h - 4), (20, 20, 20), 5, cv2.LINE_AA)
    return img


def car(img, cx=128, cy=120, scale=1.0, color=(255, 255, 255)):
    w, h = int(80 * scale), int(38 * scale)
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - w // 3, cy - h), (cx + w // 3, cy - h // 2), color, -1, cv2.LINE_AA)
    r = max(4, int(9 * scale))
    cv2.circle(img, (cx - w // 3, cy + h // 2), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + w // 3, cy + h // 2), r, color, -1, cv2.LINE_AA)


def bus(img, cx=128, cy=110, scale=1.0, color=(255, 255, 255)):
    w, h = int(92 * scale), int(60 * scale)
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - w // 2 + 8, cy - h // 2 + 8), (cx + w // 2 - 8, cy), (170, 80, 0), -1)
    r = max(3, int(7 * scale))
    cv2.circle(img, (cx - w // 3, cy + h // 2), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + w // 3, cy + h // 2), r, color, -1, cv2.LINE_AA)


def moto(img, cx=180, cy=150, scale=0.7, color=(255, 255, 255)):
    r = max(3, int(8 * scale))
    cv2.circle(img, (cx - 22, cy + 10), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + 22, cy + 10), r, color, -1, cv2.LINE_AA)
    cv2.line(img, (cx - 20, cy + 8), (cx + 18, cy + 8), color, max(3, int(5 * scale)), cv2.LINE_AA)
    cv2.line(img, (cx + 12, cy + 8), (cx + 2, cy - 16), color, max(3, int(4 * scale)), cv2.LINE_AA)


def slash(img):
    h, w = img.shape[:2]
    cv2.line(img, (18, h - 18), (w - 18, 18), (30, 30, 220), 12, cv2.LINE_AA)


def make_r404a():
    img = blue_square()
    car(img, 128, 130, 1.25)
    slash(img)
    return img


def make_r404b():
    img = blue_square()
    car(img, 110, 115, 1.0)
    moto(img, 175, 170, 0.8)
    slash(img)
    return img


def make_r412():
    img = blue_square()
    bus(img, 128, 105, 1.15)
    cv2.arrowedLine(img, (128, 205), (128, 165), (255, 255, 255), 8, cv2.LINE_AA, tipLength=0.35)
    return img


def make_icon_cross():
    img = blue_square()
    cv2.rectangle(img, (108, 55), (148, 201), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (55, 108), (201, 148), (255, 255, 255), -1, cv2.LINE_AA)
    return img


def make_icon_wrench():
    img = blue_square()
    cv2.line(img, (80, 185), (170, 80), (255, 255, 255), 18, cv2.LINE_AA)
    cv2.circle(img, (170, 80), 28, (255, 255, 255), 10, cv2.LINE_AA)
    cv2.circle(img, (80, 185), 22, (255, 255, 255), 10, cv2.LINE_AA)
    return img


def make_icon_fuel():
    img = blue_square()
    cv2.rectangle(img, (88, 60), (140, 196), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (100, 76), (128, 108), (170, 80, 0), -1)
    cv2.line(img, (140, 120), (172, 120), (255, 255, 255), 8, cv2.LINE_AA)
    cv2.line(img, (172, 120), (172, 170), (255, 255, 255), 8, cv2.LINE_AA)
    return img


def make_icon_wash():
    img = blue_square()
    car(img, 128, 130, 1.1)
    for x in (95, 128, 161):
        cv2.circle(img, (x, 78), 6, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def make_icon_phone():
    img = blue_square()
    cv2.rectangle(img, (86, 60), (170, 196), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (98, 78), (158, 160), (170, 80, 0), -1)
    cv2.circle(img, (128, 178), 7, (170, 80, 0), -1)
    return img


def make_icon_food():
    img = blue_square()
    cv2.line(img, (92, 60), (92, 196), (255, 255, 255), 10, cv2.LINE_AA)
    for x in (80, 92, 104):
        cv2.line(img, (x, 60), (x, 110), (255, 255, 255), 4, cv2.LINE_AA)
    cv2.rectangle(img, (140, 60), (180, 196), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (150, 60), (170, 110), (170, 80, 0), -1)
    return img


def make_icon_bed():
    img = blue_square()
    cv2.rectangle(img, (60, 140), (196, 176), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (60, 110), (110, 140), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (90, 104), 14, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (60, 176), (72, 200), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (184, 176), (196, 200), (255, 255, 255), -1, cv2.LINE_AA)
    return img


def make_icon_resort():
    img = blue_square()
    cv2.line(img, (128, 196), (128, 110), (255, 255, 255), 10, cv2.LINE_AA)
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.ellipse(img, (128 + dx * 32, 110 + dy * 22), (36, 14), dx * dy * 35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (188, 68), 20, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def make_icon_bus_charge():
    img = blue_square()
    bus(img, 120, 120, 1.0)
    cv2.line(img, (190, 70), (170, 120), (255, 255, 255), 7, cv2.LINE_AA)
    cv2.line(img, (170, 120), (192, 120), (255, 255, 255), 7, cv2.LINE_AA)
    cv2.line(img, (192, 120), (172, 170), (255, 255, 255), 7, cv2.LINE_AA)
    return img


def make_i438():
    img = blue_square()
    cv2.line(img, (128, 200), (128, 90), (255, 255, 255), 14, cv2.LINE_AA)
    cv2.line(img, (128, 140), (190, 100), (255, 255, 255), 12, cv2.LINE_AA)
    cv2.line(img, (128, 110), (70, 70), (255, 255, 255), 12, cv2.LINE_AA)
    slash(img)
    return img


def make_i439():
    img = blue_square()
    text(img, "80", 72, (128, 95))
    text(img, "60", 72, (128, 175))
    cv2.line(img, (70, 135), (186, 135), (255, 255, 255), 4, cv2.LINE_AA)
    return img


def make_i440():
    img = blue_square(256, 160)
    text(img, "CẦU", 34, (128, 48))
    text(img, "SÔNG HỒNG", 30, (128, 104))
    return img


def make_i441():
    img = blue_square()
    cv2.rectangle(img, (70, 150), (186, 190), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (128, 90), 24, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(img, (128, 114), (128, 150), (255, 255, 255), 10, cv2.LINE_AA)
    cv2.line(img, (128, 125), (95, 145), (255, 255, 255), 8, cv2.LINE_AA)
    cv2.line(img, (128, 125), (161, 145), (255, 255, 255), 8, cv2.LINE_AA)
    return img


def make_i443():
    img = blue_square()
    cv2.rectangle(img, (60, 100), (196, 190), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.polylines(img, [np.array([[52, 100], [128, 50], [204, 100]], np.int32)], True, (255, 255, 255), 8, cv2.LINE_AA)
    cv2.rectangle(img, (110, 140), (146, 190), (170, 80, 0), -1)
    return img


def make_i444():
    img = blue_square()
    car(img, 95, 125, 0.95)
    cv2.rectangle(img, (160, 105), (210, 150), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (178, 160), 10, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (202, 160), 10, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def make_s504():
    img = white_rect()
    for x, arrow in ((75, "up"), (128, "up"), (181, "right")):
        cv2.arrowedLine(img, (x, 128), (x, 55) if arrow == "up" else (x + 45, 90), (20, 20, 20), 8, cv2.LINE_AA, tipLength=0.35)
    return img


def make_s507():
    img = white_rect()
    for x in range(-160, 300, 40):
        cv2.line(img, (x, 160), (x + 160, 0), (30, 30, 220), 12, cv2.LINE_AA)
    cv2.arrowedLine(img, (128, 130), (128, 50), (20, 20, 20), 10, cv2.LINE_AA, tipLength=0.35)
    return img


def make_s509():
    img = white_rect(256, 150)
    text(img, "CHIỀU CAO AN TOÀN", 20, (128, 45), (20, 20, 20))
    text(img, "4,5m", 48, (128, 105), (20, 20, 20))
    return img


def make_ie450():
    img = green_rect()
    cv2.arrowedLine(img, (55, 125), (120, 60), (255, 255, 255), 12, cv2.LINE_AA, tipLength=0.35)
    text(img, "CAO TỐC", 28, (178, 80))
    return img


def make_ie451(variant: int):
    img = green_rect()
    names = [
        ("HÀ NỘI", "60 km"), ("HẢI PHÒNG", "120 km"), ("ĐÀ NẴNG", "80 km"),
        ("TP. HCM", "40 km"), ("CẦU GIẼ", "15 km"), ("NỘI BÀI", "25 km"),
        ("HẠ LONG", "150 km"), ("VINH", "200 km"), ("THANH HÓA", "90 km"),
        ("NAM ĐỊNH", "110 km"), ("THÁI NGUYÊN", "70 km"), ("VIỆT TRÌ", "85 km"),
        ("LẠNG SƠN", "160 km"), ("CAO BẰNG", "240 km"), ("MÓNG CÁI", "180 km"),
        ("ĐỒNG HỚI", "300 km"),
    ]
    a, b = names[variant % len(names)]
    text(img, a, 24, (115, 58))
    text(img, b, 26, (115, 108))
    cv2.arrowedLine(img, (205, 118), (235, 82), (255, 255, 255), 8, cv2.LINE_AA, tipLength=0.4)
    return img


def make_blue_place(variant: int):
    img = blue_square(256, 160)
    names = [
        ("HÀ NỘI", "HẢI PHÒNG"), ("ĐÀ NẴNG", "HUẾ"), ("TP. HCM", "VŨNG TÀU"),
        ("CẦN THƠ", "SÓC TRĂNG"), ("NHA TRANG", "PHAN THIẾT"), ("ĐÀ LẠT", "BẢO LỘC"),
        ("QUY NHƠN", "TUY HÒA"), ("BUÔN MA THUỘT", "GIA NGHĨA"),
    ]
    a, b = names[variant % len(names)]
    text(img, a, 22, (120, 58))
    text(img, b, 22, (120, 108))
    cv2.arrowedLine(img, (210, 118), (238, 82), (255, 255, 255), 8, cv2.LINE_AA, tipLength=0.4)
    return img


def make_ie465(variant: int):
    img = np.full((256, 128, 3), (20, 20, 20), np.uint8)
    step = 36 + variant * 8
    width = 14 + variant * 4
    direction = 1 if variant % 2 == 0 else -1
    for y in range(-256, 320, step):
        cv2.line(img, (0, y), (128, y + direction * 128), (0, 215, 245), width, cv2.LINE_AA)
    cv2.rectangle(img, (2, 2), (125, 253), (255, 255, 255), 4, cv2.LINE_AA)
    return img


def make_ie454():
    img = green_rect()
    text(img, "P", 64, (75, 80))
    cv2.rectangle(img, (125, 50), (225, 110), (255, 255, 255), 5, cv2.LINE_AA)
    text(img, "☕", 32, (175, 80))
    return img


def main():
    specs = {
        "R.404a": ("Hết đường dành cho ô tô", "mandatory", "square", make_r404a()),
        "R.404b": ("Hết đường dành cho ô tô, mô tô", "mandatory", "square", make_r404b()),
        "R.412": ("Làn đường dành riêng cho xe khách/xe buýt", "mandatory", "square", make_r412()),
        "I.425": ("Bệnh viện", "informatory", "square", make_icon_cross()),
        "I.427": ("Trạm sửa chữa", "informatory", "square", make_icon_wrench()),
        "I.428": ("Cửa hàng xăng dầu", "informatory", "square", make_icon_fuel()),
        "I.429": ("Nơi rửa xe", "informatory", "square", make_icon_wash()),
        "I.430": ("Điện thoại", "informatory", "square", make_icon_phone()),
        "I.431": ("Trạm dừng nghỉ/Ăn uống", "informatory", "square", make_icon_food()),
        "I.432": ("Khách sạn", "informatory", "square", make_icon_bed()),
        "I.433": ("Nơi nghỉ mát", "informatory", "square", make_icon_resort()),
        "I.435": ("Bến xe điện", "informatory", "square", make_icon_bus_charge()),
        "I.438": ("Hết đường cao tốc", "informatory", "square", make_i438()),
        "I.439": ("Tốc độ tối đa/tối thiểu trên cao tốc", "informatory", "square", make_i439()),
        "I.440": ("Tên cầu", "informatory", "rectangle", make_i440()),
        "I.441": ("Đoạn đường thi công", "informatory", "square", make_i441()),
        "I.443": ("Chợ", "informatory", "square", make_i443()),
        "I.444": ("Xe kéo moóc", "informatory", "square", make_i444()),
        "I.452": ("Chỉ dẫn địa danh/khoảng cách", "informatory", "rectangle", make_blue_place(0)),
        "I.463a": ("Chỉ dẫn địa danh", "informatory", "rectangle", make_blue_place(1)),
        "S.504": ("Làn xe", "auxiliary", "rectangle", make_s504()),
        "S.507": ("Hướng rẽ sọc đỏ trắng", "auxiliary", "rectangle", make_s507()),
        "S.509": ("Thuyết minh biển chính / Chiều cao an toàn", "auxiliary", "rectangle", make_s509()),
        "IE.450": ("Lối vào đường cao tốc", "informatory", "rectangle", make_ie450()),
        "IE.451": ("Chỉ dẫn khoảng cách/lối ra cao tốc", "informatory", "rectangle", make_ie451(0)),
        "IE.454": ("Trạm nghỉ/Đỗ xe cao tốc", "informatory", "rectangle", make_ie454()),
        "IE.465": ("Tiêu phản quang sọc vàng đen", "informatory", "rectangle", make_ie465(0)),
    }
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    for code, (name, category, geometry, img) in specs.items():
        cv2.imwrite(str(ASSET / f"{code}.png"), img)
        idx[code] = {
            "code": code,
            "name": name,
            "category": category,
            "geometry": geometry,
            "file": f"{code}.png",
        }
    # Biến thể địa danh cho IE.451 để synthetic không học vẹt một chuỗi.
    for i in range(1, 16):
        cv2.imwrite(str(ASSET / f"IE.451-var{i}.png"), make_ie451(i))
    # Biến thể địa danh cho I.452/I.463a.
    for i in range(1, 8):
        cv2.imwrite(str(ASSET / f"I.452-var{i}.png"), make_blue_place(i))
        cv2.imwrite(str(ASSET / f"I.463a-var{i}.png"), make_blue_place(i + 1))
    # Biến thể sọc vàng/đen cho IE.465.
    for i in range(1, 4):
        cv2.imwrite(str(ASSET / f"IE.465-var{i}.png"), make_ie465(i))
    # Biến thể tên cầu cho I.440.
    for i, name in enumerate(("CẦU NHẬT TÂN", "CẦU VĨNH TUY", "CẦU THĂNG LONG")):
        img = blue_square(256, 160)
        text(img, "CẦU", 30, (128, 44))
        text(img, name.replace("CẦU ", ""), 26, (128, 100))
        cv2.imwrite(str(ASSET / f"I.440-var{i}.png"), img)
    INDEX.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(specs)} missing templates; index total {len(idx)}")


if __name__ == "__main__":
    main()
