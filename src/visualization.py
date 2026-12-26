"""Encode image results for the browser."""
import base64
from io import BytesIO

from PIL import ImageDraw, ImageFont


def annotate(image, detections):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width = max(2, round(min(image.size) / 400))
    size = max(16, round(min(image.size) / 36))
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for item in detections:
        draw.rectangle(item["bbox_px"], outline=(0, 220, 120), width=width)
        x, y = item["bbox_px"][:2]
        code = item["code"].split("*")[0]
        text = f'{code} {item["confidence"]:.0%}'
        label = (x, max(0, y - size - 6))
        draw.rectangle(draw.textbbox(label, text, font=font), fill=(0, 60, 45))
        draw.text(label, text, font=font, fill="white")
    return result


def image_url(image):
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
