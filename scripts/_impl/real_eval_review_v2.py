"""Da Lat review_v2: zoom overlay, old GT vs predictions, proposed label file.

The proposed R.303/right-board boxes come from blue face/board contours in the
image, not from detector output.  They remain unconfirmed and are never copied
into labels_bundle.json automatically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.real_eval_common import (  # noqa: E402
    EVAL_DIR,
    IMAGES_DIR,
    LABELS_DIR,
    PROPOSALS_DIR,
    load_labels,
    save_json,
)

NAME = "Road_sign,_Tran_Hung_Dao_&_Ho_Tung_Mau_&_3_Thang_4_Street,_Da_Lat.JPG"
OUT_DIR = EVAL_DIR / "overlays_review_v2"
PROPOSAL_DIR = EVAL_DIR / "labels_proposals_review_v2"


def _font(size: int):
    for path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def _blue_contours(bgr: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (92, 70, 45), (132, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 150:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        out.append(((x, y, x + w, y + h), area))
    return sorted(out, key=lambda t: -t[1])


def _draw(draw, box, color, label, width=2):
    draw.rectangle(box, outline=color, width=width)
    bbox = draw.textbbox((0, 0), label)
    th = bbox[3] - bbox[1]
    draw.rectangle([box[0], max(0, box[1] - th - 4), box[0] + bbox[2] + 8, box[1]], fill=color)
    draw.text((box[0] + 4, max(0, box[1] - th - 3)), label, fill="white")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROPOSAL_DIR.mkdir(parents=True, exist_ok=True)
    image_path = IMAGES_DIR / NAME
    bgr = _load_bgr(image_path)
    labels = load_labels(LABELS_DIR)
    old = labels.get(NAME, {})
    old_labels = old.get("labels", [])
    proposal_path = PROPOSALS_DIR / f"{Path(NAME).stem}.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8")) if proposal_path.exists() else {"labels": []}

    blue = _blue_contours(bgr)
    face = next((b for b, a in blue if b[0] < 140 and b[1] < 150 and b[2] <= 140), None)
    board = next((b for b, a in blue if b[0] >= 140), None)
    if face is None:
        face = (90, 102, 116, 127)
    if board is None:
        board = (147, 86, 215, 131)

    # Zoom region covers old GT, face proposal and right board with padding.
    xs = [b[0] for b in [face, board] + [tuple(map(int, g["bbox"])) for g in old_labels]]
    ys = [b[1] for b in [face, board] + [tuple(map(int, g["bbox"])) for g in old_labels]]
    xe = [b[2] for b in [face, board] + [tuple(map(int, g["bbox"])) for g in old_labels]]
    ye = [b[3] for b in [face, board] + [tuple(map(int, g["bbox"])) for g in old_labels]]
    pad = 18
    x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
    x2, y2 = min(bgr.shape[1], max(xe) + pad), min(bgr.shape[0], max(ye) + pad)
    crop = bgr[y1:y2, x1:x2]
    zoom = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT_DIR / "Da_Lat_zoom_original.jpg"), zoom)

    view = cv2.cvtColor(zoom, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(view)
    draw = ImageDraw.Draw(pil)

    def zbox(box):
        return [int((box[0] - x1) * 4), int((box[1] - y1) * 4),
                int((box[2] - x1) * 4), int((box[3] - y1) * 4)]

    for item in old_labels:
        _draw(draw, zbox(tuple(map(int, item["bbox"]))), (34, 197, 94), f"OLD GT {item['code']}", 3)
    for item in proposal.get("labels", []):
        _draw(draw, zbox(tuple(map(int, item["bbox"]))), (245, 158, 11), f"PRED {item['code']}", 2)
    _draw(draw, zbox(face), (34, 211, 238), "PROPOSAL R.303 face (not confirmed)", 2)
    _draw(draw, zbox(board), (168, 85, 247), "PROPOSAL right board (code TBD)", 2)
    pil.save(OUT_DIR / "Da_Lat_zoom_old_gt_predictions.jpg", quality=94)

    proposed = {
        "generated_at": "2026-12-13T00:00:00",
        "label_version": "proposed_unconfirmed",
        "image": NAME,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "seen": True,
        "confirmed": False,
        "source": "review_v2 blue-face/board contours; NOT detector boxes",
        "labels": [
            {
                "code": "R.303",
                "bbox": list(face),
                "proposed": True,
                "confirmed": False,
                "note": "Đề xuất mặt biển R.303 từ contour xanh; chờ duyệt, không phải box model.",
            },
            {
                "code": "",
                "suggested_code": "I.452?",
                "bbox": list(board),
                "proposed": True,
                "confirmed": False,
                "note": "Bảng hướng bên phải; KHÔNG tự xác nhận I.452, chờ người duyệt.",
            },
        ],
        "old_label": old,
    }
    save_json(PROPOSAL_DIR / "labels_bundle.json", {"images": {NAME: proposed}})

    md = [
        "# Đà Lạt review_v2 — nhãn cũ, dự đoán, đề xuất",
        "",
        f"- Ảnh: `{NAME}`",
        f"- Overlay zoom: `{OUT_DIR / 'Da_Lat_zoom_old_gt_predictions.jpg'}`",
        f"- Ảnh gốc zoom: `{OUT_DIR / 'Da_Lat_zoom_original.jpg'}`",
        f"- Nhãn đề xuất (chưa confirmed): `{PROPOSAL_DIR / 'labels_bundle.json'}`",
        "",
        "## Nhãn cũ (giữ nguyên)",
        "",
        *[f"- `{g['code']}` bbox `{g['bbox']}`" for g in old_labels],
        "",
        "## Đề xuất chờ duyệt",
        "",
        f"- R.303 face bbox `{list(face)}` — từ contour xanh, không phải prediction.",
        f"- Bảng phải bbox `{list(board)}` — mã chưa xác nhận (`I.452?`).",
        "",
        "Không sửa `labels_bundle.json` gốc. Không đặt `confirmed=true` cho 15 ảnh còn lại. "
        "Kết quả với nhãn đề xuất chỉ là chẩn đoán, không dùng làm độ chính xác tổng quát.",
    ]
    (PROJECT / "docs" / "DA_LAT_REVIEW_V2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[DONE]", OUT_DIR, "|", PROPOSAL_DIR, "|", PROJECT / "docs" / "DA_LAT_REVIEW_V2.md")


if __name__ == "__main__":
    main()
