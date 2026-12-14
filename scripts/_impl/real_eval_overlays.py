"""Export review overlays for all 21 real-eval images and a review queue.

This never changes labels/images.  Green = confirmed label, orange = automatic
proposal (NOT ground truth), red banner = image still lacks a confirmed label.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.real_eval_common import (  # noqa: E402
    EVAL_DIR,
    IMAGES_DIR,
    LABELS_DIR,
    PROPOSALS_DIR,
    list_images,
    load_labels,
    save_json,
)

OVERLAY_DIR = EVAL_DIR / "overlays"
REVIEW_JSON = EVAL_DIR / "review_queue_task.json"
REVIEW_MD = PROJECT / "docs" / "REAL_EVAL_REVIEW_QUEUE_TASK.md"
MAX_SIDE = 1600


def _font(size: int = 15):
    for path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _load_proposals() -> dict[str, dict]:
    out = {}
    if not PROPOSALS_DIR.exists():
        return out
    for p in PROPOSALS_DIR.glob("*.json"):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            out[Path(raw.get("image", p.stem)).name] = raw
        except Exception:
            continue
    return out


def _draw_box(draw, box, color, label, width=3):
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    if label:
        bbox = draw.textbbox((0, 0), label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x1, max(0, y1 - th - 5), x1 + tw + 8, y1], fill=color)
        draw.text((x1 + 4, max(0, y1 - th - 4)), label, fill="white")


def main() -> None:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels(LABELS_DIR)
    proposals = _load_proposals()
    images = list_images(IMAGES_DIR)
    rows = []
    flags_count = Counter()
    for path in images:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            scale = min(1.0, MAX_SIDE / float(max(w, h)))
            view = im.copy()
            if scale < 1.0:
                view = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            draw = ImageDraw.Draw(view)
            font = _font(15)
            label = labels.get(path.name)
            proposal = proposals.get(path.name)
            status = "no_labels"
            flags = []
            if label and label.get("confirmed"):
                status = "confirmed"
                for item in label.get("labels", []):
                    _draw_box(draw, item["bbox"], (34, 197, 94), f"GT {item['code']}", 3)
            elif label:
                status = "unconfirmed_label"
                flags.append("label_not_confirmed")
            if proposal and (not label or not label.get("confirmed")):
                for item in proposal.get("labels", []):
                    _draw_box(draw, item["bbox"], (245, 158, 11), f"PROP {item['code']}", 2)
                flags.append("proposal_only_not_gt")
            if status == "no_labels":
                draw.rectangle([0, 0, view.width, 34], fill=(153, 27, 27))
                draw.text((10, 8), "CHƯA CÓ NHÃN ĐÃ DUYỆT — chỉ overlay đề xuất", font=font, fill="white")
            if path.name.startswith("Road_sign,_Tran_Hung_Dao"):
                flags += ["r303_gt_bbox_wide_offset", "right_blue_board_unlabelled"]
            if label and label.get("seen"):
                flags.append("seen_image")
            for f in flags:
                flags_count[f] += 1
            out = OVERLAY_DIR / f"{path.stem}.jpg"
            view.save(out, quality=88)
            rows.append({
                "image": path.name,
                "status": status,
                "seen": bool((label or {}).get("seen", False)),
                "confirmed": bool((label or {}).get("confirmed", False)),
                "n_confirmed_boxes": len((label or {}).get("labels", [])) if label else 0,
                "n_proposals": len((proposal or {}).get("labels", [])),
                "flags": flags,
                "overlay": str(out),
            })

    payload = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "images": len(rows),
        "confirmed_images": sum(1 for r in rows if r["confirmed"]),
        "unlabelled_images": sum(1 for r in rows if r["status"] == "no_labels"),
        "flag_counts": dict(flags_count),
        "review_rules": {
            "ignore_regions": [
                "bầu trời, mặt đường trống, thân xe, cột điện không mang biển",
                "vật thể < 12 px hoặc không đọc được pictogram/chữ",
            ],
            "out_of_scope": [
                "bảng quảng cáo, logo công ty, biển hiệu chữ không phải QCVN",
                "đèn tín hiệu giao thông thật (không phải biển W.209)",
                "ảnh infographic/ghép nhiều biển trang trí không phải cảnh đường",
            ],
            "do_not": [
                "không lấy proposal làm nhãn chuẩn",
                "không sửa labels_bundle.json nếu chưa duyệt tay",
                "không gộp box chứa nhiều biển thành một nhãn",
            ],
        },
        "items": rows,
    }
    save_json(REVIEW_JSON, payload)

    lines = [
        "# Real-eval review queue (21 ảnh)",
        "",
        f"- JSON: `{REVIEW_JSON}`",
        f"- Overlay: `{OVERLAY_DIR}`",
        f"- Ảnh confirmed: **{payload['confirmed_images']}** / {payload['images']}",
        f"- Ảnh chưa có nhãn: **{payload['unlabelled_images']}**",
        f"- Cờ: `{json.dumps(payload['flag_counts'], ensure_ascii=False)}`",
        "",
        "## Quy tắc duyệt",
        "",
        "- **Xanh lá** = nhãn confirmed hiện có; **cam** = proposal tự động, KHÔNG phải GT.",
        "- Bỏ qua bầu trời/mặt đường/thân xe/cột không mang biển và vật thể <12 px.",
        "- Ngoài phạm vi: bảng quảng cáo/logo/biển hiệu chữ, đèn tín hiệu thật, infographic.",
        "- Không tự lấy dự đoán làm nhãn; không sửa `labels_bundle.json` trước khi duyệt tay.",
        "",
        "| Ảnh | Trạng thái | Seen | GT boxes | Proposals | Cờ |",
        "|---|---|:---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['image']}` | {row['status']} | {'✓' if row['seen'] else ''} | "
            f"{row['n_confirmed_boxes']} | {row['n_proposals']} | {', '.join(row['flags'])} |"
        )
    lines += [
        "",
        "## Ghi chú ưu tiên",
        "",
        "- R.303: GT `[92,100,132,140]` rộng/lệch so với mặt biển; cần chỉnh tay, giữ bản cũ để so sánh.",
        "- Ảnh R.303 còn bảng chỉ hướng xanh bên phải chưa có nhãn.",
        "- 15 ảnh chưa có nhãn confirmed: chỉ dùng overlay để duyệt, không tính là ground truth.",
    ]
    REVIEW_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE]", REVIEW_JSON, "|", REVIEW_MD, "| overlays:", len(rows))


if __name__ == "__main__":
    main()
