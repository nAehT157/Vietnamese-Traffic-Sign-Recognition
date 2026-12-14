"""Export side-by-side dHash near-duplicate pairs for manual review.

Reads official82 train/val/test only.  Never deletes, moves or relabels data.
Outputs JPEG contact sheets + manifest + an offline HTML index.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from scripts._impl.build_clean_ext_dataset import (  # noqa: E402
    _dhash,
    _image_size,
    _md5,
    _valid_boxes,
)
from scripts._impl.eval_target import _label_for  # noqa: E402

OFFICIAL = PROJECT / "preprocessing_output" / "official82"
OUT = PROJECT / "preprocessing_output" / "near_duplicates_final_review_v2"
NAMES = yaml.safe_load(
    (PROJECT / "preprocessing_output" / "data_82.yaml").read_text(encoding="utf-8")
)["names"]
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _font(size: int):
    for path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _boxes_and_classes(path: Path) -> tuple[list[tuple[int, list[float]]], list[str]]:
    size = _image_size(path)
    if size is None:
        return [], []
    raw, errors = _valid_boxes(_label_for(path), size)
    boxes: list[tuple[int, list[float]]] = []
    classes: list[str] = []
    for cid, vals in raw:
        try:
            cx, cy, bw, bh = (float(v) for v in vals)
        except ValueError:
            continue
        boxes.append(
            (
                int(cid),
                [
                    (cx - bw / 2) * size[0],
                    (cy - bh / 2) * size[1],
                    (cx + bw / 2) * size[0],
                    (cy + bh / 2) * size[1],
                ],
            )
        )
        classes.append(NAMES[cid] if 0 <= cid < len(NAMES) else f"class {cid}")
    return boxes, sorted(set(classes))


def _draw_boxes(pil: Image.Image, path: Path) -> tuple[Image.Image, list[str], list[tuple[int, list[float]]]]:
    boxes, classes = _boxes_and_classes(path)
    if not boxes:
        return pil, classes, boxes
    draw = ImageDraw.Draw(pil)
    font = _font(13)
    scale_x = pil.width / max(1, _image_size(path)[0] if _image_size(path) else pil.width)
    scale_y = pil.height / max(1, _image_size(path)[1] if _image_size(path) else pil.height)
    for cid, box in boxes:
        x1, y1, x2, y2 = box
        xy = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
        draw.rectangle(xy, outline=(255, 40, 40), width=2)
        label = NAMES[cid] if 0 <= cid < len(NAMES) else f"class {cid}"
        tx, ty = xy[0] + 2, max(0, xy[1] - 16)
        bbox = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle(bbox, fill=(255, 40, 40))
        draw.text((tx, ty), label, fill="white", font=font)
    return pil, classes, boxes


def _thumb(path: Path, height: int) -> Image.Image:
    pil = _load_rgb(path)
    ratio = height / max(1, pil.height)
    width = max(1, int(round(pil.width * ratio)))
    return pil.resize((width, height), Image.LANCZOS)


def _pair_sheet(pair: dict, out_path: Path, height: int = 360) -> dict:
    a = OFFICIAL / pair["split_a"] / "images" / pair["image_a"]
    b = OFFICIAL / pair["split_b"] / "images" / pair["image_b"]
    left = _thumb(a, height)
    right = _thumb(b, height)
    left, classes_a, _boxes_a = _draw_boxes(left, a)
    right, classes_b, _boxes_b = _draw_boxes(right, b)
    gap = 16
    header = 54
    canvas = Image.new("RGB", (left.width + gap + right.width, height + header), (15, 23, 42))
    canvas.paste(left, (0, header))
    canvas.paste(right, (left.width + gap, header))
    draw = ImageDraw.Draw(canvas)
    font = _font(15)
    small = _font(12)
    title = (
        f"dHash {pair['distance']} · {pair['split_a']}/{pair['image_a']}  ↔  "
        f"{pair['split_b']}/{pair['image_b']}"
    )
    draw.text((8, 6), title, fill=(226, 232, 240), font=font)
    draw.text(
        (8, 28),
        f"classes A: {', '.join(classes_a) or '—'}  |  classes B: {', '.join(classes_b) or '—'}",
        fill=(148, 163, 184),
        font=small,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    pair["output"] = str(out_path.relative_to(OUT)).replace("\\", "/")
    pair["classes_a"] = classes_a
    pair["classes_b"] = classes_b
    pair["class_set_equal"] = set(classes_a) == set(classes_b)
    pair["class_diff"] = sorted(set(classes_a) ^ set(classes_b))
    pair["class_conflict"] = not pair["class_set_equal"]
    return pair


def _scan_split(split: str) -> list[dict]:
    img_dir = OFFICIAL / split / "images"
    entries = []
    for path in sorted(p for p in img_dir.glob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS):
        h = _dhash(path)
        if h is None:
            continue
        entries.append(
            {
                "split": split,
                "name": path.name,
                "path": path,
                "md5": _md5(path),
                "dhash": h,
            }
        )
    return entries


def _html_index(pairs: list[dict], counts: dict[str, int], threshold: int) -> str:
    conflict_counts = Counter(
        f"{p['split_a']}-{p['split_b']}" for p in pairs if p.get("class_conflict")
    )
    rows = []
    for idx, pair in enumerate(pairs):
        rows.append(
            f"""
            <tr data-group="{pair['split_a']}-{pair['split_b']}">
              <td><input type="checkbox" class="seen" data-idx="{idx}"></td>
              <td><a href="{pair['output']}" target="_blank"><img src="{pair['output']}" loading="lazy" alt="pair"></a></td>
              <td><code>{pair['split_a']}/{pair['image_a']}</code><br><code>{pair['split_b']}/{pair['image_b']}</code></td>
              <td>{pair['distance']}</td>
              <td>{'⚠ lớp khác' if pair.get('class_conflict') else '—'}</td>
              <td>{', '.join(pair.get('classes_a') or []) or '—'}<br>{', '.join(pair.get('classes_b') or []) or '—'}</td>
            </tr>
            """
        )
    count_text = ", ".join(f"{k}: {v}" for k, v in counts.items())
    return f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Near-duplicate dHash review</title>
<style>
 body {{ font-family: system-ui, "Segoe UI", Arial, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:20px; }}
 h1 {{ font-size:20px; }} .meta {{ color:#94a3b8; font-size:13px; line-height:1.6; }}
 table {{ border-collapse:collapse; width:100%; margin-top:14px; }}
 th,td {{ border-bottom:1px solid #24324d; padding:8px; vertical-align:top; font-size:13px; }}
 th {{ text-align:left; color:#cbd5e1; position:sticky; top:0; background:#111c33; }}
 img {{ max-width:520px; width:100%; border:1px solid #334155; }}
 code {{ color:#93c5fd; word-break:break-all; }}
 tr.done {{ opacity:.45; }}
 .bar {{ display:flex; gap:8px; flex-wrap:wrap; margin:12px 0; }}
 button {{ background:#1d4ed8; color:#fff; border:0; border-radius:6px; padding:7px 12px; cursor:pointer; }}
 button.ghost {{ background:#24324d; }}
</style></head><body>
<h1>Near-duplicate dHash — duyệt tay</h1>
<div class="meta">
 Ngưỡng Hamming ≤ {threshold} bit. Tổng cặp: <b>{len(pairs)}</b> ({count_text}).<br>
 Cặp có tập lớp khác nhau: <b>{sum(conflict_counts.values())}</b> ({dict(conflict_counts)}).<br>
 Đây là công cụ duyệt, <b>không tự xóa/gộp/sửa</b> ảnh hay nhãn. Tick để đánh dấu đã xem (lưu localStorage).
</div>
<div class="bar">
 <button class="ghost" data-filter="all">Tất cả</button>
 <button class="ghost" data-filter="train-test">Train–Test ({counts.get('train-test', 0)})</button>
 <button class="ghost" data-filter="val-test">Val–Test ({counts.get('val-test', 0)})</button>
 <button class="ghost" data-filter="train-val">Train–Val ({counts.get('train-val', 0)})</button>
 <button data-clear>Bỏ đánh dấu</button>
</div>
<table><thead><tr><th>Đã xem</th><th>Ảnh đối chiếu</th><th>Tên</th><th>dHash</th><th>Cảnh báo</th><th>Lớp có box</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<script>
const KEY = "vn_tsr_near_dup_review_v1";
const seen = new Set(JSON.parse(localStorage.getItem(KEY) || "[]"));
function save() {{ localStorage.setItem(KEY, JSON.stringify([...seen])); }}
document.querySelectorAll("input.seen").forEach(cb => {{
  const idx = cb.dataset.idx;
  if (seen.has(idx)) {{ cb.checked = true; cb.closest("tr").classList.add("done"); }}
  cb.onchange = () => {{
    if (cb.checked) seen.add(idx); else seen.delete(idx);
    cb.closest("tr").classList.toggle("done", cb.checked); save();
  }};
}});
document.querySelectorAll("[data-filter]").forEach(btn => {{
  btn.onclick = () => {{
    const f = btn.dataset.filter;
    document.querySelectorAll("tbody tr").forEach(tr => {{
      tr.style.display = (f === "all" || tr.dataset.group === f) ? "" : "none";
    }});
  }};
}});
document.querySelector("[data-clear]").onclick = () => {{
  if (!confirm("Bỏ toàn bộ đánh dấu đã xem?")) return;
  seen.clear(); save();
  document.querySelectorAll("input.seen").forEach(cb => {{ cb.checked = false; cb.closest("tr").classList.remove("done"); }});
}};
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dHash near-duplicate pairs for review")
    parser.add_argument("--threshold", type=int, default=6, help="Hamming distance threshold")
    parser.add_argument("--height", type=int, default=360, help="Height of each image in the pair sheet")
    parser.add_argument("--out", default=str(OUT), help="Output directory")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries = {split: _scan_split(split) for split in SPLITS}

    pairs: list[dict] = []
    counts: Counter[str] = Counter()
    for i, split_a in enumerate(SPLITS):
        for split_b in SPLITS[i + 1:]:
            group = f"{split_a}-{split_b}"
            for a in entries[split_a]:
                for b in entries[split_b]:
                    if a["md5"] == b["md5"]:
                        continue
                    distance = (a["dhash"] ^ b["dhash"]).bit_count()
                    if distance > args.threshold:
                        continue
                    pair = {
                        "split_a": split_a,
                        "image_a": a["name"],
                        "md5_a": a["md5"],
                        "split_b": split_b,
                        "image_b": b["name"],
                        "md5_b": b["md5"],
                        "distance": distance,
                    }
                    counts[group] += 1
                    pairs.append(pair)

    # Train-test first (the group explicitly requested for manual review).
    pairs.sort(key=lambda p: (p["split_a"] != "train" or p["split_b"] != "test", p["distance"]))
    for idx, pair in enumerate(pairs):
        group = f"{pair['split_a']}-{pair['split_b']}"
        out_path = out / group / f"{idx:03d}_d{pair['distance']:02d}.jpg"
        _pair_sheet(pair, out_path, height=args.height)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": args.threshold,
        "splits": {split: len(items) for split, items in entries.items()},
        "counts": dict(counts),
        "class_conflicts": dict(
            Counter(f"{p['split_a']}-{p['split_b']}" for p in pairs if p.get("class_conflict"))
        ),
        "total_pairs": len(pairs),
        "pairs": pairs,
        "note": "Chỉ xuất ảnh đối chiếu để duyệt tay; không sửa/xóa/gộp dữ liệu.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "index.html").write_text(_html_index(pairs, dict(counts), args.threshold), encoding="utf-8")
    (out / "train_test_pairs.json").write_text(
        json.dumps(
            {
                "threshold": args.threshold,
                "count": counts.get("train-test", 0),
                "pairs": [p for p in pairs if p["split_a"] == "train" and p["split_b"] == "test"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "counts": dict(counts), "total": len(pairs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
