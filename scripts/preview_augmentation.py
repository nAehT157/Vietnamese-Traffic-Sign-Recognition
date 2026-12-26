"""Preview online YOLO transforms without loading weights or starting training."""
import random
import shutil
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import ultralytics
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/preprocessing"
SAMPLES = ("0859", "3156", "1325")  # landscape, Full HD, portrait from train
KEYS = ("degrees", "translate", "scale", "hsv_h", "hsv_s", "hsv_v")
VIEWS = {
    "letterbox": ("Letterbox", ()),
    "rotate": ("Xoay", ("degrees",)),
    "translate": ("Dịch chuyển", ("translate",)),
    "scale": ("Thay đổi tỉ lệ", ("scale",)),
    "hsv": ("Điều chỉnh HSV", ("hsv_h", "hsv_s", "hsv_v")),
    "combined": ("Kết hợp khi train", KEYS),
}


def draw(image, boxes, classes):
    h, w = image.shape[:2]
    for (x, y, bw, bh), k in zip(boxes, classes, strict=True):
        x1, x2 = round((x - bw/2)*w), round((x + bw/2)*w)
        y1, y2 = round((y - bh/2)*h), round((y + bh/2)*h)
        color = (50, 240, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        pos = (x1, max(20, y1 - 5))
        for ink, stroke in [((0, 0, 0), 4), (color, 2)]:
            cv2.putText(image, str(int(k)), pos, cv2.FONT_HERSHEY_SIMPLEX, .65, ink, stroke, cv2.LINE_AA)
    return image


def save(stem, key, title, image, count):
    name = f"{stem}_{key}.jpg"
    if not cv2.imwrite(str(OUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(name)
    h, w = image.shape[:2]
    return (f'<figure><a href="{name}"><img src="{name}" alt="{title}"></a>'
            f'<figcaption>{title} · {w} × {h} · {count} hộp</figcaption></figure>')


def preview(ds, i, cfg, names):
    path = Path(ds.im_files[i])
    label = ds.labels[i]
    boxes, ids = label["bboxes"], label["cls"].reshape(-1)
    legend = " · ".join(f"{int(k)} — {escape(names[int(k)])}" for k in np.unique(ids))
    html = f"<h2>{path.name}</h2><p>{legend}</p><section>"
    if path.stem == "1325":
        html += "<p>Cảnh đã xoay 90° trong ảnh gốc. Letterbox giữ nguyên hướng ảnh.</p>"
    original = cv2.imread(str(path))
    html += save(path.stem, "raw", "Ảnh gốc", draw(original, boxes, ids), len(ids))
    for key, (title, enabled) in VIEWS.items():
        options = {**cfg, **{k: 0.0 for k in KEYS if k not in enabled}}
        ds.augment = key != "letterbox"
        ds.transforms = ds.build_transforms(get_cfg(overrides=options))
        random.seed(cfg["seed"] + i)
        np.random.seed(cfg["seed"] + i)
        sample = ds[i]
        # Format produces RGB CHW. The detector normally divides by 255 in preprocess_batch.
        rgb = sample["img"].float() / 255
        size = cfg["imgsz"]
        if tuple(rgb.shape) != (3, size, size) or not (0 <= rgb.min() <= rgb.max() <= 1):
            raise ValueError(f"Invalid tensor: {path.name} {key}")
        b = sample["bboxes"].numpy()
        classes = sample["cls"].numpy().reshape(-1)
        xy, wh = b[:, :2], b[:, 2:]
        if not (np.isfinite(b).all() and (wh > 0).all() and (xy - wh/2 >= -1e-6).all()
                and (xy + wh/2 <= 1.000001).all() and np.isin(classes, ids).all()):
            raise ValueError(f"Invalid labels: {path.name} {key}")
        if key == "letterbox":
            baseline = b.copy()
            np.testing.assert_array_equal(classes, ids)
        if key == "hsv":
            np.testing.assert_allclose(b, baseline, atol=1e-6)
        image = cv2.cvtColor((rgb.permute(1, 2, 0).numpy()*255).round().astype("uint8"), cv2.COLOR_RGB2BGR)
        html += save(path.stem, key, title, draw(image, b, classes), len(classes))
    return html + "</section>"


def main():
    config = ROOT / "configs"
    cfg = yaml.safe_load((config / "train.yaml").read_text(encoding="utf-8"))
    data = yaml.safe_load((config / "dataset.yaml").read_text(encoding="utf-8"))
    images = (config / data["train"]).resolve()
    labels = images.parents[1] / "labels" / images.name
    OUT.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
        <title>VN-TSR · Ảnh huấn luyện</title>
        <style>body{{font:16px/1.5 system-ui;color:#153435;background:#f5f7f6;margin:4% auto;width:94%;max-width:1280px}}
        section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
        figure{{margin:0;background:white;padding:12px}}img{{width:100%;aspect-ratio:1;object-fit:contain;background:#e1e8e7}}
        h2{{margin-top:42px;border-top:1px solid #bcc;padding-top:16px}}figcaption{{font-weight:600}}</style>
        <main>VN-TSR · 1.3 · Ultralytics {ultralytics.__version__} · Seed {cfg['seed']}
        <h1>Ảnh trước và sau tăng cường</h1>
        <p>Chọn ảnh để xem kích thước đầy đủ. Số màu vàng là ID lớp. Letterbox là mốc so sánh.
        Các phép riêng được minh họa độc lập. Ảnh cuối dùng toàn bộ cấu hình train.</p>
        <p>Xoay ±{cfg['degrees']:g}° · Dịch tối đa {cfg['translate']:.0%} · Tỉ lệ ±{cfg['scale']:.0%}
        · HSV ({cfg['hsv_h']} / {cfg['hsv_s']} / {cfg['hsv_v']}) · Tensor RGB 3 × {cfg['imgsz']} × {cfg['imgsz']} trong [0, 1]</p>"""
    # Isolate Ultralytics label caches and any JPEG repair from the real dataset.
    with TemporaryDirectory() as tmp:
        for folder, src, ext in [("images", images, ".jpg"), ("labels", labels, ".txt")]:
            dest = Path(tmp) / folder
            dest.mkdir()
            for stem in SAMPLES:
                shutil.copyfile(src / (stem + ext), dest / (stem + ext))
        ds = YOLODataset(img_path=str(Path(tmp) / "images"), data=data, imgsz=cfg["imgsz"],
                         rect=cfg["rect"], hyp=get_cfg(overrides=cfg), augment=True)
        if len(ds) != len(SAMPLES):
            raise ValueError("Missing preview images")
        for i in range(len(ds)):
            html += preview(ds, i, cfg, data["names"])
    (OUT / "report.html").write_text(html + "</main></html>", encoding="utf-8")
    print(OUT / "report.html")


if __name__ == "__main__":
    main()
