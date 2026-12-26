"""Run validation, freeze settings, then benchmark E0–E6 on the test split."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import evaluate, table
from src.detector import Detector
from src.preprocessing import filter_settings, preprocess
from src.sahi_detector import regions, slice_settings


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def images(cfg, split):
    folder = ROOT / cfg["dataset"] / "images" / split
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


def sample(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    label = path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt")
    data = np.asarray([line.split() for line in label.read_text().splitlines() if line.strip()],
                      dtype=np.float64).reshape(-1, 5)
    cls, x, y, w, h = data.T
    if not (np.isfinite(data).all() and (cls == cls.astype(int)).all() and
            ((0 <= cls) & (cls < 52)).all() and (w > 0).all() and (h > 0).all()):
        raise ValueError(label)
    corners = np.column_stack((x-w/2, y-h/2, x+w/2, y+h/2))
    corners = corners.clip(0, 1) * [image.width, image.height, image.width, image.height]
    return image, np.column_stack((corners, cls)).tolist()


def predict_split(detector, cfg, split, name, params, out):
    files = images(cfg, split)
    settings = filter_settings({**cfg["filters"], **params})
    slicing = slice_settings({**cfg["sahi"], **params})
    folder = out / split / name
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "settings.json", {"filters": settings, "sahi": slicing})
    target = folder / "predictions.jsonl"
    with target.with_suffix(".tmp").open("w", encoding="utf8") as stream:
        for i, path in enumerate(files, 1):
            image, gt = sample(path)
            brightness = float(np.asarray(image.convert("L")).mean())
            start = perf_counter()
            steps = preprocess(image, settings)
            frame = next(reversed(steps.values()), image)
            tiles = regions(*image.size, slicing) if slicing else None
            ready = perf_counter()
            boxes, count = detector.predict_boxes(
                frame, cfg["ap_conf"], cfg["nms_iou"], regions=tiles,
                merge_iou=slicing["merge_iou"] if slicing else 0.5)
            end = perf_counter()
            record = dict(file=path.name, size=image.size, gray=brightness, gt=gt, pred=boxes,
                          tiles=len(tiles) if tiles else 1, candidates=count,
                          inference_ms=(end-ready)*1000, total_ms=(end-start)*1000)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            if i % 100 == 0 or i == len(files):
                print(split, name, i, "/", len(files), flush=True)
    target.with_suffix(".tmp").replace(target)


def candidates(cfg):
    for i in range(5):
        yield f"E{i}", {"experiment": f"E{i}"}
    for threshold in cfg["merge_candidates"]:
        yield f"E5_{threshold}", {"experiment": "E5", "merge_iou": threshold}


def start(cfg):
    out = ROOT / cfg["output"] / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    weights = ROOT / cfg["weights"]
    save(out / "config.json", cfg)
    save(out / "environment.json", dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
         torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__,
         device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         imgsz=960, rect=False, batch=1))
    print(out, flush=True)
    return out


def warmup(cfg):
    detector = Detector(ROOT / cfg["weights"])
    image, _ = sample(images(cfg, "val")[0])
    for _ in range(3):
        detector.predict_boxes(image, cfg["ap_conf"], cfg["nms_iou"])
    return detector


def validate(cfg, out, detector):
    for name, params in candidates(cfg):
        if not (out / "val" / name / "predictions.jsonl").exists():
            predict_split(detector, cfg, "val", name, params, out)


def freeze(cfg, out):
    path = out / "frozen.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = evaluate(out, "val", [name for name, _ in candidates(cfg)])
    best_filter = max(rows[1:5], key=lambda r: r["map50_95"])["run"]
    best_merge = max(rows[5:], key=lambda r: r["map50_95"])["run"]
    threshold = dict(candidates(cfg))[best_merge]["merge_iou"]
    runs = {f"E{i}": {"experiment": f"E{i}"} for i in range(5)}
    runs["E5"] = {"experiment": "E5", "merge_iou": threshold}
    runs["E6"] = {"experiment": "E6", "merge_iou": threshold, "sahi_filter": best_filter}
    frozen = dict(config=cfg, runs=runs, selection="max validation mAP50-95; first wins ties")
    save(path, frozen)
    print("Locked E6:", best_filter, "SAHI merge IoU:", threshold, flush=True)
    return frozen


def test_split(out, detector):
    frozen = json.loads((out / "frozen.json").read_text())
    cfg = frozen["config"]
    if cfg != json.loads((out / "config.json").read_text()):
        raise ValueError("Frozen configuration mismatch")
    for name, params in frozen["runs"].items():
        if not (out / "test" / name / "predictions.jsonl").exists():
            predict_split(detector, cfg, "test", name, params, out)
    evaluate(out, "test", frozen["runs"])


def write_protocol(out):
    frozen = json.loads((out / "frozen.json").read_text())
    cfg = frozen["config"]
    selected = frozen["runs"]["E6"]
    protocol = f"""# P3.5 · Quy trình đánh giá YOLO11m

Dùng cùng trọng số cho mọi cấu hình. Tệp `environment.json` ghi thiết bị và mã SHA-256
của trọng số. Các tham số được lưu trong `frozen.json` trước khi chấm test.

- E0 dùng ảnh gốc. E1 dùng Bilateral, E2 dùng CLAHE trên kênh L, E3 dùng Gamma,
  E4 dùng Bilateral rồi CLAHE. E5 chia vùng trên ảnh gốc. E6 áp dụng {selected['sahi_filter']}
  trước khi chia vùng.
- Chọn bộ lọc tốt nhất trong E1–E4 và chọn riêng ngưỡng ghép theo mAP50–95
  của E5 trên validation. NMS giữa các vùng theo từng lớp có IoU {selected['merge_iou']}.
  SAHI chỉ chạy trên các vùng, không cộng thêm lượt suy luận toàn ảnh.
- `val/summary.csv` và `test/summary.csv` tổng hợp điểm. Các chỉ số dạng tỉ lệ có thang 0–1.
  mAP dùng các dự đoán từ confidence {cfg['ap_conf']}, NMS YOLO {cfg['nms_iou']}.
  Ghép hộp một-một theo thứ tự confidence giảm dần, cùng lớp, IoU từ 0,50 tới 0,95 bước 0,05.
- Precision, Recall và Macro F1 lấy trung bình từng lớp có nhãn thật ở confidence
  {cfg['fixed_conf']}, IoU ≥ 0,5. Lớp có nhãn nhưng không phát hiện được có điểm 0.
  Accuracy phân loại và Mean IoU dùng các cặp ghép không xét lớp ở cùng ngưỡng.
  Đọc cùng cột matched vì hai chỉ số này loại hộp không ghép được.
- Recall nhóm tính theo số hộp đúng lớp trên tổng số hộp thật trong nhóm.
  Biển nhỏ có diện tích dưới {cfg['small_area_px']} px² ở kích thước gốc.
  Ảnh tối có mức xám trung bình dưới {cfg['dark_mean_gray']}/255.
- inference_ms gồm suy luận và ghép vùng. total_ms gồm cả tiền xử lý và lập vùng,
  loại thời gian đọc tệp, ghi kết quả và tính điểm. FPS = 1000 / total_ms trung bình.
  Đo từng ảnh sau ba lượt khởi động ở ngưỡng phục vụ tính AP.
- Mỗi cấu hình có dự đoán và nhãn xyxy theo pixel gốc trong `predictions.jsonl`,
  điểm theo lớp trong `per_class.csv`, ma trận hàng thật, cột dự đoán trong `confusion.csv`.
  Trong `curves.csv`, bốn cột đầu biểu diễn chỉ số theo confidence, hai cột cuối là
  đường Precision–Recall ở IoU 0,5.
- `quality.csv` và `quality_per_image.csv` đo riêng PSNR (dB) và SSIM trên ảnh xám.
  Dùng ảnh test gốc làm tham chiếu, thêm nhiễu Gaussian độc lập từng kênh RGB với
  seed {cfg['seed']}, cùng mẫu nhiễu khi đổi sigma. So ảnh nhiễu và ảnh đã lọc Bilateral
  với cùng ảnh gốc. SSIM dùng cửa sổ Gaussian 11×11, sigma 1,5, bỏ viền 5 px.
"""
    (out / "protocol.md").write_text(protocol, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--resume", type=Path, help="Continue an existing run with its saved parameters")
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        cfg = json.loads((out / "config.json").read_text())
        environment = json.loads((out / "environment.json").read_text())
        if hashlib.sha256((ROOT / cfg["weights"]).read_bytes()).hexdigest() != environment["weights_sha256"]:
            raise ValueError("Model weights changed")
    else:
        cfg = yaml.safe_load(args.config.read_text("utf8"))
        out = start(cfg)
    detector = warmup(cfg)
    if not (out / "frozen.json").exists():
        validate(cfg, out, detector)
        freeze(cfg, out)
    test_split(out, detector)
    from scripts.image_quality import measure_quality
    measure_quality(out)
    write_protocol(out)


if __name__ == "__main__":
    main()
