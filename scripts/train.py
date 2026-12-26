"""Kiem tra mac dinh. Chi huan luyen khi truyen --train tren mot GPU."""
import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import Counter
from copy import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import ultralytics
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import EpochMetrics

DATA = ROOT / "configs/dataset.yaml"
CONFIG = ROOT / "configs/train.yaml"
CONF = 0.25  # Chi dung cho cac chi so bo sung, khong cat du doan khi tinh mAP.


class SignValidator(DetectionValidator):
    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if self.training:
            self.shapes[str(tuple(batch["img"].shape))] += 1
        return batch

    def init_metrics(self, model):
        super().init_metrics(model)
        self.extra = EpochMetrics(conf=CONF)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, pred in enumerate(preds):
            gt = self._prepare_batch(index, batch)
            self.extra.update(pred, gt["bboxes"], gt["cls"])

    def get_stats(self):
        stats = super().get_stats()
        # Average per-class F1 at the same confidence used for YOLO precision and recall.
        f1 = self.metrics.box.f1
        stats["metrics/F1_macro(B)"] = float(f1.mean()) if len(f1) else float("nan")
        stats.update({f"fixed/{k}": v for k, v in self.extra.compute().items()})
        return stats


class SignTrainer(DetectionTrainer):
    def get_validator(self):
        self.shapes = Counter()
        validator = SignValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                  _callbacks=self.callbacks)
        validator.shapes = Counter()
        return validator

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        self.shapes[str(tuple(batch["img"].shape))] += 1
        return batch

    def save_metrics(self, metrics):
        # Do tu dau epoch den khi ket thuc validation, truoc khi luu trong so.
        metrics["epoch_seconds"] = time.time() - self.epoch_time_start
        metrics["peak_vram_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        metrics["fitness"] = self.fitness
        super().save_metrics(metrics)
        torch.cuda.reset_peak_memory_stats(self.device)


def check_data():
    data = yaml.safe_load(DATA.read_text(encoding="utf-8"))
    if set(data["names"]) != set(range(52)):
        raise ValueError("Can du 52 ma lop tu 0 den 51")
    report = ROOT / "outputs/eda/split"
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    with (report / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 3191 or len({r["image"] for r in rows}) != len(rows):
        raise ValueError("Danh sach anh sai hoac trung")
    for key in ("phash_group", "group"):
        owners = {}
        for r in rows:
            if owners.setdefault(r[key], r["split"]) != r["split"]:
                raise ValueError(f"Trung nhom {key}: {r[key]}")
    for split, count in (("train", 2553), ("val", 319), ("test", 319)):
        images = (DATA.parent / data[split]).resolve()
        labels = images.parents[1] / "labels" / split
        expected = {r["image"] for r in rows if r["split"] == split}
        if len(expected) != count or expected != {p.name for p in images.glob("*.jpg")}:
            raise ValueError(f"Sai danh sach anh {split}")
        if {Path(n).stem for n in expected} != {p.stem for p in labels.glob("*.txt")}:
            raise ValueError(f"Sai danh sach nhan {split}")
        if split != "test":
            boxes, classes = 0, set()
            for path in labels.glob("*.txt"):
                lines = path.read_text(encoding="utf-8-sig").splitlines()
                if not lines:
                    raise ValueError(f"Nhan rong: {path}")
                for line in lines:
                    k, *coords = line.split()
                    x, y, w, h = map(float, coords)
                    if not (int(k) in data["names"] and 0 <= x-w/2 < x+w/2 <= 1+1e-9
                            and 0 <= y-h/2 < y+h/2 <= 1+1e-9):
                        raise ValueError(f"Nhan sai: {path}")
                    classes.add(int(k))
                    boxes += 1
            info = summary["splits"][split]
            if boxes != info["boxes"] or classes != set(data["names"]) - set(info["missing"]):
                raise ValueError(f"Sai thong ke {split}")
        print(f"{split}: {count} anh, danh sach va nhan khop")
    return summary["splits"]


def plot_extra(folder):
    with (folder / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, (title, keys) in zip(axes.flat, [
        (f"Matched detections (conf >= {CONF})", ["fixed/accuracy", "fixed/mean_iou"]),
        ("YOLO validation", ["metrics/precision(B)", "metrics/recall(B)", "metrics/F1_macro(B)"]),
        ("Matched boxes", ["fixed/matched"]),
        ("Learning rate", [k for k in rows[0] if k.startswith("lr/")]),
    ]):
        for key in keys:
            ax.plot(epochs, [float(r[key]) for r in rows], label=key.split("/")[-1], marker=".", ms=3)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(folder / "validation_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/training")
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if args.batch is not None:
        if args.batch < 1:
            parser.error("Batch phai la so duong")
        cfg["batch"] = args.batch
    cfg.update(data=str(DATA), project=str(args.output.resolve()), name="yolo11m", device=0)
    get_cfg(overrides=cfg)
    splits = check_data()
    print("Ultralytics", ultralytics.__version__, "Torch", torch.__version__, "CUDA", torch.version.cuda)
    if not args.train:
        print("Kiem tra xong. Chua tai trong so hay huan luyen.")
        return
    if not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Can chay voi mot GPU CUDA")
    trainer = SignTrainer(overrides=cfg)
    folder = trainer.save_dir
    run = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
               ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0), splits=splits,
               fixed_confidence=CONF, match_iou=0.5, settings=cfg)
    metadata = folder / "run.json"
    metadata.write_text(json.dumps(run, indent=2), encoding="utf-8")
    start = time.perf_counter()
    trainer.train()
    run.update(total_seconds=time.perf_counter() - start, best_epoch=trainer.stopper.best_epoch,
               best_fitness=float(trainer.best_fitness), actual_batch=trainer.batch_size,
               train_shapes=trainer.shapes, val_shapes=trainer.validator.shapes)
    metadata.write_text(json.dumps(run, indent=2), encoding="utf-8")
    plot_extra(folder)
    print("Ket qua:", folder)


if __name__ == "__main__":
    main()
