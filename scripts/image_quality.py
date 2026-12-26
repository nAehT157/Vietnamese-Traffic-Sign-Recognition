"""Compare Gaussian corruption and bilateral denoising against the same clean frames."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.evaluate import ROOT, table
from src.preprocessing import filter_settings, preprocess


def quality(reference, candidate):
    """PSNR and mean SSIM on 8-bit grayscale, valid 11x11 Gaussian windows."""
    x, y = reference.astype(np.float64), candidate.astype(np.float64)
    mse = np.mean((x - y) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse) if mse else float("inf")

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)[5:-5, 5:-5]

    a, b = blur(x), blur(y)
    var_x, var_y = blur(x*x) - a*a, blur(y*y) - b*b
    covariance = blur(x*y) - a*b
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    luminance = (2*a*b + c1) / (a*a + b*b + c1)
    contrast_structure = (2*covariance + c2) / (var_x + var_y + c2)
    return psnr, np.mean(luminance * contrast_structure)


def measure_quality(out: Path):
    cfg = json.loads((out / "frozen.json").read_text())["config"]
    settings = filter_settings({**cfg["filters"], "experiment": "E1"})
    rng = np.random.default_rng(cfg["seed"])
    files = [json.loads(line)["file"] for line in
             (out / "test/E0/predictions.jsonl").read_text().splitlines()]
    folder = ROOT / cfg["dataset"] / "images/test"
    rows = []
    for i, name in enumerate(files, 1):
        with Image.open(folder / name) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
            clean = np.asarray(image.convert("L"))
        noise = rng.standard_normal(rgb.shape, dtype=np.float32)
        for sigma in cfg["noise_sigma"]:
            noisy = Image.fromarray(np.clip(np.rint(rgb + sigma*noise), 0, 255).astype(np.uint8))
            restored = preprocess(noisy, settings)["S1"]
            for stage, frame in (("noisy", noisy), ("bilateral", restored)):
                psnr, ssim = quality(clean, np.asarray(frame.convert("L")))
                rows.append(dict(file=name, sigma=sigma, stage=stage, psnr_db=psnr, ssim=ssim))
        if i % 50 == 0:
            print("Quality", i, "/", len(files), flush=True)
    table(out / "quality_per_image.csv", rows)
    summary = []
    for sigma in cfg["noise_sigma"]:
        for stage in ("noisy", "bilateral"):
            subset = [r for r in rows if r["sigma"] == sigma and r["stage"] == stage]
            summary.append(dict(sigma=sigma, stage=stage, images=len(subset),
                                psnr_db=np.mean([r["psnr_db"] for r in subset]),
                                ssim=np.mean([r["ssim"] for r in subset])))
    table(out / "quality.csv", summary)
