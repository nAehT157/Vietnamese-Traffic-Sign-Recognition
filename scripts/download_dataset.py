from pathlib import Path

import kagglehub


PROJECT_DIR = Path(__file__).resolve().parents[1]
VERSION_DIR = (
    PROJECT_DIR
    / "dataset"
    / "maitam"
    / "vietnamese-traffic-signs"
    / "versions"
    / "8"
)
VERSION_DIR.mkdir(parents=True, exist_ok=True)

path = kagglehub.dataset_download(
    "maitam/vietnamese-traffic-signs/versions/8",
    output_dir=str(VERSION_DIR),
)

archive_dir = VERSION_DIR / "archive"
if not archive_dir.is_dir():
    raise FileNotFoundError(f"Không tìm thấy: {archive_dir}")

print("Dataset downloaded to:", path)