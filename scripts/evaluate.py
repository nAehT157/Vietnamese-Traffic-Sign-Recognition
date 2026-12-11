"""CLI đánh giá VN-TSR.

Subcommands:
  detector        mAP trên official82/test
  classifier-real Crop thật official82/val
  crop-enhance    Đánh giá tăng cường crop
  benchmark       Đo tốc độ pipeline opencv/yolo/hybrid
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts._impl import (  # noqa: E402
    benchmark_pipeline,
    eval_cls257_real,
    eval_crop_enhance,
    eval_official82,
)

COMMANDS = {
    "detector": (eval_official82.main, "mAP official82/test"),
    "classifier-real": (eval_cls257_real.main, "Crop thật official82/val"),
    "crop-enhance": (eval_crop_enhance.main, "Đánh giá tăng cường crop"),
    "benchmark": (benchmark_pipeline.main, "Đo tốc độ pipeline"),
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Lệnh không hợp lệ: {command}")
        print("Dùng --help để xem danh sách.")
        raise SystemExit(2)
    if len(sys.argv) > 2 and sys.argv[2] in ("-h", "--help"):
        print(COMMANDS[command][1])
        return
    if len(sys.argv) > 2 and sys.argv[2] in ("-h", "--help"):
        print(COMMANDS[command][1])
        return
    sys.argv = [f"{Path(sys.argv[0]).name} {command}", *sys.argv[2:]]
    COMMANDS[command][0]()


if __name__ == "__main__":
    main()
