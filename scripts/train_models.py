"""CLI huấn luyện VN-TSR.

Subcommands:
  detector    Train YOLO11s trên official82
  clean-ext   Fine-tune detector trên tập clean mở rộng
  classifier  Train classifier QCVN (344 lớp, khóa fliplr/flipud/erasing)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts._impl import train_clean_ext, train_official82, train_qcvn257_cls  # noqa: E402

COMMANDS = {
    "detector": (train_official82.main, "Train YOLO11s official82"),
    "clean-ext": (train_clean_ext.main, "Fine-tune detector clean-ext"),
    "classifier": (train_qcvn257_cls.main, "Train classifier QCVN"),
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
