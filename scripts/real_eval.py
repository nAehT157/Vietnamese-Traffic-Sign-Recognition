"""CLI đánh giá trên ảnh thật VN-TSR.

Subcommands:
  propose     Sinh đề xuất nhãn cho ảnh mới
  review      Dựng review.html để duyệt nhãn
  run         Chạy đánh giá end-to-end trên real_eval
  crossroute  Đánh giá cross-route
  hardcase    Dựng bundle hard-case (auto + pole_4signs)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts._impl import (  # noqa: E402
    build_hardcase_bundle,
    real_eval_crossroute,
    real_eval_propose,
    real_eval_review,
    real_eval_run,
)

COMMANDS = {
    "propose": (real_eval_propose.main, "Sinh đề xuất nhãn"),
    "review": (real_eval_review.main, "Dựng review.html"),
    "run": (real_eval_run.main, "Đánh giá real_eval end-to-end"),
    "crossroute": (real_eval_crossroute.main, "Đánh giá cross-route"),
    "hardcase": (build_hardcase_bundle.main, "Dựng bundle hard-case"),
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
