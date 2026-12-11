"""CLI dựng dữ liệu VN-TSR.

Subcommands:
  official82      Dựng split official82
  official82-aug  Bổ sung/augment lớp hiếm cho official82
  clean-ext       Dựng tập clean mở rộng từ external_train
  qcvn-library    Sinh toàn bộ PNG QCVN còn thiếu vào assets/qcvn
  value-templates Sinh template các lớp giá trị số (P.127/P.115/…)
  cls             Dựng dataset classifier (index + 6 mã ngoài + giá trị + background)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts._impl import (  # noqa: E402
    build_clean_ext_dataset,
    build_missing_qcvn_templates,
    build_official82,
    build_qcvn257_cls,
    build_qcvn_library,
    build_value_templates,
    prepare_official82_aug,
)


def _qcvn_library() -> None:
    build_qcvn_library.main()
    build_missing_qcvn_templates.main()
    build_value_templates.main()


COMMANDS = {
    "official82": (build_official82.main, "Dựng split official82"),
    "official82-aug": (prepare_official82_aug.main, "Bổ sung/augment lớp hiếm"),
    "clean-ext": (build_clean_ext_dataset.main, "Tập clean mở rộng từ external_train"),
    "qcvn-library": (_qcvn_library, "Sinh PNG QCVN còn thiếu"),
    "value-templates": (build_value_templates.main, "Template lớp giá trị số"),
    "cls": (build_qcvn257_cls.main, "Dataset classifier"),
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
    module = COMMANDS[command][0]
    if len(sys.argv) > 2 and sys.argv[2] in ("-h", "--help"):
        print(COMMANDS[command][1])
        return
    sys.argv = [f"{Path(sys.argv[0]).name} {command}", *sys.argv[2:]]
    module()


if __name__ == "__main__":
    main()
