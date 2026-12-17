"""Stage 3.5: run all Node frontend tests (node --test frontend/tests/*.test.mjs)."""
from __future__ import annotations

import glob
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "preprocessing_output" / "stage3_5_c2_audit_fixes"


def main() -> int:
    test_files = sorted(glob.glob(str(PROJECT / "frontend" / "tests" / "*.test.mjs")))
    cmd = ["node", "--test", *test_files]
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    output = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    log_path = STAGE / "node_tests.log"
    STAGE.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")

    def _find(label: str) -> int | None:
        m = re.search(rf"ℹ\s+{label}\s+(\d+)", output)
        return int(m.group(1)) if m else None

    tests_n = _find("tests")
    pass_n = _find("pass")
    fail_n = _find("fail")
    cancelled_n = _find("cancelled")
    skipped_n = _find("skipped")
    todo_n = _find("todo")
    summary_line = f"tests {tests_n} / pass {pass_n} / fail {fail_n}"
    payload = {
        "schema": "stage3_5.c2-audit-fixes.node-tests.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "command": "node --test frontend/tests/*.test.mjs",
        "exit_code": proc.returncode,
        "tests": tests_n,
        "pass": pass_n,
        "fail": fail_n,
        "cancelled": cancelled_n,
        "skipped": skipped_n,
        "todo": todo_n,
        "log": str(log_path.relative_to(PROJECT)).replace("\\", "/"),
        "summary_line": summary_line,
    }
    out = STAGE / "node_test_results.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if proc.returncode == 0 and fail_n == 0 and tests_n == pass_n else 1


if __name__ == "__main__":
    raise SystemExit(main())
