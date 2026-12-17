"""Stage 3.4: run all 28 backend CPU test files (excluding test_fix_08_recognition.py)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests"
LOGS = STAGE / "backend_test_logs"
TESTS = PROJECT / "backend" / "tests"
EXCLUDED = {"test_fix_08_recognition.py"}


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [p for p in TESTS.glob("test_*.py") if p.name not in EXCLUDED],
        key=lambda p: p.name,
    )
    if len(files) != 28:
        raise RuntimeError(
            f"Expected 28 backend tests, found {len(files)}: {[p.name for p in files]}"
        )
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["VISION_DEVICE"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    results = []
    for i, test_file in enumerate(files, 1):
        started = time.perf_counter()
        print(f"[{i}/{len(files)}] running {test_file.name} ...", flush=True)
        status = "PASS"
        exit_code = None
        timed_out = False
        try:
            proc = subprocess.run(
                [sys.executable, str(test_file)],
                cwd=str(PROJECT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1800,
            )
            exit_code = proc.returncode
            output = (proc.stdout or "") + (
                "\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""
            )
            if exit_code != 0:
                status = "FAIL"
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            status = "TIMEOUT"
            output = (
                exc.stdout
                if isinstance(exc.stdout, str)
                else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            )
            output += "\n--- TIMEOUT after 1800s ---\n"
            output += (
                exc.stderr
                if isinstance(exc.stderr, str)
                else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
            )
        duration = time.perf_counter() - started
        log_path = LOGS / f"{test_file.name}.log"
        log_path.write_text(
            f"# file: {test_file.relative_to(PROJECT)}\n# exit_code: {exit_code}\n"
            f"# status: {status}\n# duration_s: {duration:.2f}\n\n{output}\n",
            encoding="utf-8",
        )
        tail = [ln for ln in output.splitlines() if ln.strip()][-8:]
        results.append({
            "file": test_file.name,
            "status": status,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_s": round(duration, 2),
            "log": str(log_path.relative_to(PROJECT)).replace("\\", "/"),
            "tail": tail,
        })
        print(
            f"    -> {status} exit={exit_code} ({duration:.1f}s) | "
            f"{tail[-1] if tail else ''}",
            flush=True,
        )

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    timed = sum(1 for r in results if r["status"] == "TIMEOUT")
    summary = {
        "schema": "stage3_4.real-bugs-and-c2-tests.backend-tests.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "env": {"VISION_DEVICE": "cpu", "CUDA_VISIBLE_DEVICES": ""},
        "total_files": len(files),
        "excluded_files": sorted(EXCLUDED),
        "excluded_reason": (
            "test_fix_08_recognition.py excluded per Stage 3.1/3.2 recorded historical "
            "exception and the Stage 3.4 prompt allowance; all other 28 test_*.py files "
            "were run on C2 (including the 7 unpinned files and the new Stage 3.4 test)."
        ),
        "pass_count": passed,
        "fail_count": failed,
        "timeout_count": timed,
        "results": results,
    }
    out = STAGE / "backend_test_results.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SUMMARY] PASS={passed} FAIL={failed} TIMEOUT={timed} / {len(files)} -> {out}")
    return 0 if passed == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
