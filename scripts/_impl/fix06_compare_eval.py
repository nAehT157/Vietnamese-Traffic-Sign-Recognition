"""Fix 06 CLI: validate saved evaluation provenance and block unfair comparisons.

Modes:
  * single saved payload (--left-json only): validates its evaluation_context
    against current code/defaults (legacy missing context -> blocked).
  * two saved payloads (--left-json + --right-json): compares both contexts,
    allowing only explicitly registered A/B differences (--allow-param-diff /
    --allow-context-diff).  Missing or mismatched flags/model/manifest/code
    version block the comparison.

Never modifies input JSON.  Writes a small compatibility JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl.fix06_eval_context import (  # noqa: E402
    compare_contexts,
    context_from_eval_payload,
    validate_saved_payload,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fix 06 evaluation compatibility gate")
    parser.add_argument("--left-json", required=True)
    parser.add_argument("--right-json", default="")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--allow-param-diff", action="append", default=[])
    parser.add_argument("--allow-context-diff", action="append", default=[])
    args = parser.parse_args(argv)

    left_path = Path(args.left_json)
    left = json.loads(left_path.read_text(encoding="utf-8"))
    if args.right_json:
        right_path = Path(args.right_json)
        right = json.loads(right_path.read_text(encoding="utf-8"))
        left_ctx = context_from_eval_payload(left)
        right_ctx = context_from_eval_payload(right)
        blockers: list[str] = []
        if left_ctx is None:
            blockers.append("missing_evaluation_context_in_left")
        if right_ctx is None:
            blockers.append("missing_evaluation_context_in_right")
        if left_ctx is not None and right_ctx is not None:
            cmp = compare_contexts(
                left_ctx, right_ctx,
                allowed_param_diffs=args.allow_param_diff,
                allowed_context_diffs=args.allow_context_diff,
            )
            blockers.extend(cmp["blockers"])
            warnings = cmp["warnings"]
            param_diffs = cmp["param_diffs"]
            context_diffs = cmp["context_diffs"]
        else:
            warnings, param_diffs, context_diffs = [], {}, {}
        report = {
            "mode": "fix06-compare-two-eval-json",
            "left_json": str(left_path),
            "right_json": str(args.right_json),
            "ok": not blockers,
            "blockers": sorted(set(blockers)),
            "warnings": warnings,
            "param_diffs": param_diffs,
            "context_diffs": context_diffs,
            "registered_allowed_param_diffs": args.allow_param_diff,
            "registered_allowed_context_diffs": args.allow_context_diff,
        }
    else:
        validation = validate_saved_payload(
            left,
            allowed_param_diffs=args.allow_param_diff,
            allowed_context_diffs=args.allow_context_diff,
        )
        report = {
            "mode": "fix06-validate-saved-eval-json-vs-current",
            "left_json": str(left_path),
            "ok": validation["ok"],
            "blockers": validation["blockers"],
            "warnings": validation["warnings"],
            "param_diffs": validation["param_diffs"],
            "context_diffs": validation["context_diffs"],
            "source_context_present": validation.get("source_context") is not None,
            "source_context_summary": {
                k: (validation.get("source_context") or {}).get(k)
                for k in (
                    "detector_sha256", "classifier_sha256", "code_fingerprint",
                    "data_yaml_sha256", "manifest_sha256", "split",
                    "resolved_params",
                )
            } if validation.get("source_context") else None,
            "recomputed_context_summary": {
                k: (validation.get("recomputed_context") or {}).get(k)
                for k in (
                    "detector_sha256", "classifier_sha256", "code_fingerprint",
                    "data_yaml_sha256", "manifest_sha256", "split",
                    "resolved_params",
                )
            },
        }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "blockers": report["blockers"], "out_json": str(out)}, ensure_ascii=False))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
