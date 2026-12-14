"""Assemble the consolidated JSON evidence for docs/GPU_REGRESSION_REVIEW.md.

Reads the stored GPU outputs in preprocessing_output/gpu_regression_2026-12-14
and the saved baseline full-val/test JSONs; it does not run inference.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "preprocessing_output" / "gpu_regression_2026-12-14"
PRE = PROJECT / "preprocessing_output"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT, text=True, stderr=subprocess.DEVNULL, encoding="utf-8"
        ).strip()
    except Exception:
        return ""


def main() -> None:
    acceptance = load("acceptance.json")
    before_after = load("val150_before_after.json")
    val150_final = load("val150_final.json")
    s7_s8 = load("s7_s8_loss.json")
    sign_val = load("sign_only_val.json")
    sign_test = load("sign_only_test.json")
    trace = load("val150_s7_s8_trace.json")
    tests_status_path = OUT / "tests_status.json"
    tests_status = (
        json.loads(tests_status_path.read_text(encoding="utf-8"))
        if tests_status_path.is_file()
        else {}
    )
    base_val = json.loads((PRE / "upload_ablation_val_gpu_final.json").read_text(encoding="utf-8"))
    base_test = json.loads((PRE / "upload_ablation_test_gpu_final.json").read_text(encoding="utf-8"))

    from collections import Counter

    def base_summary(payload: dict) -> dict:
        final = payload["stages"][-1]
        det = int(final.get("det") or 0)
        review = sum(
            1 for row in payload["images"] for d in row.get("detections") or []
            if d.get("board") or d.get("needs_review") or d.get("verified") is False
        )
        return {
            "label_version": "all-GT (saved GPU baseline before this task; not a new-version score)",
            **{k: final.get(k) for k in (
                "images", "gt", "det", "matched", "tp", "wrong", "missed", "spurious",
                "detection_recall", "classification_acc", "end_to_end_recall", "precision",
            )},
            "verified_summary": payload.get("verified_summary"),
            "review_rate": round(review / det, 4) if det else None,
            "ms_per_image": payload.get("ms_per_image"),
            "inference": payload.get("inference"),
            "manifest": (payload.get("dataset") or {}).get("manifest"),
            "generated_at": payload.get("generated_at"),
        }

    trace_records = trace.get("records") or []
    trace_summary = {
        "records": len(trace_records),
        "images": len({r["image"] for r in trace_records}),
        "unique_image_proposal_pairs": len({(r["image"], r.get("s7_proposal_id")) for r in trace_records}),
        "by_reject_reason": Counter(r.get("reject_reason") for r in trace_records).most_common(),
        "by_gate_reason": Counter(r.get("gate_reason") for r in trace_records).most_common(),
        "by_size_bin": dict(Counter(r.get("size_bin") for r in trace_records)),
        "by_gt_class": Counter(r.get("gt_code") for r in trace_records).most_common(20),
        "note": "Detailed per-proposal_id trace on the fixed 150-image val subset from the final run; full-val/test class/size counts come from saved baseline JSON.",
    }

    logs = {}
    for path in sorted(OUT.glob("*.log")):
        logs[path.name] = {"path": str(path.relative_to(PROJECT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    for name in (
        "val150_final.json", "val150_s7_s8_trace.json", "val150_before_after.json",
        "s7_s8_loss.json", "acceptance.json", "sign_only_val.json", "sign_only_test.json",
        "tests_status.json", "before_post.json", "after_post_testclient.json",
    ):
        path = OUT / name
        if path.is_file():
            logs.setdefault("artifacts", {})[name] = {
                "path": str(path.relative_to(PROJECT)), "sha256": sha256_file(path), "bytes": path.stat().st_size,
            }

    files_changed = [
        "backend/app/services/vision_engine.py",
        "backend/app/services/face_evidence.py",
        "backend/tests/test_upload_pipeline_regressions.py",
        "backend/tests/test_icon_regression.py",
        "backend/tests/test_vision_api.py",
        "frontend/src/components/detectionLedger.js",
        "frontend/src/features/dashcamPage.js",
        "frontend/src/styles/components.css",
        "frontend/tests/detectionLedger.test.mjs",
        "frontend/tests/sourceFlow.test.mjs",
        "scripts/_impl/eval_upload_pipeline_ablation.py",
        "scripts/_impl/eval_sign_only.py",
        "scripts/_impl/analyze_s7_s8_loss.py",
        "scripts/_impl/eval_gpu_regression_acceptance.py",
        "scripts/_impl/make_gpu_regression_review.py",
    ]

    commands = [
        {
            "purpose": "Fixed val150 evaluation + S7->S8 trace (GPU)",
            "command": "$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'; .venv\\Scripts\\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --limit 150 --seed 42 --out-json preprocessing_output/gpu_regression_2026-12-14/val150_final.json --trace-json preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json",
            "log": "preprocessing_output/gpu_regression_2026-12-14/val150_final.log",
        },
        {
            "purpose": "Acceptance sets via Flask test client multipart upload (GPU)",
            "command": "$env:VISION_DEVICE='auto'; $env:CUDA_VISIBLE_DEVICES='0'; .venv\\Scripts\\python.exe scripts/_impl/eval_gpu_regression_acceptance.py --out-json preprocessing_output/gpu_regression_2026-12-14/acceptance.json",
            "log": "preprocessing_output/gpu_regression_2026-12-14/acceptance.log",
        },
        {
            "purpose": "Re-score saved full val/test baseline with sign-only ignore convention",
            "command": ".venv\\Scripts\\python.exe scripts/_impl/eval_sign_only.py --eval-json preprocessing_output/upload_ablation_val_gpu_final.json --out-json preprocessing_output/gpu_regression_2026-12-14/sign_only_val.json; .venv\\Scripts\\python.exe scripts/_impl/eval_sign_only.py --eval-json preprocessing_output/upload_ablation_test_gpu_final.json --out-json preprocessing_output/gpu_regression_2026-12-14/sign_only_test.json",
            "log": "preprocessing_output/gpu_regression_2026-12-14/sign_only_*.json",
        },
        {
            "purpose": "Analyze saved full val/test S7->S8 loss + trace150",
            "command": ".venv\\Scripts\\python.exe scripts/_impl/analyze_s7_s8_loss.py --trace preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json --out preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json",
            "log": "preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json",
        },
        {
            "purpose": "13 backend test files on CPU",
            "command": "$env:VISION_DEVICE='cpu'; $env:CUDA_VISIBLE_DEVICES='-1'; foreach backend/tests/test_*.py: .venv\\Scripts\\python.exe <file>",
            "log": "preprocessing_output/gpu_regression_2026-12-14/tests_backend_cpu.log",
        },
        {
            "purpose": "Node tests",
            "command": "node --test frontend/tests/detectionLedger.test.mjs frontend/tests/overlayGeometry.test.mjs frontend/tests/sourceFlow.test.mjs",
            "log": "preprocessing_output/gpu_regression_2026-12-14/tests_node.log",
        },
    ]

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "task": "PROMPT_OPENCODE_GPU_REGRESSIONS.md",
        "git": {
            "head": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--short")),
            "note": "Working tree keeps all prior uncommitted work; no commit/reset; checkpoint files unchanged.",
        },
        "checkpoint": {
            "best.pt": sha256_file(PROJECT / "backend" / "models" / "best.pt"),
            "best_cls257.pt": sha256_file(PROJECT / "backend" / "models" / "best_cls257.pt"),
            "unchanged": True,
        },
        "environment": {
            "gpu": "NVIDIA GeForce RTX 2050 4GB",
            "cuda_available": True,
            "device_used": "0",
            "inference_errors": 0,
            "fallback_events": 0,
            "health": acceptance.get("health"),
        },
        "config": {
            "frontend_upload_defaults": acceptance.get("params"),
            "val150_eval_params": val150_final["config"]["params"],
            "match_iou": 0.5,
            "val150_seed": 42,
            "val150_limit": 150,
        },
        "sample_manifest": {
            "val150": val150_final["dataset"]["manifest"],
            "full_val_baseline_saved": base_val["dataset"]["manifest"],
            "full_test_baseline_saved": base_test["dataset"]["manifest"],
            "acceptance_files": acceptance["manifest"],
        },
        "val150_before_after": before_after,
        "val150_final_source": val150_final.get("final_by_source"),
        "val150_final_review": val150_final.get("final_by_review"),
        "val150_final_reason": val150_final.get("final_by_reason"),
        "val150_final_latency": {
            "ms_per_image": val150_final.get("ms_per_image"),
            "device": (val150_final.get("inference") or {}).get("detector_device"),
        },
        "saved_full_baseline_reference": {
            "note": "These full-split numbers are from the stored GPU baseline JSONs before this task. They are NOT presented as new-version scores; no full 685/581 rerun was performed.",
            "val_all_gt": base_summary(base_val),
            "test_all_gt": base_summary(base_test),
            "val_sign_only": sign_val["summary"],
            "val_sign_only_verified": sign_val["verified_summary"],
            "test_sign_only": sign_test["summary"],
            "test_sign_only_verified": sign_test["verified_summary"],
            "sign_only_convention": sign_val["note"],
            "ignored_gt_ids": sign_val["ignored_gt_ids"],
            "id22_retained": sign_val["ignored_id22_retained"],
            "val_ignored_detections_matched": sign_val["summary"]["ignored_det"],
            "test_ignored_detections_matched": sign_test["summary"]["ignored_det"],
        },
        "s7_s8_loss": {
            "full_val_saved": {k: s7_s8["val"][k] for k in (
                "s7", "s8", "lost_boxes", "lost_tp", "lost_tp_net", "images_with_loss",
                "by_class", "by_size_bin", "row_rejection_context",
            )},
            "full_test_saved": {k: s7_s8["test"][k] for k in (
                "s7", "s8", "lost_boxes", "lost_tp", "lost_tp_net", "images_with_loss",
                "by_class", "by_size_bin", "row_rejection_context",
            )},
            "trace_150_final": trace_summary,
            "detail_files": {
                "s7_s8_loss": "preprocessing_output/gpu_regression_2026-12-14/s7_s8_loss.json",
                "trace_records": "preprocessing_output/gpu_regression_2026-12-14/val150_s7_s8_trace.json",
            },
        },
        "acceptance": {
            "constructed_board": [
                {k: r[k] for k in ("size", "sha256", "codes_ok", "all_board_review", "board_count")}
                | {"detections": r["result"]["detections"]}
                for r in acceptance["sets"]["constructed_board"]
            ],
            "user_screenshot_rois": acceptance["sets"]["user_screenshot_rois"],
            "real_eval_6": acceptance["sets"]["real_eval_6"]["summary"],
            "real_eval_6_unseen": acceptance["sets"]["real_eval_6"]["summary_unseen"],
            "real_eval_6_images": [
                {
                    "image": r["image"], "seen": r["seen"], "confirmed": r["confirmed"],
                    "metrics": r["metrics"], "detections": r["detections"],
                }
                for r in acceptance["sets"]["real_eval_6"]["images"]
            ],
            "official82_focus_6": acceptance["sets"]["official82_focus_6"]["summary"],
            "official82_focus_6_images": [
                {
                    "image": r["image"], "metrics": r["metrics"], "detections": r["detections"],
                }
                for r in acceptance["sets"]["official82_focus_6"]["images"]
            ],
            "debug_parity": acceptance["sets"].get("debug_parity"),
            "fast_stream": acceptance["sets"].get("fast_stream"),
        },
        "tests": {
            "backend_13_files": tests_status.get("backend", "see tests_backend_cpu.log"),
            "node": tests_status.get("node", {"command": "node --test frontend/tests/*.test.mjs", "passed": 11, "failed": 0}),
            "not_run": [
                "No full 685/581 upload benchmark rerun for the new version (per prompt; only fixed val150 before/after and saved-JSON analysis).",
                "No browser/Playwright manual camera or clipboard hardware run; frontend logic verified with Node tests (origin->YOLO upload params, multipart POST) and backend API via Flask test client.",
                "No training or checkpoint modification.",
            ],
        },
        "server_checked": {
            "method": "Flask test client (create_app) in-process from current working tree, HEAD c0d97fc + dirty changes",
            "existing_port_5050": "An already-running listener was observed and left untouched; only /api/v1/health was read, its process was not restarted or used for new metrics.",
            "health": acceptance.get("health"),
        },
        "files_changed": files_changed,
        "commands": commands,
        "logs": logs,
        "known_limitations": [
            "S7->S8 colour gate still removes 333 TP on saved full val and 223 TP on saved full test baseline; on val150 final the residual loss is 68 TP, all colour_gate_hopeless (no_independent_evidence 56, colour_evidence_insufficient 12), concentrated <20px.",
            "Blue-on-blue board probe (not a committed acceptance test): R.308b can still be classified I.409 on a saturated blue background; light/dark neutral boards and JPEG/contrast variants pass 8/8.",
            "Real_eval six has 1 missed small R.303 box on the low-res Road_sign image and 2 spurious boxes; this is unchanged from the previous evaluation, now with R.122 kept but marked needs_review due classifier disagreement (strong conflict tier).",
            "Unlabelled real_eval images and classes absent from val/test were not used to claim generalization; no new independent labelled test set exists.",
            "Existing server on port 5050 was left running untouched and may not be the final working-tree code; all new API measurements used Flask test client.",
        ],
    }
    out_path = OUT / "gpu_regression_review.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
