"""Stage 3.5 — end snapshot + DATA_FREEZE_V3/MODEL_FREEZE_V3 integrity verification.

Read-only for frozen data/models/old artifacts. Writes only into
preprocessing_output/stage3_5_c2_audit_fixes/.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "preprocessing_output" / "stage3_5_c2_audit_fixes"
DATA_FREEZE_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "DATA_FREEZE_V3_MANIFEST.json"
MODEL_FREEZE_MANIFEST = PROJECT / "preprocessing_output" / "stage3_1_model_freeze_onnx" / "MODEL_FREEZE_V3_MANIFEST.json"
DATA_FREEZE_EXPECTED_SHA = "a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d"
MODEL_FREEZE_EXPECTED_SHA = "35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a"
EXPECTED_CHECKPOINT_HASHES = {
    "best.pt": "0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618",
    "best_cls257.pt": "cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a",
    "best_cls257_prev.pt": "89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6",
}
EXTRA_CODE_FILES = [
    "backend/app/services/vision_engine.py",
    "backend/app/services/sign_value_reader.py",
    "backend/app/services/sign_number_refiner.py",
    "backend/app/services/sign_symbol_refiner.py",
    "backend/app/services/icon_verifier.py",
    "backend/app/services/face_evidence.py",
    "backend/app/services/prohibitory_matcher.py",
    "backend/app/domain/catalog.py",
    "backend/app/domain/value_classes.py",
    "backend/app/api/v1_routes.py",
    "backend/tests/test_stage3_5_p0_speed_contract.py",
    "backend/tests/test_stage3_5_p1_roi_arbitration.py",
    "backend/tests/test_stage3_4_real_bugs_and_c2_audit.py",
    "backend/tests/test_v7_regressions.py",
    "backend/tests/test_icon_regression.py",
    "backend/tests/test_fix_02_multiscale_and_verifier.py",
    "frontend/src/components/detectionLedger.js",
    "frontend/src/components/boxOverlay.js",
    "frontend/src/features/dashcamPage.js",
    "frontend/tests/detectionLedger.test.mjs",
    "scripts/_impl/stage3_5_core.py",
    "scripts/_impl/stage3_5_prepare_baseline.py",
    "scripts/_impl/stage3_5_run_eval.py",
    "scripts/_impl/stage3_5_analyze.py",
    "scripts/_impl/stage3_5_small_bins.py",
    "scripts/_impl/stage3_5_p2_review.py",
    "scripts/_impl/stage3_5_run_backend_tests.py",
    "scripts/_impl/stage3_5_run_node_tests.py",
    "scripts/_impl/stage3_5_verify_integrity.py",
    "scripts/_impl/stage3_5_api_smoke.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_cache(root: Path) -> list[str]:
    bad: list[str] = []
    if not root.exists():
        return bad
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", ".venv", "runs")]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() in (".cache", ".npy") or p.name.endswith(".cache"):
                bad.append(str(p.relative_to(PROJECT)).replace("\\", "/"))
    return bad


def main() -> int:
    checks: list[dict] = []

    def add(name: str, passed: bool, details: dict | None = None) -> None:
        checks.append({"check": name, "pass": bool(passed), "details": details or {}})

    df_sha = sha256(DATA_FREEZE_MANIFEST)
    df = json.loads(DATA_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    add("data_freeze_manifest_sha256_unchanged", df_sha == DATA_FREEZE_EXPECTED_SHA, {
        "expected_sha256": DATA_FREEZE_EXPECTED_SHA, "actual_sha256": df_sha,
    })
    df_files = []
    for key, rec in (df.get("file_sha256") or {}).items():
        p = PROJECT / rec["path"]
        sha_ok = p.is_file() and sha256(p) == rec.get("sha256")
        size_ok = p.is_file() and p.stat().st_size == rec.get("size_bytes")
        df_files.append({"key": key, "path": rec.get("path"), "size_ok": bool(size_ok), "sha_ok": bool(sha_ok)})
    add("data_freeze_8_of_8_files_unchanged", len(df_files) == 8 and all(r["sha_ok"] and r["size_ok"] for r in df_files), {
        "checked": len(df_files), "all_match": all(r["sha_ok"] and r["size_ok"] for r in df_files),
    })
    clean_cache = count_cache(PROJECT / "preprocessing_output" / "clean_det_v3")
    qcvn_cache = count_cache(PROJECT / "preprocessing_output" / "qcvn257_cls_v9")
    data_cache = count_cache(PROJECT / "preprocessing_output")
    code_cache = count_cache(PROJECT / "backend") + count_cache(PROJECT / "frontend") + count_cache(PROJECT / "scripts") + count_cache(PROJECT / "dataset")
    start_ts = (STAGE / "start_snapshot.json").stat().st_mtime
    all_cache = sorted(set(data_cache + code_cache + clean_cache + qcvn_cache))
    new_cache = [rel for rel in all_cache if (PROJECT / rel).stat().st_mtime >= start_ts]
    preexisting_cache = [rel for rel in all_cache if rel not in new_cache]
    add("data_freeze_zero_cache_files", len(clean_cache) == 0 and len(qcvn_cache) == 0 and len(new_cache) == 0, {
        "clean_det_v3_cache_files": clean_cache, "qcvn257_cls_v9_cache_files": qcvn_cache,
        "new_cache_or_npy_files_since_start": new_cache,
        "preexisting_old_cache_files_not_created_by_stage3_5": preexisting_cache,
    })

    mf_sha = sha256(MODEL_FREEZE_MANIFEST)
    mf = json.loads(MODEL_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    add("model_freeze_manifest_sha256_unchanged", mf_sha == MODEL_FREEZE_EXPECTED_SHA, {
        "expected_sha256": MODEL_FREEZE_EXPECTED_SHA, "actual_sha256": mf_sha,
    })
    model_checks = mf.get("checks") or []
    add("model_freeze_12_of_12_checks_pass", len(model_checks) == 12 and all(c.get("pass") is True for c in model_checks) and mf.get("all_checks_pass") is True and mf.get("status") == "FROZEN", {
        "checks_passed": sum(1 for c in model_checks if c.get("pass")), "checks_total": len(model_checks), "status": mf.get("status"),
    })
    deployed_ok = True
    deployed_info = {}
    for key, rec in (mf.get("deployed_models") or {}).items():
        if not isinstance(rec, dict) or "sha256" not in rec:
            continue
        p = PROJECT / rec["path"]
        ok = p.is_file() and p.stat().st_size == rec["size_bytes"] and sha256(p) == rec["sha256"]
        deployed_ok = deployed_ok and ok
        deployed_info[key] = {"path": rec["path"], "size_bytes": rec["size_bytes"], "sha256": rec["sha256"], "match": bool(ok)}
    add("checkpoints_unchanged_vs_model_freeze", deployed_ok, deployed_info)
    explicit_hashes = {}
    explicit_ok = True
    for name, expected in EXPECTED_CHECKPOINT_HASHES.items():
        p = PROJECT / "backend" / "models" / name
        actual = sha256(p) if p.is_file() else None
        ok = actual == expected
        explicit_ok = explicit_ok and ok
        explicit_hashes[name] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
    add("deployed_checkpoint_hashes_exact", explicit_ok, explicit_hashes)
    onnx_ok = True
    for name, rec in (mf.get("onnx", {}).get("files") or {}).items():
        for where in ("stage", "backend_models"):
            f = PROJECT / rec[where]["path"]
            onnx_ok = onnx_ok and f.is_file() and f.stat().st_size == rec[where]["size_bytes"] and sha256(f) == rec["sha256"]
        onnx_ok = onnx_ok and rec["stage"]["sha256"] == rec["backend_models"]["sha256"]
    add("onnx_files_unchanged_vs_model_freeze", onnx_ok)
    archive_ok = True
    for rec in mf.get("archive_c0_serving", {}).get("files", []):
        p = PROJECT / rec["path"]
        archive_ok = archive_ok and p.is_file() and p.stat().st_size == rec["size_bytes"] and sha256(p) == rec["sha256"]
    add("archive_c0_serving_unchanged_vs_model_freeze", archive_ok)

    # Old audit evidence + Stage 3.4 report must be unchanged? Record hashes for traceability.
    old_evidence = {}
    for rel in (
        "preprocessing_output/codex_audit_20261217/review.csv",
        "preprocessing_output/codex_audit_20261217/review.html",
        "preprocessing_output/stage3_4_real_bugs_and_c2_tests/full_test_A4.json",
        "docs/AUDIT_C2_2026-12-17.md",
        "docs/STAGE3_4_REAL_BUGS_AND_C2_TESTS.md",
    ):
        p = PROJECT / rel
        old_evidence[rel] = {"sha256": sha256(p) if p.is_file() else None, "exists": p.is_file()}

    # End snapshot: same code keys as start_snapshot + extras; compare hashes.
    start = json.loads((STAGE / "start_snapshot.json").read_text(encoding="utf-8"))
    start_hashes = start.get("hashes") or {}
    end_hashes = {}
    for rel in list(start_hashes.keys()):
        p = PROJECT / rel
        end_hashes[rel] = {"sha256": sha256(p) if p.is_file() else None, "size_bytes": p.stat().st_size if p.is_file() else None}
    changed_vs_start = {}
    for rel, before in start_hashes.items():
        after = end_hashes.get(rel) or {}
        if before.get("sha256") != after.get("sha256"):
            changed_vs_start[rel] = {"before": before.get("sha256"), "after": after.get("sha256")}
    end_snapshot = {
        "schema": "stage3_5.snapshot.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "a4_params": start.get("a4_params"),
        "hashes": end_hashes,
        "changed_vs_start": changed_vs_start,
        "extra_code_hashes": {
            rel: {"sha256": sha256(PROJECT / rel), "size_bytes": (PROJECT / rel).stat().st_size}
            for rel in EXTRA_CODE_FILES if (PROJECT / rel).is_file()
        },
        "model_freeze_manifest_sha256": mf_sha,
        "data_freeze_manifest_sha256": df_sha,
        "checkpoint_hashes": explicit_hashes,
        "old_evidence_hashes": old_evidence,
    }
    (STAGE / "end_snapshot.json").write_text(json.dumps(end_snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_pass = all(c["pass"] for c in checks)
    payload = {
        "schema": "stage3_5.c2-audit-fixes.integrity-verification.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "all_checks_pass": all_pass,
        "passed": sum(1 for c in checks if c["pass"]),
        "total": len(checks),
        "data_freeze_v3": {"manifest_sha256": df_sha, "manifest_sha256_expected": DATA_FREEZE_EXPECTED_SHA, "files_checked": len(df_files), "files_all_match": all(r["sha_ok"] and r["size_ok"] for r in df_files), "cache_files": clean_cache + qcvn_cache + data_cache + code_cache},
        "model_freeze_v3": {"manifest_sha256": mf_sha, "manifest_sha256_expected": MODEL_FREEZE_EXPECTED_SHA, "status": mf.get("status"), "checks_passed": sum(1 for c in model_checks if c.get("pass")), "checks_total": len(model_checks)},
        "end_snapshot_changed_files_vs_start": changed_vs_start,
        "checks": checks,
    }
    out = STAGE / "integrity_verification.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out), "all_checks_pass": all_pass, "passed": payload["passed"], "total": payload["total"],
        "failed_checks": [c["check"] for c in checks if not c["pass"]],
        "changed_vs_start": changed_vs_start,
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
