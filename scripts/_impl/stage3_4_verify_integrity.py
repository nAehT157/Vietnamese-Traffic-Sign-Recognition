"""Stage 3.4 — DATA_FREEZE_V3 + MODEL_FREEZE_V3 integrity verification.

Read-only: re-hashes frozen data manifest files, checks zero cache/npy files
inside clean_det_v3 + qcvn257_cls_v9, and independently re-hashes deployed
checkpoints, ONNX files and archive_c0_serving against MODEL_FREEZE_V3_MANIFEST.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "preprocessing_output" / "stage3_4_real_bugs_and_c2_tests"
DATA_FREEZE_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "DATA_FREEZE_V3_MANIFEST.json"
MODEL_FREEZE_MANIFEST = PROJECT / "preprocessing_output" / "stage3_1_model_freeze_onnx" / "MODEL_FREEZE_V3_MANIFEST.json"
DATA_FREEZE_EXPECTED_SHA = "a9d066c17e004ed42f9ee5db8d6fc2219506a9cf71e092465f011b2f19426e7d"
MODEL_FREEZE_EXPECTED_SHA = "35aee709ca6885debd33a106f31da7d6eadf7c254b78eab29f3fd96354b3f17a"
EXPECTED_CHECKPOINT_HASHES = {
    "best.pt": "0c1905aca479a2b25679416ac19ba2245053fe393838b228828ad86b15d12618",
    "best_cls257.pt": "cf915d69ddc0feb8300a2da211baa7aa27d3f0fcc8bb3b2b1be212cd94ee285a",
    "best_cls257_prev.pt": "89df06d9f950f9dc1a38815201d1742341215c0b7e4d662b57514c5f511cf1d6",
}
CODE_FILES = [
    "backend/app/services/vision_engine.py",
    "backend/app/services/sign_value_reader.py",
    "backend/app/services/prohibitory_matcher.py",
    "backend/app/services/icon_verifier.py",
    "backend/app/services/face_evidence.py",
    "backend/app/domain/catalog.py",
    "backend/tests/test_stage3_4_real_bugs_and_c2_audit.py",
    "backend/tests/test_v7_regressions.py",
    "backend/tests/test_bbox_and_pipeline.py",
    "backend/tests/test_fix_01_auxiliary_verified.py",
    "backend/tests/test_fix_02_multiscale_and_verifier.py",
    "backend/tests/test_fix_06_current_audit.py",
    "backend/tests/test_icon_regression.py",
    "backend/tests/test_recognition_cases.py",
    "scripts/_impl/eval_stage3_3_c2_recall_tiling.py",
    "scripts/_impl/eval_stage3_3_full_test.py",
    "scripts/_impl/stage3_4_api_smoke.py",
    "scripts/_impl/stage3_4_verify_integrity.py",
    "scripts/_impl/stage3_4_analyze.py",
    "scripts/_impl/stage3_4_run_backend_tests.py",
    "scripts/_impl/stage3_4_run_node_tests.py",
    "scripts/_impl/stage3_4_collect_evidence.py",
    "frontend/src/components/detectionLedger.js",
    "frontend/tests/detectionLedger.test.mjs",
    "docs/STAGE3_4_REAL_BUGS_AND_C2_TESTS.md",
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
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() in (".cache", ".npy") or p.name.endswith(".cache"):
                bad.append(str(p.relative_to(PROJECT)).replace("\\", "/"))
    return bad


def main() -> int:
    checks: list[dict] = []

    def add(name: str, passed: bool, details: dict | None = None) -> None:
        checks.append({"check": name, "pass": bool(passed), "details": details or {}})

    # ---- DATA_FREEZE_V3 ----
    df_sha = sha256(DATA_FREEZE_MANIFEST)
    df = json.loads(DATA_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    add(
        "data_freeze_manifest_sha256_unchanged",
        df_sha == DATA_FREEZE_EXPECTED_SHA,
        {
            "path": str(DATA_FREEZE_MANIFEST.relative_to(PROJECT)).replace("\\", "/"),
            "expected_sha256": DATA_FREEZE_EXPECTED_SHA,
            "actual_sha256": df_sha,
        },
    )
    df_files = []
    for key, rec in (df.get("file_sha256") or {}).items():
        p = PROJECT / rec["path"]
        sha_ok = p.is_file() and sha256(p) == rec.get("sha256")
        size_ok = p.is_file() and p.stat().st_size == rec.get("size_bytes")
        df_files.append({
            "key": key,
            "path": rec.get("path"),
            "size_ok": bool(size_ok),
            "sha_ok": bool(sha_ok),
            "expected_sha256": rec.get("sha256"),
            "actual_sha256": sha256(p) if p.is_file() else None,
        })
    add(
        "data_freeze_8_of_8_files_unchanged",
        len(df_files) == 8 and all(r["sha_ok"] and r["size_ok"] for r in df_files),
        {"checked": len(df_files), "all_match": all(r["sha_ok"] and r["size_ok"] for r in df_files), "files": df_files},
    )
    clean_root = PROJECT / "preprocessing_output" / "clean_det_v3"
    qcvn_root = PROJECT / "preprocessing_output" / "qcvn257_cls_v9"
    clean_cache = count_cache(clean_root)
    qcvn_cache = count_cache(qcvn_root)
    add(
        "data_freeze_zero_cache_files",
        len(clean_cache) == 0 and len(qcvn_cache) == 0,
        {
            "clean_det_v3_cache_files": clean_cache,
            "qcvn257_cls_v9_cache_files": qcvn_cache,
        },
    )

    # ---- MODEL_FREEZE_V3 ----
    mf_sha = sha256(MODEL_FREEZE_MANIFEST)
    mf = json.loads(MODEL_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    add(
        "model_freeze_manifest_sha256_unchanged",
        mf_sha == MODEL_FREEZE_EXPECTED_SHA,
        {
            "path": str(MODEL_FREEZE_MANIFEST.relative_to(PROJECT)).replace("\\", "/"),
            "expected_sha256": MODEL_FREEZE_EXPECTED_SHA,
            "actual_sha256": mf_sha,
        },
    )
    model_checks = mf.get("checks") or []
    add(
        "model_freeze_12_of_12_checks_pass",
        len(model_checks) == 12
        and all(c.get("pass") is True for c in model_checks)
        and mf.get("all_checks_pass") is True
        and mf.get("status") == "FROZEN",
        {
            "checks_passed": sum(1 for c in model_checks if c.get("pass")),
            "checks_total": len(model_checks),
            "status": mf.get("status"),
        },
    )
    deployed_ok = True
    deployed_info = {}
    for key, rec in (mf.get("deployed_models") or {}).items():
        if not isinstance(rec, dict) or "sha256" not in rec:
            continue
        p = PROJECT / rec["path"]
        ok = p.is_file() and p.stat().st_size == rec["size_bytes"] and sha256(p) == rec["sha256"]
        deployed_ok = deployed_ok and ok
        deployed_info[key] = {
            "path": rec["path"],
            "size_bytes": rec["size_bytes"],
            "sha256": rec["sha256"],
            "match": bool(ok),
        }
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
    onnx_info = {}
    for name, rec in (mf.get("onnx", {}).get("files") or {}).items():
        for where in ("stage", "backend_models"):
            f = PROJECT / rec[where]["path"]
            ok = f.is_file() and f.stat().st_size == rec[where]["size_bytes"] and sha256(f) == rec["sha256"]
            onnx_ok = onnx_ok and ok
        same = rec["stage"]["sha256"] == rec["backend_models"]["sha256"]
        onnx_ok = onnx_ok and same
        onnx_info[name] = {
            "sha256": rec["sha256"],
            "stage_matches_backend": bool(same),
            "stage_path": rec["stage"]["path"],
            "backend_path": rec["backend_models"]["path"],
        }
    add("onnx_files_unchanged_vs_model_freeze", onnx_ok, onnx_info)

    archive_ok = True
    archive_info = {}
    for rec in mf.get("archive_c0_serving", {}).get("files", []):
        p = PROJECT / rec["path"]
        ok = p.is_file() and p.stat().st_size == rec["size_bytes"] and sha256(p) == rec["sha256"]
        archive_ok = archive_ok and ok
        archive_info[rec["relative_path"]] = {
            "path": rec["path"],
            "size_bytes": rec["size_bytes"],
            "sha256": rec["sha256"],
            "match": bool(ok),
        }
    add("archive_c0_serving_unchanged_vs_model_freeze", archive_ok, archive_info)

    artifact_hashes = {}
    for rel in CODE_FILES:
        p = PROJECT / rel
        if p.is_file():
            artifact_hashes[rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
        else:
            artifact_hashes[rel] = {"exists": False}

    all_pass = all(c["pass"] for c in checks)
    payload = {
        "schema": "stage3_4.real-bugs-and-c2-tests.integrity-verification.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "all_checks_pass": all_pass,
        "passed": sum(1 for c in checks if c["pass"]),
        "total": len(checks),
        "data_freeze_v3": {
            "manifest_path": str(DATA_FREEZE_MANIFEST.relative_to(PROJECT)).replace("\\", "/"),
            "manifest_sha256": df_sha,
            "manifest_sha256_expected": DATA_FREEZE_EXPECTED_SHA,
            "files_checked": len(df_files),
            "files_all_match": all(r["sha_ok"] and r["size_ok"] for r in df_files),
            "cache_files_clean_det_v3": clean_cache,
            "cache_files_qcvn257_cls_v9": qcvn_cache,
        },
        "model_freeze_v3": {
            "manifest_path": str(MODEL_FREEZE_MANIFEST.relative_to(PROJECT)).replace("\\", "/"),
            "manifest_sha256": mf_sha,
            "manifest_sha256_expected": MODEL_FREEZE_EXPECTED_SHA,
            "status": mf.get("status"),
            "all_checks_pass": mf.get("all_checks_pass"),
            "checks_passed": sum(1 for c in model_checks if c.get("pass")),
            "checks_total": len(model_checks),
        },
        "artifact_hashes": artifact_hashes,
        "checks": checks,
    }
    out_path = STAGE / "integrity_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "all_checks_pass": all_pass,
        "passed": payload["passed"],
        "total": payload["total"],
        "failed_checks": [c["check"] for c in checks if not c["pass"]],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
