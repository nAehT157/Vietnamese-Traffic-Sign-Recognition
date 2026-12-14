"""Metrics provenance tests: never show metrics for a different checkpoint."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.api import v1_routes  # noqa: E402


class _Engine:
    def __init__(self, model_path: Path) -> None:
        self.yolo_model_path = str(model_path)


def _write_metrics(root: Path, checkpoint: Path, *, legacy: bool = False, no_hash: bool = False) -> None:
    data = {
        "model": {
            "checkpoint": str(checkpoint),
            "sha256": "" if no_hash else hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        },
        "evaluation": {"map50": 0.9126, "map50_95": 0.6906},
    }
    if legacy:
        data = {"model_name": "old", "map50": 0.9912}
    (root / "metrics.json").write_text(json.dumps(data), encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint = root / "best.pt"
        checkpoint.write_bytes(b"fake-checkpoint")
        engine = _Engine(checkpoint)
        with patch.object(v1_routes, "MODELS_DIR", root):
            payload, status = v1_routes._load_trained_metrics(engine)
            assert payload is None and status["state"] == "missing", status

            _write_metrics(root, checkpoint, legacy=True)
            payload, status = v1_routes._load_trained_metrics(engine)
            assert payload is None and status["state"] == "legacy", status

            _write_metrics(root, checkpoint, no_hash=True)
            payload, status = v1_routes._load_trained_metrics(engine)
            assert payload is None and status["state"] == "unverified", status

            _write_metrics(root, checkpoint)
            other = root / "other.pt"
            other.write_bytes(b"different")
            payload, status = v1_routes._load_trained_metrics(_Engine(other))
            assert payload is None and status["state"] == "mismatch", status

            payload, status = v1_routes._load_trained_metrics(engine)
            assert payload is not None and status["state"] == "ok", status
            assert payload["evaluation"]["map50_95"] == 0.6906

    print("[METRICS PROVENANCE TESTS]")
    print("  [OK] missing / legacy / unverified / mismatch / matching hash")
    print("[SUMMARY] metrics only returned for the loaded checkpoint hash.")


if __name__ == "__main__":
    main()
