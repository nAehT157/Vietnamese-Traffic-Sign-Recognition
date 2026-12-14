"""Create a compact comparison JSON for the upload ablation report.

Usage:
    .venv\\Scripts\\python.exe scripts/_impl/make_upload_ablation_summary.py ^
        --run "baseline_val=preprocessing_output/upload_ablation_val_baseline.json" ^
        --run "final_val=preprocessing_output/upload_ablation_val_final.json" ^
        --out preprocessing_output/upload_ablation_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs = []
    for item in args.run:
        label, _, path = item.partition("=")
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        stage = payload["stages"][-1]
        runs.append({
            "label": label,
            "path": path,
            "split": payload.get("split"),
            "generated_at": payload.get("generated_at"),
            "weights": payload.get("weights"),
            "config": (payload.get("config") or {}).get("params"),
            "final": {k: v for k, v in stage.items() if k not in ("bins",)},
            "bins": stage.get("bins"),
            "verified": payload.get("verified_summary"),
            "by_source": payload.get("final_by_source"),
            "by_reason": payload.get("final_by_reason"),
            "negatives": (
                {k: v for k, v in (payload.get("negatives") or {}).items() if k != "per_image"}
                if payload.get("negatives") else None
            ),
        })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
