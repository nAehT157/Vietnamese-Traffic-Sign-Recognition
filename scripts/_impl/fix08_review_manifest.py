"""Fix 08: audit the 91 diagnostic review-queue regions and emit a pending manifest.

This tool is read-only with respect to source images and labels.  It validates
the queue entries against the clean_det_v2 split (image SHA256, split, GT
index, label code, GT box), verifies linked qcvn257_cls_v8 crops by rebuilding
the exact crop and comparing bytes, and writes a versioned manifest with
proposed categories only.  Every decision stays ``pending`` unless an explicit
``--decisions`` file is supplied; even then no source label is modified.

Run:
    .venv\\Scripts\\python.exe scripts\\_impl\\fix08_review_manifest.py \
        --out-dir preprocessing_output/fix_08/20261216_fix08_recognition
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(PROJECT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_qcvn257_cls import _crop_from_box  # noqa: E402

SCHEMA_VERSION = "fix08.review_manifest.v1"
DEFAULT_QUEUE = PROJECT / "preprocessing_output" / "codex_audit_08" / "review_queue.json"
DEFAULT_LINKS = PROJECT / "preprocessing_output" / "codex_audit_08" / "links_v8.json"
CLEAN_ROOT = PROJECT / "preprocessing_output" / "clean_det_v2"
V8_VAL_ROOT = PROJECT / "preprocessing_output" / "qcvn257_cls_v8" / "val"
DATA82_YAML = PROJECT / "preprocessing_output" / "data_82.yaml"
ALLOWED_DECISIONS = ("pending", "approved", "rejected")
BOX_TOL = 0.05


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_names() -> list[str]:
    data = yaml.safe_load(DATA82_YAML.read_text(encoding="utf-8"))
    return [str(x) for x in data["names"]]


def _label_rows(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    if not label_path.is_file():
        return rows
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        rows.append((int(parts[0]), *(float(v) for v in parts[1:5])))
    return rows


def _bbox_from_row(row: tuple[int, float, float, float, float], w: int = 640, h: int = 640) -> list[float]:
    _cid, cx, cy, bw, bh = row
    return [
        round((cx - bw / 2) * w, 2),
        round((cy - bh / 2) * h, 2),
        round((cx + bw / 2) * w, 2),
        round((cy + bh / 2) * h, 2),
    ]


def _iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if (area_a + area_b - inter) > 0 else 0.0


def _verify_linked_v8(item: dict[str, Any], rows: list[tuple[int, float, float, float, float]]) -> dict[str, Any]:
    linked = item.get("linked_v8")
    if not linked:
        return {"present": False, "checked": False}
    target = V8_VAL_ROOT / str(item.get("label")) / str(linked)
    result: dict[str, Any] = {
        "present": target.is_file(),
        "checked": False,
        "path": str(target.relative_to(PROJECT)) if target.is_file() else str(target),
        "linked_name": linked,
        "sha256": None,
        "rebuilt_sha256": None,
        "byte_match": None,
    }
    if not target.is_file():
        return result
    result["sha256"] = _sha256_file(target)
    gt_index = item.get("gt_index")
    if gt_index is None or gt_index >= len(rows):
        return result
    img_path = CLEAN_ROOT / str(item["split"]) / "images" / str(item["image"])
    img = cv2.imread(str(img_path))
    if img is None:
        result["error"] = "image_unreadable"
        return result
    _cid, cx, cy, bw, bh = rows[int(gt_index)]
    crop = _crop_from_box(img, [cx, cy, bw, bh], min_side=8)
    if crop is None:
        result["error"] = "crop_failed"
        return result
    ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        result["error"] = "encode_failed"
        return result
    rebuilt = encoded.tobytes()
    result["rebuilt_sha256"] = _sha256_bytes(rebuilt)
    result["byte_match"] = bool(rebuilt == target.read_bytes())
    result["checked"] = True
    return result


def _propose_category(item: dict[str, Any], gt_check: dict[str, Any], linked_check: dict[str, Any]) -> str:
    tag = str(item.get("tag") or "")
    observed = str(item.get("observed") or "")
    observed_fold = observed.casefold()
    label = str(item.get("label") or "")
    if tag in ("Nhãn tốc độ", "Nhãn train"):
        return "wrong_value_label"
    if tag == "Box dư đã xác minh":
        if item.get("gt_index") is None:
            # Evidence-based split: a surplus box that partially overlaps a GT
            # box is a box-offset candidate, otherwise it stays a missing-GT
            # candidate until a human distinguishes new GT / out-of-scope.
            overlap = float(gt_check.get("gt_overlap_max_iou") or 0.0)
            if overlap > 0.0:
                return "box_offset_candidate"
            return "missing_gt_candidate"
        return "box_offset_candidate"
    if tag == "Sai mã đã xác minh":
        if label in ("P.124c", "W.205a", "W.202b") and "Đối chiếu mã" in observed:
            return "unconfirmed_code"
        if "kiểm tra lại mã gt" in observed_fold:
            return "unconfirmed_code"
        if label == "P.131a":
            return "true_wrong_prediction"
        if label.startswith("P.127"):
            if "Matcher" in observed:
                return "true_wrong_prediction"
            if "OCR" in observed or "Không có trị số" in observed:
                return "true_wrong_prediction"
    if not gt_check.get("code_matches"):
        return "label_gt_mismatch"
    if linked_check.get("checked") and linked_check.get("byte_match") is False:
        return "linked_crop_mismatch"
    return "unclassified_pending"


def _propose_subtype(item: dict[str, Any]) -> str:
    observed = str(item.get("observed") or "")
    tag = str(item.get("tag") or "")
    if "Không có trị số" in observed:
        return "missing_value"
    if "OCR" in observed or "mẫu chữ số" in observed:
        return "value_conflict"
    if "Matcher" in observed:
        return "matcher_erased_value"
    if "nét chéo" in observed:
        return "symbol_p130_vs_p131a"
    if tag == "Box dư đã xác minh":
        return "verified_surplus_box"
    if tag in ("Nhãn tốc độ", "Nhãn train"):
        return "speed_80_vs_60" if item.get("label") == "P.127-80" else "value_label"
    return ""


def build_manifest(
    queue_path: Path = DEFAULT_QUEUE,
    links_path: Path = DEFAULT_LINKS,
    decisions_path: Path | None = None,
) -> dict[str, Any]:
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if not isinstance(queue, list):
        raise ValueError("review_queue.json must be a JSON list")
    links = json.loads(links_path.read_text(encoding="utf-8")) if links_path.is_file() else {}
    links_val = (links.get("qcvn257_cls_v8/val") or {}) if isinstance(links, dict) else {}
    names = _load_names()
    decisions: dict[str, dict[str, Any]] = {}
    if decisions_path is not None and decisions_path.is_file():
        raw_dec = json.loads(decisions_path.read_text(encoding="utf-8"))
        if isinstance(raw_dec, dict):
            decisions = raw_dec
        elif isinstance(raw_dec, list):
            for row in raw_dec:
                key = str(row.get("key") or "")
                if key:
                    decisions[key] = row

    items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for idx, item in enumerate(queue):
        split = str(item.get("split") or "")
        image = str(item.get("image") or "")
        expected_sha = str(item.get("sha256") or "").lower()
        img_path = CLEAN_ROOT / split / "images" / image
        lbl_path = CLEAN_ROOT / split / "labels" / f"{Path(image).stem}.txt"
        key = f"{split}/{image}/{item.get('gt_index')}/{item.get('gt_bbox')}"
        checks: dict[str, Any] = {
            "image_exists": img_path.is_file(),
            "label_exists": lbl_path.is_file(),
            "sha256_matches": False,
            "gt_index_valid": None,
            "gt_box_matches": None,
            "gt_code_matches": None,
        }
        actual_sha = _sha256_file(img_path) if img_path.is_file() else None
        checks["sha256_matches"] = bool(actual_sha and actual_sha == expected_sha)
        rows = _label_rows(lbl_path)
        gt_row = None
        if item.get("gt_index") is not None:
            gi = int(item["gt_index"])
            checks["gt_index_valid"] = bool(0 <= gi < len(rows))
            if checks["gt_index_valid"]:
                gt_row = rows[gi]
                cid = int(gt_row[0])
                resolved = resolve_class(names[cid], cid) if 0 <= cid < len(names) else {}
                code = str((resolved or {}).get("code") or "")
                checks["gt_label_code"] = code
                checks["gt_label_class_id"] = cid
                checks["gt_code_matches"] = bool(code == str(item.get("label")))
                rebuilt_box = _bbox_from_row(gt_row)
                item_box = item.get("gt_bbox")
                box_ok = bool(
                    isinstance(item_box, list)
                    and len(item_box) == 4
                    and all(abs(float(rebuilt_box[k]) - float(item_box[k])) <= BOX_TOL for k in range(4))
                )
                checks["gt_box_matches"] = box_ok
                checks["rebuilt_gt_bbox"] = rebuilt_box
                checks["gt_box_max_abs_diff"] = (
                    round(max(abs(float(rebuilt_box[k]) - float(item_box[k])) for k in range(4)), 4)
                    if isinstance(item_box, list) and len(item_box) == 4 else None
                )
        else:
            # Surplus box: confirm it does not overlap an existing GT box.
            serving_box = item.get("serving_bbox")
            max_iou = 0.0
            for row in rows:
                max_iou = max(max_iou, _iou(serving_box, _bbox_from_row(row)))
            checks["gt_overlap_max_iou"] = round(float(max_iou), 4)
            checks["gt_index_valid"] = None
            checks["gt_box_matches"] = None
            checks["gt_code_matches"] = None
        linked_check = _verify_linked_v8(item, rows) if item.get("linked_v8") else {
            "present": False, "checked": False, "linked_name": item.get("linked_v8"),
        }
        if item.get("linked_v8"):
            links_val_name = links_val.get(image)
            linked_check["links_v8_entry"] = links_val_name
            linked_check["links_v8_matches_name"] = bool(links_val_name == item.get("linked_v8"))
        item_errors: list[str] = []
        if not checks["image_exists"]:
            item_errors.append("image_missing")
        if not checks["sha256_matches"]:
            item_errors.append("image_sha256_mismatch")
        if item.get("gt_index") is not None:
            if not checks["gt_index_valid"]:
                item_errors.append("gt_index_invalid")
            if checks["gt_index_valid"]:
                if checks["gt_box_matches"] is False:
                    item_errors.append("gt_box_mismatch")
                if checks["gt_code_matches"] is False:
                    item_errors.append("gt_code_mismatch")
        if item.get("linked_v8"):
            if not linked_check.get("present"):
                item_errors.append("linked_v8_missing")
            elif linked_check.get("checked") and linked_check.get("byte_match") is False:
                item_errors.append("linked_v8_byte_mismatch")
            if linked_check.get("links_v8_matches_name") is False:
                item_errors.append("links_v8_name_mismatch")
        entry_decision = dict(decisions.get(key) or {})
        status = str(entry_decision.get("decision") or item.get("review") or "pending").strip().lower()
        if status not in ALLOWED_DECISIONS:
            item_errors.append(f"invalid_decision:{status}")
            status = "pending"
        gt_check = {
            "gt_index": item.get("gt_index"),
            "gt_label_class_id": checks.get("gt_label_class_id"),
            "gt_label_code": checks.get("gt_label_code"),
            "code_matches": checks["gt_code_matches"],
            "box_matches": checks["gt_box_matches"],
            "max_abs_diff": checks.get("gt_box_max_abs_diff"),
        }
        proposal = _propose_category(item, gt_check, linked_check)
        if proposal == "label_gt_mismatch" and item.get("gt_index") is not None and checks["gt_code_matches"]:
            proposal = _propose_category(item, {**gt_check, "code_matches": True}, linked_check)
        entry = {
            **item,
            "queue_index": idx,
            "manifest_key": key,
            "decision": status,
            "decision_evidence": entry_decision.get("evidence") or "",
            "proposed_category": proposal,
            "proposed_subtype": _propose_subtype(item),
            "requires_human_approval": True,
            "checks": checks,
            "linked_v8_check": linked_check,
            "validation_errors": item_errors,
        }
        items.append(entry)
        if item_errors:
            errors.append({"queue_index": idx, "image": image, "split": split, "errors": item_errors})

    by_tag = Counter(str(x.get("tag")) for x in items)
    by_category = Counter(x["proposed_category"] for x in items)
    by_subtype = Counter(x["proposed_subtype"] for x in items if x.get("proposed_subtype"))
    by_decision = Counter(x["decision"] for x in items)
    surplus_clusters: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "images": [], "serving_codes": [], "all_verified_in_queue": True}
    )
    for item in items:
        if item.get("proposed_category") == "missing_gt_candidate":
            cluster = str(item.get("cluster"))
            node = surplus_clusters[cluster]
            node["count"] += 1
            node["images"].append(item.get("image"))
            node["serving_codes"].append(item.get("serving"))

    # Mapping policy checks requested by Fix 08 (IDs 11/31/37 unconfirmed, 54/55 lights vs 22 sign).
    mapping_checks: dict[str, Any] = {}
    for cid in (11, 22, 31, 37, 41, 54, 55, 57):
        if 0 <= cid < len(names):
            meta = resolve_class(names[cid], cid)
            mapping_checks[f"id_{cid}"] = {
                "raw_name": names[cid],
                "code": meta.get("code"),
                "unconfirmed_mapping": bool(meta.get("unconfirmed_mapping")),
                "non_sign": bool(meta.get("non_sign")),
            }
    linked_items = [x for x in items if x.get("linked_v8")]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_queue": str(queue_path.relative_to(PROJECT)) if queue_path.is_relative_to(PROJECT) else str(queue_path),
        "source_queue_sha256": _sha256_file(queue_path),
        "source_links": str(links_path.relative_to(PROJECT)) if links_path.is_relative_to(PROJECT) else str(links_path),
        "source_links_sha256": _sha256_file(links_path) if links_path.is_file() else None,
        "policy": (
            "Read-only audit; all decisions remain pending unless explicitly supplied; "
            "predictions/OCR/file names are never treated as ground truth; no source label is modified."
        ),
        "summary": {
            "total": len(items),
            "by_tag": dict(sorted(by_tag.items())),
            "by_proposed_category": dict(sorted(by_category.items())),
            "by_proposed_subtype": dict(sorted(by_subtype.items())),
            "by_decision": dict(sorted(by_decision.items())),
            "by_split": dict(sorted(Counter(str(x.get("split")) for x in items).items())),
            "linked_v8_total": len(linked_items),
            "linked_v8_checked": sum(1 for x in items if x["linked_v8_check"].get("checked")),
            "linked_v8_byte_matches": sum(1 for x in items if x["linked_v8_check"].get("byte_match") is True),
            "validation_error_count": len(errors),
            "validation_errors": errors,
        },
        "surplus_box_clusters": {
            k: {**v, "images": sorted(v["images"])}
            for k, v in sorted(surplus_clusters.items())
        },
        "mapping_checks": mapping_checks,
        "items": items,
    }
    return manifest


def write_outputs(manifest: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "review_queue_manifest.json"
    csv_path = out_dir / "review_queue_manifest.csv"
    json_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "queue_index", "split", "image", "sha256", "cluster", "gt_index",
        "label", "tag", "proposed_category", "proposed_subtype", "decision",
        "serving", "clean_v7", "linked_v8", "validation_errors",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in manifest["items"]:
            row = {k: item.get(k) for k in fields}
            row["validation_errors"] = ";".join(item.get("validation_errors") or [])
            writer.writerow(row)
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--links", default=str(DEFAULT_LINKS))
    parser.add_argument("--decisions", default="")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args(argv)
    decisions_path = Path(args.decisions) if args.decisions else None
    manifest = build_manifest(Path(args.queue), Path(args.links), decisions_path)
    if args.out_dir:
        json_path, csv_path = write_outputs(manifest, Path(args.out_dir))
        print(f"[OK] wrote {json_path}")
        print(f"[OK] wrote {csv_path}")
    summary = manifest["summary"]
    print(
        "[SUMMARY] items=%d categories=%s decisions=%s validation_errors=%d "
        "linked_v8=%d/%d byte_match=%d"
        % (
            summary["total"],
            summary["by_proposed_category"],
            summary["by_decision"],
            summary["validation_error_count"],
            summary["linked_v8_byte_matches"],
            summary["linked_v8_total"],
            summary["linked_v8_byte_matches"],
        )
    )
    return 1 if summary["validation_error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
