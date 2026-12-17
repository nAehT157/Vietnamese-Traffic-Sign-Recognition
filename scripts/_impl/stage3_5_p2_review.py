"""Stage 3.5 P2: build a new review worklist (review_v2) and crop coverage plan.

Reads existing audit evidence only; never edits GT, labels, crops, manifests or
old reports. Outputs new files under preprocessing_output/stage3_5_c2_audit_fixes/.
"""
from __future__ import annotations

import csv
import html
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from scripts._impl import stage3_5_core as C  # noqa: E402

AUDIT = PROJECT / "preprocessing_output" / "codex_audit_20261217"
CLS_DIR = PROJECT / "preprocessing_output" / "qcvn257_cls_v9"
PROV = CLS_DIR / "_crop_provenance.jsonl"
BUILD_MANIFEST = CLS_DIR / "_build_manifest.json"
CLEAN = PROJECT / "preprocessing_output" / "clean_det_v3"

TARGET_CLASSES = [
    "R.308b", "W.211a",
    "P.136", "P.138", "P.139",
    "R.301a", "R.301b", "R.301c", "R.301d", "R.301e", "R.301f", "R.301g", "R.301h",
    "R.308a",
    "W.201a", "W.201b", "W.201c", "W.201d",
    "W.203a", "W.203b", "W.203c",
    "R.122", "P.122",
    "R.306-60", "P.115-3t", "P.118-3.0m",
]


def rel_from_audit(path_str: str) -> str:
    """Convert audit-relative path (../clean_det_v3/...) to project-relative."""
    p = (AUDIT / path_str).resolve()
    return C.rel(p)


def main() -> int:
    rows = list(csv.DictReader((AUDIT / "review.csv").open(encoding="utf-8-sig")))
    review_html = (AUDIT / "review.html").read_text(encoding="utf-8", errors="replace")
    classifier = json.loads((AUDIT / "classifier.json").read_text(encoding="utf-8"))
    build = json.loads(BUILD_MANIFEST.read_text(encoding="utf-8"))

    # Index crop provenance by (split, clean image basename) -> outputs.
    prov_by_output: dict[str, dict] = {}
    prov_source_keys: dict[str, list[tuple[str, str]]] = defaultdict(list)
    prov_code_counts: dict[str, Counter] = defaultdict(Counter)
    prov_code_clusters: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    prov_clusters: set[str] = set()
    with PROV.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            split = str(r.get("output_split") or r.get("split") or "")
            clean_img = str(r.get("clean_image") or "")
            parent_img = str(r.get("parent_image") or "")
            out_file = str(r.get("output_file") or "")
            rec = {
                "output_file": out_file,
                "code": r.get("output_code") or r.get("code"),
                "source_code": r.get("code"),
                "kind": r.get("kind"),
                "transformation": r.get("transformation"),
                "condition": (r.get("image_condition") or {}).get("condition") if isinstance(r.get("image_condition"), dict) else r.get("image_condition"),
                "size_bin": r.get("size_bin"),
                "crop_box_px": r.get("crop_box_px"),
                "output_split": split,
                "cluster_id": r.get("cluster_id"),
                "parent_cluster_id": r.get("parent_cluster_id"),
            }
            # Background outputs crop a separate bg_v3 image; their affected
            # source is parent_image.  Other outputs use clean_image.
            src_keys = {Path(clean_img).name, Path(parent_img).name} if parent_img else {Path(clean_img).name}
            if out_file:
                prov_by_output[out_file] = rec
                for base in src_keys:
                    if base:
                        prov_source_keys[f"{split}|{base}"].append((out_file,))
            elif clean_img:
                # fallback for malformed record without output_file
                pass
            code = str(r.get("code") or r.get("output_code") or "")
            kind = str(r.get("kind") or "")
            if code in TARGET_CLASSES:
                prov_code_counts[code][kind] += 1
                prov_code_counts[code][f"split:{split}:{kind}"] += 1
                bid = str(r.get("cluster_id") or r.get("parent_cluster_id") or "")
                if bid:
                    prov_code_clusters[code][f"{split}:{kind}"].add(bid)
            if code == "background":
                # background counts are global, not per-class
                pass
            if r.get("cluster_id"):
                prov_clusters.add(str(r["cluster_id"]))

    # Build review v2 rows preserving every original row (no merge/delete).
    link_index: dict[tuple[str, str], dict] = {}
    for link in classifier.get("old80_links") or []:
        src = link.get("source") or {}
        link_index[(str(src.get("split")), str(src.get("image")))] = link

    v2_rows: list[dict] = []
    for idx, r in enumerate(rows, 1):
        section = str(r.get("section") or "")
        split = str(r.get("split") or "")
        name = str(r.get("name") or "")
        clean_rel = rel_from_audit(str(r.get("image") or ""))
        clean_path = PROJECT / clean_rel
        clean_sha = C.sha256_file(clean_path) if clean_path.is_file() else ""
        out_files = sorted({of for (of,) in prov_source_keys.get(f"{split}|{name}", [])})
        prov_outputs = [prov_by_output[of] for of in out_files if of in prov_by_output]
        kinds = Counter(str(o.get("kind") or "") for o in prov_outputs)
        codes = Counter(str(o.get("code") or "") for o in prov_outputs)
        outputs_summary = [
            {
                "output_file": o["output_file"],
                "code": o["code"],
                "kind": o["kind"],
                "transformation": o["transformation"],
                "condition": o["condition"],
                "size_bin": o["size_bin"],
            }
            for o in prov_outputs
        ]
        crop_from_review = str(r.get("crop") or "")
        crop_rel = rel_from_audit(crop_from_review) if crop_from_review else ""
        crop_exists = bool(crop_rel and (PROJECT / crop_rel).is_file())
        if not crop_rel:
            # Pick a deterministic representative real output if any (e.g. 4393
            # already has review crop; background-only sources have none).
            real_outs = [o for o in prov_outputs if o.get("kind") == "real"]
            if real_outs and real_outs[0].get("output_file"):
                cand = CLS_DIR / str(real_outs[0]["output_file"])
                if cand.is_file():
                    crop_rel = C.rel(cand)
                    crop_exists = True
        link = link_index.get((split, name))
        affected_aug = {
            "cls_v9_outputs_total": len(prov_outputs),
            "by_kind": dict(sorted(kinds.items())),
            "by_code": dict(sorted(codes.items())),
            "old80_link_outputs_total": len((link or {}).get("outputs") or []),
            "note": (
                "cls_v9 train/val outputs inherit this source label via clean_det_v3 images; "
                "test-split rows have no cls_v9 outputs (test kept separate)."
                if split in ("train", "val")
                else "test split: not in cls_v9 train/val manifests; kept separate."
            ),
        }
        group = "speed_source" if section == "0" else "test_label_mismatch_box"
        v2_rows.append({
            "row_id": idx,
            "group": group,
            "original_section": section,
            "split": split,
            "name": name,
            "source_path": clean_rel,
            "source_sha256": str(r.get("sha256") or ""),
            "source_sha256_actual": clean_sha,
            "source_sha256_matches": bool(clean_sha == str(r.get("sha256") or "")),
            "cluster": str(r.get("cluster") or ""),
            "box_index": int(r.get("gt_index") or 0),
            "box_norm_xywh": [r.get("x"), r.get("y"), r.get("w"), r.get("h")],
            "current_code": str(r.get("label") or ""),
            "old_id": str(r.get("id") or ""),
            "old_prediction_reference_only": str(r.get("prediction") or ""),
            "note": str(r.get("note") or ""),
            "crop": crop_rel,
            "crop_exists": crop_exists,
            "affected_augmentations": affected_aug,
            "review_status": "pending",
            "gt_was_modified": False,
            "prediction_used_as_label": False,
        })

    speed_rows = [r for r in v2_rows if r["group"] == "speed_source"]
    mismatch_rows = [r for r in v2_rows if r["group"] == "test_label_mismatch_box"]
    assert len(speed_rows) == 48 and len(mismatch_rows) == 21, (len(speed_rows), len(mismatch_rows))

    # Crop coverage summary for R.308b, W.211a and confusable classes.
    coverage = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provenance_rows": sum(1 for _ in PROV.open(encoding="utf-8")),
        "note": "Counts are from qcvn257_cls_v9/_crop_provenance.jsonl (train/val only; test untouched). 'real' means no synthetic compose/augmentation.",
        "classes": {},
        "train_no_real_crop_total": len((build.get("classes_missing_data") or {}).get("train_no_real_crop") or []),
        "train_no_real_crop_list": (build.get("classes_missing_data") or {}).get("train_no_real_crop") or [],
        "val_no_real_crop_total": len((build.get("classes_missing_data") or {}).get("val_no_real_crop") or []),
    }
    for code in TARGET_CLASSES:
        c = prov_code_counts.get(code, Counter())
        coverage["classes"][code] = {
            "train_real": int(c.get("split:train:real", 0)),
            "train_augmented_degrade": int(c.get("split:train:augmented_degrade", 0)),
            "train_augmented_weak_small": int(c.get("split:train:augmented_weak_small", 0)),
            "train_synthetic_compose": int(c.get("split:train:synthetic_compose", 0)),
            "val_real": int(c.get("split:val:real", 0)),
            "val_synthetic_compose": int(c.get("split:val:synthetic_compose", 0)),
            "train_real_clusters": len(prov_code_clusters.get(code, {}).get("train:real", set())),
            "val_real_clusters": len(prov_code_clusters.get(code, {}).get("val:real", set())),
            "missing_real_crops": int(c.get("split:train:real", 0)) == 0 and int(c.get("split:val:real", 0)) == 0,
        }
    # Provide direct aliases expected by report.
    coverage["sets_summary"] = {
        "speed_sources": {
            "total": len(speed_rows),
            "by_split": dict(Counter(r["split"] for r in speed_rows)),
            "by_current_code": dict(Counter(r["current_code"] for r in speed_rows)),
            "by_old_id": dict(Counter(r["old_id"] for r in speed_rows)),
            "crop_rows_existing": sum(r["crop_exists"] for r in speed_rows),
            "rows_with_cls_v9_outputs": sum(1 for r in speed_rows if r["affected_augmentations"]["cls_v9_outputs_total"] > 0),
            "affected_kind_totals": dict(sorted(sum((Counter(r["affected_augmentations"]["by_kind"]) for r in speed_rows), Counter()).items())),
        },
        "test_mismatch_boxes": {
            "total": len(mismatch_rows),
            "unique_images": len({r["name"] for r in mismatch_rows}),
            "by_split": dict(Counter(r["split"] for r in mismatch_rows)),
            "by_current_code": dict(Counter(r["current_code"] for r in mismatch_rows)),
            "crop_rows_existing": sum(r["crop_exists"] for r in mismatch_rows),
        },
    }
    build_data = {
        "schema": "stage3_5.review-v2.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_audit_files": {
            "review.csv": C.sha256_file(AUDIT / "review.csv"),
            "review.html": C.sha256_file(AUDIT / "review.html"),
            "classifier.json": C.sha256_file(AUDIT / "classifier.json"),
        },
        "policy": {
            "gt_untouched": True,
            "old_review_csv_untouched": True,
            "predictions_are_not_labels": True,
            "id_41_not_merged_or_deleted": True,
            "test_kept_separate": True,
        },
        "sets_summary": coverage["sets_summary"],
        "speed_sources": speed_rows,
        "test_mismatch_boxes": mismatch_rows,
    }
    C.write_json(C.STAGE / "review_v2.json", build_data)
    C.write_json(C.STAGE / "p2_crop_coverage.json", coverage)

    # CSV: one combined + two separated files.
    def write_csv(path: Path, list_rows: list[dict]) -> None:
        cols = [
            "row_id", "group", "split", "name", "source_sha256", "source_sha256_actual",
            "source_sha256_matches", "cluster", "box_index", "current_code", "old_id",
            "old_prediction_reference_only", "note", "crop", "crop_exists",
            "cls_v9_outputs_total", "cls_v9_kinds", "cls_v9_codes", "old80_link_outputs_total",
            "review_status", "source_path", "box_norm_x", "box_norm_y", "box_norm_w", "box_norm_h",
        ]
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in list_rows:
                aff = r["affected_augmentations"]
                w.writerow([
                    r["row_id"], r["group"], r["split"], r["name"], r["source_sha256"],
                    r["source_sha256_actual"], r["source_sha256_matches"], r["cluster"],
                    r["box_index"], r["current_code"], r["old_id"],
                    r["old_prediction_reference_only"], r["note"], r["crop"], r["crop_exists"],
                    aff["cls_v9_outputs_total"], json.dumps(aff["by_kind"], ensure_ascii=False),
                    json.dumps(aff["by_code"], ensure_ascii=False), aff["old80_link_outputs_total"],
                    r["review_status"], r["source_path"],
                    r["box_norm_xywh"][0], r["box_norm_xywh"][1], r["box_norm_xywh"][2], r["box_norm_xywh"][3],
                ])
    write_csv(C.STAGE / "review_v2.csv", v2_rows)
    write_csv(C.STAGE / "review_v2_speed_sources.csv", speed_rows)
    write_csv(C.STAGE / "review_v2_test_mismatch_boxes.csv", mismatch_rows)

    # HTML worklist: two clearly separate sections, no automatic approval UI.
    def card(r: dict) -> str:
        sha_short = r["source_sha256"][:16]
        aff = r["affected_augmentations"]
        aug_text = ", ".join(f"{k}={v}" for k, v in aff["by_kind"].items()) or "none"
        crop_html = (
            f'<img src="{html.escape("../" + r["crop"])}" alt="crop" loading="lazy" style="width:120px">'
            if r["crop_exists"] and r["crop"]
            else '<small>Không có crop trong manifest.</small>'
        )
        img_src = html.escape("../" + r["source_path"])
        return (
            f'<article data-row="{r["row_id"]}" data-group="{html.escape(r["group"])}" '
            f'data-split="{html.escape(r["split"])}" data-code="{html.escape(r["current_code"])}">'
            f'<b>{html.escape(r["name"])}</b> · box #{r["box_index"]} · split={html.escape(r["split"])} '
            f'· cluster={html.escape(r["cluster"])} · ID cũ={html.escape(r["old_id"])}<br>'
            f'<small>Mã hiện tại: <b>{html.escape(r["current_code"])}</b> · SHA nguồn: {sha_short}… '
            f'({"khớp" if r["source_sha256_matches"] else "KHÔNG khớp file"})</small><br>'
            f'<small>Ghi chú: {html.escape(r["note"])}</small><br>'
            f'<small>Dự đoán cũ (chỉ tham khảo, không phải nhãn): {html.escape(r["old_prediction_reference_only"])}</small><br>'
            f'<small>Augmentation/output bị ảnh hưởng: {html.escape(aug_text)} '
            f'(tổng {aff["cls_v9_outputs_total"]})</small>'
            f'<details><summary>Ảnh nguồn + crop</summary>'
            f'<img src="{img_src}" alt="source" loading="lazy" style="max-width:100%">{crop_html}'
            f'</details></article>'
        )

    html_out = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Danh sách duyệt v2 · Stage 3.5</title>
<style>
body{{margin:0 auto;max-width:1400px;padding:24px;background:#f3f6f5;color:#142f32;font:15px/1.5 system-ui}}
h1{{margin:0 0 8px}} h2{{margin-top:28px}}
section{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,320px),1fr));gap:14px}}
article{{padding:13px;background:#fff;border:1px solid #cedcd6;border-radius:12px}}
small{{color:#4c5d55}} details img{{max-width:100%}} .note{{max-width:95ch}}
</style>
<h1>Danh sách duyệt v2 · Stage 3.5</h1>
<p class="note">{C.load_json(C.STAGE / "review_v2.json")["generated_at"]} · Tạo mới từ review.csv/review.html gốc, không sửa GT, không dùng dự đoán làm nhãn, không gộp/xóa ID 41.
48 nguồn tốc độ được tách riêng khỏi 21 box test đang khác nhãn. Mọi dòng đều ở trạng thái <b>pending</b>.
Xem <a href="review_v2.csv">review_v2.csv</a> · <a href="review_v2_speed_sources.csv">48 nguồn tốc độ</a> · <a href="review_v2_test_mismatch_boxes.csv">21 box test</a>.</p>
<h2 id="speed">A. 48 nguồn ảnh nghi sai tốc độ (36 train · 5 val · 7 test)</h2>
<section aria-label="48 nguồn tốc độ">{''.join(card(r) for r in speed_rows)}</section>
<h2 id="test">B. 21 box test đang khác nhãn (giữ riêng, không đưa vào train)</h2>
<section aria-label="21 box test khác nhãn">{''.join(card(r) for r in mismatch_rows)}</section>
</html>"""
    (C.STAGE / "review_v2.html").write_text(html_out, encoding="utf-8")

    # Supplement plan (scene-independent, leakage-safe, test untouched).
    missing_zero = [
        code for code, s in coverage["classes"].items()
        if s["train_real"] == 0 and s["val_real"] == 0
    ]
    low_real = [
        code for code, s in coverage["classes"].items()
        if 0 < s["train_real"] < 30
    ]
    plan = {
        "schema": "stage3_5.p2-supplement-plan.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "policy": [
            "Do not edit frozen GT/labels/reviews; new worklist is review-only.",
            "Do not use model predictions as labels.",
            "Do not merge/delete all ID 41 rows; each source has its own SHA/cluster/box index.",
            "Keep test split sealed; no new training or threshold changes from test.",
            "Source-level split by parent image SHA256 and content cluster; same scene/augmentation stays in one split.",
            "Exclude old80-linked sources from val_fixed and from new train until human relabel decision is recorded.",
        ],
        "review_v2_summary": coverage["sets_summary"],
        "missing_real_crop_classes_zero": missing_zero,
        "low_real_crop_classes_lt30": low_real,
        "class_gaps": {
            code: {
                "train_real": coverage["classes"][code]["train_real"],
                "val_real": coverage["classes"][code]["val_real"],
                "train_real_clusters": coverage["classes"][code]["train_real_clusters"],
                "val_real_clusters": coverage["classes"][code]["val_real_clusters"],
                "train_synthetic_compose": coverage["classes"][code]["train_synthetic_compose"],
                "recommended_new_independent_scenes": (
                    30 if coverage["classes"][code]["train_real"] == 0 else (
                        15 if coverage["classes"][code]["train_real"] < 30 else 0
                    )
                ),
            }
            for code in TARGET_CLASSES
        },
        "phases": [
            {
                "phase": "P2-A human review of 48 speed sources",
                "actions": [
                    "Reviewer opens review_v2.html/CVS, checks 36 train + 5 val + 7 test source images at native resolution.",
                    "Record a decision per row without editing frozen CSV: confirm GT, mark needs-box-check, or quarantine source.",
                    "For 36 train + 5 val sources with cls_v9 outputs, list affected outputs/augmentations before any rebuild; do not train on quarantined sources.",
                    "Keep 7 test speed sources and all 21 test mismatch boxes sealed; never copy into train/val.",
                    "Do not collapse ID 41: each SHA/cluster/box row is reviewed independently.",
                ],
            },
            {
                "phase": "P2-B human review of 21 test mismatch boxes",
                "actions": [
                    "Review 19 unique test images / 21 boxes for label-vs-prediction mismatch (W.202b, P.123b, P.117, W.201a, P.131b, P.130).",
                    "If a GT error is confirmed, log it in a new test erratum file; do not silently change test GT and do not tune thresholds on it.",
                    "Keep original test artifacts intact; predictions stay reference-only.",
                ],
            },
            {
                "phase": "P2-C real crop collection for missing/zero-real classes",
                "actions": [
                    "Collect independent real scenes for zero-real classes: R.308b, W.211a, P.136, P.138, R.301a/b/c/f/g/h, R.308a, W.201c/d (target 30 scenes each) and low-real (<30 train crops) confusables.",
                    "Require at least 10 distinct content clusters and varied lighting/distance/angle/small sizes; one source image contributes to one split only.",
                    "Hold out an independent val group from new clusters; keep current test untouched; no synthetic-only claim of real coverage.",
                    "For 48 speed sources, after human review rebuild crops/augmentations only for confirmed labels and re-check provenance links.",
                ],
            },
        ],
        "coverage": coverage,
    }
    C.write_json(C.STAGE / "p2_supplement_plan.json", plan)
    print("[P2] review_v2 rows:", len(v2_rows), "speed:", len(speed_rows), "mismatch:", len(mismatch_rows))
    print("[P2] speed summary:", json.dumps(coverage["sets_summary"]["speed_sources"], ensure_ascii=False))
    print("[P2] mismatch summary:", json.dumps(coverage["sets_summary"]["test_mismatch_boxes"], ensure_ascii=False))
    print("[P2] zero-real classes:", missing_zero)
    print("[P2] low-real classes:", low_real)
    for code in ("R.308b", "W.211a", "P.139", "P.138", "P.136", "R.301d", "R.301e", "W.201a", "W.203a"):
        print("  ", code, coverage["classes"].get(code))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
