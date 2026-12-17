"""Fix 06 tests: eval accounting/guards, provenance, mapping, crop/gate flags, UI helpers.

Run (CPU only, no training/deploy):
    VISION_DEVICE=cpu .venv\\Scripts\\python.exe backend\\tests\\test_fix_06_current_audit.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("VISION_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import yaml

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from scripts._impl import eval_cls_clean_holdout as cls_eval  # noqa: E402
from scripts._impl import fix06_eval_context as ctxmod  # noqa: E402
from scripts._impl import fix06_trace_jsonl as trace_mod  # noqa: E402
from app.domain.sign_registry import resolve_class, resolve_yolo_label  # noqa: E402
from app.services.vision_engine import (  # noqa: E402
    DEFAULT_ENABLE_CONCORDANT_REVIEW_GATE,
    DEFAULT_ENABLE_GREEN_GUIDE_REQUIRE_CLS,
    DEFAULT_ENABLE_LETTERBOX_TRIM,
    DEFAULT_ENABLE_RELATIVE_CLASSIFIER_CROP,
    DEFAULT_ENABLE_SMALL_RAW_PAD,
    TrafficSignVisionEngine,
    compute_image_stats,
    detect_letterbox_content,
)


def test_cls_accounting_boundaries_and_balanced() -> None:
    assert cls_eval.classify_padded_side(7.99) == "below_min_side"
    assert cls_eval.classify_padded_side(8.0) == "ok"
    assert cls_eval.classify_padded_side(8.01) == "ok"
    img = np.zeros((20, 20, 3), np.uint8)
    # 7x7 box after 12% padding is <8 -> crop None/below8.
    cx, cy, bw, bh = 10.0 / 20.0, 10.0 / 20.0, 7.0 / 20.0, 7.0 / 20.0
    geom_small = cls_eval.padded_crop_geometry([cx, cy, bw, bh], 20, 20)
    assert geom_small["crop_none"] and geom_small["reason"] == "crop_none_below8", geom_small
    geom_ok = cls_eval.padded_crop_geometry([0.5, 0.5, 8.0 / 20.0, 8.0 / 20.0], 20, 20)
    assert not geom_ok["crop_none"], geom_ok
    # 7.99/8/8.01 px source short-side grouping uses the real source float.
    geom_799 = cls_eval.padded_crop_geometry([0.5, 0.5, 0.0799, 0.2], 100, 100)
    assert geom_799["source_short_side_pre_pad_px"] == 7.99, geom_799
    assert cls_eval._size_bin4(geom_799["source_short_side_px"]) == "<12"
    # corner crop clamps inside source bounds and does not crash
    geom_corner = cls_eval.padded_crop_geometry([0.05, 0.05, 0.1, 0.1], 100, 100)
    x1, y1, x2, y2 = geom_corner["padded_box_int"]
    assert 0 <= x1 <= x2 <= 100 and 0 <= y1 <= y2 <= 100, geom_corner
    crop = cv2.resize(img, (20, 20))
    assert crop is not None
    # Full real accounting counts (fast: PIL header only, no inference)
    manifest = json.loads((PROJECT / "preprocessing_output/qcvn257_cls_v8/_build_manifest.json").read_text(encoding="utf-8"))
    allowed = set(manifest["taxonomy"]["class_names"]) | {"P.115-3t", "P.115-4t"}
    names = [str(x) for x in yaml.safe_load((PROJECT / "preprocessing_output/data_82.yaml").read_text(encoding="utf-8"))["names"]]
    specs_v, acc_v = cls_eval.extract_specs("val", names, allowed, legacy_fix05_code_map=True)
    specs_t, acc_t = cls_eval.extract_specs("test", names, allowed, legacy_fix05_code_map=True)
    assert acc_v["total_boxes"] == 2429 and acc_v["skipped_by_reason"].get("out_of_scope_non_sign_or_unconfirmed") == 148
    assert acc_v["skipped_by_reason"].get("crop_none_below8") == 107 and len(specs_v) == 2174
    assert acc_t["total_boxes"] == 2289 and acc_t["skipped_by_reason"].get("out_of_scope_non_sign_or_unconfirmed") == 157
    assert acc_t["skipped_by_reason"].get("crop_none_below8") == 71 and len(specs_t) == 2061
    assert acc_v["balanced_at_extract"] and acc_t["balanced_at_extract"]
    # every outcome is accounted (specs + skipped_boxes == total_boxes)
    assert len(specs_v) + len(acc_v["skipped_boxes"]) == acc_v["total_boxes"]
    assert len(specs_t) + len(acc_t["skipped_boxes"]) == acc_t["total_boxes"]
    # synthetic mixed fixture: out-of-scope + below8 + valid in one file
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "clean"
        images = root / "val" / "images"
        labels = root / "val" / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        cv2.imwrite(str(images / "x.jpg"), np.full((100, 100, 3), 200, np.uint8))
        (labels / "x.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n"      # valid class 0 P.102
            "11 0.5 0.5 0.4 0.4\n"     # ID 11 unconfirmed -> out of scope
            "0 0.05 0.05 0.02 0.02\n", # tiny corner box -> crop None below8
            encoding="utf-8",
        )
        specs, acc = cls_eval.extract_specs("val", names, allowed, clean_det=root)
        assert len(specs) == 1 and acc["total_boxes"] == 3 and len(acc["skipped_boxes"]) == 2
        assert acc["balanced_at_extract"], acc
        reasons = {b["reason"] for b in acc["skipped_boxes"]}
        assert reasons == {"out_of_scope_non_sign_or_unconfirmed", "crop_none_below8"}, reasons
    print("  [OK] cls accounting 7.99/8/8.01 + corner + exact val/test totals balanced")


def test_eval_context_guards_block_mismatch_and_legacy() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_yaml = root / "data.yaml"
        data_yaml.write_text(yaml.safe_dump({"path": root.as_posix(), "train": "train/images", "names": ["a", "b"]}), encoding="utf-8")
        params = {"detector_mode": "yolo", "yolo_conf": 0.45, "yolo_iou": 0.45, "yolo_imgsz": 640, "fast_stream": False}
        ctx = ctxmod.build_eval_context(data_yaml=data_yaml, params=params, split="val", device="cpu", detector_path=None, classifier_path=None, image_list=["x.jpg"])
        payload_ok = {
            "dataset": {"yaml": str(data_yaml), "root": str(root)},
            "config": {"params": params, "device": "cpu"},
            "split": "val",
            "images": [{"image": "x.jpg", "detections": []}],
            "evaluation_context": ctx,
        }
        assert ctxmod.validate_saved_payload(payload_ok)["ok"] is True
        # Missing context (legacy JSON like Fix03 val685) must be blocked.
        legacy = {k: v for k, v in payload_ok.items() if k != "evaluation_context"}
        v = ctxmod.validate_saved_payload(legacy)
        assert v["ok"] is False and "missing_evaluation_context_in_source" in v["blockers"], v
        # Different behaviour flag must be blocked unless explicitly registered.
        changed = json.loads(json.dumps(payload_ok))
        changed["config"]["params"]["letterbox_trim"] = True
        v2 = ctxmod.validate_saved_payload(changed)
        assert v2["ok"] is False and any("letterbox_trim" in b for b in v2["blockers"]), v2
        v2_allowed = ctxmod.validate_saved_payload(changed, allowed_param_diffs=["letterbox_trim"])
        assert v2_allowed["ok"] is True, v2_allowed
        # Two saved contexts with same settings pass; code fingerprint mismatch blocks.
        cmp_ok = ctxmod.compare_contexts(ctx, ctx)
        assert cmp_ok["ok"] is True
        ctx_bad = dict(ctx, code_fingerprint="deadbeef")
        cmp_bad = ctxmod.compare_contexts(ctx, ctx_bad)
        assert cmp_bad["ok"] is False and any("code_fingerprint" in b for b in cmp_bad["blockers"])
        # Real Fix05 legacy rescored artifact is blocked (not rewritten).
        legacy_artifact = PROJECT / "preprocessing_output/fix_05_clean_retrain_ab/val685_baseline_rescored.json"
        if legacy_artifact.is_file():
            real_payload = json.loads(legacy_artifact.read_text(encoding="utf-8"))
            assert ctxmod.validate_saved_payload(real_payload)["ok"] is False
    print("  [OK] context guards: legacy/missing/flag/code mismatch blocked; registered A/B diff allowed")


def test_runtime_default_flags_and_crop_mapping_and_trace() -> None:
    assert DEFAULT_ENABLE_LETTERBOX_TRIM is False
    assert DEFAULT_ENABLE_SMALL_RAW_PAD is False
    assert DEFAULT_ENABLE_RELATIVE_CLASSIFIER_CROP is False
    assert DEFAULT_ENABLE_CONCORDANT_REVIEW_GATE is False
    # Fix 07 GPU gates enabled green_guide_require_cls by default; the other
    # Fix06 flags failed hard gates and remain OFF.
    assert DEFAULT_ENABLE_GREEN_GUIDE_REQUIRE_CLS is True
    # relative 12% per-dimension padding: aspect/edge/no-drop test
    src = np.zeros((40, 60, 3), np.uint8)
    # near top-left corner: clamps to source edge, keeps aspect ratio of padded box
    rel = TrafficSignVisionEngine._relative_padded_classifier_crop(src, [0, 0, 8, 8])
    assert rel is not None
    crop, box = rel
    assert box == [0, 0, 9, 9] and crop.shape[:2] == (9, 9), (box, crop.shape)
    # rectangular box keeps aspect ratio (no letterbox square here)
    rel2 = TrafficSignVisionEngine._relative_padded_classifier_crop(src, [10, 10, 30, 20])
    assert rel2 is not None
    crop2, box2 = rel2
    assert abs(crop2.shape[1] / crop2.shape[0] - 20.0 / 10.0) < 0.05, (box2, crop2.shape)
    # tiny box (<8) is not dropped by a 16 px gate in classifier-crop helper
    rel3 = TrafficSignVisionEngine._relative_padded_classifier_crop(src, [5, 5, 7, 7])
    assert rel3 is not None and rel3[0].size > 0
    # model_class_id preserved + template/verified suppressed for unresolved IDs
    eng = object.__new__(TrafficSignVisionEngine)
    eng._qcvn_thumb_cache = {}
    eng.templates = {}
    det = eng._make_detection(
        "CLS-37", 0.99, [0, 0, 20, 20], (30, 30), 37, "YOLO",
        source_min_side=25,
    )
    assert det is not None
    assert det["code"] == "CLS-37" and det["class_id"] == 37 and det["model_class_id"] == 37
    assert det["verified"] is False and det["needs_review"] is True
    assert det["has_template"] is False and not det["template_data_url"]
    det_ok = eng._make_detection("P.104", 0.99, [0, 0, 20, 20], (30, 30), 13, "YOLO", source_min_side=25)
    assert det_ok is not None and det_ok["model_class_id"] == 13 and det_ok["code"] == "P.104"
    # trace exporter preserves stable proposal_id/model_class_id and strips data URLs
    result = {"resolution": {"width": 10, "height": 10}, "detections": [det], "debug": {
        "stages": {"S0": {"shape": [10, 10]}, "yolo_input": {"stage": "S0"}},
        "yolo_proposals": [{
            "source": "yolo", "proposal_id": 7, "status": "accepted", "det_bbox": [1, 1, 5, 5],
            "crop_box": [0, 0, 6, 6], "source_roi_box": [1, 1, 5, 5], "source_min_side": 4,
            "final_code": "CLS-37", "verified": False, "needs_review": True,
            "crop_data_url": "data:image/jpeg;base64,AAAA",
        }],
        "final_detections": [{**det, "_proposal_id": 7}],
    }}
    recs = trace_mod.build_trace_records(result, image_name="x.jpg", image_sha256="abc", params={})
    prop = next(r for r in recs if r["record_type"] == "proposal")
    assert prop["proposal_id"] == 7 and prop["source_roi_box"] == [1, 1, 5, 5]
    assert prop["classifier_input_images_present"]["crop_data_url"] is True
    fin = next(r for r in recs if r["record_type"] == "final_detection")
    assert fin["proposal_id"] == 7 and fin["model_class_id"] == 37
    assert "AAAA" not in json.dumps(recs)
    print("  [OK] default flags off; relative crop/mapping/trace model_class_id checks")


def test_green_guide_and_concordant_review_gate() -> None:
    eng = object.__new__(TrafficSignVisionEngine)
    # green guide require_cls behavior: colour alone cannot invent IE.451;
    # real IE.451/IE.* classifier or YOLO support is preserved.
    non_ie = {"code": "P.106a", "top": [{"code": "P.106a", "score": 0.9}, {"code": "IE.468c", "score": 0.05}]}
    assert TrafficSignVisionEngine._green_guide_classifier_supported(
        "P.106a", "P.106a", non_ie, require_cls=True
    ) is False
    assert TrafficSignVisionEngine._green_guide_classifier_supported(
        "IE.451", "P.106a", non_ie, require_cls=True
    ) is True
    ie_top = {"code": "IE.451", "top": [{"code": "IE.451", "score": 0.8}]}
    assert TrafficSignVisionEngine._green_guide_classifier_supported(
        "P.106a", "IE.451", ie_top, require_cls=True
    ) is True
    weak_ie = {"code": "P.106a", "top": [{"code": "IE.451", "score": 0.25}]}
    assert TrafficSignVisionEngine._green_guide_classifier_supported(
        "P.106a", "P.106a", weak_ie, require_cls=True
    ) is True
    # Real 1424 proposal [295,140,349,164]: strict gate rejects; opt-in review keeps it.
    img_path = PROJECT / "preprocessing_output/official82/val/images/1424.jpg"
    assert img_path.is_file()
    img = cv2.imread(str(img_path))
    assert img is not None
    h, w = img.shape[:2]
    inner = img[140:164, 295:349].copy()
    meta = resolve_yolo_label("P.130")
    cls_best = {"code": "P.130", "score": 0.9991, "margin": 0.999, "top": [{"code": "P.130", "score": 0.9991}]}
    gate_off = eng._color_gate_decision(
        inner, meta, yolo_code="P.130", yolo_conf=0.5316, cls_best=cls_best,
        cls_score=0.9991, cls_margin=0.999, bits=[], touches_edge=False, fallback=False,
        source_min_side=24, inner_bgr=inner, allow_concordant_review=False,
    )
    assert gate_off["accepted"] is False and gate_off["reason"] == "no_independent_evidence", gate_off
    gate_on = eng._color_gate_decision(
        inner, meta, yolo_code="P.130", yolo_conf=0.5316, cls_best=cls_best,
        cls_score=0.9991, cls_margin=0.999, bits=[], touches_edge=False, fallback=False,
        source_min_side=24, inner_bgr=inner, allow_concordant_review=True,
    )
    assert gate_on["accepted"] is True and gate_on["reason"] == "concordant_review_gate", gate_on
    assert gate_on["concordant_review"] is True
    # Same image 8x8 blob with disagreement must stay rejected even with flag.
    inner8 = img[350:358, 444:452].copy()
    meta104 = resolve_yolo_label("P.104")
    cls_dis = {"code": "P.127-80", "score": 0.8604, "margin": 0.8295, "top": [{"code": "P.130", "score": 0.8604}]}
    gate_small = eng._color_gate_decision(
        inner8, meta104, yolo_code="P.104", yolo_conf=0.4756, cls_best=cls_dis,
        cls_score=0.86, cls_margin=0.83, bits=[], touches_edge=False, fallback=False,
        source_min_side=8, inner_bgr=inner8, allow_concordant_review=True,
    )
    assert gate_small["accepted"] is False, gate_small
    # Fix 07 enabled green_guide_require_cls by default after passing all hard gates.
    assert DEFAULT_ENABLE_GREEN_GUIDE_REQUIRE_CLS is True
    # Unconfirmed mapping keeps its own code, but legacy classifier P.104 can
    # support tiny review-only rescue for CLS-37 (v7/v8 taxonomy has no CLS).
    meta37 = resolve_yolo_label("CLS-37")
    assert meta37 and meta37.get("classifier_legacy_codes") == ("P.104",), meta37
    small = np.full((11, 11, 3), (238, 244, 248), np.uint8)
    small[:2, :] = (0, 0, 210)
    small[-2:, :] = (0, 0, 210)
    small[:, :2] = (0, 0, 210)
    small[:, -2:] = (0, 0, 210)
    cls104 = {"code": "P.104", "score": 0.90, "margin": 0.80, "top": [{"code": "P.104", "score": 0.90}]}
    rescue_alias = TrafficSignVisionEngine._small_sign_rescue_evidence(
        code="CLS-37", category="prohibitory", cls_best=cls104,
        cls_score=0.90, cls_margin=0.80, inner_bgr=small,
        source_min_side=11, yolo_code="CLS-37", fallback=False,
        dropped_background=False, yolo_conf=0.659,
        legacy_cls_codes=("P.104",),
    )
    assert rescue_alias and rescue_alias["path"] == "classifier_colour", rescue_alias
    assert rescue_alias.get("legacy_cls_alias") == "P.104", rescue_alias
    rescue_without_alias = TrafficSignVisionEngine._small_sign_rescue_evidence(
        code="CLS-37", category="prohibitory", cls_best=cls104,
        cls_score=0.90, cls_margin=0.80, inner_bgr=small,
        source_min_side=11, yolo_code="CLS-37", fallback=False,
        dropped_background=False, yolo_conf=0.659,
        legacy_cls_codes=(),
    )
    assert rescue_without_alias is None, rescue_without_alias
    print("  [OK] green guide require-cls helper; 1424 concordant review gate opt-in keeps P.130 review; 8x8 disagreement rejected; CLS-37 review-only alias rescue")


def test_letterbox_content_stats_and_default_flags() -> None:
    # Synthetic letterboxed scene: content coordinates stay in original canvas.
    img = np.zeros((120, 160, 3), np.uint8)
    rng = np.random.default_rng(7)
    content = rng.integers(80, 220, size=(80, 140, 3), dtype=np.uint8)
    img[20:100, 10:150] = content
    info = detect_letterbox_content(img)
    assert info["applied"] is True, info
    assert info["content_bbox"] == [10, 20, 150, 100], info
    full = compute_image_stats(img)
    cropped = compute_image_stats(img, content_bbox=info["content_bbox"])
    assert full["mean_luminance"] < cropped["mean_luminance"], (full, cropped)
    # True night-like scene (dark but non-uniform across the frame, no artificial bars).
    night = rng.integers(4, 42, size=(120, 160, 3), dtype=np.uint8)
    night[30:90, 40:120] = rng.integers(25, 130, size=(60, 80, 3), dtype=np.uint8)
    info_night = detect_letterbox_content(night)
    assert info_night["applied"] is False, info_night
    assert info_night["content_bbox"] == [0, 0, 160, 120]
    # A flat dark frame is indistinguishable from artificial padding by this
    # heuristic; document as limitation rather than force-trimming night scenes.
    # Fix 03 both flags remain off by default (do not enable just for TP).
    assert DEFAULT_ENABLE_LETTERBOX_TRIM is False and DEFAULT_ENABLE_SMALL_RAW_PAD is False
    print("  [OK] letterbox content stats preserve original coords; night scene untouched; Fix03 flags off")


def test_1424_runtime_mapping_and_concordant_flag() -> None:
    from scripts._impl.eval_upload_pipeline_ablation import UPLOAD_PARAMS
    # Active C2 runtime fixture for 1424.jpg mapping + opt-in concordant_review_gate
    eng = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    img = cv2.imread(str(PROJECT / "preprocessing_output/official82/val/images/1424.jpg"))
    params = dict(UPLOAD_PARAMS)
    res = eng.process_frame(img, params)
    dets = res["detections"]
    assert not any(d["code"] == "P.107" for d in dets), dets
    id37 = [d for d in dets if d["model_class_id"] == 37 and d["code"] == "CLS-37"]
    assert id37, dets
    assert id37[0]["verified"] is False and id37[0]["needs_review"] is True
    assert id37[0]["has_template"] is False and not id37[0].get("template_data_url")
    # C2 directly detects P.130 at the content edge (bbox [293,140,349,163],
    # 2 px left / 1 px shorter than the old C0 [295,140,349,164] fixture).
    p130 = [
        d for d in dets
        if d["code"] == "P.130"
        and abs(d["bbox_px"][0] - 293) <= 5
        and abs(d["bbox_px"][1] - 140) <= 3
    ]
    assert p130, dets
    td = p130[0]
    assert td["verified"] is True and td["needs_review"] is False, td
    res_dbg = eng.process_frame(img, {**params, "debug": True, "debug_images": False})
    dbg = res_dbg.get("debug") or {}
    content_bbox = (dbg.get("letterbox") or {}).get("content_bbox")
    assert content_bbox == [0, 140, 640, 500], content_bbox
    prop = next(
        (
            p for p in (dbg.get("yolo_proposals") or [])
            if p.get("status") == "accepted"
            and p.get("final_code") == "P.130"
            and p.get("touches_content_edge") is True
            and abs(float((p.get("det_bbox") or [0])[0]) - 293) <= 5
            and abs(float((p.get("det_bbox") or [0, 0])[1]) - 140) <= 3
        ),
        None,
    )
    assert prop is not None, [(p.get("final_code"), p.get("det_bbox"), p.get("touches_content_edge")) for p in (dbg.get("yolo_proposals") or [])]
    assert prop.get("touches_edge") is True and prop.get("touches_canvas_edge") is False, prop
    assert prop.get("source_roi_box") == prop.get("det_bbox"), prop
    res_on = eng.process_frame(img, {**params, "concordant_review_gate": True})
    target_on = [
        d for d in res_on["detections"]
        if d["code"] == "P.130" and abs(d["bbox_px"][0] - 293) <= 5 and abs(d["bbox_px"][1] - 140) <= 3
    ]
    assert target_on and target_on[0]["verified"] is True, res_on["detections"]
    print("  [OK] 1424 runtime on C2: ID37 -> CLS-37 review/no template; P.130 maps at content edge (touches_content_edge=True, verified)")


def run_all() -> int:
    tests = [
        test_cls_accounting_boundaries_and_balanced,
        test_eval_context_guards_block_mismatch_and_legacy,
        test_runtime_default_flags_and_crop_mapping_and_trace,
        test_green_guide_and_concordant_review_gate,
        test_letterbox_content_stats_and_default_flags,
        test_1424_runtime_mapping_and_concordant_flag,
    ]
    print("[FIX 06 CURRENT AUDIT TESTS]")
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  [PASS] {test.__name__}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {test.__name__}")
            import traceback
            traceback.print_exc()
    if failed:
        print(f"[SUMMARY] {failed}/{len(tests)} Fix 06 checks FAILED")
        return 1
    print(f"[SUMMARY] all {len(tests)} Fix 06 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
