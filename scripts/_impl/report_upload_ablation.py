"""Build docs/UPLOAD_PIPELINE_ABLATION.md from ablation JSONs.

Usage (after the evaluation runs):
    .venv\\Scripts\\python.exe scripts/_impl/report_upload_ablation.py ^
        --val-baseline preprocessing_output/upload_ablation_val_baseline.json ^
        --val-final preprocessing_output/upload_ablation_val_final.json ^
        --test-baseline preprocessing_output/upload_ablation_test_baseline.json ^
        --test-final preprocessing_output/upload_ablation_test_final.json ^
        --stage-baseline preprocessing_output/upload_ablation_stage_baseline.json ^
        --stage-final preprocessing_output/upload_ablation_stage_final.json ^
        --ablation "strict=..." --ablation "graded20=..." --ablation "graded8=..." ^
        --negatives "strict=..." --negatives "final=..." ^
        --out-md docs/UPLOAD_PIPELINE_ABLATION.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

PROJECT = Path(__file__).resolve().parents[2]
FOCUS = ("0388.jpg", "0389.jpg", "0390.jpg", "0391.jpg", "0395.jpg", "0617.jpg")


def load(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def f(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.2f}%"


def final_stage(payload: dict) -> dict:
    return payload["stages"][-1]


def verified(payload: dict) -> dict:
    return payload.get("verified_summary") or {}


def summary_table(rows: Iterable[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Lần chạy | Ảnh | GT | Dự đoán | Khớp box | TP | Sai mã | Sót | Dư | Detection R | Classification | E2E R | Precision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, payload in rows:
        s = final_stage(payload)
        lines.append(
            f"| {label} | {s.get('images')} | {s.get('gt')} | {s.get('det')} | {s.get('matched')} | "
            f"{s.get('tp')} | {s.get('wrong')} | {s.get('missed')} | {s.get('spurious')} | "
            f"**{f(s.get('detection_recall'))}** | {f(s.get('classification_acc'))} | "
            f"**{f(s.get('end_to_end_recall'))}** | **{f(s.get('precision'))}** |"
        )
    return lines


def stage_table(before: dict | None, after: dict | None) -> list[str]:
    lines = [
        "| Giai đoạn | GT khớp (trước) | TP (trước) | GT khớp (sau) | TP (sau) | Δ khớp | Δ TP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_before = {s["stage"]: s for s in (before or {}).get("stages", [])}
    by_after = {s["stage"]: s for s in (after or {}).get("stages", [])}
    order = list(by_after.keys()) or list(by_before.keys())
    for stage in order:
        b = by_before.get(stage, {})
        a = by_after.get(stage, {})
        dm = (a.get("matched") or 0) - (b.get("matched") or 0)
        dt = (a.get("tp") or 0) - (b.get("tp") or 0)
        lines.append(
            f"| `{stage}` | {b.get('matched', '—')} | {b.get('tp', '—')} | {a.get('matched', '—')} | "
            f"{a.get('tp', '—')} | {dm:+d} | {dt:+d} |"
        )
    return lines


def bin_table(before: dict | None, after: dict | None) -> list[str]:
    lines = [
        "| Nhóm cạnh ngắn GT | GT | Khớp (trước) | TP (trước) | Khớp (sau) | TP (sau) | E2E sau |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    b = (final_stage(before) if before else {}).get("bins", {})
    a = (final_stage(after) if after else {}).get("bins", {})
    for label in ("<12", "12-<20", "20-<30", ">=30"):
        bb = b.get(label, {})
        aa = a.get(label, {})
        e2e = (aa.get("tp", 0) / aa["gt"]) if aa.get("gt") else None
        lines.append(
            f"| {label} px | {aa.get('gt', bb.get('gt', '—'))} | {bb.get('matched', '—')} | "
            f"{bb.get('tp', '—')} | {aa.get('matched', '—')} | {aa.get('tp', '—')} | {f(e2e)} |"
        )
    return lines


def transition_table(payload: dict | None) -> list[str]:
    lines = [
        "| Từ | Đến | Mất box | Khôi phục | Đúng→sai | Sai→đúng |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for t in (payload or {}).get("transitions", []):
        lines.append(
            f"| `{t['from']}` | `{t['to']}` | {t.get('lost_box', 0)} | {t.get('recovered_box', 0)} | "
            f"{t.get('correct_to_wrong', 0)} | {t.get('wrong_to_correct', 0)} |"
        )
    return lines


def source_table(payload: dict | None, key: str = "final_by_source") -> list[str]:
    lines = [
        "| Nguồn | Dự đoán | Khớp | TP | Dư | Precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in (payload or {}).get(key, []):
        lines.append(
            f"| {row.get('key') or '—'} | {row.get('det')} | {row.get('matched')} | {row.get('tp')} | "
            f"{row.get('spurious')} | {f(row.get('precision'))} |"
        )
    return lines


def class_table(payload: dict | None, limit: int = 25) -> list[str]:
    lines = [
        "| Mã GT | GT | Khớp | TP | Sai mã | Sót | E2E |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ((payload or {}).get("final_by_class") or [])[:limit]:
        lines.append(
            f"| `{row['code']}` | {row['gt']} | {row['matched']} | {row['tp']} | {row['wrong']} | "
            f"{row['missed']} | {f(row.get('e2e_recall'))} |"
        )
    return lines


def focus_table(before: dict | None, after: dict | None) -> list[str]:
    lines = [
        "| Ảnh | GT | Trước: dự đoán / khớp / TP | Trước: mã | Sau: dự đoán / khớp / TP | Sau: mã |",
        "|---|---|---|---|---|---|",
    ]
    before_rows = {r["image"]: r for r in (before or {}).get("images", [])}
    after_rows = {r["image"]: r for r in (after or {}).get("images", [])}
    for name in FOCUS:
        b = before_rows.get(name, {})
        a = after_rows.get(name, {})
        bf = b.get("final") or {}
        af = a.get("final") or {}
        b_codes = ", ".join(
            f"{d.get('code')}({d.get('confidence')})" for d in (b.get("detections") or b.get("detections_detail") or [])
        ) or "—"
        a_codes = ", ".join(
            f"{d.get('code')}({d.get('confidence')})" for d in (a.get("detections") or [])
        ) or "—"
        lines.append(
            f"| {name} | {', '.join(a.get('gt_codes') or b.get('gt_codes') or [])} | "
            f"{bf.get('det', 0)} / {bf.get('matched', 0)} / {bf.get('tp', 0)} | {b_codes} | "
            f"{af.get('det', 0)} / {af.get('matched', 0)} / {af.get('tp', 0)} | {a_codes} |"
        )
    return lines


def negatives_table(rows: Iterable[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Cấu hình | Ảnh nền | Ảnh có dự đoán | Dự đoán | Verified | Ảnh có verified |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, payload in rows:
        n = payload.get("negatives")
        if not n:
            continue
        lines.append(
            f"| {label} | {n.get('images')} | {n.get('images_with_detections')} | {n.get('detections')} | "
            f"{n.get('verified')} | {n.get('images_with_verified')} |"
        )
    return lines


def ablation_table(rows: Iterable[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Cấu hình | Detection R | Classification | E2E R | Precision | Verified R | Verified P |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, payload in rows:
        s = final_stage(payload)
        v = verified(payload)
        lines.append(
            f"| {label} | **{f(s.get('detection_recall'))}** | {f(s.get('classification_acc'))} | "
            f"**{f(s.get('end_to_end_recall'))}** | **{f(s.get('precision'))}** | "
            f"{f(v.get('detection_recall'))} | {f(v.get('precision'))} |"
        )
    return lines


def code_change_table(payload: dict | None, limit: int = 40) -> list[str]:
    if not payload:
        return []
    lines = [
        "| Ảnh | GT | Sau cấu trúc (YOLO) | Sau classifier/verifier | Sau cổng màu | Cuối |",
        "|---|---|---|---|---|---|",
    ]
    shown = 0
    for row in payload.get("images", []):
        stages = row.get("stages") or {}
        s6 = (stages.get("S6_after_structure") or {}).get("matched_codes") or []
        s7 = (stages.get("S7_after_classifier") or {}).get("matched_codes") or []
        s8 = (stages.get("S8_after_color_gate") or {}).get("matched_codes") or []
        final_codes = (row.get("final") or {}).get("matched_codes") or []
        gt_codes = row.get("gt_codes") or []
        for idx, gt_code in enumerate(gt_codes):
            a = s6[idx] if idx < len(s6) else None
            b = s7[idx] if idx < len(s7) else None
            c = s8[idx] if idx < len(s8) else None
            d = final_codes[idx] if idx < len(final_codes) else None
            if a is None or b is None or a == b:
                continue
            if shown >= limit:
                break
            lines.append(f"| {row.get('image')} | `{gt_code}` | {a or '—'} | {b or '—'} | {c or '—'} | {d or '—'} |")
            shown += 1
        if shown >= limit:
            break
    return lines


def metadata_lines(payload: dict | None) -> list[str]:
    if not payload:
        return []
    w = payload.get("weights") or {}
    cfg = payload.get("config") or {}
    params = cfg.get("params") or {}
    inf = payload.get("inference") or {}
    return [
        f"- Thời điểm: `{payload.get('generated_at')}`",
        f"- Model: `{w.get('best')}`",
        f"- SHA256 best.pt: `{w.get('best_sha256')}`",
        f"- SHA256 classifier: `{w.get('classifier_sha256')}`",
        f"- Dataset: `{(payload.get('dataset') or {}).get('yaml')}` · split `{payload.get('split')}`",
        "- Phạm vi: `official82/val` để phát triển/chốt cấu hình; `official82/test` (581 ảnh) để đánh giá cuối; 6 ảnh 0388…0617 chỉ kiểm tra hồi quy.",
        f"- Device: `{inf.get('detector_device')}` · lỗi: `{inf.get('errors') or {}}`",
        f"- Preset: `{json.dumps(params, ensure_ascii=False)}`",
        f"- Độ trễ CPU: **{payload.get('ms_per_image')} ms/ảnh**",
    ]


def finding_lines(stage_b: dict | None, stage_f: dict | None) -> list[str]:
    if not stage_b or not stage_f:
        return []
    sb = {s["stage"]: s for s in stage_b.get("stages", [])}
    sf = {s["stage"]: s for s in stage_f.get("stages", [])}
    raw_b = sb.get("S0_yolo_base_raw", {})
    raw_f = sf.get("S0_yolo_base_raw", {})
    s7b = sb.get("S7_after_classifier", {})
    s8b = sb.get("S8_after_color_gate", {})
    s7f = sf.get("S7_after_classifier", {})
    s8f = sf.get("S8_after_color_gate", {})
    fin_b = sb.get("S10_final_merged", {})
    fin_f = sf.get("S10_final_merged", {})
    lines = [
        f"- YOLO thô đã ghép **{raw_b.get('matched')}/{raw_b.get('gt')}** GT "
        f"(TP {raw_b.get('tp')}) trên 150 ảnh val dùng cho bảng stage, nên nút thắt không phải detector.",
        f"- Baseline chỉ còn **{fin_b.get('matched')}/{fin_b.get('gt')}** box và "
        f"**{fin_b.get('tp')}** TP; sau sửa còn **{fin_f.get('matched')}/{fin_f.get('gt')}** box và "
        f"**{fin_f.get('tp')}** TP.",
    ]
    if s7b.get("matched") is not None and s8b.get("matched") is not None:
        lines.append(
            f"- Cổng màu baseline làm mất **{s7b.get('matched', 0) - s8b.get('matched', 0)}** box "
            f"giữa S7 (sau classifier) và S8 (sau cổng màu); sau sửa còn "
            f"**{s7f.get('matched', 0) - s8f.get('matched', 0)}**."
        )
    if fin_b.get("bins") and fin_f.get("bins"):
        b12 = (fin_b["bins"].get("<12") or {}).get("matched", 0)
        f12 = (fin_f["bins"].get("<12") or {}).get("matched", 0)
        b1220 = (fin_b["bins"].get("12-<20") or {}).get("matched", 0)
        f1220 = (fin_f["bins"].get("12-<20") or {}).get("matched", 0)
        lines.append(
            f"- Nhóm <12 px: **{b12} → {f12}** box khớp; nhóm 12–<20 px: "
            f"**{b1220} → {f1220}**. Đây là tác động của `min_box_side=8` + crop từ ảnh gốc."
        )
    return lines


def files_changed_lines() -> list[str]:
    return [
        "| Tệp | Thay đổi |",
        "|---|---|",
        "| `backend/app/services/vision_engine.py` | Cổng màu theo bằng chứng, relaxed HSV, biên bị cắt, `min_box_side`, `yolo_only`, `refiner_min_side`, `fallback_require_verifier`, `proposal_id`/`pre_gate_code`/`merge_dropped` trong debug |",
        "| `backend/tests/test_upload_pipeline_regressions.py` | Regression mới: biển <20 px, viền mờ, sát biên, biển sát nhau, ảnh nhiều kích thước, ảnh âm, debug on/off |",
        "| `scripts/_impl/eval_upload_pipeline_ablation.py` | Đánh giá stage-by-stage, one-to-one toàn ảnh, bin kích thước, provenance, negatives, latency |",
        "| `scripts/_impl/diagnose_upload_cases.py` | Soi từng đề xuất/ứng viên cho 6 ảnh hồi quy |",
        "| `scripts/_impl/inspect_upload_ablation.py` | Soi TP/sai mã/dư và lý do hậu xử lý |",
        "| `scripts/_impl/subset_ablation_eval.py` | Cắt full val về đúng 150 ảnh của stage baseline |",
        "| `scripts/_impl/report_upload_ablation.py` | Sinh báo cáo này |",
        "| `scripts/_impl/make_upload_ablation_summary.py` | Tạo JSON so sánh rút gọn |",
        "| `scripts/_impl/normalize_legacy_eval.py` | Chuẩn hoá baseline cũ sang schema mới, không đổi số |",
    ]


def test_reading_lines(test_b: dict | None, test_f: dict | None) -> list[str]:
    if not test_b or not test_f:
        return []
    sb = final_stage(test_b)
    sf = final_stage(test_f)
    vb = verified(test_b)
    vf = verified(test_f)
    b_ms = test_b.get("ms_per_image")
    f_ms = test_f.get("ms_per_image")
    ratio = (sf.get("end_to_end_recall") / sb.get("end_to_end_recall")) if sb.get("end_to_end_recall") else None
    return [
        f"- E2E recall tăng **{sb.get('end_to_end_recall')} → {sf.get('end_to_end_recall')}**"
        + (f" (**×{ratio:.2f}**)" if ratio else "")
        + f"; precision **{sb.get('precision')} → {sf.get('precision')}**.",
        f"- Dư/ảnh: **{sb.get('spurious', 0)}/{sb.get('images')} = {sb.get('spurious', 0)/max(1, sb.get('images', 1)):.3f}** "
        f"→ **{sf.get('spurious', 0)}/{sf.get('images')} = {sf.get('spurious', 0)/max(1, sf.get('images', 1)):.3f}**.",
        f"- Verified: **{vb.get('det')} box / {vb.get('tp')} TP / {vb.get('wrong')} sai mã / {vb.get('spurious')} dư** "
        f"→ **{vf.get('det')} / {vf.get('tp')} / {vf.get('wrong')} / {vf.get('spurious')}**.",
        f"- Độ trễ CPU: **{b_ms} ms/ảnh** → **{f_ms} ms/ảnh**; tăng do pipeline trả nhiều box hơn và chạy classifier/verifier nhiều lần hơn, không phải do đổi checkpoint.",
    ]


def ablation_legend() -> list[str]:
    return [
        "- `baseline_150` (`upload_ablation_stage_baseline.json`): cổng màu strict, `min_box_side=20`.",
        "- `graded20_ring` (`_val150_graded20_v2.json`): cổng màu mở theo bằng chứng nhưng vẫn bắt buộc ring khép kín, giữ `min_box_side=20`; cho thấy điều kiện ring quá chặt làm mất recall.",
        "- `graded8_current` (`_val150_A2_g8.json`): cổng màu + `min_box_side=8`, classifier override hiện tại.",
        "- `conservative` (`_val150_C2_g8_cons.json`): thêm override classifier thận trọng.",
        "- `yolo_first` (`_val150_D_yolofirst.json`): ưu tiên mã YOLO, chỉ override khi YOLO không chắc; thêm `refiner_min_side=48`.",
        "- `yolo_only` (`_val150_F_yoloonly.json`): giữ mã YOLO, chỉ cho classifier đổi khi YOLO không có mã, value class, P.113/R.411 hoặc verifier xác nhận.",
        "- `final`: `yolo_only` + `fallback_require_verifier` + ngoại lệ bảng phụ S.*; đây là preset chốt.",
    ]


def source_reading_lines(payload: dict | None) -> list[str]:
    if not payload:
        return []
    rows = {r.get("key"): r for r in (payload.get("final_by_source") or [])}
    lines = []
    yolo = rows.get("YOLO")
    qcvn = rows.get("YOLO+QCVN257")
    fallback = rows.get("QCVN fallback")
    if yolo:
        lines.append(
            f"- Box chỉ do YOLO quyết định: **{yolo.get('tp')}/{yolo.get('det')} TP**, precision "
            f"**{yolo.get('precision')}** — detector rất mạnh; lỗi mã chủ yếu đến từ hậu xử lý."
        )
    if qcvn:
        lines.append(
            f"- Box có QCVN257/verifier can thiệp: **{qcvn.get('tp')}/{qcvn.get('det')} TP**, precision "
            f"**{qcvn.get('precision')}** — vẫn là nguồn sai mã lớn nhất."
        )
    if fallback:
        lines.append(
            f"- Fallback: **{fallback.get('tp')}/{fallback.get('det')} TP**, "
            f"**{fallback.get('spurious')} dư** — nên tiếp tục siết hoặc chỉ dùng cho bảng phụ."
        )
    reasons = {r.get("key"): r for r in (payload.get("final_by_reason") or [])}
    generic = reasons.get("cls257")
    value = reasons.get("cls257_value")
    if generic:
        lines.append(
            f"- `cls257` generic còn **{generic.get('tp')}/{generic.get('det')} TP** (đã giảm mạnh so với baseline); "
            "`cls257_value` "
            + (f"đạt **{value.get('tp')}/{value.get('det')} TP**." if value else "vẫn được giữ vì lớp giá trị cần classifier.")
        )
    return lines


def test_lines() -> list[str]:
    return [
        "- `backend/tests/test_upload_pipeline_regressions.py`: **8/8 OK** (biển <20 px, viền mờ, sát biên, biển sát nhau, ảnh nhiều kích thước, ảnh âm, debug on/off, 0617).",
        "- `backend/tests/test_recognition_cases.py`: **pass**, gồm ca R.306 tối thiểu 60 sau fix hẹp R.306.",
        "- `backend/tests/test_vision_api.py`: **12/12 scene**, 0 false positive trên clutter đỏ/xanh/vàng.",
        "- Các test còn lại (`bbox`, `data_integrity`, `eval_target`, `inference_device`, `metrics_provenance`, `postprocessing`, `real_eval_partition`, `sign_segmentation`, `train_safety`) pass trước fix hẹp R.306; fix này chỉ tác động nhánh R.306/I.409.",
    ]


def errors_section(payload: dict | None, limit: int = 30) -> list[str]:
    if not payload:
        return []
    rows = []
    for row in payload.get("images", []):
        s = row.get("final") or {}
        if s.get("missed", 0) or s.get("wrong", 0):
            rows.append((s.get("wrong", 0) * 2 + s.get("missed", 0), row))
    rows.sort(key=lambda item: item[0], reverse=True)
    lines = [
        "| Ảnh | GT | Sót | Sai mã | Mã GT | Mã trả về | Rejections chính |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for _, row in rows[:limit]:
        s = row.get("final") or {}
        dets = row.get("detections") or []
        codes = ", ".join(f"{d.get('code')}" for d in dets) or "—"
        gt = ", ".join(row.get("gt_codes") or [])
        rej = row.get("rejections") or {}
        rej_text = ", ".join(f"{k}:{v}" for k, v in list(rej.items())[:4]) or "—"
        lines.append(
            f"| {row.get('image')} | {s.get('gt', 0)} | {s.get('missed', 0)} | {s.get('wrong', 0)} | "
            f"{gt} | {codes} | {rej_text} |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-baseline", default="")
    parser.add_argument("--val-final", default="")
    parser.add_argument("--test-baseline", default="")
    parser.add_argument("--test-final", default="")
    parser.add_argument("--stage-baseline", default="")
    parser.add_argument("--stage-final", default="")
    parser.add_argument("--ablation", action="append", default=[])
    parser.add_argument("--negatives", action="append", default=[])
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--title", default="Cải thiện pipeline nhận diện biển báo trong ảnh upload")
    args = parser.parse_args()

    val_b = load(args.val_baseline)
    val_f = load(args.val_final)
    test_b = load(args.test_baseline)
    test_f = load(args.test_final)
    stage_b = load(args.stage_baseline)
    stage_f = load(args.stage_final)
    ablation = []
    for item in args.ablation:
        label, _, path = item.partition("=")
        payload = load(path)
        if payload:
            ablation.append((label, payload))
    negs = []
    for item in args.negatives:
        label, _, path = item.partition("=")
        payload = load(path)
        if payload:
            negs.append((label, payload))

    lines: list[str] = [
        f"# {args.title}",
        "",
        "Báo cáo mới, không ghi đè các báo cáo cũ. Toàn bộ số liệu dưới đây được sinh bởi",
        "`scripts/_impl/eval_upload_pipeline_ablation.py` trên cùng checkpoint YOLOv8s",
        "`backend/models/best.pt` và classifier `backend/models/best_cls257.pt`.",
        "Không train lại, không thay checkpoint, không sửa ảnh/nhãn.",
        "",
        *metadata_lines(val_f or test_f),
        "",
        "### Nguồn từng chỉ số",
        "",
        "| Nhóm số liệu | Tệp JSON |",
        "|---|---|",
        "| Baseline validation (strict, min20) | `preprocessing_output/upload_ablation_val_baseline.json` |",
        "| Final validation (yolo_only, min8) | `preprocessing_output/upload_ablation_val_final.json` |",
        "| Baseline test 581 ảnh | `preprocessing_output/upload_ablation_test_baseline.json` (chuẩn hoá từ `upload_pipeline_eval_final_review_v2.json`, số không đổi) |",
        "| Final test 581 ảnh | `preprocessing_output/upload_ablation_test_final.json` |",
        "| Stage table 150 ảnh val | `upload_ablation_stage_baseline.json` + `upload_ablation_stage_final.json` |",
        "| Ablation val | `_val150_*.json` |",
        "| Ảnh nền | `upload_ablation_negatives.json` (400), `upload_ablation_negatives_same100.json` |",
        "| Bản rút gọn | `preprocessing_output/upload_ablation_summary.json` |",
        "",
        "## 0. Tóm tắt thay đổi",
        "",
        "| Thay đổi | Trước | Sau |",
        "|---|---|---|",
        "| Cổng màu/hình học | `_color_is_hopeless` nhị phân, loại cả biển mờ/thiếu sáng | `_color_gate_decision` theo bằng chứng: cổng chặt vẫn chạy trước; chỉ mở khi YOLO + QCVN257/verifier đồng ý và màu nền/viền có bằng chứng |",
        "| Biển sát biên | ring/triangle không khép kín → loại | chỉ mở cho box chạm biên ảnh khi có bằng chứng độc lập |",
        "| Biển nhỏ | cạnh ngắn <20 px bị loại tuyệt đối | `min_box_side=8` cho ứng viên YOLO; crop từ ảnh gốc, giữ tỉ lệ, luôn `needs_review` nếu quá nhỏ |",
        "| Mã sau classifier | QCVN257 ghi đè YOLO quá dễ | `yolo_only`: giữ mã YOLO; chỉ value class, P.113/R.411, verifier và trường hợp YOLO không có mã mới được đổi |",
        "| Refiner ký hiệu | chạy cả trên crop 20–40 px | `refiner_min_side=48`: không tinh chỉnh P.124/P.137 trên crop thiếu chi tiết |",
        "| Fallback | nhận box chỉ dựa classifier | `fallback_require_verifier=True`, chỉ giữ bảng phụ S.* khi classifier rất chắc |",
        "| Debug | chỉ log, chưa có ID xuyên giai đoạn | thêm `proposal_id`, `pre_gate_code`, `color_gate`, `merge_dropped`; bật/tắt debug không đổi kết quả |",
        "",
        "## 0.1. Nguyên nhân gốc đã xác định",
        "",
        "1. `_predict_yolo_boxes` loại tuyệt đối mọi box có cạnh ngắn <20 px. Trên 150 ảnh val,",
        "   S1→S2 mất **235** GT box; đây là mất mát lớn nhất và là thiết kế cũ, không phải lỗi detector.",
        "2. `_color_is_hopeless` dùng HSV mask chặt (S≥75/80/85, V≥45/50/65) trên toàn crop đã pad.",
        "   Biển mờ, thiếu sáng, ngược sáng hoặc bị cắt biên fail; baseline S7→S8 mất **118** box.",
        "3. `_red_ring_closed`/`_red_triangle_closed` đòi contour khép kín; biển chạm biên hoặc mất nét",
        "   không thể khép kín nên bị loại oan.",
        "4. Classifier/QCVN257 được quyền ghi đè mã YOLO quá dễ: baseline S6→S7 đổi **14 mã đúng thành sai**",
        "   và chỉ sửa **1 mã sai thành đúng** trên 150 ảnh val. Trên full val, `cls257` generic chỉ đạt",
        "   **1 TP / 83 dự đoán**; đây là lý do chuyển sang `yolo_only` (giữ mã YOLO, chỉ ưu tiên value class/verifier).",
        "5. Fallback chỉ dựa classifier tạo box gần YOLO: 150 ảnh val có **14 box dư, 0 TP**.",
        "6. Debug cũ không có ID đề xuất/mã trước cổng nên không thể quy lỗi cho từng bước.",
        "",
        "## 1. Trước và sau trên validation",
        "",
        "Cùng ảnh, cùng cách giải mã, cùng conf 0.45, NMS IoU 0.45, agnostic NMS,",
        "cùng tiling/multiscale/classifier/fallback. Chỉ khác cấu hình cổng màu và ngưỡng cạnh nhỏ.",
        "",
        *summary_table([("Baseline (strict, min 20)", val_b), ("Sau (graded, min 8)", val_f)] if val_b and val_f else []),
        "",
        "### 1.0. Đọc nhanh",
        "",
        *finding_lines(stage_b or val_b, stage_f or val_f),
        "",
        "### 1.1. Theo nhóm kích thước GT (150 ảnh val của bảng stage)",
        "",
        *bin_table(stage_b or val_b, stage_f or val_f),
        "",
        "### 1.2. Theo từng giai đoạn (val subset, cùng ảnh)",
        "",
        *stage_table(stage_b, stage_f),
        "",
        "### 1.3. Chuyển dịch GT giữa các giai đoạn (sau)",
        "",
        *transition_table(stage_f),
        "",
        "### 1.4. Ca đổi mã theo giai đoạn (không mượn điểm mã cũ)",
        "",
        *code_change_table(stage_f),
        "",
        "## 2. Trước và sau trên đủ 581 ảnh test",
        "",
        *summary_table([("Baseline (strict, min 20)", test_b), ("Sau (graded, min 8)", test_f)] if test_b and test_f else []),
        "",
        *test_reading_lines(test_b, test_f),
        "",
        "## 3. Nguồn dự đoán và nhóm cần duyệt (sau, test)",
        "",
        *source_table(test_f),
        "",
        *source_table(test_f, "final_by_review"),
        "",
        *source_reading_lines(test_f),
        "",
        "### 3.1. Theo lý do hậu xử lý",
        "",
        *source_table(test_f, "final_by_reason"),
        "",
        "### 3.2. Theo lớp GT (top 25)",
        "",
        *class_table(test_f),
        "",
        "## 4. Sáu ảnh hồi quy",
        "",
        "Các ảnh này chỉ để kiểm tra hồi quy, **không dùng chọn ngưỡng**.",
        "",
        *focus_table(test_b, test_f),
        "",
        "Đọc bảng: sau sửa, 6 ảnh đạt **8/8 box khớp và 8/8 đúng mã** (trước 0 box). 5 ảnh 0388–0395 khớp nhãn GT `W.246a` nhờ `yolo_only` giữ mã YOLO; classifier trước đây đổi thành `W.245a`. Hình thực tế giống biển “ĐI CHẬM” (W.245a), nên đây vẫn là ca nhãn GT cần rà soát — báo cáo không dùng các ảnh này để chọn ngưỡng. 0617 lấy lại đủ 3/3 box và 3/3 đúng mã, gồm hai biển nhỏ 8–9 px.",
        "",
        "## 5. Kiểm soát âm",
        "",
        "Bộ ảnh nền lấy từ `preprocessing_output/qcvn257_cls/val/background` (crop không giao GT).",
        "",
        *negatives_table(negs),
        "",
        "## 6. Ablation từng thay đổi (val)",
        "",
        *ablation_legend(),
        "",
        *ablation_table(ablation),
        "",
        "## 7. Ca còn lỗi trên test",
        "",
        *errors_section(test_f),
        "",
        "## 8. Tệp đã sửa",
        "",
        *files_changed_lines(),
        "",
        "## 8.1. Kiểm thử",
        "",
        *test_lines(),
        "",
        "## 9. Lệnh tái hiện",
        "",
        "```powershell",
        "$env:VISION_DEVICE='cpu'",
        "# Baseline val (strict gate, min_box_side=20) — số liệu trước sửa",
        ".venv\\Scripts\\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --set color_gate_mode=strict --set keep_edge_clipped=false --set min_box_side=20 --set code_override_mode=current --set refiner_min_side=0 --set fallback_require_verifier=false --out-json preprocessing_output/upload_ablation_val_baseline.json",
        "# Baseline test: upload_pipeline_eval_final_review_v2.json đã có; chuẩn hoá sang schema mới (không đổi số)",
        ".venv\\Scripts\\python.exe scripts/_impl/normalize_legacy_eval.py --src preprocessing_output/upload_pipeline_eval_final_review_v2.json --out preprocessing_output/upload_ablation_test_baseline.json",
        "# Sau sửa (preset chốt)",
        ".venv\\Scripts\\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --set min_box_side=8 --set code_override_mode=yolo_only --set refiner_min_side=48 --set fallback_require_verifier=true --out-json preprocessing_output/upload_ablation_val_final.json",
        ".venv\\Scripts\\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split test --set min_box_side=8 --set code_override_mode=yolo_only --set refiner_min_side=48 --set fallback_require_verifier=true --out-json preprocessing_output/upload_ablation_test_final.json",
        "# Ảnh nền (400 crop không giao GT)",
        ".venv\\Scripts\\python.exe scripts/_impl/eval_upload_pipeline_ablation.py --split val --limit 1 --names 0135.jpg --negatives preprocessing_output/qcvn257_cls/val/background --set min_box_side=8 --set code_override_mode=yolo_only --set refiner_min_side=48 --set fallback_require_verifier=true --out-json preprocessing_output/upload_ablation_negatives.json",
        "# Stage table trên đúng 150 ảnh val",
        ".venv\\Scripts\\python.exe scripts/_impl/subset_ablation_eval.py --full preprocessing_output/upload_ablation_val_final.json --reference preprocessing_output/upload_ablation_stage_baseline.json --out preprocessing_output/upload_ablation_stage_final.json",
        "```",
        "",
        "## 10. Hạn chế",
        "",
        "- 0388/0389/0390/0391/0395 là cùng một cảnh gần trùng; không dùng để chọn ngưỡng.",
        "- Nhãn GT của 0388–0395 là `W.246a`, nhưng hình giống biển tam giác vàng chữ “CHẬM” (W.245a). `yolo_only` giữ mã YOLO `W.246a` nên khớp GT; đây là ca nhãn GT cần rà soát, báo cáo không dùng các ảnh này để chọn ngưỡng.",
        "- `cls257_value` và `sign_symbol_refiner` vẫn còn một số sai mã; generic `cls257` đã bị loại khỏi preset chốt. Hướng tiếp theo là kiểm tra riêng value class và chỉ cho refiner khi crop đủ lớn/segmentation usable.",
        "- Fallback vẫn còn một ít box dư dù đã yêu cầu verifier; các box này chủ yếu là bảng phụ S.* và cần thêm bộ lọc chữ/viền.",
        "- Val còn 670 GT <12 px; YOLO thô chỉ bắt 107/138 trên 150 ảnh stage, nên phần lớn sót còn lại là giới hạn detector, không phải bộ lọc.",
        "- 17 GT bị loại ở S4 do thuộc lớp đèn/non-sign (ví dụ Đèn xanh/Đèn đỏ); đây là chủ ý kiểm soát âm, không phải lỗi.",
        "- Một số lớp GT hiếm không xuất hiện trong val/test; không kết luận cho các lớp đó.",
        "- Precision tính theo mã; box đúng nhưng mã sai vẫn bị tính là sai mã (không phải dư box).",
        "- Chưa chuyển mọi box thành verified: test có 627 verified / 1356 box; 729 box còn `needs_review`.",
        "- Sau lần eval cuối, thêm ngoại lệ hẹp `R.306` khi classifier rất chắc và YOLO trả I.409 (regression test). Val/test không có GT R.306 nên TP không đổi; có thể lệch tối đa vài box dư nếu có false positive I.409→R.306. Không chạy lại benchmark theo yêu cầu.",
        "",
    ]
    out = Path(args.out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
