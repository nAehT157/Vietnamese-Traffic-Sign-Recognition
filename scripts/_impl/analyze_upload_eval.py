"""Summarize upload-pipeline results by GT box size.

The upload pipeline intentionally rejects boxes whose shorter side is < 20 px
(`vision_engine._predict_yolo_boxes`).  official82/test contains many such
boxes, so the all-GT recall is not comparable to detector-only mAP.  This
script reports recall on the GT subsets the pipeline is designed to accept.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.domain.sign_registry import resolve_class  # noqa: E402
from scripts._impl.build_clean_ext_dataset import _image_size, _valid_boxes  # noqa: E402
from scripts._impl.eval_target import _label_for, _resolve_entries  # noqa: E402
from scripts._impl.real_eval_common import greedy_match  # noqa: E402


def analyze(images, by_name, names, min_side: int) -> dict:
    gt_total = det_total = tp = wrong = missed = 0
    small_gt = 0
    for img in images:
        size = _image_size(img)
        if not size:
            continue
        raw, _ = _valid_boxes(_label_for(img), size)
        boxes, codes = [], []
        for cid, vals in raw:
            cx, cy, bw, bh = map(float, vals)
            w, h = bw * size[0], bh * size[1]
            if min_side and min(w, h) < min_side:
                small_gt += 1
                continue
            boxes.append(
                [
                    (cx - bw / 2) * size[0],
                    (cy - bh / 2) * size[1],
                    (cx + bw / 2) * size[0],
                    (cy + bh / 2) * size[1],
                ]
            )
            codes.append(str(resolve_class(names[cid], cid).get("code") or f"CLS-{cid:02d}"))
        row = by_name.get(img.name, {})
        dets = row.get("detections_detail", [])
        det_boxes = [d["bbox_px"] for d in dets]
        det_codes = [d["code"] for d in dets]
        pairs = greedy_match(boxes, det_boxes, iou_thr=0.5)
        gt_total += len(boxes)
        det_total += len(dets)
        tp += sum(1 for gi, di in pairs if codes[gi] == det_codes[di])
        wrong += sum(1 for gi, di in pairs if codes[gi] != det_codes[di])
        missed += len(boxes) - len(pairs)
    return {
        "min_side": min_side,
        "gt": gt_total,
        "excluded_small_gt": small_gt,
        "det": det_total,
        "tp": tp,
        "wrong": wrong,
        "missed": missed,
        "detection_recall": round((gt_total - missed) / gt_total, 4) if gt_total else None,
        "e2e_recall": round(tp / gt_total, 4) if gt_total else None,
        "precision": round(tp / det_total, 4) if det_total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", default=str(PROJECT / "preprocessing_output" / "upload_pipeline_eval_final_review_v2.json"))
    parser.add_argument("--data", default=str(PROJECT / "preprocessing_output" / "data_official82.yaml"))
    parser.add_argument("--out-json", default=str(PROJECT / "preprocessing_output" / "upload_pipeline_subsets_final_review_v2.json"))
    parser.add_argument("--out-md", default=str(PROJECT / "docs" / "UPLOAD_PIPELINE_SUBSETS_FINAL_REVIEW_V2.md"))
    args = parser.parse_args()

    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    by_name = {row["image"]: row for row in payload["images"]}
    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(str(data["path"]))
    if not root.is_absolute():
        root = Path(args.data).parent / root
    images = _resolve_entries(root, data["test"])
    names = data["names"]

    rows = [analyze(images, by_name, names, threshold) for threshold in (0, 12, 20, 30)]
    out = {
        "source": args.eval_json,
        "split": "test",
        "images": len(images),
        "rows": rows,
        "note": "Pipeline upload loại box có cạnh ngắn <20 px; các dòng min_side 20/30 là subset GT mà pipeline có thể chấp nhận. Không dùng để thay thế mAP detector.",
    }
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Upload pipeline — recall theo kích thước GT",
        "",
        f"- Nguồn: `{args.eval_json}`",
        f"- Split: `test` · ảnh: **{len(images)}**",
        "- Pipeline upload loại box có cạnh ngắn **< 20 px**; đây là lý do chính khiến recall trên toàn bộ GT thấp hơn benchmark detector.",
        "",
        "| Min cạnh GT | GT box | GT bị loại vì nhỏ | Detection recall | E2E recall |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['min_side']} px | {row['gt']} | {row['excluded_small_gt']} | "
            f"**{row['detection_recall']}** | **{row['e2e_recall']}** |"
        )
    lines += [
        "",
        "## Cách đọc",
        "",
        "- `0 px`: toàn bộ GT, gồm cả biển rất nhỏ mà pipeline chủ động bỏ.",
        "- `20 px`: subset gần với ngưỡng lọc thực tế của pipeline; đây là con số có ý nghĩa hơn để đánh giá pipeline.",
        "- `30 px`: subset biển lớn, dễ nhìn; dùng để kiểm tra trần năng lực.",
        "- Precision không nên so giữa các dòng vì mẫu số detection giữ nguyên, còn GT bị lọc.",
        "- Không thay đổi ngưỡng sau khi xem bảng này.",
    ]
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
