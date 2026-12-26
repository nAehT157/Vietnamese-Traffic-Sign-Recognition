"""Read-only EDA for VN-TSR. Run: python scripts/analyze_dataset.py"""
import argparse
import csv
import json
from html import escape
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# YOLO coordinates are rounded to six decimals (center + half side).
EPS = 1e-6


def inspect_pair(pair):
    image, label = pair
    issues = []
    width = height = 0
    mode = ""
    try:
        with Image.open(image) as im:
            im.load()  # Force full decoding, including truncated JPEGs.
            width, height = im.size
            mode = im.mode
    except (OSError, ValueError) as exc:
        issues.append((image.name, 0, "image_error", str(exc)))
    if not label.is_file():
        issues.append((image.name, 0, "missing_label", ""))
        return width, height, mode, None, issues
    try:
        rows = label.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        issues.append((label.name, 0, "label_error", str(exc)))
        return width, height, mode, None, issues
    boxes = [(i, line.strip()) for i, line in enumerate(rows, 1) if line.strip()]
    if not boxes:
        issues.append((label.name, 0, "empty_label", ""))
    return width, height, mode, boxes, issues


def parse_box(row, n_classes):
    fields = row.split()
    if len(fields) != 5:
        raise ValueError("field_count")
    if not fields[0].isascii() or not fields[0].isdigit() or int(fields[0]) >= n_classes:
        raise ValueError("class_id")
    try:
        x, y, w, h = map(float, fields[1:])
    except ValueError:
        raise ValueError("non_numeric") from None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError("coordinate_range")
    overflow = max(w/2 - x, h/2 - y, x + w/2 - 1, y + h/2 - 1)
    if overflow > EPS:
        raise ValueError("out_of_bounds")
    return (int(fields[0]), x, y, w, h), overflow > 1e-12


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def analyze(raw, out):
    codes, names, english = [
        (raw / filename).read_text(encoding="utf-8-sig").splitlines()
        for filename in ("classes.txt", "classes_vie.txt", "classes_en.txt")
    ]
    if not codes or not len(codes) == len(names) == len(english) or not all(
        s.strip() for s in codes + names + english
    ):
        raise ValueError("Check class lists for missing or blank rows")
    images = sorted(p for p in (raw / "images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    labels = sorted((raw / "labels").glob("*.txt"))
    stems = {p.stem for p in images}
    if not images or len(stems) != len(images):
        raise ValueError("Missing images or duplicate image stems")
    pairs = [(p, raw / "labels" / (p.stem + ".txt")) for p in images]
    issues = [(p.name, 0, "orphan_label", "") for p in labels if p.stem not in stems]
    sizes, modes, instances, presence = Counter(), Counter(), Counter(), Counter()
    areas, inventory = [], []
    total = invalid = duplicates = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (image, label), result in zip(pairs, pool.map(inspect_pair, pairs)):
            width, height, mode, rows, problems = result
            issues.extend(problems)
            if mode:
                sizes[f"{width} × {height}"] += 1
                modes[mode] += 1
            seen, classes = set(), set()
            for i, row in rows or []:
                total += 1
                try:
                    box, rounded = parse_box(row, len(names))
                except ValueError as exc:
                    invalid += 1
                    issues.append((label.name, i, str(exc), row))
                    continue
                if box in seen:
                    duplicates += 1
                    issues.append((label.name, i, "duplicate_box", row))
                    continue
                seen.add(box)
                if rounded:
                    issues.append((label.name, i, "rounding", row))
                if mode:
                    cls, _, _, w, h = box
                    instances[cls] += 1
                    classes.add(cls)
                    areas.append(100 * w * h)
            presence.update(classes)
            inventory.append((image.name, width, height, mode,
                              len(rows) if rows is not None else "", len(seen) if mode else 0))

    stats = dict(images=len(images), labels=len(labels), classes=len(names),
                 sizes_width_height=dict(sizes), modes=dict(modes), rows=total,
                 invalid_rows=invalid, duplicate_rows=duplicates, usable_boxes=len(areas),
                 issues=dict(Counter(r[2] for r in issues)))
    table = [(i, code, names[i], english[i], presence[i], instances[i])
             for i, code in enumerate(codes)]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "classes.csv", "id code vi en images boxes", table)
    write_csv(out / "images.csv", "file width height mode label_rows usable_boxes", inventory)
    write_csv(out / "issues.csv", "file line issue detail", issues)
    (out / "summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return table, areas, stats, issues


def report(out, table, areas, stats, issues):
    """Standalone HTML with counts and proportional bars for offline review."""
    def chart(headers, rows):
        peak = max((r[-1] for r in rows), default=0) or 1
        html = "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in headers)
        html += "<th>Phân bố</th></tr></thead><tbody>"
        for row in rows:
            html += "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row)
            html += f'<td><i style="width:{row[-1]*100/peak:.3f}%"></i></td></tr>'
        return html + "</tbody></table>"

    edges = [0, .05, .1, .25, .5, 1, 2, 5, 10]
    bins = [(f"{a:g} – dưới {b:g}%", sum(a <= v < b for v in areas))
            for a, b in zip(edges, edges[1:])]
    bins.append(("Từ 10%", sum(v >= 10 for v in areas)))
    counts = stats["issues"]
    review = [f"{name} · {line} · {kind} · {detail}" for name, line, kind, detail in issues
              if kind not in ("empty_label", "rounding")]
    empty = [name for name, _, kind, _ in issues if kind == "empty_label"]
    classes = sorted([(i, code, vi, n, k) for i, code, vi, _, n, k in table],
                     key=lambda row: -row[-1])
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
        <title>VN-TSR | Khảo sát dữ liệu gốc</title>
        <style>
        body{{font:16px/1.55 system-ui;color:#17343a;margin:3% auto;padding:0 3%;max-width:1050px}}
        h1,h2{{line-height:1.25}} h2{{margin-top:2em}} strong{{color:#006c60}}
        table{{width:100%;border-collapse:collapse;font-size:14px}} td,th{{text-align:left;padding:6px;border-bottom:1px solid #dce6e6}}
        th{{background:#e3f4ef}}td:last-child{{width:30%}} i{{display:block;min-width:0;height:12px;background:#128273}}
        pre{{white-space:pre-wrap;background:#fff4d8;padding:12px}}a{{color:#07645b}}
        </style><main>VN-TSR / PHASE 1 / DỮ LIỆU GỐC
        <h1>Khảo sát ảnh biển báo giao thông</h1>
        <strong>{stats['images']} ảnh · {stats['labels']} tệp nhãn · {stats['classes']} lớp · {len(areas)} hộp được thống kê</strong>
        <h2>Kiểm tra chất lượng</h2>
        <p>{stats['rows']} dòng nhãn, {stats['invalid_rows']} dòng sai, {stats['duplicate_rows']} dòng trùng.
        Chỉ đếm hộp hợp lệ, không trùng trong cùng ảnh và có ảnh đọc được.
        Kiểm tra cấu trúc không xác nhận nhãn đúng về ngữ nghĩa.</p>
        <pre>{escape(chr(10).join(review) or 'Không có lỗi cấu trúc.')}</pre>
        <p>{counts.get('rounding',0)} hộp vượt biên tối đa 0,000001 theo tọa độ chuẩn hóa, vẫn được tính.
        {len(empty)} tệp rỗng cần xem ảnh trước khi coi là ảnh nền.</p>
        <details><summary>Danh sách nhãn rỗng</summary>{escape(', '.join(empty))}</details>
        <p><a href="issues.csv">Chi tiết kiểm tra</a> · <a href="images.csv">Từng ảnh</a> · <a href="classes.csv">Từng lớp</a> · <a href="summary.json">JSON</a></p>
        <h2>Kích thước ảnh và kênh màu</h2>
        <p>{escape(str(stats['modes']))}</p>
        {chart(['Rộng × cao (px)', 'Số ảnh'], sorted(stats['sizes_width_height'].items()))}
        <h2>Diện tích hộp so với diện tích ảnh</h2>
        <p>Diện tích tương đối bằng chiều rộng nhân chiều cao chuẩn hóa. Các khoảng chỉ dùng để mô tả dữ liệu.</p>
        {chart(['Tỷ lệ diện tích', 'Số hộp'], bins)}
        <h2>Phân bố theo lớp</h2>
        <p>Mỗi ảnh được tính một lần cho mỗi lớp xuất hiện. Thanh ngang biểu diễn số hộp.</p>
        {chart(['ID','Mã','Tên biển','Số ảnh','Số hộp'], classes)}
        </main></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dataset/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()):
        parser.error("Output must be outside the raw dataset")
    report(args.output, *analyze(args.source, args.output))
    print(args.output / "report.html")
