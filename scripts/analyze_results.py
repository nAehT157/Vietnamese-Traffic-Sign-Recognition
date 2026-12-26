"""Generate a test-only error audit and figures from frozen P3.5 predictions."""

import argparse
import base64
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import table
from src.metrics import _iou, match_boxes
from src.sahi_detector import regions, slice_settings

RUNS = [f"E{i}" for i in range(7)]
COLORS = ["#114d40", "#2679b8", "#b94a14", "#6b54ac", "#9a7114", "#b42a53", "#07848e"]
KINDS = {"ok": "Đúng", "miss": "Bỏ sót", "wrong": "Sai lớp", "offset": "Lệch hộp",
         "duplicate": "Trùng hộp", "background": "Không khớp nhãn", "weak": "Dưới ngưỡng"}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inspect_frame(run, record, cfg, names, tiles):
    gt = np.array(record["gt"]).reshape(-1, 5)
    pred = np.array(record["pred"]).reshape(-1, 6)
    pred = pred[np.argsort(-pred[:, 4], kind="stable")]
    n = int((pred[:, 4] >= cfg["fixed_conf"]).sum())
    iou = np.zeros((len(gt), len(pred)))
    for i, box in enumerate(gt):
        iou[i] = _iou(box[:4], pred[:, :4])
    same = gt[:, 4, None] == pred[:, 5]
    matches = dict(match_boxes((iou * same)[:, :n]))
    used = set(matches.values())

    def event(kind, i, j):
        box = gt[i] if i is not None else None
        guess = pred[j] if j is not None else None
        area = None
        cut = False
        contained = 0
        if box is not None:
            x, y, u, v = box[:4]
            area = (u-x)*(v-y)
            for a, b, c, d in tiles:
                if a <= x and b <= y and c >= u and d >= v:
                    contained += 1
                elif max(a, x) < min(c, u) and max(b, y) < min(d, v):
                    cut = True
        return dict(run=run, file=record["file"], width=record["size"][0], height=record["size"][1],
                    gt_index=i, kind=kind, true=names[int(box[4])] if box is not None else "",
                    predicted=names[int(guess[5])] if guess is not None else "",
                    confidence=guess[4] if guess is not None else None,
                    iou=iou[i, j] if i is not None and j is not None else None,
                    area=area, small=area is not None and area < cfg["small_area_px"],
                    dark=record["gray"] < cfg["dark_mean_gray"], cut=cut, full_tiles=contained,
                    gt_box=box[:4].tolist() if box is not None else None,
                    pred_box=guess[:4].tolist() if guess is not None else None)

    # Keep the exact TP assignments used by the fixed-confidence evaluator.
    for i, j in matches.items():
        yield event("ok", i, j)
    remaining = set(range(len(gt))) - matches.keys()
    for kind, minimum in (("wrong", .5), ("offset", .1)):
        for j in range(n):
            if j in used or not remaining:
                continue
            i = max(sorted(remaining), key=lambda k: iou[k, j])
            if iou[i, j] >= minimum:
                yield event(kind, i, j)
                used.add(j)
                remaining.remove(i)
    for i in sorted(remaining):
        low = np.flatnonzero(same[i, n:] & (iou[i, n:] >= .5))
        yield event("weak", i, n + low[0]) if len(low) else event("miss", i, None)
    for j in range(n):
        if j not in used:
            i = int(iou[:, j].argmax()) if len(gt) else None
            if i is not None and iou[i, j] >= .5:
                yield event("duplicate", i, j)
            else:
                yield event("background", None, j)


def audit(path, dest):
    frozen = json.loads((path / "frozen.json").read_text())
    cfg = frozen["config"]
    names = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text("utf8"))["names"]
    slicing = slice_settings({**cfg["sahi"], **frozen["runs"]["E5"]})
    rows = []
    metrics = read_csv(path / "test/summary.csv")
    truth = {}
    for run, metric in zip(RUNS, metrics, strict=True):
        samples = [json.loads(line) for line in (path / f"test/{run}/predictions.jsonl").read_text().splitlines()]
        manifest = {s["file"]: (s["gt"], s["size"]) for s in samples}
        if run == "E0":
            truth = manifest
        assert manifest == truth and len(manifest) == len(samples) == int(metric["images"])
        events = []
        for record in samples:
            tiles = regions(*record["size"], slicing)
            if run in ("E5", "E6"):
                assert len(tiles) == record["tiles"]
            events.extend(inspect_frame(run, record, cfg, names, tiles))
        counts = Counter(e["kind"] for e in events)
        classes = read_csv(path / f"test/{run}/per_class.csv")
        assert counts["ok"] == sum(int(c["tp"]) for c in classes)
        assert len(events) - counts["duplicate"] - counts["background"] == int(metric["boxes"])
        assert len(events) - counts["weak"] - counts["miss"] == sum(int(c["predictions"]) for c in classes)
        assert sum(e["small"] and e["kind"] == "ok" for e in events) == int(metric["small_hits"])
        print(run, counts)
        rows.extend(events)
    table(dest / "events.csv", rows)
    objects = {run: {(r["file"], r["gt_index"]): r for r in rows
                     if r["run"] == run and r["kind"] not in ("duplicate", "background")} for run in RUNS}
    pairs = []
    for key, base in objects["E0"].items():
        pairs.append({**{k: base[k] for k in ("file", "gt_index", "true", "small", "dark", "cut",
                                              "full_tiles", "width", "height")},
                      **{run: objects[run][key]["kind"] for run in RUNS}})
    table(dest / "paired.csv", pairs)
    return rows, pairs, metrics, cfg

def save_figure(fig, dest, name):
    fig.savefig(dest / (name + ".png"), dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plots(path, dest, metrics, names):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#173a34", "axes.titleweight": "bold",
                         "axes.edgecolor": "#adbfbb", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for ax, (key, title) in zip(axes.flat, [
            ("map50_95", "mAP50–95 (%)"), ("macro_f1", "Macro F1 (%)"),
            ("small_recall", "Recall biển nhỏ (%)"), ("fps", "Tốc độ (FPS)")]):
        values = [float(r[key]) * (1 if key == "fps" else 100) for r in metrics]
        bars = ax.barh(RUNS, values, color=COLORS, height=.62)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_xlim(0, max(values)*1.16)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
    save_figure(fig, dest, "comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for run, color in zip(RUNS, COLORS):
        curve = np.loadtxt(path / f"test/{run}/curves.csv", delimiter=",", skiprows=1)
        for ax, (x, y) in zip(axes, [(4, 5), (0, 3)]):
            ax.plot(curve[:, x], curve[:, y], label=run, color=color, lw=1.65)
    for ax, (title, x, y) in zip(axes, [("Precision–Recall", "Recall", "Precision"),
                                     ("Macro F1 theo ngưỡng tin cậy", "Confidence", "Macro F1")]):
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=x, ylabel=y)
        ax.set_title(title, loc="left")
        ax.grid(alpha=.2)
    axes[0].legend(loc="lower left", ncol=2, frameon=False)
    axes[1].axvline(.25, ls="--", color="#566960", alpha=.65)
    save_figure(fig, dest, "curves")

    ap = []
    for run in RUNS:
        folder = path / "test" / run
        classes = read_csv(folder / "per_class.csv")
        ap.append([float(r["ap50_95"] or "nan") for r in classes])
        matrix = np.loadtxt(folder / "confusion.csv", delimiter=",", skiprows=1,
                            usecols=range(1, len(names)+2), dtype=int)
        labels = list(names.values()) + ["Nền"]
        fig, ax = plt.subplots(figsize=(14, 13))
        normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        ax.imshow(normalized, cmap="BuGn", vmin=0, vmax=1)
        for y, x in zip(*np.nonzero(matrix)):
            ax.text(x, y, matrix[y, x], ha="center", va="center", fontsize=7,
                    color="white" if normalized[y, x] > .55 else "#132d38")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set(xlabel="Dự đoán", ylabel="Nhãn thật")
        ax.set_title(f"{run} · Ma trận nhầm lẫn    /    Số hộp, màu theo tỉ lệ từng hàng", pad=18)
        save_figure(fig, dest, f"confusion_{run}")
    values = np.array(ap).T * 100
    fig, ax = plt.subplots(figsize=(9, 15))
    ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_yticks(range(len(classes)), [r["code"] + "  ·  " + r["support"] for r in classes], fontsize=8)
    ax.set_xticks(range(7), RUNS)
    ax.xaxis.tick_top()
    for (y, x), value in np.ndenumerate(values):
        ax.text(x, y, "—" if np.isnan(value) else f"{value:.1f}", ha="center", va="center",
                color="white" if value > 58 else "#152f3c", fontsize=8)
    ax.set_title("AP50–95 (%)    /    Mã biển · số hộp thật", pad=18)
    save_figure(fig, dest, "ap_by_class")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    quality = read_csv(path / "quality.csv")
    for ax, (key, title) in zip(axes, [("psnr_db", "PSNR (dB)"), ("ssim", "SSIM")]):
        for stage, label, color in [("noisy", "Ảnh nhiễu", COLORS[2]), ("bilateral", "Bilateral", COLORS[0])]:
            subset = [r for r in quality if r["stage"] == stage]
            x = [r["sigma"] for r in subset]
            y = [float(r[key]) for r in subset]
            ax.plot(x, y, "o-", label=label, color=color)
            for a, b in zip(x, y):
                ax.annotate(f"{b:.3f}", (a,b), xytext=(0,7), textcoords="offset points", ha="center")
        ax.margins(x=.14, y=.24)
        ax.set_xlabel("Độ lệch chuẩn nhiễu Gaussian (σ)")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower left", frameon=False)
    save_figure(fig, dest, "quality")


def gallery(dest, rows, cfg):
    from PIL import Image
    from matplotlib.patches import Rectangle

    # Curated examples from the test split. Fall back to the same type on another run.
    chosen = [("ok", "E0", "2497.jpg"), ("miss", "E5", "2415.jpg"),
              ("weak", "E5", "0157.jpg"), ("wrong", "E5", "3036.jpg"),
              ("offset", "E5", "2856.jpg"), ("duplicate", "E5", "2647.jpg"),
              ("background", "E5", "0069.jpg"), ("background", "E0", "1917.jpg")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), layout="constrained")
    for ax, (kind, run, file) in zip(axes.flat, chosen):
        ax.axis("off")
        options = [r for r in rows if r["kind"] == kind]
        if not options:
            continue
        r = next((v for v in options if v["run"] == run and v["file"] == file), options[0])
        a, b, c, d = r["gt_box"] or r["pred_box"]
        half = max(35, int(max(c-a, d-b)*1.5))
        cx, cy = (a+c)/2, (b+d)/2
        with Image.open(ROOT / cfg["dataset"] / "images/test" / r["file"]) as im:
            ax.imshow(im)
        ax.set_xlim(max(0, cx-half), min(r["width"], cx+half))
        ax.set_ylim(min(r["height"], cy+half), max(0, cy-half))
        def box(coords, color, style="-"):
            if coords:
                x, y, u, v = coords
                ax.add_patch(Rectangle((x,y), u-x, v-y, fill=False, lw=2, ec=color, ls=style))
        box(r["gt_box"], "#23ffab")
        if kind == "duplicate":
            first = next(t for t in rows if t["file"] == r["file"] and t["run"] == r["run"]
                         and t["gt_index"] == r["gt_index"] and t["kind"] != "duplicate")
            box(first["pred_box"], "white", "--")
        box(r["pred_box"], "#ff9b38", "--" if kind == "weak" else "-")
        score = f" {r['confidence']:.1%}" if r["confidence"] is not None else ""
        ax.set_title(f"{r['run']} · {r['file']} · {KINDS[kind]}", fontsize=10)
        subtitle = f"{r['true'] or '—'} → {r['predicted'] or '—'}{score}"
        if r["iou"] is not None:
            subtitle += f" · IoU {r['iou']:.2f}"
        ax.text(.5, -.05, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=9)
    save_figure(fig, dest, "examples")

def report(dest, rows, pairs, metrics, cfg):
    from html import escape

    def figure(name, alt):
        encoded = base64.b64encode((dest / (name + ".png")).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{encoded}" alt="{alt}">'

    def grid(headers, body):
        head = "".join(f"<th>{escape(h)}</th>" for h in headers)
        lines = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in line) + "</tr>" for line in body)
        return f'<div class="grid"><table><thead><tr>{head}</tr></thead><tbody>{lines}</tbody></table></div>'

    errors = []
    for run in RUNS:
        counts = Counter(r["kind"] for r in rows if r["run"] == run)
        errors.append(dict(run=run, **{k: counts[k] for k in KINDS}))
    table(dest / "error_counts.csv", errors)
    breakdown = []
    for run in ("E5", "E6"):
        for group in ["Tất cả", "Biển nhỏ", "Ảnh tối"]:
            subset = [p for p in pairs if group == "Tất cả" or p["small" if group == "Biển nhỏ" else "dark"]]
            lost = [p for p in subset if p["E0"] == "ok" and p[run] != "ok"]
            counts = Counter(p[run] for p in lost)
            breakdown.append(dict(run=run, group=group, boxes=len(subset), lost=len(lost),
                                  gained=sum(p["E0"] != "ok" and p[run] == "ok" for p in subset),
                                  weak=counts["weak"], miss=counts["miss"], wrong=counts["wrong"],
                                  offset=counts["offset"], cut=sum(p["cut"] for p in lost),
                                  fully_visible=sum(p["full_tiles"] > 0 for p in lost)))
    table(dest / "sahi_changes.csv", breakdown)
    small = [p for p in pairs if p["small"]]
    by_size = []
    for w,h in sorted({(p["width"],p["height"]) for p in small}):
        group = [p for p in small if (p["width"],p["height"]) == (w,h)]
        by_size.append([f"{w} × {h}", len(group)] + [sum(p[r] == "ok" for p in group) for r in ("E0","E5","E6")])
    selected = json.loads((dest.parent / "frozen.json").read_text())["runs"]["E6"]
    chosen_filter = selected["sahi_filter"]
    if chosen_filter == "E3":
        chosen_filter += f' (Gamma {cfg["filters"]["gamma"]})'
    fields = ["map50_95", "map50", "precision", "recall", "macro_f1", "accuracy", "mean_iou",
              "small_recall", "dark_recall", "total_ms", "fps"]
    overall = [[r["run"]] + [format(float(r[k]), ".2f" if k in ("total_ms","fps") else ".2%")
                             for k in fields] for r in metrics]
    best = max(metrics, key=lambda row: float(row["map50_95"]))
    delta = (float(metrics[0]["map50_95"]) - float(metrics[5]["map50_95"])) * 100
    review = {("1402.jpg", "P.130", "I.434a"), ("2889.jpg", "P.127*60", "P.127*80"),
              ("2889.jpg", "P.127*80", "P.127*60")}
    observed = {(r["file"],r["true"],r["predicted"]) for r in rows if r["run"]=="E0" and r["kind"]=="wrong"}
    notes = ""
    if review == observed:
        notes = """<p><b>Ba cặp sai lớp của E0 cần kiểm tra lại nhãn.</b> Ở 1402.jpg, vùng gán P.130 trông giống biển bến xe buýt.
        Ở 2889.jpg, hai nhãn giới hạn tốc độ 60 và 80 có dấu hiệu bị đảo. Đây là nhận xét trực quan.
        Điểm vẫn tính theo nhãn gốc. Nên rà soát các hộp này trước khi kết luận mô hình nhầm lớp.</p>"""
    matrices = "".join(f'<div id="matrix{r}" {"hidden" if r != "E0" else ""}>' +
                       figure("confusion_"+r, "Ma trận " + r) + "</div>" for r in RUNS)
    options = "".join(f"<option>{r}</option>" for r in RUNS)
    html = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>VN-TSR · Phân tích tập test</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1240px;padding:3vw;background:#f3f7f5;color:#173a34;font:16px/1.55 'Segoe UI',sans-serif}}
header,section{{padding:clamp(14px,3vw,36px);border-radius:14px;background:white;margin-bottom:20px}}
header{{background:#103e34;color:white}}h1,h2,h3{{line-height:1.22;margin:0 0 14px}}h1{{font-size:clamp(26px,4vw,44px)}}h2{{font-size:24px}}
p{{max-width:92ch}}img{{display:block;width:100%;margin:22px auto}}.grid{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}}
td,th{{padding:9px;text-align:right;border-bottom:1px solid #dbe5e0}}th,tbody tr:hover{{background:#edf6f2}}
td:first-child,th:first-child{{text-align:left;font-weight:600}}select{{padding:7px 16px}}summary{{cursor:pointer;font-weight:bold}}
nav a{{color:#a6f0d6;margin-right:18px;display:inline-block}}strong{{color:#076954}}small{{letter-spacing:.12em}}
@media print{{section,header{{padding:0}}body{{background:white;font-size:12px}}header{{color:#103e34;background:white}}nav{{display:none}}img{{break-inside:avoid;max-height:85vh;object-fit:contain}}td,th{{font-size:9px;padding:3px}}}}
</style>
<header><small>VN-TSR  /  P3.6  /  YOLO11m</small>
<h1>Phân tích kết quả nhận diện biển báo</h1>
<p>{best['images']} ảnh test · {best['boxes']} hộp · {best['classes']}/52 lớp có nhãn · cùng trọng số best.pt</p>
<nav><a href="#results">Kết quả</a><a href="#sahi">SAHI</a><a href="#errors">Phân tích lỗi</a><a href="#classes">Từng lớp</a><a href="#quality">Khử nhiễu</a></nav></header>
<section id="results"><h2>01 · {best['run']} dẫn đầu về mAP50–95 ({float(best['map50_95']):.2%})</h2>
<p>E0 dùng ảnh gốc. E1 lọc Bilateral, E2 dùng CLAHE, E3 dùng Gamma và E4 kết hợp Bilateral với CLAHE.
E5 chạy SAHI trên ảnh gốc. E6 áp dụng {chosen_filter} trước khi chia vùng. E5 và E6 dùng cạnh vùng {cfg["sahi"]["slice_size"]} px, chồng lấn yêu cầu {cfg["sahi"]["slice_overlap"]:.0%} và NMS theo lớp với IoU {selected["merge_iou"]}.</p>
{figure('comparison','So sánh độ chính xác và tốc độ')}
{grid(['Mã','mAP50–95','mAP50','Precision','Recall','Macro F1','Accuracy','IoU','R nhỏ','R tối','ms/ảnh','FPS'],overall)}
<p>Precision, Recall và F1 lấy trung bình trên các lớp có nhãn, confidence ≥ {cfg['fixed_conf']}, IoU ≥ 0,5.
Accuracy và Mean IoU chỉ tính trên các cặp ghép không xét lớp. mAP dùng dự đoán từ {cfg['ap_conf']}.
FPS tính cả tiền xử lý và ghép hộp, không tính đọc tệp hay vẽ ảnh.</p>
{figure('curves','Đường cong PR và F1 theo confidence')}</section>
<section id="sahi"><h2>02 · SAHI và các biển nhỏ</h2>
<p>mAP50–95 của E5 thấp hơn E0 {delta:.2f} điểm phần trăm. Ghép theo cùng ảnh và cùng chỉ số hộp nhãn để đếm
những biển E0 tìm đúng nhưng SAHI bỏ mất và những biển SAHI tìm thêm. Ba nhóm dưới đây có thể giao nhau.</p>
{grid(['Mã','Nhóm','Hộp','Mất','Thêm','Dưới ngưỡng','Bỏ sót','Sai lớp','Lệch','Bị cắt','Có vùng đủ'],[r.values() for r in breakdown])}
<p><strong>{breakdown[1]['weak']}/{breakdown[1]['lost']} biển nhỏ E5 mất vẫn có dự đoán đúng lớp dưới ngưỡng.</strong>
Có {breakdown[1]['cut']} biển bị cắt ở ít nhất một vùng. Cả hai cột cuối chỉ xét các biển bị mất.
Một biển bị cắt trong vùng này vẫn có thể nằm trọn trong vùng khác.</p>
<h3>Số biển nhỏ nhận đúng theo kích thước ảnh gốc</h3>
{grid(['Kích thước','Số biển nhỏ','E0','E5','E6'],by_size)}
<p>Biển nhỏ có diện tích dưới {cfg['small_area_px']} px². Ảnh tối có mức xám trung bình dưới {cfg['dark_mean_gray']}/255.
Việc đổi tỉ lệ và giảm bối cảnh khi cắt ảnh có thể làm giảm điểm dự đoán. Dữ liệu sau ghép chưa tách được ảnh hưởng
của từng bước. Nếu khảo sát thêm, hãy lưu hộp trước ghép và thử kết hợp toàn ảnh với vùng trên validation.</p></section>
<section id="errors"><h2>03 · Đối chiếu từng hộp</h2>
{grid(['Mã',*KINDS.values()],[r.values() for r in errors])}
<p>Ghép đúng lớp trước, rồi xét các hộp còn lại theo confidence giảm dần. Sai lớp có IoU ≥ 0,5.
Lệch hộp có IoU từ 0,1 đến dưới 0,5. Dưới ngưỡng nghĩa là còn ứng viên đúng lớp tại IoU ≥ 0,5 nhưng điểm thấp.
Bỏ sót là các nhãn còn lại. Hộp dự đoán dư có IoU ≥ 0,5 với nhãn đã ghép tính là trùng, còn lại là không khớp nhãn.</p>
{figure("examples","Minh họa trên tập test")}
<p>Xanh lá là nhãn, cam là dự đoán, cam đứt là ứng viên dưới ngưỡng và trắng đứt là hộp đã ghép khi có dự đoán trùng.
Hai ảnh cuối minh họa lý do cần xem lại hộp không khớp nhãn. Vùng trên nền đường ở 0069.jpg có vẻ là nhận nhầm,
còn 1917.jpg có biển 60 ở vị trí dự đoán.</p>
{notes}
<p>Ma trận bên dưới ưu tiên vị trí khi ghép cặp để đo Accuracy. Bảng lỗi ưu tiên đúng lớp để đối chiếu Recall,
nên một số cặp có thể khác nhau khi nhiều dự đoán cùng phủ một biển.</p></section>
<section id="classes"><h2>04 · AP từng lớp và ma trận nhầm lẫn</h2>
<p>Dấu gạch ngang chỉ lớp thiếu nhãn test. Với lớp có ít hộp, một lần bỏ sót có thể làm thay đổi điểm đáng kể.</p>
<details><summary>Xem AP50–95 và số mẫu của 52 lớp</summary>{figure("ap_by_class","AP từng lớp")}</details>
<p><label>Ma trận nhầm lẫn <select id="pick">{options}</select></label></p><div id="matrices">{matrices}</div>
<script>document.querySelector('#pick').onchange=e=>document.querySelectorAll('#matrices>div').forEach(d=>d.hidden=d.id!=='matrix'+e.target.value)</script></section>
<section id="quality"><h2>05 · Ảnh nhiễu trước và sau Bilateral</h2>
<p>Mỗi mức nhiễu được đo trên cùng tập ảnh với ảnh gốc làm tham chiếu. PSNR và SSIM đánh giá độ gần ảnh gốc,
còn chất lượng nhận diện được đo riêng trên các ảnh test chưa thêm nhiễu.</p>
{figure("quality","PSNR và SSIM theo mức nhiễu")}</section></html>"""
    (dest / "report.html").write_text(html, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    path = parser.parse_args().run.resolve()
    dest = path / "analysis"
    dest.mkdir(exist_ok=True)
    rows, pairs, metrics, cfg = audit(path, dest)
    names = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text("utf8"))["names"]
    plots(path, dest, metrics, names)
    gallery(dest, rows, cfg)
    report(dest, rows, pairs, metrics, cfg)
    print(dest / "report.html")


if __name__ == "__main__":
    main()
