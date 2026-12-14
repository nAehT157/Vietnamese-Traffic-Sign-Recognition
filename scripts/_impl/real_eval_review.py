"""
Dựng công cụ gán nhãn `dataset/real_eval/review.html` (chạy offline trong trình duyệt).

- Nạp ảnh trong dataset/real_eval/images/
- Nạp đề xuất trong dataset/real_eval/proposals/ (nếu có)
- Người dùng kéo chuột để thêm box, chọn/xoá/sửa mã biển, đánh dấu đã duyệt
- Bấm "Xuất nhãn" để tải `labels_bundle.json`, lưu vào dataset/real_eval/labels/

Cách chạy:
    .venv\\Scripts\\python.exe scripts\\real_eval_review.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys_path = PROJECT / "backend"
import sys
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(sys_path))

from scripts._impl.real_eval_common import (  # noqa: E402
    EVAL_DIR,
    IMAGES_DIR,
    PROPOSALS_DIR,
    LABELS_DIR,
    list_images,
    load_labels,
)

MAX_VIEW = 1400
JPEG_Q = 84

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Duyệt nhãn ảnh thật — VN traffic signs</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, "Segoe UI", Arial, sans-serif;
         background:#0f172a; color:#e2e8f0; display:flex; height:100vh; overflow:hidden; }
  #stage { flex:1; display:flex; flex-direction:column; min-width:0; }
  #topbar { display:flex; gap:10px; align-items:center; padding:8px 12px;
            background:#111c33; border-bottom:1px solid #24324d; flex-wrap:wrap; }
  #topbar .title { font-weight:600; margin-right:auto; }
  #topbar button, .btn { background:#1d4ed8; color:#fff; border:0; border-radius:6px;
            padding:7px 12px; font-size:13px; cursor:pointer; }
  #topbar button.ghost { background:#24324d; }
  #topbar button:disabled { opacity:.4; cursor:default; }
  #canvasWrap { flex:1; overflow:auto; display:flex; align-items:center; justify-content:center;
                padding:12px; background:#0b1220; }
  canvas { max-width:100%; max-height:100%; cursor:crosshair; background:#000;
           box-shadow:0 0 0 1px #334155; }
  #side { width:360px; min-width:320px; background:#111c33; border-left:1px solid #24324d;
          display:flex; flex-direction:column; }
  #side .head { padding:10px 12px; border-bottom:1px solid #24324d; }
  #side .head h2 { margin:0 0 4px; font-size:14px; word-break:break-all; }
  .meta { font-size:12px; color:#94a3b8; }
  #boxList { flex:1; overflow:auto; padding:8px; }
  .row { display:flex; gap:6px; align-items:center; padding:6px; border-radius:6px;
         border:1px solid #24324d; margin-bottom:6px; background:#0f1a2e; }
  .row.sel { border-color:#ef4444; background:#2a1620; }
  .row .idx { width:20px; text-align:center; color:#94a3b8; font-size:12px; }
  .row input { flex:1; min-width:0; background:#0b1220; color:#e2e8f0; border:1px solid #334155;
               border-radius:4px; padding:4px 6px; font-size:12px; }
  .row .conf { font-size:11px; color:#94a3b8; width:46px; text-align:right; }
  .row button { background:#7f1d1d; border:0; color:#fff; border-radius:4px; padding:4px 7px;
                cursor:pointer; font-size:12px; }
  .row .warn { color:#fbbf24; }
  #foot { padding:10px 12px; border-top:1px solid #24324d; display:flex; flex-direction:column; gap:8px; }
  label.chk { display:flex; gap:8px; align-items:center; font-size:12px; color:#cbd5e1; }
  #hint { padding:8px 12px; font-size:11px; color:#94a3b8; line-height:1.5; }
  .badge { font-size:11px; padding:2px 7px; border-radius:999px; background:#24324d; }
  .badge.ok { background:#14532d; color:#86efac; }
  .badge.pending { background:#3f2d10; color:#fcd34d; }
</style>
</head>
<body>
<div id="stage">
  <div id="topbar">
    <span class="title">Duyệt nhãn ảnh thật</span>
    <span id="progress" class="badge"></span>
    <button id="prev" class="ghost">◀ Trước</button>
    <button id="next" class="ghost">Sau ▶</button>
    <button id="confirmBtn">Đánh dấu đã duyệt</button>
    <button id="exportBtn" class="ghost">Xuất nhãn</button>
  </div>
  <div id="canvasWrap"><canvas id="cv"></canvas></div>
</div>
<div id="side">
  <div class="head">
    <h2 id="imgName">—</h2>
    <div class="meta" id="imgMeta"></div>
    <div class="meta" id="imgState" style="margin-top:4px"></div>
    <div class="meta" id="imgFlags" style="margin-top:4px;color:#fbbf24"></div>
  </div>
  <div id="boxList"></div>
  <div id="hint">
    Kéo chuột trên ảnh để thêm box. Bấm vào box để chọn; kéo góc phải-dưới để đổi kích thước;
    phím Delete để xoá; ←/→ để chuyển ảnh. Nhãn phải liệt kê <b>đủ mọi biển</b> trong ảnh.<br>
    <b>R.303 / bảng chỉ hướng Đà Lạt:</b> xem `docs/DA_LAT_REVIEW_V2.md` và overlay zoom;
    không tự sửa `labels_bundle.json` khi chưa duyệt tay.
  </div>
  <div id="foot">
    <label class="chk"><input type="checkbox" id="seenChk"/> Ảnh đã từng dùng để chỉnh code/mẫu (seen)</label>
    <label class="chk"><input type="checkbox" id="confirmedChk"/> Đã duyệt đủ mọi biển</label>
    <div class="meta" id="saveState">Tự lưu vào trình duyệt.</div>
  </div>
</div>

<datalist id="codelist"></datalist>

<script>
const DATA = __DATA__;
const CODES = __CODES__;
const LS_KEY = "vn_tsr_real_eval_v1";

let idx = 0;
let boxes = [];           // [{code,bbox:[x1,y1,x2,y2],conf,src}]
let selected = -1;
let img = null;
let dragging = null;      // {mode:'new'|'move'|'resize', start, orig, boxStart}
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

function loadState() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (!saved || !saved.images) return;
    saved.images.forEach((s, i) => {
      if (!DATA.images[i] || DATA.images[i].name !== s.name) return;
      DATA.images[i].boxes = s.boxes || [];
      DATA.images[i].seen = !!s.seen;
      DATA.images[i].confirmed = !!s.confirmed;
    });
  } catch (e) { console.warn(e); }
}
function saveState() {
  const payload = { images: DATA.images.map(im => ({name: im.name, boxes: im.boxes, seen: im.seen, confirmed: im.confirmed})) };
  try { localStorage.setItem(LS_KEY, JSON.stringify(payload)); } catch (e) { console.warn(e); }
  document.getElementById("saveState").textContent = "Đã tự lưu " + new Date().toLocaleTimeString();
}

const codeListEl = document.getElementById("codelist");
CODES.forEach(c => {
  const o = document.createElement("option");
  o.value = c.code; o.label = c.name || "";
  codeListEl.appendChild(o);
});

function cur() { return DATA.images[idx]; }
function viewScale() { return cur().sw / cur().w; }

function go(delta) {
  if (!DATA.images.length) return;
  idx = Math.min(DATA.images.length - 1, Math.max(0, idx + delta));
  selected = -1;
  render();
}

function render() {
  const im = cur();
  if (!im) return;
  img = new Image();
  img.onload = () => {
    cv.width = im.sw; cv.height = im.sh;
    draw();
  };
  img.src = im.dataUrl;
  boxes = im.boxes;
  document.getElementById("imgName").textContent = im.name;
  document.getElementById("imgMeta").textContent =
    im.w + " × " + im.h + " px";
  document.getElementById("imgFlags").textContent =
    (im.flags && im.flags.length) ? "Cờ duyệt: " + im.flags.join(" · ") : "";
  document.getElementById("seenChk").checked = !!im.seen;
  document.getElementById("confirmedChk").checked = !!im.confirmed;
  updateStateBadge();
  renderList();
  document.getElementById("prev").disabled = idx === 0;
  document.getElementById("next").disabled = idx === DATA.images.length - 1;
  const confirmed = DATA.images.filter(x => x.confirmed).length;
  document.getElementById("progress").textContent =
    (idx + 1) + "/" + DATA.images.length + " · đã duyệt " + confirmed;
}

function updateStateBadge() {
  const im = cur();
  const el = document.getElementById("imgState");
  el.innerHTML = im.confirmed
    ? '<span class="badge ok">Đã duyệt</span>'
    : '<span class="badge pending">Chưa duyệt</span>';
}

function draw() {
  if (!img || !img.complete) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(img, 0, 0, cv.width, cv.height);
  const s = viewScale();
  boxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b.bbox;
    const rx = x1 * s, ry = y1 * s, rw = (x2 - x1) * s, rh = (y2 - y1) * s;
    const sel = i === selected;
    ctx.lineWidth = sel ? 3 : 2;
    ctx.strokeStyle = sel ? "#ef4444" : (b.code ? "#22c55e" : "#94a3b8");
    ctx.strokeRect(rx, ry, rw, rh);
    const label = b.code || "?";
    ctx.font = "13px system-ui, Arial";
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = sel ? "rgba(239,68,68,.85)" : "rgba(34,197,94,.85)";
    ctx.fillRect(rx, Math.max(0, ry - 19), tw, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, rx + 4, Math.max(13, ry - 5));
    if (sel) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(rx + rw - 6, ry + rh - 6, 12, 12);
    }
  });
}

function renderList() {
  const host = document.getElementById("boxList");
  host.innerHTML = "";
  boxes.forEach((b, i) => {
    const row = document.createElement("div");
    row.className = "row" + (i === selected ? " sel" : "");
    row.onclick = () => { selected = i; draw(); renderList(); };
    const num = document.createElement("div");
    num.className = "idx"; num.textContent = i + 1;
    const inp = document.createElement("input");
    inp.value = b.code || "";
    inp.setAttribute("list", "codelist");
    inp.placeholder = "mã biển, vd P.106a";
    inp.oninput = () => { b.code = inp.value.trim(); draw(); saveState(); };
    const conf = document.createElement("div");
    conf.className = "conf";
    if (b.conf !== undefined && b.conf !== null) {
      conf.textContent = Math.round(b.conf * 100) + "%";
      if (b.conf < 0.55) conf.classList.add("warn");
    }
    const del = document.createElement("button");
    del.textContent = "✕";
    del.onclick = (e) => { e.stopPropagation(); boxes.splice(i, 1); selected = -1; draw(); renderList(); saveState(); };
    row.append(num, inp, conf, del);
    host.appendChild(row);
  });
  if (!boxes.length) {
    const p = document.createElement("div");
    p.className = "meta"; p.textContent = "Chưa có box. Kéo chuột trên ảnh để thêm.";
    host.appendChild(p);
  }
}

function canvasPoint(evt) {
  const r = cv.getBoundingClientRect();
  const x = (evt.clientX - r.left) * (cv.width / r.width);
  const y = (evt.clientY - r.top) * (cv.height / r.height);
  return {x, y};
}
function toOrig(x, y) { const s = viewScale(); return {x: x / s, y: y / s}; }

function hitTest(px, py) {
  const s = viewScale();
  let best = -1, bestArea = Infinity;
  boxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b.bbox;
    if (px >= x1 * s && px <= x2 * s && py >= y1 * s && py <= y2 * s) {
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) { best = i; bestArea = area; }
    }
  });
  return best;
}

cv.addEventListener("mousedown", (e) => {
  const p = canvasPoint(e);
  const s = viewScale();
  const hit = hitTest(p.x, p.y);
  if (hit >= 0) {
    const b = boxes[hit];
    const [x1, y1, x2, y2] = b.bbox;
    const brx = x2 * s, bry = y2 * s;
    if (Math.hypot(p.x - brx, p.y - bry) < 12) {
      dragging = {mode: "resize", start: p, orig: toOrig(p.x, p.y), boxStart: [...b.bbox], index: hit};
    } else {
      dragging = {mode: "move", start: p, orig: toOrig(p.x, p.y), boxStart: [...b.bbox], index: hit};
    }
    selected = hit;
  } else {
    const o = toOrig(p.x, p.y);
    dragging = {mode: "new", start: p, orig: o};
    selected = -1;
  }
  draw(); renderList();
});

cv.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  const p = canvasPoint(e);
  const o = toOrig(p.x, p.y);
  if (dragging.mode === "new") {
    const b = boxes[boxes.length - 1];
    // create/update a temporary box
    if (!dragging.temp) {
      dragging.temp = {code: "", bbox: [o.x, o.y, o.x, o.y], conf: null, src: "manual"};
      boxes.push(dragging.temp);
      selected = boxes.length - 1;
    }
    dragging.temp.bbox = [
      Math.min(dragging.orig.x, o.x), Math.min(dragging.orig.y, o.y),
      Math.max(dragging.orig.x, o.x), Math.max(dragging.orig.y, o.y),
    ];
  } else if (dragging.mode === "move") {
    const dx = o.x - dragging.orig.x, dy = o.y - dragging.orig.y;
    const [x1, y1, x2, y2] = dragging.boxStart;
    boxes[dragging.index].bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy];
  } else if (dragging.mode === "resize") {
    const [x1, y1] = dragging.boxStart;
    boxes[dragging.index].bbox = [x1, y1, Math.max(x1 + 4, o.x), Math.max(y1 + 4, o.y)];
  }
  draw();
});

function endDrag() {
  if (dragging && dragging.mode === "new" && dragging.temp) {
    const [x1, y1, x2, y2] = dragging.temp.bbox;
    if (x2 - x1 < 4 || y2 - y1 < 4) {
      boxes.pop(); selected = -1;
    }
  }
  if (dragging && dragging.mode !== "new") renderList();
  dragging = null;
  draw(); saveState();
}
cv.addEventListener("mouseup", endDrag);
window.addEventListener("mouseup", () => { if (dragging) endDrag(); });

document.getElementById("prev").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("confirmBtn").onclick = () => {
  const im = cur();
  im.confirmed = !im.confirmed;
  document.getElementById("confirmedChk").checked = im.confirmed;
  updateStateBadge(); saveState();
  document.getElementById("progress").textContent =
    (idx + 1) + "/" + DATA.images.length + " · đã duyệt " +
    DATA.images.filter(x => x.confirmed).length;
};
document.getElementById("seenChk").onchange = (e) => { cur().seen = e.target.checked; saveState(); };
document.getElementById("confirmedChk").onchange = (e) => { cur().confirmed = e.target.checked; updateStateBadge(); saveState(); };

document.getElementById("exportBtn").onclick = () => {
  const out = { generated_at: new Date().toISOString(), images: {} };
  DATA.images.forEach(im => {
    out.images[im.name] = {
      image: im.name, width: im.w, height: im.h,
      seen: !!im.seen, confirmed: !!im.confirmed,
      labels: im.boxes.map(b => ({
        code: (b.code || "").trim(),
        bbox: b.bbox.map(v => Math.round(v * 10) / 10),
      })).filter(b => b.code),
    };
  });
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels_bundle.json";
  a.click();
  URL.revokeObjectURL(a.href);
};

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") { go(-1); e.preventDefault(); }
  if (e.key === "ArrowRight") { go(1); e.preventDefault(); }
  if ((e.key === "Delete" || e.key === "Backspace") && selected >= 0) {
    boxes.splice(selected, 1); selected = -1; draw(); renderList(); saveState();
    e.preventDefault();
  }
  if (["ArrowUp","ArrowDown"].includes(e.key) && selected >= 0) {
    const step = e.shiftKey ? 10 : 1;
    const dy = e.key === "ArrowUp" ? -step : step;
    boxes[selected].bbox = boxes[selected].bbox.map((v, k) => k % 2 ? v + dy : v);
    draw(); saveState(); e.preventDefault();
  }
});

loadState();
render();
</script>
</body>
</html>
"""


def _data_url(path: Path) -> tuple[str, int, int, int, int]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = min(1.0, MAX_VIEW / float(max(w, h)))
        sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
        view = im.resize((sw, sh), Image.LANCZOS) if scale < 1.0 else im.copy()
        buf = io.BytesIO()
        view.save(buf, format="JPEG", quality=JPEG_Q)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", w, h, sw, sh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(IMAGES_DIR))
    parser.add_argument("--proposals", default=str(PROPOSALS_DIR))
    parser.add_argument("--labels", default=str(LABELS_DIR))
    parser.add_argument("--out", default=str(EVAL_DIR / "review.html"))
    parser.add_argument(
        "--only-unconfirmed",
        action="store_true",
        help="Chỉ đưa các ảnh chưa confirmed vào công cụ duyệt.",
    )
    parser.add_argument(
        "--queue",
        default=str(EVAL_DIR / "review_queue_task.json"),
        help="JSON hàng đợi để lấy cờ ưu tiên (R.303, bảng Đà Lạt, …).",
    )
    args = parser.parse_args()

    images_dir = Path(args.images)
    proposals_dir = Path(args.proposals)
    labels_dir = Path(args.labels)
    images = list_images(images_dir)
    if not images:
        print(f"[WARN] Chưa có ảnh trong {images_dir}")
        print("       Copy ảnh thật vào đó rồi chạy lại.")
        return

    existing = load_labels(labels_dir)
    if args.only_unconfirmed:
        images = [p for p in images if not bool(existing.get(p.name, {}).get("confirmed", False))]
        if not images:
            print("[OK] Không còn ảnh chưa confirmed.")
            return

    flags_by_image: dict[str, list[str]] = {}
    queue_path = Path(args.queue)
    if queue_path.exists():
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
            for item in queue.get("items", []):
                name = Path(str(item.get("image", ""))).name
                flags = [str(f) for f in (item.get("flags") or []) if f]
                if name and flags:
                    flags_by_image[name] = flags
        except Exception as exc:
            print(f"[WARN] Không đọc được queue flags: {exc}")

    proposal_files: dict[str, dict] = {}
    if proposals_dir.exists():
        for p in proposals_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                proposal_files[Path(raw.get("image", p.stem)).name] = raw
            except Exception:
                continue

    code_names: dict[str, str] = {}
    index_path = PROJECT / "backend" / "app" / "assets" / "qcvn" / "index.json"
    if index_path.exists():
        for code, meta in json.loads(index_path.read_text(encoding="utf-8")).items():
            code_names[str(code)] = str(meta.get("name", ""))
    # Cho phép các mã không nằm trong thư viện QCVN (ví dụ lớp CLS-xx)
    for name, lab in list(existing.items()) + list(proposal_files.items()):
        for item in lab.get("labels", []):
            code_names.setdefault(str(item.get("code", "")), "")

    data_images = []
    for path in images:
        data_url, w, h, sw, sh = _data_url(path)
        source = existing.get(path.name) or proposal_files.get(path.name) or {}
        boxes = []
        for item in source.get("labels", []):
            boxes.append({
                "code": item.get("code", ""),
                "bbox": [float(v) for v in item.get("bbox", [0, 0, 0, 0])],
                "conf": item.get("confidence"),
                "src": item.get("source_engine", "manual"),
            })
        data_images.append({
            "name": path.name,
            "w": w, "h": h, "sw": sw, "sh": sh,
            "dataUrl": data_url,
            "seen": bool(source.get("seen", False)),
            "confirmed": bool(source.get("confirmed", False)),
            "flags": flags_by_image.get(path.name, []),
            "boxes": boxes,
            "_source": "label" if path.name in existing else ("proposal" if path.name in proposal_files else "empty"),
        })

    codes = [{"code": c, "name": n} for c, n in sorted(code_names.items())]
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps({"images": data_images}, ensure_ascii=False))
    html = html.replace("__CODES__", json.dumps(codes, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[OK] {out} ({size_mb:.1f} MB, {len(data_images)} ảnh)")
    print("     Mở file này bằng trình duyệt, duyệt nhãn, bấm 'Xuất nhãn',")
    print("     rồi lưu labels_bundle.json vào dataset/real_eval/labels/")


if __name__ == "__main__":
    main()
