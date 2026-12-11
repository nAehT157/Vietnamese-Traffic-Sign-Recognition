"""
Tải và render toàn bộ icon QCVN 41:2019 từ bộ MIT trên Hugging Face.

Nguồn: ghbihuy/vietnam_traffic_sign (MIT)
  - 5 trang markdown: biển cấm, nguy hiểm, hiệu lệnh, chỉ dẫn, phụ
  - 249 file SVG: images/Vietnam_road_sign_<code>.svg

Output:
  backend/app/assets/qcvn/<CODE>.png
  backend/app/assets/qcvn/index.json

Cách chạy:
  .venv\\Scripts\\python.exe scripts\\build_qcvn_library.py
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

PROJECT = Path(__file__).resolve().parents[2]
META_DIR = PROJECT / "dataset" / "qcvn_meta"
SVG_DIR = PROJECT / "dataset" / "qcvn_svg"
ASSET_DIR = PROJECT / "backend" / "app" / "assets" / "qcvn"
INDEX_JSON = ASSET_DIR / "index.json"
TMP = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "opencode" / "qcvn_render"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

RAW_BASE = "https://huggingface.co/datasets/ghbihuy/vietnam_traffic_sign/raw/main/"
SVG_BASE = "https://huggingface.co/datasets/ghbihuy/vietnam_traffic_sign/resolve/main/images/"
MD_FILES = {
    "cam": "https_thibanglai.vn_on-thi-gplx_b1_bien-bao_cam_.md",
    "nguy-hiem": "https_thibanglai.vn_on-thi-gplx_b1_bien-bao_nguy-hiem_.md",
    "hieu-lenh": "https_thibanglai.vn_on-thi-gplx_b1_bien-bao_hieu-lenh_.md",
    "chi-dan": "https_thibanglai.vn_on-thi-gplx_b1_bien-bao_chi-dan_.md",
    "phu": "https_thibanglai.vn_on-thi-gplx_b1_bien-bao_phu_.md",
}
CATEGORY = {
    "cam": "prohibitory",
    "nguy-hiem": "warning",
    "hieu-lenh": "mandatory",
    "chi-dan": "informatory",
    "phu": "auxiliary",
}
CELL = 128
COLS = 16


def parse_meta() -> dict[str, dict]:
    META_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for cat, filename in MD_FILES.items():
        path = META_DIR / filename
        if not path.exists():
            resp = requests.get(RAW_BASE + filename, timeout=60)
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8")
        text = path.read_text(encoding="utf-8")
        pattern = re.compile(
            r"Vietnam_road_sign_([A-Za-z0-9.\-]+)\.svg\)\s*\n\s*Biển số\s+([A-Za-z0-9.]+)\s*[“\"]([^”\"]+)[”\"]"
        )
        for match in pattern.finditer(text):
            filecode, code, name = match.groups()
            entries.setdefault(code, {
                "code": code,
                "name": name.strip(),
                "filecode": filecode,
                "category": CATEGORY.get(cat, "informatory"),
                "source_category": cat,
            })
    return entries


def download_svgs(entries: dict[str, dict]) -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    filecodes = sorted({e["filecode"] for e in entries.values()})

    def fetch(filecode: str) -> None:
        dest = SVG_DIR / f"{filecode}.svg"
        if dest.exists() and dest.stat().st_size > 100:
            return
        resp = requests.get(SVG_BASE + f"Vietnam_road_sign_{filecode}.svg", timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, filecodes))
    print(f"[INFO] SVG: {len(filecodes)} file trong {SVG_DIR}")


def render_grid(entries: dict[str, dict]) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    items = list(entries.values())
    rows = math.ceil(len(items) / COLS)

    cells = []
    for item in items:
        svg = SVG_DIR / f"{item['filecode']}.svg"
        uri = "file:///" + str(svg.resolve()).replace("\\", "/")
        cells.append(f'<div class="c"><img src="{uri}"></div>')

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{{margin:0;padding:0;background:#fff;}}
.g{{display:grid;grid-template-columns:repeat({COLS},{CELL}px);}}
.c{{width:{CELL}px;height:{CELL}px;display:flex;align-items:center;justify-content:center;background:#fff;}}
img{{width:120px;height:120px;object-fit:contain;}}
</style></head><body><div class="g">{''.join(cells)}</div></body></html>"""

    html_path = TMP / "grid.html"
    html_path.write_text(html, encoding="utf-8")
    png_path = TMP / "grid.png"
    if png_path.exists():
        png_path.unlink()

    subprocess.run(
        [
            str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={COLS * CELL},{rows * CELL}",
            "--virtual-time-budget=20000",
            f"--screenshot={png_path}",
            "file:///" + str(html_path).replace("\\", "/"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    grid = cv2.imdecode(np.fromfile(str(png_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if grid is None:
        raise RuntimeError("Không đọc được ảnh grid từ Chrome")
    print(f"[INFO] grid: {grid.shape[1]}x{grid.shape[0]} cho {len(items)} icon")

    index: dict[str, dict] = {}
    blank: list[str] = []
    for i, item in enumerate(items):
        r, c = divmod(i, COLS)
        cell = grid[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        if cell.size == 0:
            blank.append(item["code"])
            continue
        if float(np.std(cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY))) < 3.0:
            blank.append(item["code"])
        out = ASSET_DIR / f"{item['code']}.png"
        cv2.imwrite(str(out), cell)
        index[item["code"]] = {
            "code": item["code"],
            "name": item["name"],
            "category": item["category"],
            "file": out.name,
        }

    existing: dict[str, dict] = {}
    if INDEX_JSON.exists():
        try:
            existing = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(index)
    INDEX_JSON.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Đã ghi {len(index)} icon vào {ASSET_DIR} (index giữ {len(existing)} mã)")
    if blank:
        print(f"[WARN] {len(blank)} icon trống: {blank[:20]}")
    print(f"[INFO] index: {INDEX_JSON}")


def main() -> None:
    entries = parse_meta()
    print(f"[INFO] metadata: {len(entries)} mã biển")
    download_svgs(entries)
    render_grid(entries)


if __name__ == "__main__":
    main()
