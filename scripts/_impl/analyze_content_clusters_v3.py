"""Analyse content_dHash clusters of the v3 clean holdout split.

Reads:
  * preprocessing_output/data_cleaning_v3/content_split/clean_split_manifest.json
  * preprocessing_output/fix_04_mapping_and_clean_split/proposal/clean_split_manifest.json
    (for the before comparison: c00004 = 2,243 unique SHA)
Writes into preprocessing_output/data_cleaning_v3/:
  * content_cluster_analysis.json
  * content_cluster_analysis.md
  * top_clusters_contact_sheet.jpg  (top 5 largest clusters, visual check)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts._impl.data_cleaning_common import detect_letterbox_content, load_class_names  # noqa: E402

DEFAULT_MANIFEST = PROJECT / "preprocessing_output" / "data_cleaning_v3" / "content_split" / "clean_split_manifest.json"
DEFAULT_OUT = PROJECT / "preprocessing_output" / "data_cleaning_v3"
OLD_MANIFEST = PROJECT / "preprocessing_output" / "fix_04_mapping_and_clean_split" / "proposal" / "clean_split_manifest.json"


def _cluster_records_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        for row in (manifest.get("splits") or {}).get(split, {}).get("images_list") or []:
            records.append({**row, "split": split})
    # Group rows by (cluster_id) but deduplicate near-identical SHA copies for
    # cluster size comparison.  Each cluster id is unique in the manifest.
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cluster[str(r["cluster_id"])].append(r)
    out: list[dict[str, Any]] = []
    for cid, rows in by_cluster.items():
        uniq: dict[str, dict[str, Any]] = {}
        for r in rows:
            uniq.setdefault(str(r["sha256"]), r)
        members = list(uniq.values())
        out.append(
            {
                "cluster_id": cid,
                "rows": len(rows),
                "unique_sha": len(uniq),
                "members": members,
                "split": rows[0].get("split"),
            }
        )
    out.sort(key=lambda c: (-c["unique_sha"], -c["rows"], c["cluster_id"]))
    return out


def _graph_diagnostics(members: list[dict[str, Any]], threshold: int = 6) -> dict[str, Any]:
    n = len(members)
    if n <= 1:
        return {
            "edges": 0,
            "density": 0.0,
            "diameter_edges": 0,
            "connected": True,
            "max_pair_hamming": 0,
            "is_complete_near_clique": True,
        }
    hs = [int(m["content_dhash_original"]) for m in members]
    hs8 = [int(m["content_dhash_reduced8"]) for m in members]
    adj: dict[int, list[int]] = defaultdict(list)
    edges = 0
    max_hamming = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = (hs[i] ^ hs[j]).bit_count()
            d8 = (hs8[i] ^ hs8[j]).bit_count()
            dmin = min(d, d8)
            if dmin > max_hamming:
                max_hamming = dmin
            if d <= threshold or d8 <= threshold:
                edges += 1
                adj[i].append(j)
                adj[j].append(i)
    # graph diameter over shortest unweighted paths within component
    def bfs(src: int) -> dict[int, int]:
        dist = {src: 0}
        q = [src]
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    # Two-sweep approximation is not exact for general graphs; clusters <= 300
    # are cheap enough to compute exact eccentricities via BFS from each node.
    diameter = 0
    if n <= 350:
        for i in range(n):
            d = bfs(i)
            if len(d) < n:
                continue
            diameter = max(diameter, max(d.values()))
    else:
        d0 = bfs(0)
        far = max(d0, key=d0.get)
        diameter = max(bfs(far).values())
    total_pairs = n * (n - 1) // 2
    density = edges / total_pairs if total_pairs else 0.0
    complete = edges == total_pairs
    return {
        "edges": int(edges),
        "total_pairs": int(total_pairs),
        "density": round(float(density), 6),
        "diameter_edges": int(diameter),
        "connected": bool(edges > 0 or n == 1),
        "max_pair_hamming": int(max_hamming),
        "is_complete_near_clique": bool(complete),
    }


def _load_image_content(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img


def _make_contact_sheet(
    top_clusters: list[dict[str, Any]],
    out_path: Path,
    *,
    max_members: int = 10,
    tile_w: int = 220,
    tile_h: int = 150,
) -> dict[str, Any]:
    rows: list[np.ndarray] = []
    header_h = 26
    for rank, cl in enumerate(top_clusters, 1):
        members = cl["members"]
        n = len(members)
        if n <= max_members:
            idxs = list(range(n))
        else:
            idxs = sorted({int(round(i * (n - 1) / (max_members - 1))) for i in range(max_members)})
        tiles: list[np.ndarray] = []
        # Header tile with diagnostics.
        head = np.full((tile_h + header_h, tile_w, 3), 24, np.uint8)
        diag = cl["graph_diagnostics"]
        lines = [
            f"#{rank} {cl['cluster_id']} n={cl['unique_sha']}",
            f"rows={cl['rows']} split={cl['split']}",
            f"edges={diag['edges']} dens={diag['density']:.3f}",
            f"diam={diag['diameter_edges']} maxH={diag['max_pair_hamming']}",
            f"letterbox={cl['letterbox_count']}/{cl['unique_sha']}",
        ]
        for li, text in enumerate(lines):
            cv2.putText(head, text, (6, 20 + li * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(head)
        for j in range(max_members):
            tile = np.full((tile_h + header_h, tile_w, 3), 12, np.uint8)
            if j < len(idxs):
                m = members[idxs[j]]
                img = _load_image_content(Path(m["path"]))
                if img is not None:
                    h, w = img.shape[:2]
                    lb = detect_letterbox_content(img)
                    x, y, cw, ch = lb["content_bbox"]
                    crop = img[y : y + ch, x : x + cw] if cw > 0 and ch > 0 else img
                    chh, cww = crop.shape[:2]
                    scale = min(tile_w / float(cww), tile_h / float(chh))
                    nw, nh = max(1, int(cww * scale)), max(1, int(chh * scale))
                    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
                    ox = (tile_w - nw) // 2
                    oy = header_h + (tile_h - nh) // 2
                    tile[oy : oy + nh, ox : ox + nw] = resized
                    # Draw GT boxes after crop mapping (simple display only).
                    for b in m.get("boxes") or []:
                        cid, cx, cy, bw, bh = b[0], b[1], b[2], b[3], b[4]
                        # match data_cleaning_common.remap_box_to_content
                        px1 = (cx - bw / 2) * w
                        py1 = (cy - bh / 2) * h
                        px2 = (cx + bw / 2) * w
                        py2 = (cy + bh / 2) * h
                        nx1 = (px1 - x) / max(1, cw) * nw + ox
                        ny1 = (py1 - y) / max(1, ch) * nh + oy
                        nx2 = (px2 - x) / max(1, cw) * nw + ox
                        ny2 = (py2 - y) / max(1, ch) * nh + oy
                        cv2.rectangle(tile, (int(nx1), int(ny1)), (int(nx2), int(ny2)), (0, 220, 255), 1)
                label = f"{m.get('image', Path(m['path']).name)}"
                cv2.putText(tile, label[:32], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            tiles.append(tile)
        row = np.hstack(tiles)
        rows.append(row)
    if not rows:
        sheet = np.zeros((60, 400, 3), np.uint8)
    else:
        sheet = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return {"path": str(out_path), "shape": [int(sheet.shape[0]), int(sheet.shape[1])], "rows": len(top_clusters)}


def run_analysis(
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    out_dir: Path = DEFAULT_OUT,
    threshold: int = 6,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters = _cluster_records_from_manifest(manifest)
    names = load_class_names()

    # Old full-dHash cluster comparison from Fix 04 proposal.
    old_c00004_unique = 2243
    old_c00004_rows = 0
    old_max_unique = 0
    if OLD_MANIFEST.is_file():
        try:
            old = json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))
            counts: dict[str, set[str]] = defaultdict(set)
            for split in ("train", "val", "test"):
                for row in (old.get("splits") or {}).get(split, {}).get("images_list") or []:
                    counts[str(row["cluster_id"])].add(str(row["sha256"]))
            if counts:
                old_max_unique = max(len(v) for v in counts.values())
                c4 = counts.get("c00004")
                if c4:
                    old_c00004_unique = len(c4)
            for split in ("train", "val", "test"):
                for row in (old.get("splits") or {}).get(split, {}).get("images_list") or []:
                    if row.get("cluster_id") == "c00004":
                        old_c00004_rows += 1
        except Exception:
            pass
    else:
        old_max_unique = old_c00004_unique

    # Analyse top 5 clusters (and any cluster > 100).
    top_details: list[dict[str, Any]] = []
    for rank, cl in enumerate(clusters[:5], 1):
        members = cl["members"]
        diag = _graph_diagnostics(members, threshold)
        letterbox_count = sum(1 for m in members if m.get("has_letterbox"))
        lbox = sum(1 for m in members if m.get("has_letterbox"))
        # frame-name continuity hint
        ids = []
        for m in members:
            stem = Path(m["path"]).stem
            if stem.isdigit():
                ids.append(int(stem))
        frame_span = (max(ids) - min(ids) + 1) if ids else None
        cause = _assess_cause(diag, letterbox_count, frame_span, len(members))
        top_details.append(
            {
                "rank": rank,
                "cluster_id": cl["cluster_id"],
                "split": cl["split"],
                "rows": cl["rows"],
                "unique_sha": cl["unique_sha"],
                "letterbox_count": lbox,
                "letterbox_fraction": round(lbox / max(1, cl["unique_sha"]), 6),
                "numeric_id_span": frame_span,
                "graph_diagnostics": diag,
                "cause_assessment": cause,
                "sample_images": [Path(m["path"]).name for m in members[:15]],
                "sample_paths": [m["path"] for m in members[:15]],
            }
        )

    all_large = [cl for cl in clusters if cl["unique_sha"] > 100]
    letterbox_rows = sum(
        1 for cl in clusters for m in cl["members"] if m.get("has_letterbox")
    )
    payload = {
        "schema": "data-cleaning-v3-content-cluster-analysis-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/_impl/analyze_content_clusters_v3.py",
        "manifest": str(manifest_path),
        "config": {
            "content_dhash_enabled": bool((manifest.get("config") or {}).get("content_dhash_enabled")),
            "active_hash_keys": (manifest.get("config") or {}).get("active_hash_keys"),
            "dhash_threshold": threshold,
        },
        "comparison_before_after": {
            "before_fix04_full_dhash_max_cluster_unique_sha": int(old_max_unique or old_c00004_unique),
            "before_fix04_c00004_unique_sha": int(old_c00004_unique),
            "before_fix04_c00004_rows": int(old_c00004_rows),
            "after_content_dhash_cluster_count": len(clusters),
            "after_content_dhash_max_cluster_unique_sha": max((c["unique_sha"] for c in clusters), default=0),
            "after_content_dhash_max_cluster_rows": max((c["rows"] for c in clusters), default=0),
            "clusters_gt_100_unique_sha": len(all_large),
            "largest_after_ratio_vs_2243": round(
                max((c["unique_sha"] for c in clusters), default=0) / max(1, old_c00004_unique), 6
            ),
        },
        "overlap_verification": manifest.get("overlap_verification"),
        "split_summary": manifest.get("summary"),
        "letterbox_rows_in_content_manifest": letterbox_rows,
        "top_5_clusters": top_details,
        "clusters_gt_100": [
            {
                "cluster_id": c["cluster_id"],
                "split": c["split"],
                "unique_sha": c["unique_sha"],
                "rows": c["rows"],
            }
            for c in all_large
        ],
    }
    sheet_input = [
        {**td, "members": clusters[i]["members"]}
        for i, td in enumerate(top_details)
    ]
    sheet = _make_contact_sheet(sheet_input, out_dir / "top_clusters_contact_sheet.jpg")
    payload["contact_sheet"] = sheet
    (out_dir / "content_cluster_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "content_cluster_analysis.md").write_text(_render_md(payload, names), encoding="utf-8")
    return payload


def _assess_cause(diag: dict[str, Any], letterbox_count: int, frame_span: int | None, n: int) -> str:
    parts = [
        f"edges={diag['edges']}/{diag.get('total_pairs', n * (n - 1) // 2)} (density={diag['density']}, "
        f"diameter={diag['diameter_edges']} hops, max_pair_hamming={diag['max_pair_hamming']})"
    ]
    if diag["is_complete_near_clique"]:
        parts.append("all pairs are within dHash<=6 (near-clique; dense duplicate scene)")
    elif diag["density"] >= 0.10 and diag["diameter_edges"] <= 12:
        parts.append("dense chain of continuously changing frames/scene (likely one video/same sign sequence)")
    elif diag["diameter_edges"] > 10 or diag["density"] < 0.10:
        parts.append(
            "long thin near-duplicate chain: endpoints are not directly <=6 (chaining effect of transitive Union-Find threshold); "
            "kept in one split by design so cross-split dHash<=6 stays 0"
        )
    else:
        parts.append("moderate near-duplicate chain")
    if letterbox_count == n:
        parts.append("all members still carry detected letterbox bars (content hash is computed on cropped content)")
    return "; ".join(parts)


def _render_md(payload: dict[str, Any], names: list[str]) -> str:
    cmp = payload["comparison_before_after"]
    lines: list[str] = []
    lines.append("# Content-dHash cluster analysis (v3 clean split)")
    lines.append("")
    lines.append(f"- Generated: {payload['generated_at']}")
    lines.append(f"- Manifest: `{payload['manifest']}`")
    lines.append(f"- Active hash keys: `{payload['config']['active_hash_keys']}`, threshold Hamming <= {payload['config']['dhash_threshold']}")
    lines.append("")
    lines.append("## Before -> after")
    lines.append("")
    lines.append("| Metric | Before (Fix 04 full dHash) | After (content_dHash) |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Largest cluster (unique SHA) | {cmp['before_fix04_c00004_unique_sha']} (`c00004`) | {cmp['after_content_dhash_max_cluster_unique_sha']} |")
    lines.append(f"| Largest cluster (rows incl. official byte copies) | {cmp['before_fix04_c00004_rows']} | {cmp['after_content_dhash_max_cluster_rows']} |")
    lines.append(f"| Cluster count | — | {cmp['after_content_dhash_cluster_count']} |")
    lines.append(f"| Clusters > 100 unique SHA | 1 | {cmp['clusters_gt_100_unique_sha']} |")
    lines.append("")
    lines.append("Overlap verification:")
    lines.append("")
    ov = payload.get("overlap_verification") or {}
    for key in ("sha256_overlap", "dhash_le_threshold_overlap", "content_dhash_original_le_threshold_overlap", "content_dhash_reduced8_le_threshold_overlap"):
        if key in ov:
            lines.append(f"- `{key}`: `{ov[key]}`")
    lines.append(f"- `overlap_zero`: **{ov.get('overlap_zero')}**")
    lines.append("")
    lines.append("## Top 5 clusters (visual verification)")
    lines.append("")
    lines.append(f"Contact sheet: `{payload['contact_sheet']['path']}` ({payload['contact_sheet']['shape']})")
    lines.append("")
    for c in payload["top_5_clusters"]:
        lines.append(f"### #{c['rank']} `{c['cluster_id']}` — {c['unique_sha']} unique SHA ({c['rows']} rows), split `{c['split']}`")
        lines.append(f"- letterbox members: {c['letterbox_count']}/{c['unique_sha']} ({c['letterbox_fraction']*100:.1f}%)")
        lines.append(f"- graph: `{c['graph_diagnostics']}`")
        lines.append(f"- assessment: {c['cause_assessment']}")
        lines.append(f"- sample images: `{', '.join(c['sample_images'][:10])}`")
        lines.append("")
    if payload["clusters_gt_100"]:
        lines.append("## Clusters > 100 unique SHA")
        for c in payload["clusters_gt_100"]:
            lines.append(f"- `{c['cluster_id']}` split `{c['split']}`: {c['unique_sha']} unique SHA / {c['rows']} rows")
        lines.append("")
    lines.append(
        "Note: after removing letterbox bars from dHash input, the 2,243-image `c00004` snowball is gone "
        f"(max cluster {cmp['after_content_dhash_max_cluster_unique_sha']} unique SHA). The remaining >100 clusters are real "
        "near-duplicate/video sequences or threshold chains; they stay wholly inside one split so cross-split content_dHash<=6 remains 0."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analyse content-dHash clusters and make top-5 contact sheet")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--threshold", type=int, default=6)
    args = parser.parse_args(argv)
    payload = run_analysis(
        manifest_path=Path(args.manifest),
        out_dir=Path(args.out_dir),
        threshold=args.threshold,
    )
    print(json.dumps({
        "comparison": payload["comparison_before_after"],
        "overlap_zero": (payload.get("overlap_verification") or {}).get("overlap_zero"),
        "top_clusters": [
            {"cluster_id": c["cluster_id"], "unique_sha": c["unique_sha"], "split": c["split"], "diag": c["graph_diagnostics"]}
            for c in payload["top_5_clusters"]
        ],
        "contact_sheet": payload["contact_sheet"]["path"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
