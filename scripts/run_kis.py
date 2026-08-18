#!/usr/bin/env python
from __future__ import annotations

import argparse
import base64
import html
import sys
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "outputs" / "kis_ranked_view"
HTML_PATH = OUT_DIR / "index.html"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run competition Textual KIS interactively")
    p.add_argument("--query", help="Run one query and exit")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--profile", choices=("fast", "competition", "best"), default="competition")
    p.add_argument("--source", choices=("anchor", "fusion"), default="fusion")
    p.add_argument("--mode", choices=("fast", "auto", "dual", "pe"), default="auto", help="Interactive retrieval strategy")
    p.add_argument("--expand", action="store_true", help="Enable local Qwen query expansion (off by default)")
    p.add_argument("--no-vi-api", action="store_true")
    p.add_argument("--objects", action="store_true", help="Enable soft object rescue branch")
    p.add_argument("--text-index", action="store_true", help="Enable prebuilt OCR/ASR/caption text index")
    p.add_argument("--ocr", action="store_true", help="Enable the prebuilt OCR text branch (alias of --text-index)")
    p.add_argument("--no-objects", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-text-index", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--pe", action="store_true", help="Enable PE-Core if its offline index exists")
    p.add_argument("--neighbor", action="store_true", help="Enable local neighboring-keyframe rescue")
    p.add_argument("--max-frames-per-video", type=int, choices=(1, 2, 3, 4, 5))
    p.add_argument("--no-browser", action="store_true")
    return p.parse_args()


def clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def vid(value: Any) -> str:
    text = clean(value)
    return text[:-4] if text.lower().endswith(".mp4") else text


def score(row: dict[str, Any]) -> float:
    for key in ("score", "fusion_score", "semantic_score", "cosine_score"):
        try:
            if row.get(key) is not None:
                return float(row[key])
        except Exception:
            pass
    return 0.0


def resolve_image(row: dict[str, Any], metadata: list[dict[str, Any]]) -> Path | None:
    for key in ("keyframe_path", "path", "image_path"):
        raw = row.get(key)
        if raw:
            path = Path(str(raw))
            if not path.is_absolute():
                path = ROOT / path
            if path.exists():
                return path.resolve()
    try:
        index = int(row.get("index"))
    except Exception:
        index = -1
    if 0 <= index < len(metadata):
        raw = metadata[index].get("keyframe_path")
        if raw:
            path = ROOT / str(raw)
            if path.exists():
                return path.resolve()
    return None


def image_src(path: Path | None) -> str:
    if path is not None:
        return path.as_uri()
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='360'>"
        "<rect width='100%' height='100%' fill='#17191f'/>"
        "<text x='50%' y='50%' fill='#777' text-anchor='middle' dominant-baseline='middle' "
        "font-family='Arial' font-size='24'>IMAGE NOT FOUND</text></svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def build_html(payload: dict[str, Any], metadata: list[dict[str, Any]], top_k: int) -> str:
    cards = []
    for rank, row in enumerate(payload["results"][:top_k], start=1):
        image = image_src(resolve_image(row, metadata))
        video_id = html.escape(vid(row.get("video_id")))
        kid = html.escape(clean(row.get("keyframe_id")))
        fid = row.get("frame_id")
        ts = row.get("timestamp_seconds")
        mapping = "mapped" if row.get("frame_mapping_valid") else "UNMAPPED"
        time_text = "" if ts is None else f" · {float(ts):.2f}s"
        frame_text = "?" if fid is None else html.escape(str(fid))
        modalities = row.get("fusion_modalities") or row.get("modalities") or []
        if isinstance(modalities, list):
            modality_text = ", ".join(map(str, modalities))
        else:
            modality_text = str(modalities or "")
        cards.append(
            f"""
            <article class="card">
              <div class="rank">#{rank}</div>
              <img src="{image}" loading="lazy">
              <div class="meta">
                <div class="video">{video_id}</div>
                <div class="line"><span>KF {kid} · frame {frame_text}{time_text}</span><span>{score(row):.4f}</span></div>
                <div class="tiny">{html.escape(mapping)}{(' · ' + html.escape(modality_text)) if modality_text else ''}</div>
              </div>
            </article>
            """
        )

    timing = payload.get("timing_seconds") or {}
    diagnostics = payload.get("diagnostics") or {}
    active = diagnostics.get("active_auxiliary_branches") or []
    mapping = diagnostics.get("frame_mapping") or {}
    route = payload.get("query_route") or {}
    query_input = html.escape(str(payload.get("query_original", "")))
    anchor = html.escape(str(payload.get("anchor_query") or payload.get("query_original", "")))
    visual = html.escape(str(payload.get("visual_query") or ""))
    profile = html.escape(str((payload.get("config") or {}).get("profile", "")))

    rewrite = ""
    if anchor != query_input or visual:
        rewrite = f'<div class="rewrite"><b>EN:</b> {anchor}'
        if visual:
            rewrite += f'<br><b>Visual:</b> {visual}'
        rewrite += "</div>"

    timing_text = " · ".join(
        f"{html.escape(k)}={float(v):.2f}s"
        for k, v in timing.items()
        if isinstance(v, (int, float)) and k in {"query_build", "siglip_search", "object", "text_index", "pe_core", "neighbor_refine", "total"}
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AIC2026 KIS</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#0b0d11;color:#eee;font-family:Segoe UI,Arial,sans-serif}}
header{{position:sticky;top:0;z-index:5;background:#0b0d11f2;border-bottom:1px solid #292d36;padding:14px 18px}}
h1{{font-size:20px;margin:0 0 7px}} .q{{font-size:16px;color:#e1e4ea}} .rewrite,.stats{{font-size:12px;color:#9da5b2;line-height:1.5;margin-top:5px}}
main{{padding:14px;display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:11px}}
.card{{position:relative;background:#15181e;border:1px solid #2a2f38;border-radius:7px;overflow:hidden}} .card:hover{{border-color:#8c96aa}}
.card img{{width:100%;aspect-ratio:16/9;object-fit:contain;background:#050608;display:block}}
.rank{{position:absolute;top:7px;left:7px;background:#000d;padding:5px 9px;border-radius:4px;font-size:18px;font-weight:800}}
.meta{{padding:9px 10px}} .video{{font-weight:800;font-size:17px;margin-bottom:5px}} .line{{display:flex;justify-content:space-between;gap:8px;color:#b3bac5;font-size:13px}}
.tiny{{margin-top:5px;font-size:11px;color:#777f8c}}
</style></head><body>
<header><h1>AIC2026 · Textual KIS</h1><div class="q">{query_input}</div>{rewrite}
<div class="stats">profile={profile} · aux={html.escape(','.join(active) or 'none')} · route={html.escape(str(route))} · mapped={mapping.get('mapped_final',0)}/{mapping.get('final_count',0)}</div>
<div class="stats">{html.escape(timing_text)}</div></header><main>{''.join(cards)}</main></body></html>"""


def main() -> None:
    args = parse_args()
    from src.tasks.kis import KISConfig, KISPipeline

    top_k = max(1, int(args.top_k))
    overrides: dict[str, Any] = {
        "final_top_k": top_k,
        "preview_k": top_k,
        "use_query_expansion": bool(args.expand),
        "use_vietnamese_api_translation": not args.no_vi_api,
    }
    if args.objects:
        overrides["use_object_branch"] = True
    if args.text_index or args.ocr:
        overrides["use_text_index"] = True
    if args.no_objects:
        overrides["use_object_branch"] = False
    if args.no_text_index:
        overrides["use_text_index"] = False
    if args.pe:
        overrides["use_pe_core"] = True
    if args.neighbor:
        overrides["use_neighbor_refine"] = True
    if args.max_frames_per_video is not None:
        overrides["max_frames_per_video"] = args.max_frames_per_video

    config = KISConfig.for_profile(args.profile, **overrides)
    print(f"[KIS] Loading profile={args.profile} once...")
    kis = KISPipeline(config=config)
    print("[KIS] Ready. Blank query exits.")

    def run(query: str) -> None:
        payload = kis.search(query, top_k=top_k, result_source=args.source, search_mode=args.mode)
        kis.print_summary(payload, preview=top_k)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        HTML_PATH.write_text(build_html(payload, kis.siglip.metadata, top_k), encoding="utf-8")
        print("Ranked view:", HTML_PATH)
        if not args.no_browser:
            webbrowser.open(HTML_PATH.resolve().as_uri())

    if args.query:
        run(args.query.strip())
        return
    while True:
        query = input("\nKIS query: ").strip()
        if not query:
            return
        try:
            run(query)
        except Exception as exc:
            print("[KIS] ERROR:", exc)


if __name__ == "__main__":
    main()
