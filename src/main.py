from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple

from rich.console import Console
from dotenv import load_dotenv

from src.transcripts import acquire_transcript
from src.punctuate import restore_punctuation_on_rows
from src.segmentation import (
    build_candidates,
    save_candidates,
)
from src.llm_rank import (
    score_candidates,
    select_top_segments,
    save_ranked,
    save_selected,
)
from src.ffmpeg_edit import (
    download_source_mp4,
    make_segments,
    write_concat_list,
    concat_segments,
)

console = Console()


def ensure_dirs() -> None:
    Path("out").mkdir(exist_ok=True)
    Path("out/logs").mkdir(parents=True, exist_ok=True)
    Path("out/segments").mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(exist_ok=True)


def remove_if_exists(p: str | Path) -> None:
    pp = Path(p)
    try:
        if pp.is_file():
            pp.unlink()
        elif pp.is_dir():
            for c in pp.glob("*"):
                if c.is_file():
                    c.unlink()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcript -> punctuate -> rank (1 call) -> optional boundary nudge -> cut -> concat"
    )
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument("--target_seconds", type=float, default=150.0, help="Desired teaser length (s)")
    parser.add_argument("--cap_seconds", type=float, default=180.0, help="Hard cap (s)")
    parser.add_argument("--force", action="store_true", help="Ignore caches and recompute all stages")
    parser.add_argument("--redownload", action="store_true", help="Force re-download the source MP4")
    parser.add_argument("--verbose", action="store_true", help="Show detailed progress from yt-dlp/ffmpeg")
    parser.add_argument("--max_clips", type=int, default=None, help="Optional cap on number of clips")
    parser.add_argument("--top_k", type=int, default=28, help="Shortlist size for single-call hybrid (one API call)")
    parser.add_argument(
        "--models",
        type=str,
        default=os.environ.get("LLM_MODEL", "deepseek/deepseek-chat-v3.1:free"),
        help="Comma-separated model fallbacks for single-call scoring",
    )
    parser.add_argument("--no_punct", action="store_true", help="Disable punctuation restoration pre-processing")
    parser.add_argument("--no_nudge", action="store_true", help="Disable boundary nudging after selection")
    parser.add_argument("--nudge_window_s", type=float, default=1.5, help="Max ± seconds to nudge boundaries")
    return parser.parse_args()


def _row_bounds(row: Dict) -> Tuple[float, float]:
    s = float(row["start"])
    e = float(row.get("end", s + float(row.get("duration", 0.0))))
    return s, e


def _nearest_punct_time(transcript: List[Dict], target: float, window: float) -> float:
    """
    Find a nearby row boundary that aligns with strong punctuation or a clean start.
    Uses row-end if text ends with .,?!, otherwise prefers next row start with capitalized text.
    Returns original target if nothing better is within window.
    """
    lo = max(0.0, target - window)
    hi = target + window
    candidates: List[Tuple[float, float]] = []  # (time, distance)

    # Collect candidate times with simple cues
    for i, r in enumerate(transcript):
        s, e = _row_bounds(r)
        if e < lo or s > hi:
            continue
        txt = (r.get("text") or "").strip()
        if not txt:
            continue
        # Strong punctuation at row end
        if len(txt) and txt[-1] in ".?!…":
            candidates.append((e, abs(e - target)))
        # Next row start with uppercase looks like a natural entry
        if i + 1 < len(transcript):
            nxt = transcript[i + 1]
            ns, _ = _row_bounds(nxt)
            ntxt = (nxt.get("text") or "").strip()
            if ns >= lo and ns <= hi and ntxt[:1].isupper():
                candidates.append((ns, abs(ns - target)))
        # Current row start if capitalized
        if txt[:1].isupper():
            candidates.append((s, abs(s - target)))

    if not candidates:
        return target
    # Choose nearest in time
    candidates.sort(key=lambda x: x[1])
    return candidates[0][0]


def nudge_selected_boundaries(
    transcript: List[Dict],
    selected: List[Dict],
    max_nudge_s: float = 1.5,
) -> List[Dict]:
    """
    Adjust start/end within ±max_nudge_s toward nearby punctuation/clean starts.
    Keeps clips within original order and duration sanity.
    """
    out: List[Dict] = []
    for seg in selected:
        s0 = float(seg["start"])
        e0 = float(seg["end"])
        dur0 = e0 - s0
        # Find nearby better boundaries
        s1 = _nearest_punct_time(transcript, s0, max_nudge_s)
        e1 = _nearest_punct_time(transcript, e0, max_nudge_s)
        # Keep ordering and minimum duration
        if e1 <= s1:
            s1, e1 = s0, e0
        if (e1 - s1) < 3.5:
            s1, e1 = s0, e0
        # Clamp extreme change to avoid drastic shifts
        if abs(s1 - s0) > max_nudge_s or abs(e1 - e0) > max_nudge_s:
            s1, e1 = s0, e0

        new = dict(seg)
        new["start"] = round(s1, 3)
        new["end"] = round(e1, 3)
        new["duration"] = round(e1 - s1, 3)
        out.append(new)
    return out


def main() -> int:
    load_dotenv()
    args = parse_args()
    ensure_dirs()

    artifacts = {
        "transcript_json": "out/transcript.json",
        "subtitle_srt": "out/subs.srt",
        "chunks_json": "out/chunks.json",
        "ranked_json": "out/ranked.json",
        "selected_json": "out/selected.json",
        "selected_nudged_json": "out/selected_nudged.json",
        "cuts_list": "out/concat_list.txt",
        "segments_dir": "out/segments",
        "final_mp4": "out/final.mp4",
        "source_mp4": "data/source.mp4",
    }

    if args.force:
        console.rule("Reset — clearing caches")
        for key in [
            "transcript_json",
            "subtitle_srt",
            "chunks_json",
            "ranked_json",
            "selected_json",
            "selected_nudged_json",
            "cuts_list",
            "final_mp4",
        ]:
            remove_if_exists(artifacts[key])
        remove_if_exists(artifacts["segments_dir"])

    # Step 2 — Transcript
    console.rule("Step 2 — Transcript (cached if exists)")
    try:
        raw_transcript = acquire_transcript(
            url=args.url,
            out_json=artifacts["transcript_json"],
            out_srt=artifacts["subtitle_srt"],
        )
        console.print(f"[green]Transcript entries:[/green] {len(raw_transcript)}")
    except Exception as e:
        console.print(f"[red]Transcript failed:[/red] {e}")
        return 1

    # Optional punctuation restoration (local, offline)
    if args.no_punct:
        transcript = raw_transcript
        console.print("[cyan]Punctuation restoration disabled[/cyan]")
    else:
        transcript = restore_punctuation_on_rows(raw_transcript)
        console.print("[green]Punctuation restored on transcript rows[/green]")

    # Step 3 — Segmentation & single-call ranking
    console.rule("Step 3 — Segmentation & Ranking")
    try:
        if not args.force and Path(artifacts["chunks_json"]).exists():
            with open(artifacts["chunks_json"], "r", encoding="utf-8") as f:
                candidates = json.load(f)
            console.print(f"[cyan]Loaded cached candidates:[/cyan] {len(candidates)}")
        else:
            candidates = build_candidates(
                transcript,
                min_dur=6.0, max_dur=18.0, stride=4.0,
                max_chars=400, max_candidates=250,
            )
            save_candidates(candidates, artifacts["chunks_json"])
            console.print(f"[green]Generated candidates:[/green] {len(candidates)} -> {artifacts['chunks_json']}")
    except Exception as e:
        console.print(f"[red]Segmentation failed:[/red] {e}")
        return 1

    try:
        if not args.force and Path(artifacts["ranked_json"]).exists():
            with open(artifacts["ranked_json"], "r", encoding="utf-8") as f:
                scores = json.load(f)
            console.print(f"[cyan]Loaded cached scores:[/cyan] {len(scores)}")
        else:
            console.print(f"[white]Scoring with:[/white] single-call hybrid ({args.models}), top_k={args.top_k}")
            scores = score_candidates(
                candidates,
                model=args.models,
                use_heuristic=False,
                single_call_hybrid=True,
                top_k=int(args.top_k),
                timeout_s=120,
            )
            save_ranked(artifacts["ranked_json"], scores)
            console.print(f"[green]Saved scores:[/green] {artifacts['ranked_json']}")
    except Exception as e:
        console.print(f"[red]Ranking failed:[/red] {e}")
        return 1

    # Selection (no sentence/VAD snapping)
    try:
        if not args.force and Path(artifacts["selected_json"]).exists():
            with open(artifacts["selected_json"], "r", encoding="utf-8") as f:
                selected = json.load(f)
            console.print(f"[cyan]Loaded cached selection:[/cyan] {len(selected)}")
        else:
            selected = select_top_segments(
                candidates, scores,
                target_seconds=float(args.target_seconds),
                hard_cap_seconds=float(args.cap_seconds),
                min_clip_s=6.0, max_clip_s=18.0, min_gap_s=1.5,
                max_clips=args.max_clips,
            )
            save_selected(artifacts["selected_json"], selected)
            total = sum(float(s["duration"]) for s in selected)
            console.print(f"[green]Selected clips:[/green] {len(selected)} -> total ~{total:.1f}s")
        if not selected:
            console.print("[red]No clips selected — nothing to edit.[/red]")
            return 1
    except Exception as e:
        console.print(f"[red]Selection failed:[/red] {e}")
        return 1

    # Optional boundary nudge within ±window toward punctuation/caps
    if args.no_nudge:
        nudged = selected
        console.print("[cyan]Boundary nudge disabled — cutting exact windows[/cyan]")
    else:
        console.rule("Step 3.5 — Boundary nudge (± window)")
        try:
            nudged = nudge_selected_boundaries(
                transcript, selected, max_nudge_s=float(args.nudge_window_s)
            )
            with open(artifacts["selected_nudged_json"], "w", encoding="utf-8") as f:
                json.dump(nudged, f, ensure_ascii=False, indent=2)
            console.print(f"[green]Nudged clips:[/green] {len(nudged)}")
        except Exception as e:
            console.print(f"[red]Boundary nudge failed (using original windows):[/red] {e}")
            nudged = selected

    # Step 4 — Download, cut, concat
    console.rule("Step 4 — Download, cut, concat")
    try:
        if args.redownload or not Path(artifacts["source_mp4"]).exists():
            console.print(f"[cyan]Downloading source MP4 ->[/cyan] {artifacts['source_mp4']}")
            download_source_mp4(args.url, artifacts["source_mp4"], verbose=args.verbose)
        else:
            console.print(f"[cyan]Using cached source MP4:[/cyan] {artifacts['source_mp4']}")

        json_for_cuts = artifacts["selected_nudged_json"] if not args.no_nudge else artifacts["selected_json"]
        seg_files = make_segments(
            artifacts["source_mp4"],
            json_for_cuts,
            artifacts["segments_dir"],
            verbose=args.verbose,
            use_silence_nudge=False,  # keep FFmpeg silence nudge off; textual nudge already applied
        )
        lst = write_concat_list(seg_files, artifacts["cuts_list"])
        final_path = concat_segments(str(lst), artifacts["final_mp4"])
        console.print(f"[green]Final teaser:[/green] {final_path}")
    except Exception as e:
        console.print(f"[red]FFmpeg edit failed:[/red] {e}")
        return 1

    console.rule("[bold green]Done[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
