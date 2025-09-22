from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Optional
import json
import shutil
import yt_dlp

from .utils import extract_video_id
from .srt_parse import parse_srt_to_segments

# Import youtube-transcript-api and handle exceptions in a version-robust way.
# Some exception names may not be exported in all releases; rely on common ones and
# define safe fallbacks when missing. This prevents ImportError on import. [web:188]
from youtube_transcript_api import YouTubeTranscriptApi
try:
    from youtube_transcript_api import TranscriptsDisabled  # common
except Exception:
    class TranscriptsDisabled(Exception): ...
try:
    from youtube_transcript_api import NoTranscriptFound  # common
except Exception:
    class NoTranscriptFound(Exception): ...
try:
    from youtube_transcript_api import CouldNotRetrieveTranscript  # base for many failures
except Exception:
    class CouldNotRetrieveTranscript(Exception): ...
try:
    from youtube_transcript_api import VideoUnavailable  # optional
except Exception:
    class VideoUnavailable(Exception): ...
try:
    from youtube_transcript_api import TooManyRequests  # optional
except Exception:
    class TooManyRequests(Exception): ...


def fetch_youtube_transcript(url: str, preferred_langs: Optional[list] = None) -> List[Dict]:
    """
    Try to fetch transcript via youtube-transcript-api, preferring English (manual > generated).
    Returns list of dicts: {start, duration, text}. [web:34]
    """
    vid = extract_video_id(url)
    langs = preferred_langs or ['en', 'en-US', 'en-GB']
    # First attempt: direct API call for preferred languages
    try:
        return YouTubeTranscriptApi.get_transcript(vid, languages=langs)
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable, TooManyRequests, CouldNotRetrieveTranscript):
        # Second attempt: enumerate available transcripts and pick best language
        # This mirrors documented recovery flows in issues/answers. [web:188]
        tlist = YouTubeTranscriptApi.list_transcripts(vid)
        try:
            t = tlist.find_manually_created_transcript(langs)
        except Exception:
            t = tlist.find_transcript(langs)
        return t.fetch()


def download_auto_subs_srt(url: str, out_srt: str) -> str:
    """
    Use yt-dlp to download auto-generated English subtitles as SRT only (no media),
    then place/rename the resulting file to the exact path out_srt. [web:94][web:202]
    """
    out_path = Path(out_srt)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use a template that writes into out_dir; yt-dlp will append language/extension.
    # We'll find the resulting .srt and rename to out_srt afterwards. [web:202]
    outtmpl = str(out_dir / "subs_%(id)s")

    ydl_opts = {
        'writeautomaticsub': True,        # auto subtitles [web:202]
        'subtitlesformat': 'srt',         # convert to SRT [web:94]
        'subtitleslangs': ['en'],         # prefer English [web:202]
        'skip_download': True,            # no media [web:202]
        'outtmpl': outtmpl,               # write into our folder with a stable prefix [web:202]
        # Keep requests modest; optional throttling to avoid 429s if needed.
        # 'sleep_interval': 0.5,
        # 'max_sleep_interval': 1.0,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Locate the produced .srt (e.g., subs_<id>.*.srt) and rename/move to out_srt.
    candidates = list(out_dir.glob("subs_*.srt"))
    if not candidates:
        raise FileNotFoundError("yt-dlp did not produce an SRT subtitle file as expected.")
    # Pick the largest SRT (best bet if multiple files created)
    best = max(candidates, key=lambda p: p.stat().st_size)
    if best.resolve() != out_path.resolve():
        shutil.move(str(best), str(out_path))
    return str(out_path)


def normalize_transcript(items: List[Dict]) -> List[Dict]:
    """
    Convert youtube-transcript-api items ({start, duration, text}) to unified schema with end. [web:34]
    """
    norm = []
    for it in items:
        s = float(it['start'])
        d = float(it.get('duration', 0.0))
        e = s + d
        norm.append({"start": s, "end": e, "duration": d, "text": it.get('text', '')})
    return norm


def acquire_transcript(url: str, out_json: str, out_srt: str) -> List[Dict]:
    """
    Idempotent acquisition:
    - If out_json exists, load and return it.
    - Else try youtube-transcript-api path (manual/generated English preferred), save normalized JSON.
    - If that fails (exceptions/censorship/rate-limit), fall back to yt-dlp auto SRT, parse to segments, save JSON. [web:34][web:94][web:188]
    """
    p_json = Path(out_json)
    if p_json.exists():
        with open(p_json, "r", encoding="utf-8") as f:
            return json.load(f)

    # Try primary path
    try:
        items = fetch_youtube_transcript(url)
        norm = normalize_transcript(items)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump(norm, f, ensure_ascii=False, indent=2)
        return norm
    except Exception:
        # Fallback to yt-dlp auto SRT
        srt_path = download_auto_subs_srt(url, out_srt)
        with open(srt_path, "r", encoding="utf-8", errors="ignore") as f:
            srt_text = f.read()
        segs = parse_srt_to_segments(srt_text)
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump(segs, f, ensure_ascii=False, indent=2)
        return segs
