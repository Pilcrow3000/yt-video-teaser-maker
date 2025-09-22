from __future__ import annotations
from typing import List, Dict, Tuple
from pathlib import Path
import json
import re

# Very light terminal check used only for optional heuristics
_TERMINALS = re.compile(r'[\.!\?…]"?$')


def _row_start_end(row: Dict) -> Tuple[float, float]:
    s = float(row["start"])
    e = float(row.get("end", s + float(row.get("duration", 0.0))))
    return s, e


def _text(row: Dict) -> str:
    return (row.get("text") or "").strip()


def _merge_rows_text(rows: List[Dict]) -> str:
    return " ".join(" ".join((r.get("text") or "").strip() for r in rows).split())


def _edge_penalty(text: str) -> float:
    """
    Penalize windows likely to start/end mid-token or with awkward edges.
    Returns a small penalty in 0..1 range (higher -> worse).
    """
    if not text:
        return 0.5
    start_bad = 0.3 if (len(text) > 0 and text[0].isalpha() and text[0].islower()) else 0.0
    end_bad = 0.3 if (len(text) > 0 and not _TERMINALS.search(text) and not text.endswith(("\"", "'", "”", "’"))) else 0.0
    # Density check: characters per second proxy will be applied later (need duration)
    return start_bad + end_bad


def build_candidates(
    transcript: List[Dict],
    min_dur: float = 6.0,
    max_dur: float = 18.0,
    stride: float = 4.0,
    max_chars: int = 400,
    max_candidates: int = 250,
) -> List[Dict]:
    """
    Sliding-window candidate generation over transcript rows with light edge heuristics.
    Windows are time-based; text is merged for ranking and scoring.
    """
    if not transcript:
        return []
    video_start = float(transcript[0]["start"])
    video_end = max(_row_start_end(r)[1] for r in transcript)
    durations = [min_dur, (min_dur + max_dur) / 2.0, max_dur]
    t = video_start
    out: List[Dict] = []

    while t < video_end and len(out) < max_candidates:
        for d in durations:
            w_start = t
            w_end = min(t + d, video_end)
            if w_end - w_start < min_dur * 0.75:
                continue
            rows = []
            for r in transcript:
                s, e = _row_start_end(r)
                if e <= w_start or s >= w_end:
                    continue
                rows.append(r)
            text = _merge_rows_text(rows)[:max_chars]
            if not text:
                continue
            cid = f"{w_start:.3f}-{w_end:.3f}"
            dur = w_end - w_start
            edge_pen = _edge_penalty(text)
            density = len(text) / max(dur, 1e-6)
            density_pen = 0.2 if density < 5.0 or density > 80.0 else 0.0  # very sparse or overly dense
            out.append({
                "id": cid,
                "start": round(w_start, 3),
                "end": round(w_end, 3),
                "duration": round(dur, 3),
                "text": text,
                "edge_penalty": round(edge_pen + density_pen, 3),
                "char_density": round(density, 1),
            })
            if len(out) >= max_candidates:
                break
        t += stride
    return out


def save_candidates(candidates: List[Dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)
