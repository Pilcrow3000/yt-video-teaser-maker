from __future__ import annotations
from typing import List, Dict
import json
import os
import re
from openai import OpenAI  # single-call route

SYSTEM_PROMPT = """You are a Teaser Editor selecting the most compelling short clips to create a cinematic teaser that builds intrigue without spoilers.

Task:
- Score each candidate clip and explain briefly.
- Return STRICT JSON only: [{"id":"<candidate_id>","score":<0-10>,"rationale":"<≤240 chars>"}].

Scoring (0–10):
1) Opening hook in first 3–5s (mystery, stakes, paradox).
2) Suspense: hints at payoff while withholding crucial details.
3) Quotability: memorable, clean phrasing; minimal filler.
4) Emotional/Intellectual pull (surprise, awe, humor, conflict).
5) Clarity standalone (works without setup).
6) Narrative motion (setup → tension → implied payoff later).
7) Diversity vs other top clips (avoid redundancy).
8) Platform fit (6–18s ideal; dense value; safe).
9) Safety (no policy violations).
10) Cinematic teaser fit: end on soft cliffhanger (question/tension).

Tie-breakers: stronger opening hook; more mystery without confusion; higher quote density and fewer fillers.

Hard rules:
- Do not invent facts outside the text/context.
- Do not rewrite transcripts; only score windows.
- Reserve 9–10 for exceptional “stop-scroll” suspense.

Output JSON only, no markdown or extra text.
"""

def score_candidates_heuristic(candidates: List[Dict], min_clip_s=6.0, max_clip_s=18.0) -> Dict[str, Dict]:
    HOOK_WORDS = {
        "what", "why", "how", "imagine", "wait", "proof", "secret", "surprising",
        "paradox", "free will", "quantum", "crazy", "shocking", "we found", "you won’t believe",
    }
    out: Dict[str, Dict] = {}
    for c in candidates:
        dur = float(c.get("duration", 0.0))
        if dur < min_clip_s or dur > max_clip_s:
            continue
        text = (c.get("text") or "").strip()
        low = text.lower()
        dur_fit = max(0.0, 1.0 - abs(dur - 12.0) / 12.0)
        complete = 1.0 if re.search(r'[\.!\?…]"?$', text) else 0.0
        hooks = sum(1 for w in HOOK_WORDS if w in low)
        question = 1.0 if "?" in text else 0.0
        exclaim = 0.5 if "!" in text else 0.0
        fillers = sum(low.count(w) for w in [" um ", " uh ", " you know ", " kinda ", " sort of "])
        filler_pen = min(0.4, 0.05 * fillers)
        score = 5.0 + 2.0 * dur_fit + 1.5 * complete + 1.0 * hooks + 0.8 * question + 0.3 * exclaim - filler_pen
        rationale = []
        if complete: rationale.append("ends cleanly")
        if hooks: rationale.append("hook words")
        if question: rationale.append("question")
        if dur_fit > 0.6: rationale.append("good duration")
        out[c["id"]] = {"score": round(float(score), 2), "rationale": ", ".join(rationale)[:240]}
    return out

def _build_client(timeout_s: int) -> OpenAI:
    return OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"),
        timeout=timeout_s,
    )

def score_candidates_llm_single_call(shortlist: List[Dict], model: str, timeout_s: int = 120) -> Dict[str, Dict]:
    client = _build_client(timeout_s)
    if hasattr(client, "default_headers"):
        if os.getenv("HTTP_REFERER"):
            client.default_headers["HTTP-Referer"] = os.getenv("HTTP_REFERER")
        if os.getenv("X_TITLE"):
            client.default_headers["X-Title"] = os.getenv("X_TITLE")
    payload = [
        {"id": c["id"], "start": round(float(c["start"]), 3), "end": round(float(c["end"]), 3),
         "duration": round(float(c["duration"]), 3), "text": (c["text"] or "").strip()[:500]}
        for c in shortlist
    ]
    user_prompt = "Candidates:\n" + json.dumps(payload, ensure_ascii=False) + "\nReturn JSON list only."
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
        temperature=0.2,
    )
    content = resp.choices[0].message.content.strip()
    try:
        data = json.loads(content)
    except Exception:
        lb = content.find("["); rb = content.rfind("]")
        data = json.loads(content[lb:rb+1]) if lb >= 0 and rb > lb else []
    out: Dict[str, Dict] = {}
    for item in data:
        cid = item.get("id")
        if not cid:
            continue
        out[cid] = {"score": float(item.get("score", 0.0)), "rationale": (item.get("rationale") or "")[:240]}
    return out

def score_candidates_single_call_hybrid_with_retry(
    candidates: List[Dict],
    model_candidates: List[str],
    top_k: int = 28,
    timeout_s: int = 120,
    retries: int = 2,
    backoff_s: float = 2.0,
) -> Dict[str, Dict]:
    # Local prefilter
    heuristic = score_candidates_heuristic(candidates)
    def dens(c):
        s = heuristic.get(c["id"], {}).get("score", 0.0)
        d = float(c.get("duration", 0.0)) or 1.0
        edge_pen = float(c.get("edge_penalty", 0.0))
        # Penalize ugly edges and prefer score density
        return (s / d - 0.4 * edge_pen, s - 0.8 * edge_pen)
    shortlist = sorted(candidates, key=dens, reverse=True)[:max(1, top_k)]

    last_err = None
    import time as _t
    for attempt in range(retries + 1):
        for mdl in model_candidates:
            try:
                return score_candidates_llm_single_call(shortlist, model=mdl, timeout_s=timeout_s)
            except Exception as e:
                last_err = e
                _t.sleep(backoff_s * (attempt + 1))
                continue
    # Fallback: heuristic for shortlist
    out = {c["id"]: {"score": heuristic.get(c["id"], {}).get("score", 0.0), "rationale": "heuristic fallback"} for c in shortlist}
    return out

def score_candidates(
    candidates: List[Dict],
    model: str | None,
    use_heuristic: bool = False,
    single_call_hybrid: bool = True,
    top_k: int = 28,
    timeout_s: int = 120,
) -> Dict[str, Dict]:
    if use_heuristic:
        return score_candidates_heuristic(candidates)
    model_list = [m.strip() for m in (model or "").split(",") if m.strip()] or ["deepseek/deepseek-chat-v3.1:free"]
    return score_candidates_single_call_hybrid_with_retry(
        candidates, model_candidates=model_list, top_k=top_k, timeout_s=timeout_s, retries=2, backoff_s=2.0
    )

def select_top_segments(
    candidates: List[Dict],
    scores: Dict[str, Dict],
    target_seconds: float = 150.0,
    hard_cap_seconds: float = 180.0,
    min_clip_s: float = 6.0,
    max_clip_s: float = 18.0,
    min_gap_s: float = 1.5,
    max_clips: int | None = None,
) -> List[Dict]:
    enriched = []
    for c in candidates:
        dur = float(c.get("duration", 0.0))
        if dur < min_clip_s or dur > max_clip_s:
            continue
        sc = scores.get(c["id"], {"score": 0.0, "rationale": ""})
        e = dict(c)
        e["score"] = float(sc.get("score", 0.0))
        e["rationale"] = sc.get("rationale", "")
        # Slightly downweight non-terminal text
        if not re.search(r'[\.!\?…]"?$', (e.get("text") or "").strip()):
            e["score"] *= 0.95
        # Downweight bad edges from prefilter tags
        e["score"] -= 0.3 * float(e.get("edge_penalty", 0.0))
        enriched.append(e)

    enriched.sort(key=lambda x: (x["score"] / max(float(x["duration"]), 1e-3), x["score"]), reverse=True)

    chosen: List[Dict] = []
    total = 0.0
    def overlaps(a, b):
        return not (a["end"] + min_gap_s <= b["start"] or a["start"] >= b["end"] + min_gap_s)
    for seg in enriched:
        if any(overlaps(seg, o) for o in chosen):
            continue
        if total + seg["duration"] > hard_cap_seconds:
            continue
        chosen.append(seg)
        total += seg["duration"]
        if (max_clips and len(chosen) >= max_clips) or total >= target_seconds:
            break
    chosen.sort(key=lambda x: x["start"])
    return chosen

def save_ranked(path_scores: str, scores: Dict[str, Dict]) -> None:
    with open(path_scores, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)

def save_selected(path_selected: str, selected: List[Dict]) -> None:
    with open(path_selected, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
