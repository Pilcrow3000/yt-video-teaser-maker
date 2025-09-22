# Teaser AI (Simple Cuts)

### Overview
Create short teaser videos from a single long YouTube video by scoring overlapping time windows once, selecting the top windows to meet a target duration, and cutting/concatenating those exact ranges with FFmpeg.  
This flow minimizes external calls to exactly one shortlist-scoring request per run, with all media processing performed locally for predictable outputs.  

### Features
- Single model call per run for shortlist scoring with optional fallback models.  
- Fixed-window FFmpeg cuts and concatenation for reliable editing.  
- Optional local punctuation restoration to improve window text quality.  
- Optional boundary nudge within a small window toward nearby punctuation or clean token boundaries.  

### Requirements
- Python 3.10+ with a virtual environment recommended.  
- System FFmpeg on PATH for cutting and concatenation.  
- Model endpoint and key exported as environment variables for the single shortlist-scoring request.  

### Install
- Create and activate a virtual environment.  
- Install dependencies from requirements.txt or use the list below.  
- Ensure FFmpeg is installed and available on PATH.

Minimal requirements.txt (example):
- deepmultilingualpunctuation==1.0.1
- transformers>=4.30
- sentencepiece
- torch==2.8.0+cpu
- openai
- python-dotenv
- rich
- yt-dlp
- youtube-transcript-api

If installing torch CPU wheel:
- python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0

### Environment
- Set endpoint and key for the single-call scoring:
  - export OPENAI_BASE_URL="<YOUR_ENDPOINT>"
  - export OPENROUTER_API_KEY="<YOUR_KEY>"

### Quick start
- Standard run:
  - python -m src.main --url "<YOUTUBE_URL>" --top_k 28 --verbose
- Clean rebuild:
  - python -m src.main --url "<YOUTUBE_URL>" --force --redownload --top_k 28 --verbose
- Single-call failover models:
  - LLM_MODEL="modelA,modelB" python -m src.main --url "<YOUTUBE_URL>" --top_k 28 --verbose

### CLI flags
- --url: YouTube link to process.  
- --top_k: shortlist size for the single scoring call (typ. 24–32).  
- --target_seconds, --cap_seconds: desired and hard-cap runtime.  
- --no_punct: disable local punctuation restoration.  
- --no_nudge, --nudge_window_s: disable or tune boundary nudge.  
- --force, --redownload: clear caches and re-fetch media.

### How it works
- Fetch transcript and optionally restore punctuation locally to add ., ?, ! without extra calls.  
- Build overlapping 6–18 s windows with light edge and density heuristics.  
- Send one shortlist for scoring, pick top non-overlapping windows to meet target seconds.  
- Use FFmpeg to trim each selected window and concatenate segments into the final MP4.

### Cutting and concat
- FFmpeg trims precise time ranges and concatenates clips in order.  
- Output artifacts and final video are saved under out/.

### Outputs
- out/chunks.json: candidate windows.  
- out/ranked.json: scores from the single call.  
- out/selected.json: chosen non-overlapping windows.  
- out/final.mp4: final teaser created by FFmpeg.

### Tips
- Increase --top_k or target seconds if the final runtime is too short.  
- Enable punctuation and boundary nudge to improve perceived start/end quality without sentence or VAD snapping.  
- Keep FFmpeg on PATH to ensure cutting and concat work reliably.

### Contributing
- Open a branch and pull request with a short description and steps to reproduce.  
- Update README and requirements.txt when changing flags, dependencies, or defaults.
