from __future__ import annotations
import re, subprocess, json
from pathlib import Path

YOUTUBE_ID_RE = re.compile(r'(?:v=|/)([0-9A-Za-z_-]{11}).*')

def extract_video_id(url: str) -> str:
    m = YOUTUBE_ID_RE.search(url)
    if m:
        return m.group(1)
    if re.fullmatch(r'[0-9A-Za-z_-]{11}', url):
        return url
    raise ValueError(f"Cannot parse YouTube video id from: {url}")

def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    return p.returncode, out, err

def write_json(path: str, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
