import re

SRT_BLOCK_RE = re.compile(
    r'(?:^|\n)\s*\d+\s*\n(?P<ts>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<te>\d{2}:\d{2}:\d{2},\d{3})\s*\n(?P<text>.*?)(?=\n\s*\n|\Z)',
    re.DOTALL
)

def srt_time_to_seconds(ts: str) -> float:
    hh, mm, rest = ts.split(':')
    ss, ms = rest.split(',')
    return int(hh)*3600 + int(mm)*60 + int(ss) + int(ms)/1000.0

def parse_srt_to_segments(srt_text: str):
    segs = []
    for m in SRT_BLOCK_RE.finditer(srt_text):
        ts = srt_time_to_seconds(m.group('ts'))
        te = srt_time_to_seconds(m.group('te'))
        text = ' '.join(line.strip() for line in m.group('text').splitlines()).strip()
        if text:
            segs.append({"start": ts, "end": te, "duration": max(0.0, te - ts), "text": text})
    return segs
