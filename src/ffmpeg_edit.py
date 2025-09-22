# File: src/ffmpeg_edit.py

from __future__ import annotations
import subprocess, json, shutil, os, re
from pathlib import Path
from typing import Optional, List

def _resolve_ffmpeg_bin() -> str:
    if os.getenv("FFMPEG_BIN"):
        return os.getenv("FFMPEG_BIN")
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("FFmpeg not found. Install with apt/brew or pip install imageio-ffmpeg.")

def _run_stream(cmd: List[str]) -> None:
    proc = subprocess.Popen(cmd)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed ({ret}).")

def _probe_silence_near(ffmpeg: str, source_mp4: str, center_s: float, search_radius_s: float = 0.8) -> Optional[float]:
    start = max(0.0, center_s - search_radius_s)
    dur = search_radius_s * 2.0
    cmd = [
        ffmpeg, "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
        "-i", source_mp4, "-vn",
        "-af", "silencedetect=n=-50dB:d=0.15",
        "-f", "null", "-"
    ]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    stderr = proc.communicate()[1]
    if proc.returncode != 0:
        return None
    sil_times = []
    for line in stderr.splitlines():
        m = re.search(r"silence_(?:start|end):\s*([0-9.]+)", line)
        if m:
            local_t = float(m.group(1))
            sil_times.append(start + local_t)
    if not sil_times:
        return None
    return min(sil_times, key=lambda t: abs(t - center_s))

def download_source_mp4(url: str, out_mp4: str, verbose: bool = True) -> str:
    try:
        import yt_dlp
    except Exception:
        raise RuntimeError("yt-dlp is required. Install it (pip install yt-dlp).")
    ffmpeg_bin = _resolve_ffmpeg_bin()
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    def _hook(d):
        if d.get("status") == "finished":
            print("[yt-dlp] Download finished")
    ydl_opts = {
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "outtmpl": str(out_path),
        "ffmpeg_location": str(Path(ffmpeg_bin).parent),
        "progress_hooks": [_hook],
        "quiet": not verbose,
        "noprogress": not verbose,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return str(out_path)

def make_segments(
    source_mp4: str,
    selected_json: str = "out/selected.json",
    segments_dir: str = "out/segments",
    vcodec: str = "libx264",
    acodec: str = "aac",
    crf: int = 20,
    preset: str = "veryfast",
    audio_bitrate: str = "160k",
    verbose: bool = True,
    use_silence_nudge: bool = True,
    max_seg_s: float = 24.0,   # hard guard: never encode clips longer than this
    min_seg_s: float = 3.5,    # skip tiny slivers
) -> List[Path]:
    ffmpeg = _resolve_ffmpeg_bin()
    Path(segments_dir).mkdir(parents=True, exist_ok=True)
    with open(selected_json, "r", encoding="utf-8") as f:
        selected = json.load(f)
    seg_paths: List[Path] = []
    for idx, seg in enumerate(selected, start=1):
        start = float(seg["start"])
        end = float(seg["end"])
        dur = end - start

        # Guard against runaway durations or tiny fragments
        if dur > max_seg_s:
            print(f"[skip] seg_{idx:02d}: duration {dur:.3f}s > {max_seg_s:.1f}s (guard)")
            continue
        if dur < min_seg_s:
            print(f"[skip] seg_{idx:02d}: duration {dur:.3f}s < {min_seg_s:.1f}s (guard)")
            continue

        if use_silence_nudge:
            ns = _probe_silence_near(ffmpeg, source_mp4, start, search_radius_s=0.6) or start
            ne = _probe_silence_near(ffmpeg, source_mp4, end, search_radius_s=0.6) or end
            ndur = ne - ns
            # Accept nudge only if it keeps duration sane and similar to original
            if min_seg_s <= ndur <= max_seg_s and ndur >= min(dur - 0.4, dur * 0.9):
                start, end, dur = ns, ne, ndur

        outp = Path(segments_dir) / f"seg_{idx:02d}.mp4"
        print(f"[ffmpeg] Cutting {outp.name}  ({start:.3f}s -> {end:.3f}s, {dur:.3f}s)")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-stats",
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", source_mp4,
            "-c:v", vcodec,
            "-preset", preset,
            "-crf", str(crf),
            "-c:a", acodec,
            "-b:a", audio_bitrate,
            "-movflags", "+faststart",
            str(outp),
        ]
        _run_stream(cmd)
        seg_paths.append(outp)
    return seg_paths

def write_concat_list(seg_files: List[Path], list_path: str = "out/concat_list.txt") -> Path:
    p = Path(list_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for path in seg_files:
            f.write(f"file '{path.resolve().as_posix()}'\n")
    return p

def concat_segments(list_file: str, output_mp4: str = "out/final.mp4") -> str:
    ffmpeg = _resolve_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-stats",
        "-f", "concat",
        "-safe", "0",
        "-i", str(Path(list_file).resolve()),
        "-c", "copy",
        str(Path(output_mp4).resolve()),
    ]
    print("[ffmpeg] Concatenating segments...")
    _run_stream(cmd)
    return output_mp4
