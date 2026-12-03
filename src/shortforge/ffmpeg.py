"""Thin, typed wrapper around the ffmpeg / ffprobe binaries.

This is the built-in implementation of the "FFmpeg skill" stage. All rendering goes
through `run()` so commands are logged into the job dir and reproducible by hand.
"""
from __future__ import annotations

import json
import logging
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from .models import MediaInfo, Span

log = logging.getLogger(__name__)


class FFmpegError(RuntimeError):
    pass


def require_binaries() -> None:
    for b in ("ffmpeg", "ffprobe"):
        if not shutil.which(b):
            raise FFmpegError(f"'{b}' not found on PATH. Install FFmpeg (with libass) first.")


def run(args: Sequence[str], log_file: Optional[Path] = None, timeout: Optional[float] = None) -> str:
    """Run ffmpeg/ffprobe; raise FFmpegError with the stderr tail on failure."""
    cmd = [str(a) for a in args]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(shlex.join(cmd) + "\n\n")
    log.debug("exec: %s", shlex.join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-25:])
        raise FFmpegError(f"{cmd[0]} failed ({proc.returncode}):\n{tail}")
    return proc.stdout + proc.stderr


def probe(path: Path) -> MediaInfo:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    data = json.loads(out[out.index("{"):])
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise FFmpegError(f"No video stream in {path}")
    num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if not rotation and "rotate" in (v.get("tags") or {}):
        rotation = int(v["tags"]["rotate"])
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    return MediaInfo(
        duration=duration,
        width=int(v["width"]),
        height=int(v["height"]),
        fps=round(fps or 30.0, 3),
        rotation=rotation,
        has_audio=a is not None,
        video_codec=v.get("codec_name"),
        audio_codec=a.get("codec_name") if a else None,
        color_transfer=v.get("color_transfer"),
    )


def output_fps(src_fps: float) -> int:
    """Keep cinematic 24/25 fps sources at their native rate (converting 24->30 repeats every 4th
    frame and judders on pans); everything else (30, 60, odd VFR) delivers at 30."""
    return 24 if 23.0 <= src_fps < 24.5 else 25 if 24.5 <= src_fps < 26 else 30


def sdr_chain(transfer: Optional[str]) -> str:
    """HDR (HLG / PQ, e.g. iPhone 'HDR video') -> Rec.709 SDR with real tone-mapping. Without it,
    an 8-bit encode of HLG looks grey and washed out on every platform. '' for SDR sources."""
    if transfer not in ("arib-std-b67", "smpte2084"):
        return ""
    return (f"zscale=tin={transfer}:pin=bt2020:min=bt2020nc:t=linear:npl=203,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=mobius:param=0.3:desat=0,"  # mobius: bright, natural; hable ran dim
            
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


_SIL_START = re.compile(r"silence_start: (-?[\d.]+)")
_SIL_END = re.compile(r"silence_end: (-?[\d.]+)")


def detect_silences(path: Path, noise_db: float = -35.0, min_dur: float = 0.3) -> list[Span]:
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
               "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"])
    spans: list[Span] = []
    start: Optional[float] = None
    for line in out.splitlines():
        if (m := _SIL_START.search(line)):
            start = max(0.0, float(m.group(1)))
        elif (m := _SIL_END.search(line)) and start is not None:
            spans.append(Span(start=start, end=float(m.group(1))))
            start = None
    if start is not None:
        spans.append(Span(start=start, end=probe(path).duration))
    return spans


_PTS = re.compile(r"pts_time:([\d.]+)")


def detect_scenes(path: Path, threshold: float = 0.35) -> list[float]:
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an",
               "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"])
    return [round(float(m.group(1)), 3) for m in _PTS.finditer(out)]


def mean_volume(path: Path) -> Optional[float]:
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
               "-af", "volumedetect", "-f", "null", "-"])
    m = re.search(r"mean_volume: (-?[\d.]+) dB", out)
    return float(m.group(1)) if m else None


def extract_audio(src: Path, dst: Path) -> Path:
    """16 kHz mono WAV — the format every Whisper variant wants."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
    return dst


def escape_filter_path(p: Path) -> str:
    """Escape a path for use inside an ffmpeg filtergraph option value."""
    s = str(p.resolve())
    return s.replace("\\", "/").replace(":", r"\:").replace("'", r"\'").replace(",", r"\,")


_STAT = re.compile(r"pts_time:([\d.]+)")


def frame_stats(path: Path, fps: float = 4.0) -> list[tuple[float, float, float, float]]:
    """Sampled (time, mean luma 0-255, frame-to-frame luma change, blur 0..~10) — a cheap 'is this shot
    usable, does it move, is it sharp' signal used to pick flash-intro and b-roll shots. Blur comes
    from ffmpeg's blurdetect (higher = blurrier); whip pans and lens-covered frames score high."""
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an",
               "-vf", f"fps={fps},scale=270:-2,signalstats,blurdetect,metadata=print:file=-",
               "-f", "null", "-"])
    rows, t, yavg, ydif = [], None, None, None
    for line in out.splitlines():
        if "pts_time:" in line:
            m = _STAT.search(line)
            t, yavg, ydif = (float(m.group(1)) if m else None), None, None
        elif "lavfi.signalstats.YAVG=" in line:
            yavg = float(line.split("=")[1])
        elif "lavfi.signalstats.YDIF=" in line:
            ydif = float(line.split("=")[1])
        elif "lavfi.blur=" in line and None not in (t, yavg, ydif):
            rows.append((t, yavg, ydif, float(line.split("=")[1])))
    return rows


def loudness_envelope(path: Path, hop: float = 0.01) -> list[float]:
    """Short-term RMS level in dBFS every `hop` seconds (default 10 ms). Used to place cut points in
    real silence instead of trusting ASR word times, which often end a word 50-150 ms early."""
    n = max(1, int(round(16000 * hop)))
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
               "-af", f"aformat=channel_layouts=mono,aresample=16000,asetnsamples=n={n}:p=0,"
                      "astats=metadata=1:reset=1,"
                      "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
               "-f", "null", "-"])
    env = []
    for line in out.splitlines():
        if "RMS_level=" in line:
            v = line.split("=")[1].strip()
            env.append(-120.0 if v in ("-inf", "inf", "nan") else max(-120.0, float(v)))
    return env


def gray_frames(path: Path, start: float, dur: float, fps: float = 8.0, width: int = 96):
    """Small grayscale frames (bytes, w, h) of a window — input for motion-based subject tracking."""
    info = probe(path)
    sw, sh = info.display_size
    h = int(round(width * sh / sw / 2)) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
                          "-vf", f"fps={fps},scale={width}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    n = width * h
    return [raw[i:i + n] for i in range(0, len(raw) - n + 1, n)], width, h
