"""Stage 3 — signal analysis (no editorial decisions here).

Silence + scene detection via ffmpeg, speech spans from Whisper word timings.
"""
from __future__ import annotations

from pathlib import Path

from . import ffmpeg
from .models import Analysis, MediaInfo, Span, Transcript


def speech_spans(t: Transcript, join_gap: float = 0.25) -> list[Span]:
    spans: list[Span] = []
    for w in t.all_words():
        if spans and w.start - spans[-1].end <= join_gap:
            spans[-1].end = max(spans[-1].end, w.end)
        else:
            spans.append(Span(start=w.start, end=w.end))
    return spans


def analyze(source: Path, media: MediaInfo, transcript: Transcript) -> Analysis:
    silences = ffmpeg.detect_silences(source) if media.has_audio else []
    try:
        scenes = ffmpeg.detect_scenes(source)
    except ffmpeg.FFmpegError:
        scenes = []
    return Analysis(
        silences=silences,
        scene_changes=scenes,
        speech_spans=speech_spans(transcript),
        mean_volume_db=ffmpeg.mean_volume(source) if media.has_audio else None,
    )
