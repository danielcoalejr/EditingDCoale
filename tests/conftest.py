import json
import shutil
import subprocess
from pathlib import Path

import pytest

from shortforge.models import Segment, Transcript, Word


def make_transcript(lines: list[tuple[float, str]], word_dur: float = 0.3, gap: float = 0.05) -> Transcript:
    """lines = [(start_time, text)] -> Transcript with evenly timed words."""
    segs = []
    for start, text in lines:
        t = start
        words = []
        for tok in text.split():
            words.append(Word(start=round(t, 3), end=round(t + word_dur, 3), text=tok))
            t += word_dur + gap
        segs.append(Segment(start=start, end=words[-1].end, text=text, words=words))
    return Transcript(backend="test", segments=segs)


@pytest.fixture
def store(tmp_path):
    from shortforge.storage import JobStore
    return JobStore(tmp_path / "data")


@pytest.fixture(scope="session")
def sample_clip(tmp_path_factory) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("media")
    out = d / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000",
                    "-t", "14", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


@pytest.fixture
def sidecar_json(tmp_path) -> Path:
    t = make_transcript([
        (0.5, "So today I want to talk about my morning routine"),
        (4.5, "Stop doing cardio first thing it is a mistake"),
        (8.6, "Here is the simple fix for your workout"),
    ])
    p = tmp_path / "t.json"
    p.write_text(t.model_dump_json())
    return p
