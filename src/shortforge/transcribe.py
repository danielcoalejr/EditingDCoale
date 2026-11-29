"""Stage 2 — transcription (Whisper skill).

Backends (settings.yaml transcription.backend):
  faster_whisper  local, CTranslate2; fastest on CPU. Default when installed.
  openai_whisper  local, reference `openai-whisper` package.
  whisper_cpp     local whisper.cpp CLI (good on Apple Silicon).
  openai_api      hosted Whisper. NEEDS OPENAI_API_KEY.
  sidecar         use an existing transcript: <job>/transcript.sidecar.{json,srt,vtt}
  skill           delegate to your Whisper skill via the JSON command contract.
  auto            sidecar if present, else first local backend that is installed.
All backends return models.Transcript with word timestamps (synthesised evenly if a
backend gives only segments — flagged in transcript.model).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .config import load_settings
from .models import Segment, Transcript, Word
from .skills.registry import run_skill_command, stage_config

log = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    pass


def _settings() -> dict:
    s = dict(load_settings().get("transcription") or {})
    if m := os.environ.get("SHORTFORGE_WHISPER_MODEL"):
        s["model"] = m
    if b := os.environ.get("SHORTFORGE_WHISPER_BACKEND"):
        s["backend"] = b
    return s


def ensure_words(seg: Segment) -> Segment:
    """If a backend gave no word timings, spread words evenly across the segment."""
    if seg.words:
        return seg
    toks = seg.text.split()
    if not toks:
        return seg
    step = (seg.end - seg.start) / len(toks)
    seg.words = [Word(start=round(seg.start + i * step, 3), end=round(seg.start + (i + 1) * step, 3), text=t)
                 for i, t in enumerate(toks)]
    return seg


# ------------------------------------------------------------------------- backends
def _load_wav(path: Path):
    import wave

    import numpy as np
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise TranscriptionError(f"{path} must be 16 kHz mono s16 WAV")
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


_FW_MODELS: dict[tuple, object] = {}


def _faster_whisper(audio: Path, s: dict) -> Transcript:
    from faster_whisper import WhisperModel  # type: ignore
    model_name = s.get("model", "small")
    device = s.get("device", "auto")
    compute = s.get("compute_type", "auto")
    if compute == "auto":
        compute = "default"
    key = (model_name, device, compute)
    if key not in _FW_MODELS:  # cache across jobs in a batch — model load is the slow part
        _FW_MODELS[key] = WhisperModel(model_name, device=device, compute_type=compute)
    model = _FW_MODELS[key]
    # Pass decoded PCM instead of a path: avoids faster-whisper's PyAV decoder, which breaks
    # with some PyAV releases (e.g. av 19 + faster-whisper 1.2.1). ffmpeg already made a 16k mono WAV.
    segments, info = model.transcribe(_load_wav(audio), language=s.get("language"), word_timestamps=True,
                                      vad_filter=True, beam_size=5)
    segs = []
    for sg in segments:
        words = [Word(start=w.start, end=w.end, text=w.word.strip(), confidence=w.probability)
                 for w in (sg.words or []) if w.word.strip()]
        segs.append(Segment(start=sg.start, end=sg.end, text=sg.text.strip(), words=words))
    return Transcript(language=info.language, backend="faster_whisper", model=model_name, segments=segs)


def _openai_whisper(audio: Path, s: dict) -> Transcript:
    import whisper  # type: ignore
    model_name = s.get("model", "small")
    model = whisper.load_model(model_name)
    res = model.transcribe(str(audio), language=s.get("language"), word_timestamps=True)
    segs = []
    for sg in res.get("segments", []):
        words = [Word(start=w["start"], end=w["end"], text=w["word"].strip(), confidence=w.get("probability"))
                 for w in sg.get("words", []) if w["word"].strip()]
        segs.append(Segment(start=sg["start"], end=sg["end"], text=sg["text"].strip(), words=words))
    return Transcript(language=res.get("language"), backend="openai_whisper", model=model_name, segments=segs)


def _whisper_cpp(audio: Path, s: dict) -> Transcript:
    """VERIFY: flags match whisper.cpp >= 1.6 `whisper-cli`. -ml 1 -sow gives ~word-level segments."""
    binary = s.get("whisper_cpp_binary", "whisper-cli")
    model = s.get("whisper_cpp_model")
    if not shutil.which(binary) or not model:
        raise TranscriptionError("whisper_cpp backend needs whisper_cpp_binary on PATH and whisper_cpp_model set")
    out_base = audio.with_suffix("")
    cmd = [binary, "-m", model, "-f", str(audio), "-oj", "-ml", "1", "-sow", "-of", str(out_base)]
    if lang := s.get("language"):
        cmd += ["-l", lang]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise TranscriptionError(f"whisper.cpp failed: {proc.stderr[-500:]}")
    data = json.loads(Path(str(out_base) + ".json").read_text())
    words = []
    for item in data.get("transcription", []):
        t = item.get("text", "").strip()
        if t:
            off = item["offsets"]
            words.append(Word(start=off["from"] / 1000, end=off["to"] / 1000, text=t))
    return Transcript(language=s.get("language"), backend="whisper_cpp", model=Path(model).name,
                      segments=group_words(words))


def _openai_api(audio: Path, s: dict) -> Transcript:
    """Hosted Whisper. CREDENTIAL: OPENAI_API_KEY. Max upload 25 MB (16 kHz mono WAV ≈ 13 min)."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise TranscriptionError("openai_api backend requires OPENAI_API_KEY")
    import httpx  # type: ignore
    with open(audio, "rb") as fh:
        r = httpx.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {key}"},
            data={"model": s.get("api_model", "whisper-1"), "response_format": "verbose_json",
                  "timestamp_granularities[]": ["word", "segment"],
                  **({"language": s["language"]} if s.get("language") else {})},
            files={"file": (audio.name, fh, "audio/wav")}, timeout=600)
    r.raise_for_status()
    d = r.json()
    words = [Word(start=w["start"], end=w["end"], text=w["word"].strip()) for w in d.get("words", [])]
    if d.get("segments"):
        segs = []
        for sg in d["segments"]:
            sw = [w for w in words if w.start >= sg["start"] - 0.01 and w.end <= sg["end"] + 0.01]
            segs.append(Segment(start=sg["start"], end=sg["end"], text=sg["text"].strip(), words=sw))
    else:
        segs = group_words(words)
    return Transcript(language=d.get("language"), backend="openai_api", model="whisper-1", segments=segs)


# ------------------------------------------------------------------------ sidecars
_TS = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")


def _ts(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(s)
    h, mi, se, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + se + ms / 1000


def parse_srt(text: str) -> Transcript:
    segs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        tline = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if tline is None:
            continue
        a, b = lines[tline].split("-->")
        body = " ".join(lines[tline + 1:]).strip()
        body = re.sub(r"<[^>]+>", "", body)
        if body:
            segs.append(ensure_words(Segment(start=_ts(a), end=_ts(b), text=body)))
    return Transcript(backend="sidecar", model="srt (word timings estimated)", segments=segs)


def find_sidecar(job_dir: Path) -> Optional[Path]:
    for ext in ("json", "srt", "vtt"):
        p = job_dir / f"transcript.sidecar.{ext}"
        if p.exists():
            return p
    return None


def load_sidecar(p: Path) -> Transcript:
    if p.suffix == ".json":
        t = Transcript.model_validate_json(p.read_text())
        t.segments = [ensure_words(s) for s in t.segments]
        return t
    return parse_srt(p.read_text().replace("WEBVTT", ""))


def group_words(words: list[Word], max_gap: float = 0.8, max_len: float = 8.0) -> list[Segment]:
    """Group a flat word list into sentence-ish segments."""
    segs: list[Segment] = []
    cur: list[Word] = []
    for w in words:
        if cur and (w.start - cur[-1].end > max_gap or w.end - cur[0].start > max_len
                    or cur[-1].text.endswith((".", "?", "!"))):
            segs.append(Segment(start=cur[0].start, end=cur[-1].end, text=" ".join(x.text for x in cur), words=cur))
            cur = []
        cur.append(w)
    if cur:
        segs.append(Segment(start=cur[0].start, end=cur[-1].end, text=" ".join(x.text for x in cur), words=cur))
    return segs


# ---------------------------------------------------------------------------- entry
BACKENDS = {
    "faster_whisper": _faster_whisper,
    "openai_whisper": _openai_whisper,
    "whisper_cpp": _whisper_cpp,
    "openai_api": _openai_api,
}


def _auto_backend(s: dict) -> str:
    import importlib.util
    if importlib.util.find_spec("faster_whisper"):
        return "faster_whisper"
    if importlib.util.find_spec("whisper"):
        return "openai_whisper"
    if shutil.which(s.get("whisper_cpp_binary", "whisper-cli")) and s.get("whisper_cpp_model"):
        return "whisper_cpp"
    raise TranscriptionError(
        "No Whisper backend available. Install one: pip install 'shortforge[whisper]' "
        "(faster-whisper), or set transcription.backend to openai_api / skill / sidecar.")


def transcribe(audio: Path, job_dir: Path, has_audio: bool = True) -> tuple[Transcript, str]:
    """Returns (transcript, handled_by)."""
    s = _settings()
    backend = s.get("backend", "auto")
    side = find_sidecar(job_dir)
    if backend == "sidecar" or (backend == "auto" and side):
        if not side:
            raise TranscriptionError(f"backend=sidecar but no transcript.sidecar.* in {job_dir}")
        return load_sidecar(side), "sidecar"
    if not has_audio:
        return Transcript(backend="none", model="no audio stream"), "builtin"

    cfg = stage_config("transcribe")
    if backend == "skill" or cfg.mode == "command":
        try:
            out = run_skill_command(cfg, job_dir, {"audio_path": str(audio), "language": s.get("language"),
                                                    "model": s.get("model")})
            t = Transcript.model_validate(out)
            t.segments = [ensure_words(sg) for sg in t.segments]
            return t, f"skill:{cfg.skill}"
        except Exception as e:  # noqa: BLE001
            if cfg.fallback != "builtin":
                raise
            log.warning("whisper skill failed (%s); falling back to builtin", e)
            backend = "auto"

    if backend == "auto":
        backend = _auto_backend(s)
    if backend not in BACKENDS:
        raise TranscriptionError(f"Unknown transcription backend '{backend}'")
    t = BACKENDS[backend](audio, s)
    t.segments = [ensure_words(sg) for sg in t.segments if sg.text.strip()]
    return t, backend
