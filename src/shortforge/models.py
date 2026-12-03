"""Stage contracts.

Every pipeline stage reads and writes one of these models as JSON inside the job
directory. They are the input/output contract between stages and between this
code and any external Claude skill plugged into a stage (see skills/registry.py).
Times are always seconds as floats, relative to the *source* clip unless the
field name says otherwise.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- intake
class MediaInfo(BaseModel):
    """Output of intake probe (ffprobe)."""
    duration: float
    width: int
    height: int
    fps: float
    rotation: int = 0
    has_audio: bool = True
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    color_transfer: Optional[str] = None   # e.g. arib-std-b67 (HLG, iPhone HDR) or smpte2084 (PQ)

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in ("arib-std-b67", "smpte2084")

    @property
    def display_size(self) -> tuple[int, int]:
        if abs(self.rotation) % 180 == 90:
            return self.height, self.width
        return self.width, self.height

    @property
    def is_vertical(self) -> bool:
        w, h = self.display_size
        return h > w


class SourceAsset(BaseModel):
    """Contract: intake -> everything downstream."""
    path: str                      # path to the (copied) source inside the job dir
    original_name: str
    sha256: str
    origin: Literal["upload", "local", "url"] = "local"
    origin_url: Optional[str] = None
    media: MediaInfo


# --------------------------------------------------------------------- transcription
class Word(BaseModel):
    start: float
    end: float
    text: str
    confidence: Optional[float] = None


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Transcript(BaseModel):
    """Contract: transcription (Whisper) -> analysis / planner / captions."""
    language: Optional[str] = None
    backend: str
    model: Optional[str] = None
    segments: list[Segment] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments).strip()

    def all_words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]


# -------------------------------------------------------------------------- analysis
class Span(BaseModel):
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class Analysis(BaseModel):
    """Contract: analysis -> planner. Signal extraction, no editorial decisions."""
    silences: list[Span] = Field(default_factory=list)
    scene_changes: list[float] = Field(default_factory=list)
    speech_spans: list[Span] = Field(default_factory=list)
    mean_volume_db: Optional[float] = None


# ---------------------------------------------------------------------------- trends
class TrendSignal(BaseModel):
    """One current trend/format signal. Produced by a TrendProvider.

    Everything is optional so providers can supply whatever they actually know.
    The planner only applies fields that are present and only within brand guardrails.
    """
    id: str
    label: str = ""
    source: str = "manual"
    brands: list[str] = Field(default_factory=list)      # empty = applies to all
    topics: list[str] = Field(default_factory=list)       # keywords to boost in segment scoring
    hashtags: list[str] = Field(default_factory=list)
    hook_templates: list[str] = Field(default_factory=list)  # e.g. "Nobody talks about {topic}"
    target_duration: Optional[float] = None
    avg_shot_length: Optional[float] = None               # seconds, drives cut pacing
    caption_style: Optional[str] = None                   # name of a caption style
    weight: float = 1.0
    observed_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    notes: str = ""

    def is_live(self, now: Optional[datetime] = None) -> bool:
        now = now or utcnow()
        return self.expires_at is None or self.expires_at > now


class TrendSnapshot(BaseModel):
    provider: str
    fetched_at: datetime = Field(default_factory=utcnow)
    signals: list[TrendSignal] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- planning
class Cut(BaseModel):
    """A kept span of the source, in output order."""
    start: float
    end: float
    role: Literal["flash", "hook", "body", "payoff"] = "body"   # flash = rapid-fire intro montage shot
    zoom: float = 1.0      # punch-in factor; alternating zooms create visual change on talking heads
    focus_x: float = 0.5   # where the zoomed crop sits (0 = left edge, 1 = right): keeps the subject centred
    focus_y: float = 0.5
    gain_db: float = 0.0   # per-shot audio level, e.g. talking at 0 dB, b-roll at -14 dB under a voiceover
    speed: float = 1.0     # per-shot playback speed (1.3 = a quick speed-ramp through a slow rep)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def out_duration(self) -> float:
        """Seconds this shot occupies on the output timeline (before the plan-wide speed)."""
        return self.duration / max(self.speed, 0.01)


class SfxCue(BaseModel):
    """A sound effect placed on the OUTPUT timeline (e.g. a pop on a blooper)."""
    path: str
    at: float
    gain_db: float = 0.0


class TextOverlay(BaseModel):
    """On-screen text, timed on the OUTPUT timeline."""
    text: str
    start: float
    end: float
    kind: Literal["hook", "label", "cta", "stats"] = "hook"
    # hook/cta: big boxed text in the hook slot. label: small chip (e.g. a stat line) under it.
    # stats: centred end card; separate lines with "\n" (e.g. "3.00 MI\n9:00 /MI\n112 FT").


class GraphicOverlay(BaseModel):
    """A pre-rendered graphic (PNG / alpha video) from Hyperframes, Motion Skills, etc.
    Timed on the OUTPUT timeline. Position is in 1080x1920 canvas pixels (top-left)."""
    path: str
    start: float
    end: float
    x: int = 0
    y: int = 0
    source_skill: Optional[str] = None


class EditPlan(BaseModel):
    """Contract: planner -> renderer. Fully describes the edit; the renderer makes no
    editorial decisions. Hand-editing plan.json and re-running `render` is supported."""
    brand: str
    cuts: list[Cut]
    speed: float = 1.0
    reframe: Literal["center_crop", "blur_pad", "fit"] = "blur_pad"
    crop_x_bias: float = 0.5           # 0 = left edge, 1 = right edge, for center_crop
    caption_style: str = "word_pop"
    captions_enabled: bool = True
    text_overlays: list[TextOverlay] = Field(default_factory=list)
    graphic_overlays: list[GraphicOverlay] = Field(default_factory=list)
    intro_clip: Optional[str] = None
    outro_clip: Optional[str] = None
    music_bed: Optional[str] = None
    music_volume_db: float = -18.0
    grade: Optional[str] = None          # ffmpeg filter chain applied to the 9:16 master (colour look)
    flash_audio: Literal["mute", "source"] = "mute"   # sound under flash-intro shots
    source_audio_db: float = 0.0         # level of the clips' own sound (e.g. -14 = low bed under a voiceover)
    fade_out: float = 0.0                # seconds of fade to black + silence at the very end
    sfx: list[SfxCue] = Field(default_factory=list)   # sound effects mixed over the edit
    fps: Optional[int] = None            # output frame rate; None = 30. Follows the source (24 stays 24)
    format: Optional[str] = None         # format preset used (config/formats/<id>.yaml)
    title: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    applied_trends: list[str] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)  # human-readable decisions log

    @property
    def output_duration(self) -> float:
        return sum(c.out_duration for c in self.cuts) / max(self.speed, 0.01)


# ---------------------------------------------------------------------------- export
class ExportResult(BaseModel):
    platform: str
    path: str
    metadata_path: str
    duration: float
    width: int
    height: int
    size_bytes: int
    warnings: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------- job
class StageName(str, Enum):
    intake = "intake"
    transcribe = "transcribe"
    analyze = "analyze"
    plan = "plan"
    render = "render"
    export = "export"


class StageStatus(BaseModel):
    status: Literal["pending", "running", "done", "failed", "skipped"] = "pending"
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error: Optional[str] = None
    handled_by: Optional[str] = None   # which skill/adapter produced this stage's output


class Job(BaseModel):
    id: str
    brand: str
    platforms: list[str]
    created_at: datetime = Field(default_factory=utcnow)
    source: Optional[SourceAsset] = None
    stages: dict[str, StageStatus] = Field(
        default_factory=lambda: {s.value: StageStatus() for s in StageName}
    )
    exports: list[ExportResult] = Field(default_factory=list)
    notes: str = ""
    format: Optional[str] = None   # e.g. "lift" / "run" (config/formats/)

    @property
    def status(self) -> str:
        states = [s.status for s in self.stages.values()]
        if "failed" in states:
            return "failed"
        if "running" in states:
            return "running"
        if all(s in ("done", "skipped") for s in states):
            return "done"
        return "pending"
