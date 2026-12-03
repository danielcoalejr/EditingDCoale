"""Brand presets, platform specs and runtime settings (loaded from config/*.yaml)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("SHORTFORGE_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = Path(os.environ.get("SHORTFORGE_CONFIG", ROOT / "config"))


def data_dir() -> Path:
    """Resolved at call time so `--data` / SHORTFORGE_DATA set after import still apply."""
    return Path(os.environ.get("SHORTFORGE_DATA", ROOT / "data"))


# ----------------------------------------------------------------------------- brand
class PacingPreset(BaseModel):
    target_duration: float = 35.0       # seconds of finished output we aim for
    min_duration: float = 12.0
    max_duration: float = 59.0
    max_pause: float = 0.45             # silences longer than this are cut out
    cut_padding: float = 0.08           # breathing room kept around speech
    avg_shot_length: float = 3.0        # target seconds between visual changes
    shot_length_range: tuple[float, float] = (1.5, 6.0)  # guardrail for trend overrides
    speed: float = 1.0                  # global playback speed (1.0-1.15 sensible)


class HookPreset(BaseModel):
    enabled: bool = True
    cold_open: bool = True              # move strongest line to the front
    max_hook_seconds: float = 4.0
    overlay_seconds: float = 2.5        # how long hook text stays on screen
    keywords: list[str] = Field(default_factory=list)  # phrases that signal a strong hook
    templates: list[str] = Field(default_factory=list)  # fallback hook text e.g. "{topic} in 30s"


class CaptionPreset(BaseModel):
    style: str = "word_pop"             # word_pop | karaoke | phrase | minimal
    font: str = "Inter"
    font_size: int = 82
    bold: bool = True
    uppercase: bool = True
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFD400"
    outline_color: str = "#000000"
    outline: float = 5.0
    shadow: float = 2.0
    words_per_chunk: int = 3
    position: float = 0.68              # vertical centre of captions as fraction of height


class OverlayTextPreset(BaseModel):
    font: str = "Inter"
    font_size: int = 92
    color: str = "#FFFFFF"
    box_color: str = "#000000"
    box_opacity: float = 0.65
    uppercase: bool = True
    position: float = 0.16              # fraction of height


class AssetPreset(BaseModel):
    intro_clip: Optional[str] = None    # e.g. 3D stinger from the Three.js skill
    outro_clip: Optional[str] = None
    watermark: Optional[str] = None     # PNG with alpha
    watermark_position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "top_right"
    music_dir: Optional[str] = None     # optional royalty-free beds; one is chosen per job
    music_volume_db: float = -20.0


class TrendPolicy(BaseModel):
    enabled: bool = True
    allow_caption_style_override: bool = False
    allow_duration_override: bool = True
    allowed_caption_styles: list[str] = Field(default_factory=list)  # empty = any
    min_weight: float = 0.0
    max_signals: int = 3


class BrandPreset(BaseModel):
    id: str
    display_name: str
    description: str = ""
    topics: list[str] = Field(default_factory=list)
    default_platforms: list[str] = Field(default_factory=lambda: ["tiktok", "youtube_shorts", "instagram_reels"])
    reframe: Literal["center_crop", "blur_pad", "fit"] = "blur_pad"
    pacing: PacingPreset = Field(default_factory=PacingPreset)
    hook: HookPreset = Field(default_factory=HookPreset)
    captions: CaptionPreset = Field(default_factory=CaptionPreset)
    overlay_text: OverlayTextPreset = Field(default_factory=OverlayTextPreset)
    assets: AssetPreset = Field(default_factory=AssetPreset)
    trend_policy: TrendPolicy = Field(default_factory=TrendPolicy)
    hashtags: list[str] = Field(default_factory=list)
    cta: str = ""
    title_template: str = "{hook}"
    grade: Optional[str] = None         # ffmpeg colour-grade chain for this brand's look


# ---------------------------------------------------------------------------- format
class FlashIntro(BaseModel):
    count: int = 30
    shot_seconds: float = 0.1     # 0.1 s = 3 frames at 30 fps
    mute: bool = True             # silence under the flashes (music/voiceover goes on top later)
    min_brightness: float = 28.0  # skip near-black frames (mean luma 0-255)
    max_brightness: float = 235.0


class OutroPreset(BaseModel):
    text: str = ""                # white end text, e.g. your handle; "" = none
    seconds: float = 2.0
    fade_out: float = 0.6


class FormatPreset(BaseModel):
    """A repeatable video recipe (Lift, Run, ...) layered on top of a brand preset."""
    id: str
    display_name: str = ""
    flash_intro: Optional[FlashIntro] = None
    hook_text: Optional[str] = None       # fixed opener title, e.g. "Day in the life"
    captions: bool = True                 # False for voiceover-first edits (captions added after VO)
    caption_style: Optional[str] = None
    source_audio_db: float = 0.0
    grade: Optional[str] = None           # overrides the brand look
    pacing: dict = Field(default_factory=dict)   # overrides for brand.pacing fields
    keep_broll: bool = True               # keep non-speech footage (b-roll) in the body
    broll_shot_seconds: float = 1.6
    outro: Optional[OutroPreset] = None


# -------------------------------------------------------------------------- platform
class SafeZone(BaseModel):
    """Pixels on a 1080x1920 canvas covered by platform UI. Keep text out of these."""
    top: int = 160
    bottom: int = 380
    left: int = 60
    right: int = 140


class PlatformSpec(BaseModel):
    id: str
    display_name: str
    width: int = 1080
    height: int = 1920
    fps: int = 30
    max_duration: float = 60.0
    video_bitrate: str = "8M"
    max_bitrate: str = "12M"
    audio_bitrate: str = "192k"
    loudness_lufs: float = -14.0
    burn_captions: bool = True
    safe_zone: SafeZone = Field(default_factory=SafeZone)
    caption_char_limit: int = 2200
    hashtag_limit: int = 5


# ---------------------------------------------------------------------------- loader
def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=None)
def load_brands(config_dir: Path = CONFIG_DIR) -> dict[str, BrandPreset]:
    brands: dict[str, BrandPreset] = {}
    for p in sorted((config_dir / "brands").glob("*.y*ml")):
        data = _load_yaml(p)
        data.setdefault("id", p.stem)
        b = BrandPreset.model_validate(data)
        brands[b.id] = b
    return brands


@lru_cache(maxsize=None)
def load_platforms(config_dir: Path = CONFIG_DIR) -> dict[str, PlatformSpec]:
    data = _load_yaml(config_dir / "platforms.yaml")
    return {k: PlatformSpec.model_validate({"id": k, **v}) for k, v in data.get("platforms", {}).items()}


@lru_cache(maxsize=None)
def load_settings(config_dir: Path = CONFIG_DIR) -> dict:
    p = config_dir / "settings.yaml"
    return _load_yaml(p) if p.exists() else {}


@lru_cache(maxsize=None)
def load_formats(config_dir: Path = CONFIG_DIR) -> dict[str, FormatPreset]:
    out: dict[str, FormatPreset] = {}
    for p in sorted((config_dir / "formats").glob("*.y*ml")):
        data = _load_yaml(p)
        data.setdefault("id", p.stem)
        f = FormatPreset.model_validate(data)
        out[f.id] = f
    return out


def get_format(format_id: str) -> FormatPreset:
    fm = load_formats()
    if format_id not in fm:
        raise KeyError(f"Unknown format '{format_id}'. Known: {', '.join(fm) or 'none'}")
    return fm[format_id]


def get_brand(brand_id: str) -> BrandPreset:
    brands = load_brands()
    if brand_id not in brands:
        raise KeyError(f"Unknown brand '{brand_id}'. Known: {', '.join(brands) or 'none'}")
    return brands[brand_id]


def get_platform(platform_id: str) -> PlatformSpec:
    plats = load_platforms()
    if platform_id not in plats:
        raise KeyError(f"Unknown platform '{platform_id}'. Known: {', '.join(plats)}")
    return plats[platform_id]


def resolve_path(p: Optional[str]) -> Optional[Path]:
    """Resolve config-relative asset paths (relative to repo root)."""
    if not p:
        return None
    path = Path(os.path.expandvars(os.path.expanduser(p)))
    return path if path.is_absolute() else ROOT / path


def clear_caches() -> None:
    load_brands.cache_clear()
    load_platforms.cache_clear()
    load_settings.cache_clear()
    load_formats.cache_clear()
