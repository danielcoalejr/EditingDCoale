"""Built-in comedic sound effects, synthesised with ffmpeg (no samples, no licensing).

    path = sfx.get("boing")      # -> assets/sfx/boing.wav (created on first use)

Names: pop, boing, slide_down, slide_up, splat, ding.
"""
from __future__ import annotations

from pathlib import Path

from . import ffmpeg
from .config import ROOT

SFX_DIR = ROOT / "assets" / "sfx"
PI2 = "2*PI"

# expression, duration (s). t is time; output is mono, 48 kHz.
_RECIPES: dict[str, tuple[str, float]] = {
    # cork-pop: fast downward chirp with a sharp decay
    "pop": (f"0.9*sin({PI2}*(900*t-3000*t*t))*exp(-38*t)", 0.12),
    # cartoon spring: 220 Hz with a wobbling pitch and a slow decay
    "boing": (f"0.8*sin({PI2}*(190*t+9*sin({PI2}*11*t)/({PI2}*11)*60))*exp(-4.5*t)", 0.75),
    # slide whistle down (the "wah-wah" fail) and up
    # (linear sweep 1700 -> 400 Hz over 0.8 s: phase = f0*t + (f1-f0)/(2*d)*t^2)
    "slide_down": (f"0.55*sin({PI2}*(1700*t-812.5*t*t))*(1-exp(-40*t))*exp(-1.2*t)", 0.8),
    "slide_up": (f"0.55*sin({PI2}*(400*t+812.5*t*t))*(1-exp(-40*t))*exp(-1.2*t)", 0.8),
    # wet splat: filtered noise burst
    "splat": ("0.9*(random(0)*2-1)*exp(-14*t)", 0.35),
    # bright ding
    "ding": (f"0.5*(sin({PI2}*1320*t)+0.5*sin({PI2}*2640*t))*exp(-5*t)", 0.9),
}
_POST = {"splat": "lowpass=f=1400,highpass=f=120"}


def names() -> list[str]:
    return sorted(_RECIPES)


def get(name: str) -> Path:
    if name not in _RECIPES:
        raise KeyError(f"unknown sfx '{name}'. Known: {', '.join(names())}")
    out = SFX_DIR / f"{name}.wav"
    if not out.exists():
        expr, dur = _RECIPES[name]
        out.parent.mkdir(parents=True, exist_ok=True)
        af = ["-af", _POST[name]] if name in _POST else []
        ffmpeg.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", f"aevalsrc='{expr}':s=48000:d={dur}", *af, "-ac", "2", str(out)])
    return out
