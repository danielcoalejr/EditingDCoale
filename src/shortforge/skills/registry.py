"""Stage -> Claude skill mapping and the external-skill adapter.

Each pipeline stage names the skill that owns it (config/settings.yaml `skills:`).
A stage runs in one of three modes:

  builtin   this repo's implementation runs (default; works with only ffmpeg+whisper)
  command   delegate to an external CLI (your skill's entrypoint) via a JSON contract
  disabled  stage is skipped (optional enrichment stages)

JSON contract for `command` mode
--------------------------------
The command template may use {input} {output} {job_dir} {source}. ShortForge writes the
stage's input model to {input} (JSON) and expects the stage's output model at {output}.
Exit code != 0 or missing/invalid {output} => the stage fails (or falls back to builtin
when `fallback: builtin` is set). Contracts per stage are in STAGE_CONTRACTS below and
documented in docs/SKILLS.md.

NONE of the ten skills' real interfaces have been verified from this repo — they were not
installed in the build environment. `verified: false` is reported for every skill until you
set `verified: true` in settings.yaml after checking the skill's actual CLI/IO.
"""
from __future__ import annotations

import json
import logging
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import load_settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillInfo:
    key: str
    skill: str
    role: str
    input_contract: str
    output_contract: str
    needs_credentials: str = ""
    verify_notes: str = ""


# The canonical mapping. One skill per stage; none are interchangeable.
STAGE_CONTRACTS: dict[str, SkillInfo] = {
    "intake_url": SkillInfo(
        "intake_url", "yt-dlp", "Pull source clips from URLs (your own uploads, long-form VODs, licensed footage).",
        "{url, out_dir}", "{path} — downloaded media file",
        needs_credentials="Cookies file only for private/age-gated sources (YTDLP_COOKIES).",
        verify_notes="Builtin uses the yt-dlp Python package/CLI directly. Only download content you own or have rights to."),
    "transcribe": SkillInfo(
        "transcribe", "whisper", "Speech-to-text with word timestamps.",
        "{audio_path, language, model}", "Transcript (models.Transcript)",
        needs_credentials="None for local models. OPENAI_API_KEY only if backend=openai_api.",
        verify_notes="Builtin supports faster-whisper / openai-whisper / whisper.cpp. Check your skill's output has word-level timestamps."),
    "rough_cut": SkillInfo(
        "rough_cut", "ghost-editor", "Dead-air / filler / retake removal -> keep-spans.",
        "{transcript, analysis, pacing}", "{keep: [Span]}",
        verify_notes="ASSUMED role from the name. Confirm Ghost Editor does silence/filler removal and how it reports spans."),
    "highlight": SkillInfo(
        "highlight", "claude-shorts", "Pick the best short-form moment(s) + hook line from a longer clip.",
        "{transcript, brand, trends, target_duration}", "{segments: [{start,end,score,hook_text}]}",
        needs_credentials="Likely ANTHROPIC_API_KEY if it calls Claude directly.",
        verify_notes="Builtin is a deterministic keyword/structure scorer. Confirm Claude Shorts' segment output format."),
    "format_clone": SkillInfo(
        "format_clone", "motion-clone", "Reverse-engineer a reference viral video into a reusable format template (pacing, text timing, zooms).",
        "{reference_path}", "TrendSignal (models.TrendSignal)",
        verify_notes="Feeds the trend layer. Confirm what Motion Clone actually outputs (template JSON? code?)."),
    "graphics": SkillInfo(
        "graphics", "hyperframes", "HTML-composed graphics (lower thirds, stat cards, title cards) rendered to alpha video/PNG.",
        "{plan, brand, canvas: 1080x1920}", "{overlays: [GraphicOverlay]}",
        verify_notes="Confirm Hyperframes render command and whether it emits alpha (ProRes 4444 / WebM VP9) or flat MP4."),
    "motion_text": SkillInfo(
        "motion_text", "motion-skills", "Animated kinetic text / caption treatments beyond ASS styling.",
        "{plan, transcript, brand}", "{overlays: [GraphicOverlay]}",
        verify_notes="Builtin animated captions are ASS-based. Confirm Motion Skills' renderer and output format."),
    "bumpers_3d": SkillInfo(
        "bumpers_3d", "threejs-skills", "3D logo stingers / intros / outros, rendered once per brand and reused.",
        "{brand}", "{intro_clip?, outro_clip?}",
        verify_notes="Three.js renders in a browser; needs a headless capture step (e.g. Playwright/puppeteer + ffmpeg). Output is cached per brand."),
    "render": SkillInfo(
        "render", "ffmpeg", "Cut, reframe 9:16, burn captions/overlays, mix audio, encode.",
        "EditPlan", "cut master + per-platform MP4s",
        verify_notes="Builtin calls the ffmpeg binary directly; the FFmpeg skill is what Claude uses for ad-hoc fixes."),
    "packaging": SkillInfo(
        "packaging", "austin-video-skills", "Titles, post captions, hashtags, cover-frame pick, final QA checklist.",
        "{plan, transcript, brand, platform}", "{title, description, hashtags}",
        verify_notes="LEAST CERTAIN mapping — I could not determine this skill's scope. Reassign in settings.yaml if it does something else."),
}


@dataclass
class StageConfig:
    key: str
    skill: str
    mode: str = "builtin"
    command: Optional[str] = None
    fallback: Optional[str] = "builtin"
    verified: bool = False
    timeout: float = 1800


def stage_config(key: str) -> StageConfig:
    raw = (load_settings().get("skills") or {}).get(key) or {}
    default_skill = STAGE_CONTRACTS[key].skill if key in STAGE_CONTRACTS else key
    return StageConfig(
        key=key,
        skill=raw.get("skill", default_skill),
        mode=raw.get("mode", "builtin"),
        command=raw.get("command"),
        fallback=raw.get("fallback", "builtin"),
        verified=bool(raw.get("verified", False)),
        timeout=float(raw.get("timeout", 1800)),
    )


class SkillCommandError(RuntimeError):
    pass


def run_skill_command(cfg: StageConfig, job_dir: Path, payload: dict, source: Optional[Path] = None) -> dict:
    """Invoke an external skill CLI using the JSON file contract. Returns parsed output JSON."""
    if not cfg.command:
        raise SkillCommandError(f"Stage '{cfg.key}' is mode=command but has no `command`.")
    if not cfg.verified:
        log.warning("Stage '%s' delegates to skill '%s' which is marked verified=false.", cfg.key, cfg.skill)
    skill_dir = job_dir / "work" / "skills" / cfg.key
    skill_dir.mkdir(parents=True, exist_ok=True)
    inp, out = skill_dir / "input.json", skill_dir / "output.json"
    inp.write_text(json.dumps(payload, indent=2, default=str))
    out.unlink(missing_ok=True)
    cmd = cfg.command.format(input=shlex.quote(str(inp)), output=shlex.quote(str(out)),
                             job_dir=shlex.quote(str(job_dir)), source=shlex.quote(str(source or "")))
    log.info("stage %s -> skill %s: %s", cfg.key, cfg.skill, cmd)
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=cfg.timeout)
    (skill_dir / "stdout.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        raise SkillCommandError(f"skill '{cfg.skill}' exited {proc.returncode}: {proc.stderr[-800:]}")
    if not out.exists():
        raise SkillCommandError(f"skill '{cfg.skill}' did not write {out}")
    return json.loads(out.read_text())


def describe() -> list[dict]:
    rows = []
    for key, info in STAGE_CONTRACTS.items():
        cfg = stage_config(key)
        rows.append({
            "stage": key, "skill": cfg.skill, "mode": cfg.mode, "verified": cfg.verified,
            "role": info.role, "credentials": info.needs_credentials or "-", "verify": info.verify_notes,
        })
    return rows
