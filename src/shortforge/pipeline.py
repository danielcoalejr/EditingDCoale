"""Orchestrator: runs the stages for a job, resumably.

intake -> transcribe -> analyze -> plan -> render -> export

Each stage writes its contract model into the job dir. A stage whose output exists is
skipped unless `force` or it is at/after `from_stage`. So after hand-editing plan.json:
    shortforge run <job> --from render
"""
from __future__ import annotations

import logging
import threading
import traceback
from pathlib import Path
from typing import Callable, Optional

from . import ffmpeg
from .analyze import analyze
from .config import get_brand, get_format, get_platform, resolve_path
from .models import Analysis, EditPlan, GraphicOverlay, Job, StageName, StageStatus, Transcript, utcnow
from .planner import apply_format, build_plan
from .render import export_platform, render_master
from .skills.registry import run_skill_command, stage_config
from .storage import JobStore
from .transcribe import transcribe
from .trends import get_provider, select_signals

log = logging.getLogger(__name__)
ORDER = [s.value for s in StageName]
_whisper_lock = threading.Lock()  # one transcription at a time; model is big and CPU-bound

ProgressFn = Callable[[Job, str], None]


class StageFailed(RuntimeError):
    pass


def _should_run(job: Job, stage: str, output_exists: bool, force: bool, from_stage: Optional[str]) -> bool:
    if force:
        return True
    if from_stage and ORDER.index(stage) >= ORDER.index(from_stage):
        return True
    return not (output_exists and job.stages[stage].status == "done")


def _enrich(plan: EditPlan, store: JobStore, job: Job, transcript: Transcript) -> None:
    """Optional skill stages that add assets to a plan: Hyperframes, Motion Skills, Three.js."""
    jd = store.dir(job.id)
    for key in ("graphics", "motion_text"):
        cfg = stage_config(key)
        if cfg.mode != "command":
            continue
        try:
            out = run_skill_command(cfg, jd, {"plan": plan.model_dump(), "brand": job.brand,
                                              "transcript": transcript.model_dump(),
                                              "canvas": {"width": 1080, "height": 1920, "fps": 30}})
            for o in out.get("overlays", []):
                plan.graphic_overlays.append(GraphicOverlay.model_validate({"source_skill": cfg.skill, **o}))
            plan.rationale.append(f"{cfg.skill}: added {len(out.get('overlays', []))} overlays.")
        except Exception as e:  # noqa: BLE001 — enrichment is optional
            plan.rationale.append(f"{cfg.skill} failed, skipped: {e}")
            log.warning("%s enrichment failed: %s", cfg.skill, e)
    cfg = stage_config("bumpers_3d")
    if cfg.mode == "command" and not (plan.intro_clip or plan.outro_clip):
        cache = store.root / "brand_cache" / job.brand
        intro = cache / "intro.mp4"
        if not intro.exists():
            try:
                out = run_skill_command(cfg, cache, {"brand": job.brand, "out_dir": str(cache),
                                                     "canvas": {"width": 1080, "height": 1920, "fps": 30}})
                for k in ("intro_clip", "outro_clip"):
                    if out.get(k):
                        Path(out[k]).replace(cache / f"{k.split('_')[0]}.mp4")
            except Exception as e:  # noqa: BLE001
                plan.rationale.append(f"{cfg.skill} failed, no bumpers: {e}")
        if intro.exists():
            plan.intro_clip = str(intro)
        if (cache / "outro.mp4").exists():
            plan.outro_clip = str(cache / "outro.mp4")


def run_job(store: JobStore, job_id: str, force: bool = False, from_stage: Optional[str] = None,
            until: Optional[str] = None, on_progress: Optional[ProgressFn] = None) -> Job:
    job = store.load(job_id)
    if not job.source:
        raise StageFailed("job has no source (intake incomplete)")
    jd = store.dir(job.id)
    work = jd / "work"
    source = Path(job.source.path)
    brand = get_brand(job.brand)
    plats = [get_platform(p) for p in job.platforms]

    def stage(name: str, fn: Callable[[], Optional[str]], output: Path) -> None:
        if until and ORDER.index(name) > ORDER.index(until):
            return
        if not _should_run(job, name, output.exists(), force, from_stage):
            return
        job.stages[name] = StageStatus(status="running", started_at=utcnow())
        store.save(job)
        if on_progress:
            on_progress(job, name)
        try:
            handled = fn() or "builtin"
        except Exception as e:
            job.stages[name].status = "failed"
            job.stages[name].error = f"{type(e).__name__}: {e}"
            job.stages[name].finished_at = utcnow()
            store.save(job)
            (work / "error.log").parent.mkdir(parents=True, exist_ok=True)
            (work / "error.log").write_text(traceback.format_exc())
            raise StageFailed(f"[{job.id}] stage '{name}' failed: {e}") from e
        job.stages[name].status = "done"
        job.stages[name].finished_at = utcnow()
        job.stages[name].handled_by = handled
        store.save(job)
        # invalidate downstream: they must re-run against new upstream output
        for later in ORDER[ORDER.index(name) + 1:]:
            if job.stages[later].status == "done":
                job.stages[later].status = "pending"
        store.save(job)

    def do_transcribe() -> str:
        audio = ffmpeg.extract_audio(source, jd / "audio.wav") if job.source.media.has_audio else jd / "audio.wav"
        with _whisper_lock:
            t, by = transcribe(audio, jd, has_audio=job.source.media.has_audio)
        store.write_model(job.id, "transcript.json", t)
        return by

    def do_analyze() -> str:
        t = store.read_model(job.id, "transcript.json", Transcript)
        store.write_model(job.id, "analysis.json", analyze(source, job.source.media, t))
        return "builtin:ffmpeg"

    def do_plan() -> str:
        t = store.read_model(job.id, "transcript.json", Transcript)
        a = store.read_model(job.id, "analysis.json", Analysis)
        snap = get_provider().fetch(brand.id)
        store.write_model(job.id, "trends.json", snap)
        for w in snap.warnings:
            log.warning("trends: %s", w)
        fmt = get_format(job.format) if job.format else None
        b = brand
        if fmt and fmt.pacing:
            b = brand.model_copy(update={"pacing": brand.pacing.model_copy(update=fmt.pacing)})
        plan = build_plan(b, plats, job.source.media, t, a, select_signals(snap, b), jd, seed=job.id)
        plan.fps = ffmpeg.output_fps(job.source.media.fps)
        if fmt:
            import json as _json
            clips_p = jd / "clips.json"
            clips = _json.loads(clips_p.read_text()) if clips_p.exists() else None
            stats = ffmpeg.frame_stats(source)
            cap = min([b.pacing.max_duration] + [p.max_duration for p in plats])
            plan = apply_format(plan, fmt, b, job.source.media, t, stats, clips, cap)
        elif b.grade:
            plan.grade = b.grade
        _enrich(plan, store, job, t)
        store.write_model(job.id, "plan.json", plan)
        return "builtin"

    def do_render() -> str:
        plan = store.read_model(job.id, "plan.json", EditPlan)
        render_master(source, job.source.media, plan, work / "master.mp4", log_file=work / "ffmpeg.log")
        return "builtin:ffmpeg"

    def do_export() -> str:
        plan = store.read_model(job.id, "plan.json", EditPlan)
        t = store.read_model(job.id, "transcript.json", Transcript)
        job.exports = []
        for p in plats:
            job.exports.append(export_platform(work / "master.mp4", plan, t, brand, p, jd / "exports", work))
        return "builtin:ffmpeg"

    stage("transcribe", do_transcribe, jd / "transcript.json")
    stage("analyze", do_analyze, jd / "analysis.json")
    stage("plan", do_plan, jd / "plan.json")
    stage("render", do_render, work / "master.mp4")
    stage("export", do_export, jd / "exports" / f"{job.platforms[-1]}.mp4")
    store.save(job)
    return job


def asset_check(brand_id: str) -> list[str]:
    """Report brand asset paths that are configured but missing."""
    b = get_brand(brand_id)
    issues = []
    for label, p in (("intro_clip", b.assets.intro_clip), ("outro_clip", b.assets.outro_clip),
                     ("watermark", b.assets.watermark), ("music_dir", b.assets.music_dir)):
        if p and not (rp := resolve_path(p)).exists():
            issues.append(f"{brand_id}.assets.{label}: {rp} does not exist")
    return issues
