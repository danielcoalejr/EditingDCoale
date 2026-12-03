"""Stage 4 — trend-aware edit planning. Produces an EditPlan; renders nothing.

Sub-steps, each owned by a skill (builtin implementations below):
  effective_params  brand preset + live trend signals, clamped to brand guardrails
  highlight         (Claude Shorts)   choose the best window of a long clip
  hook              (Claude Shorts)   strongest opening line; cold-open it
  rough_cut         (Ghost Editor)    remove dead air / fillers inside the window
  pacing                              split long takes into punch-in shots at avg_shot_length
  packaging         (Austin skills)   title, description, hashtags
The builtins are deterministic heuristics so output is reproducible and explainable;
every decision is appended to plan.rationale.
"""
from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .config import BrandPreset, PlatformSpec, resolve_path
from .models import (Analysis, Cut, EditPlan, MediaInfo, Segment, Span, TextOverlay, TrendSignal,
                     Transcript, Word)
from .skills.registry import run_skill_command, stage_config

log = logging.getLogger(__name__)

FILLERS = {"um", "uh", "erm", "uhm", "hmm", "mm", "ah"}
STRONG = {"never", "always", "best", "worst", "biggest", "nobody", "everyone", "stop", "secret",
          "truth", "mistake", "insane", "crazy", "wrong", "actually", "exactly", "only"}


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", t.lower()).strip()


# ----------------------------------------------------------------- effective params
@dataclass
class Params:
    target_duration: float
    max_duration: float
    min_duration: float
    avg_shot_length: float
    caption_style: str
    topics: list[str]
    trend_topics: list[str]
    hook_templates: list[str]
    hashtags: list[str]
    applied: list[str] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)


def effective_params(brand: BrandPreset, platforms: list[PlatformSpec], signals: list[TrendSignal]) -> Params:
    pol, pace = brand.trend_policy, brand.pacing
    plat_cap = min((p.max_duration for p in platforms), default=pace.max_duration)
    max_d = min(pace.max_duration, plat_cap)
    p = Params(target_duration=min(pace.target_duration, max_d), max_duration=max_d, min_duration=pace.min_duration,
               avg_shot_length=pace.avg_shot_length, caption_style=brand.captions.style,
               topics=list(brand.topics), trend_topics=[], hook_templates=list(brand.hook.templates),
               hashtags=list(brand.hashtags))
    p.rationale.append(f"Brand '{brand.id}': target {p.target_duration:.0f}s, shot {p.avg_shot_length}s, "
                       f"captions '{p.caption_style}', cap {max_d:.0f}s (brand/platform minimum).")
    if not signals:
        p.rationale.append("No live trend signals applied.")
        return p

    tot = sum(s.weight for s in signals) or 1.0
    shot_sigs = [s for s in signals if s.avg_shot_length]
    if shot_sigs:
        w = sum(s.weight for s in shot_sigs)
        trend_shot = sum(s.avg_shot_length * s.weight for s in shot_sigs) / w
        blend = min(1.0, w / tot) * 0.6            # trends move pacing at most 60% of the way
        lo, hi = pace.shot_length_range
        new = round(min(hi, max(lo, p.avg_shot_length * (1 - blend) + trend_shot * blend)), 2)
        p.rationale.append(f"Trend pacing: shot length {p.avg_shot_length}s -> {new}s (trend {trend_shot:.2f}s, clamp {lo}-{hi}).")
        p.avg_shot_length = new
    dur_sigs = [s for s in signals if s.target_duration]
    if dur_sigs and pol.allow_duration_override:
        w = sum(s.weight for s in dur_sigs)
        trend_d = sum(s.target_duration * s.weight for s in dur_sigs) / w
        new = round(min(max_d, max(pace.min_duration, (p.target_duration + trend_d) / 2)), 1)
        p.rationale.append(f"Trend duration: target {p.target_duration:.0f}s -> {new:.0f}s (trend {trend_d:.0f}s).")
        p.target_duration = new
    if pol.allow_caption_style_override:
        for s in signals:
            if s.caption_style and (not pol.allowed_caption_styles or s.caption_style in pol.allowed_caption_styles):
                p.rationale.append(f"Trend '{s.id}': caption style '{p.caption_style}' -> '{s.caption_style}'.")
                p.caption_style = s.caption_style
                break
    for s in signals:
        p.trend_topics += [t for t in s.topics if t not in p.trend_topics]
        p.hook_templates = s.hook_templates + p.hook_templates
        p.hashtags += [h for h in s.hashtags if h not in p.hashtags]
        p.applied.append(s.id)
    return p


# --------------------------------------------------------------------------- scoring
def score_segment(seg: Segment, brand: BrandPreset, params: Params) -> float:
    text = " " + _norm(seg.text) + " "
    words = text.split()
    if not words:
        return 0.0
    s = 0.0
    s += sum(1.5 for t in params.topics if f" {t.lower()} " in text)
    s += sum(2.5 for t in params.trend_topics if f" {t.lower()} " in text)
    s += sum(2.0 for k in brand.hook.keywords if f" {k.lower()} " in text)
    s += sum(0.8 for w in words if w in STRONG)
    s += 1.0 if "?" in seg.text else 0.0
    s += 0.8 if re.search(r"\d", seg.text) else 0.0
    s += 0.6 if re.search(r"\byou(r|'re)?\b", text) else 0.0
    dur = seg.end - seg.start
    s -= 0.5 * sum(1 for w in words if w in FILLERS)
    if dur < 1.0 or len(words) < 3:
        s -= 1.0
    conf = [w.confidence for w in seg.words if w.confidence is not None]
    if conf:
        s *= 0.6 + 0.4 * (sum(conf) / len(conf))
    return round(s, 3)


# ------------------------------------------------------------------------- highlight
def pick_window(segs: list[Segment], scores: list[float], target: float, max_d: float) -> tuple[int, int, str]:
    """Best contiguous run of segments whose speech length is near target. Returns [i, j)."""
    if not segs:
        return 0, 0, "no speech"
    speech_total = sum(s.end - s.start for s in segs)
    if speech_total <= max_d:
        return 0, len(segs), f"whole clip fits ({speech_total:.1f}s of speech)"
    best, best_ij = -1e9, (0, 1)
    for i in range(len(segs)):
        length, sc = 0.0, 0.0
        for j in range(i, len(segs)):
            length += segs[j].end - segs[j].start
            sc += scores[j]
            if length > max_d:
                break
            if length >= target * 0.6:
                closeness = 1.0 - min(1.0, abs(length - target) / target)
                val = sc + 3.0 * closeness + 1.5 * scores[i]   # reward strong opening segment
                if val > best:
                    best, best_ij = val, (i, j + 1)
    i, j = best_ij
    return i, j, f"window segments {i}-{j - 1} ({segs[i].start:.1f}s-{segs[j - 1].end:.1f}s), score {best:.1f}"


def _highlight_via_skill(transcript: Transcript, brand: BrandPreset, params: Params, job_dir: Path) -> Optional[list[Span]]:
    cfg = stage_config("highlight")
    if cfg.mode != "command":
        return None
    try:
        out = run_skill_command(cfg, job_dir, {"transcript": transcript.model_dump(), "brand": brand.id,
                                                "topics": params.topics + params.trend_topics,
                                                "target_duration": params.target_duration})
        segs = sorted(out.get("segments", []), key=lambda s: s.get("score", 0), reverse=True)
        return [Span(start=s["start"], end=s["end"]) for s in segs[:1]] or None
    except Exception as e:  # noqa: BLE001
        if cfg.fallback != "builtin":
            raise
        log.warning("highlight skill failed (%s); using builtin", e)
        return None


# ------------------------------------------------------------------------- rough cut
def keep_spans(words: list[Word], max_pause: float, pad: float, clip_end: float) -> list[Span]:
    spoken = [w for w in words if _norm(w.text) not in FILLERS]
    spans: list[Span] = []
    for w in spoken:
        s, e = max(0.0, w.start - pad), min(clip_end, w.end + pad)
        if spans and s - spans[-1].end <= max_pause:
            spans[-1].end = max(spans[-1].end, e)
        else:
            spans.append(Span(start=s, end=e))
    # merge overlaps created by padding
    merged: list[Span] = []
    for sp in spans:
        if merged and sp.start <= merged[-1].end:
            merged[-1].end = max(merged[-1].end, sp.end)
        else:
            merged.append(sp)
    return [m for m in merged if m.duration >= 0.12]


def _floor_db(env: list[float]) -> float:
    vals = sorted(env)
    return vals[len(vals) // 5] if vals else -60.0  # 20th percentile ~ room tone


def snap_to_silence(span: Span, env: list[float], hop: float = 0.01, bounds: Optional[Span] = None,
                    words: Optional[list[Word]] = None, lead_max: float = 0.45, tail: float = 0.3,
                    tail_max: float = 0.8) -> tuple[Span, list[str]]:
    """Move a speech span's edges into real silence so no word is clipped.

    ASR word times are approximate (ends are often early, quiet onsets late). Start: the quietest
    10 ms within `lead_max` before the first word (latest one on ties, so little dead air). End: walk
    forward from the last word until the level falls to room tone + 6 dB (the word's real tail), then
    add `tail` seconds of breathing room. Never crosses `bounds` (the clip) or the next/previous
    word outside the span. Returns the new span and warnings (e.g. a clip that starts mid-word)."""
    warn: list[str] = []
    b = bounds or Span(start=0.0, end=len(env) * hop)
    idx = lambda t: max(0, min(len(env) - 1, int(round(t / hop))))  # noqa: E731
    local = env[idx(b.start):idx(b.end) + 1] or env
    thr = _floor_db(local) + 6.0
    inside = [w for w in (words or []) if span.start <= w.start < span.end]
    first = inside[0].start if inside else span.start
    last = inside[-1].end if inside else span.end
    prev_end = max([w.end for w in (words or []) if w.end <= first and w.end > b.start] or [b.start])
    next_start = min([w.start for w in (words or []) if w.start >= last and w.start < b.end] or [b.end])

    # the previous (excluded) word's real tail can outlast its ASR end time — don't start inside it
    pt = prev_end
    if prev_end > b.start:
        while pt < first - 0.02 and max(env[idx(pt + k * hop)] for k in range(3)) > thr:
            pt += hop
    lo, hi = max(b.start, pt + 0.02, first - lead_max), max(b.start, first - 0.02)
    if hi - lo < hop and prev_end > b.start:
        start = hi                     # words run together: start as late as possible
        warn.append(f"no silence before '{inside[0].text if inside else ''}' at {first:.2f}s; starting tight")
    elif hi - lo < hop:
        start = b.start
        if first - b.start < 0.06 and env[idx(b.start)] > thr:
            warn.append(f"speech already under way at {b.start:.2f}s (clip starts mid-word)")
    else:
        cands = [(env[idx(lo + k * hop)], -(lo + k * hop)) for k in range(int((hi - lo) / hop) + 1)]
        start = -min(cands)[1]

    hard = b.end if next_start >= b.end else next_start - 0.04   # never into the next word
    t = last
    while t < min(hard, last + tail_max) and max(env[idx(t + k * hop)] for k in range(3)) > thr:
        t += hop
    end = max(last, min(t + tail, hard))
    if t >= b.end - 2 * hop:
        warn.append(f"clip ends during speech at {b.end:.2f}s")
    return Span(start=round(start, 3), end=round(end, 3)), warn


def _rough_cut_via_skill(transcript: Transcript, analysis: Analysis, brand: BrandPreset, job_dir: Path,
                         window: Span) -> Optional[list[Span]]:
    cfg = stage_config("rough_cut")
    if cfg.mode != "command":
        return None
    try:
        out = run_skill_command(cfg, job_dir, {"transcript": transcript.model_dump(), "analysis": analysis.model_dump(),
                                                "window": window.model_dump(), "pacing": brand.pacing.model_dump()})
        return [Span.model_validate(s) for s in out["keep"]]
    except Exception as e:  # noqa: BLE001
        if cfg.fallback != "builtin":
            raise
        log.warning("rough_cut skill failed (%s); using builtin", e)
        return None


# ---------------------------------------------------------------------------- pacing
def split_for_pacing(spans: list[Span], words: list[Word], shot: float, zoom_amount: float = 1.12) -> list[Cut]:
    """Split long continuous spans at word gaps near every `shot` seconds; alternate zoom
    so each split is a visible change (jump-cut punch-in)."""
    cuts: list[Cut] = []
    z = 0
    for sp in spans:
        bounds = [sp.start]
        gaps = [(words[k].end + words[k + 1].start) / 2 for k in range(len(words) - 1)
                if sp.start < words[k].end and words[k + 1].start < sp.end]
        t = sp.start
        while sp.end - t > shot * 1.5:
            target = t + shot
            cand = [g for g in gaps if t + shot * 0.6 < g < min(sp.end - shot * 0.4, t + shot * 1.6)]
            nxt = min(cand, key=lambda g: abs(g - target)) if cand else target
            bounds.append(nxt)
            t = nxt
        bounds.append(sp.end)
        for a, b in zip(bounds, bounds[1:]):
            cuts.append(Cut(start=round(a, 3), end=round(b, 3), zoom=zoom_amount if z % 2 else 1.0))
            z += 1
    return cuts


def _shorten(text: str, n: int = 7) -> str:
    words = text.strip().rstrip(".,").split()
    return " ".join(words[:n]) + ("…" if len(words) > n else "")


def _music_bed(brand: BrandPreset, seed: str) -> Optional[str]:
    d = resolve_path(brand.assets.music_dir)
    if not d or not d.is_dir():
        return None
    tracks = sorted(p for p in d.iterdir() if p.suffix.lower() in (".mp3", ".m4a", ".wav", ".aac"))
    return str(random.Random(seed).choice(tracks)) if tracks else None


# ------------------------------------------------------------------------------ main
def build_plan(brand: BrandPreset, platforms: list[PlatformSpec], media: MediaInfo, transcript: Transcript,
               analysis: Analysis, signals: list[TrendSignal], job_dir: Path, seed: str = "") -> EditPlan:
    params = effective_params(brand, platforms, signals)
    why = params.rationale
    segs = [s for s in transcript.segments if s.text.strip()]
    plan = EditPlan(brand=brand.id, cuts=[], speed=brand.pacing.speed, caption_style=params.caption_style,
                    reframe="center_crop" if media.is_vertical else brand.reframe, applied_trends=params.applied)
    if media.is_vertical:
        why.append("Source is already vertical: center_crop (no letterboxing).")

    # --- no speech: visual-only edit (b-roll, workout footage)
    if not segs:
        end = min(media.duration, params.target_duration)
        spans = [Span(start=0.0, end=end)]
        plan.cuts = split_for_pacing(spans, [], params.avg_shot_length, zoom_amount=1.08)
        plan.captions_enabled = False
        why.append(f"No speech detected: visual-only edit of first {end:.1f}s, captions off.")
        free = [t for t in params.hook_templates if "{topic}" not in t]
        hook_text = free[0] if free else ""
        if hook_text:
            why.append(f"No speech: hook text from template \"{hook_text}\" — check it fits the footage.")
        else:
            why.append("No speech and no topic-free hook template: no hook text (add one, or edit plan.json).")
    else:
        scores = [score_segment(s, brand, params) for s in segs]
        # highlight window
        skill_window = _highlight_via_skill(transcript, brand, params, job_dir)
        if skill_window:
            w = skill_window[0]
            idx = [k for k, s in enumerate(segs) if s.end > w.start and s.start < w.end]
            i, j = (idx[0], idx[-1] + 1) if idx else (0, len(segs))
            why.append(f"Highlight from skill '{stage_config('highlight').skill}': {w.start:.1f}-{w.end:.1f}s.")
        else:
            i, j, msg = pick_window(segs, scores, params.target_duration, params.max_duration)
            why.append(f"Highlight (builtin): {msg}.")
        win = segs[i:j]
        win_scores = scores[i:j]

        # hook: best short segment in window
        hook_idx = None
        if brand.hook.enabled:
            cands = [(sc, k) for k, (sg, sc) in enumerate(zip(win, win_scores)) if sc > 0]
            if cands:
                hook_idx = max(cands)[1]
        # rough cut per segment so the hook can be reordered as a unit
        window_span = Span(start=win[0].start, end=win[-1].end)
        skill_keep = _rough_cut_via_skill(transcript, analysis, brand, job_dir, window_span)
        pad, pause = brand.pacing.cut_padding, brand.pacing.max_pause
        if skill_keep:
            why.append(f"Rough cut from skill '{stage_config('rough_cut').skill}': {len(skill_keep)} spans.")
            groups = [skill_keep]
            hook_idx = None
        else:
            groups = [keep_spans(sg.words, pause, pad, media.duration) for sg in win]
            removed = window_span.duration - sum(sp.duration for g in groups for sp in g)
            why.append(f"Rough cut (builtin): removed {removed:.1f}s dead air/fillers (pause>{pause}s).")

        all_words = [w for sg in win for w in sg.words]
        ordered: list[tuple[list[Span], str]] = [(g, "body") for g in groups]
        if hook_idx is not None:
            hook_spans = groups[hook_idx]
            hook_len = sum(sp.duration for sp in hook_spans)
            strong_enough = win_scores[hook_idx] >= 1.0 and win_scores[hook_idx] >= win_scores[0] + 0.5
            if (hook_idx != 0 and brand.hook.cold_open and strong_enough
                    and hook_len <= brand.hook.max_hook_seconds * 1.6):
                ordered.pop(hook_idx)
                ordered.insert(0, (hook_spans, "hook"))
                why.append(f"Cold open: moved segment \"{_shorten(win[hook_idx].text)}\" "
                           f"(score {win_scores[hook_idx]}) to the front.")
            elif hook_idx == 0:
                ordered[0] = (ordered[0][0], "hook")
                why.append("Strongest line already opens the clip.")
            else:
                why.append(f"No cold open: best line (score {win_scores[hook_idx]}) not clearly stronger "
                           f"than the opener, or longer than {brand.hook.max_hook_seconds}s.")
                hook_idx = 0 if not strong_enough else hook_idx
        hook_text = _shorten(win[hook_idx].text) if hook_idx is not None else (
            _shorten(win[0].text) if win else "")
        if (hook_idx is None or win_scores[hook_idx] < 1.0) and params.hook_templates:
            # only use a template when the clip really mentions one of its topics —
            # never stamp an unrelated trending topic on the video
            spoken = " " + _norm(" ".join(s.text for s in win)) + " "
            topic = next((t for t in params.trend_topics + params.topics if f" {t.lower()} " in spoken), None)
            if topic:
                hook_text = params.hook_templates[0].format(topic=topic)
                why.append(f"Weak spoken hook; using template text \"{hook_text}\" (topic '{topic}' is mentioned).")
            else:
                why.append("Weak spoken hook and no brand/trend topic mentioned; hook text = opening line.")

        cuts: list[Cut] = []
        for spans, role in ordered:
            sub = split_for_pacing(spans, all_words, params.avg_shot_length)
            for c in sub:
                c.role = role
            cuts.extend(sub)
        # re-alternate zoom across the whole timeline so neighbours always differ
        for k, c in enumerate(cuts):
            c.zoom = 1.12 if k % 2 else 1.0
        # padding can make source-adjacent cuts overlap -> audible repeats; trim them
        for a, b in zip(cuts, cuts[1:]):
            if a.start <= b.start < a.end:
                b.start = a.end
        cuts = [c for c in cuts if c.duration >= 0.1]
        if cuts:
            cuts[-1].role = "payoff" if cuts[-1].role == "body" else cuts[-1].role
        plan.cuts = cuts

    # --- enforce max duration (trim tail at cut boundaries)
    limit = params.max_duration * plan.speed
    total, kept = 0.0, []
    for c in plan.cuts:
        if total + c.duration > limit:
            if limit - total > 1.0:
                kept.append(Cut(start=c.start, end=c.start + (limit - total), role=c.role, zoom=c.zoom))
            why.append(f"Trimmed to {params.max_duration:.0f}s cap.")
            break
        kept.append(c)
        total += c.duration
    plan.cuts = kept
    if plan.output_duration < params.min_duration:
        why.append(f"WARNING: output {plan.output_duration:.1f}s is under brand minimum {params.min_duration:.0f}s.")
    why.append(f"{len(plan.cuts)} shots, output ≈ {plan.output_duration:.1f}s at speed {plan.speed}.")

    # --- overlays
    out_d = plan.output_duration
    if brand.hook.enabled and hook_text:
        plan.text_overlays.append(TextOverlay(text=hook_text, start=0.0,
                                              end=min(brand.hook.overlay_seconds, out_d), kind="hook"))
    if brand.cta and out_d > 8:
        plan.text_overlays.append(TextOverlay(text=brand.cta, start=max(0.0, out_d - 2.2), end=out_d, kind="cta"))

    # --- assets
    plan.intro_clip = str(resolve_path(brand.assets.intro_clip)) if brand.assets.intro_clip else None
    plan.outro_clip = str(resolve_path(brand.assets.outro_clip)) if brand.assets.outro_clip else None
    plan.music_bed = _music_bed(brand, seed)
    plan.music_volume_db = brand.assets.music_volume_db

    # --- packaging (title/description/hashtags)
    package(plan, brand, transcript, hook_text, params.hashtags, job_dir)
    plan.rationale = why
    return plan


def package(plan: EditPlan, brand: BrandPreset, transcript: Transcript, hook_text: str, hashtags: list[str],
            job_dir: Path) -> None:
    cfg = stage_config("packaging")
    if cfg.mode == "command":
        try:
            out = run_skill_command(cfg, job_dir, {"plan": plan.model_dump(), "transcript_text": transcript.text,
                                                    "brand": brand.id, "hook": hook_text, "hashtags": hashtags})
            plan.title = out.get("title", "")
            plan.description = out.get("description", "")
            plan.hashtags = out.get("hashtags", hashtags)
            return
        except Exception as e:  # noqa: BLE001
            if cfg.fallback != "builtin":
                raise
            log.warning("packaging skill failed (%s); using builtin", e)
    title = brand.title_template.format(hook=hook_text.rstrip("…"), brand=brand.display_name).strip()
    plan.title = title[:95] if title else brand.display_name
    plan.description = "\n\n".join(x for x in [hook_text.rstrip("…"), brand.cta] if x)
    plan.hashtags = list(dict.fromkeys(hashtags))


# --------------------------------------------------------------------------- formats


def _snap(t: float, fps: float = 30) -> float:
    return round(round(t * fps) / fps, 4)


def flash_lengths(count: int, shot: float, fps: float) -> list[float]:
    """Per-shot durations on the output frame grid. 0.1 s at 30 fps is 3 frames each; at 24 fps it is
    2.4 frames, so shots alternate 2/3 frames (avg 0.1 s) and 30 shots still total exactly 3.0 s."""
    edges = [max(k, round(k * shot * fps)) for k in range(count + 1)]
    return [round((b - a) / fps, 6) for a, b in zip(edges, edges[1:])]


def _clip_spans(clips: Optional[list[dict]], duration: float) -> list[Span]:
    if clips:
        return [Span(start=c["start"], end=c["end"]) for c in clips]
    return [Span(start=0.0, end=duration)]


def _usable(stats, lo: float, hi: float, span: Span, margin: float = 0.25, max_blur: float = 9.0,
            sharpest: float = 0.7):
    """Rows inside the span that are well exposed and sharp. Blur (4th column, when present) is
    content-dependent, so a frame must be both under `max_blur` and among the sharpest `sharpest`
    fraction of its own clip: whip pans, focus hunts and a hand over the lens drop out."""
    rows = [r for r in stats if span.start + margin <= r[0] <= span.end - margin and lo <= r[1] <= hi]
    blurs = sorted(r[3] for r in rows if len(r) > 3)
    if not blurs:
        return rows
    cut = min(max_blur, blurs[max(0, int(len(blurs) * sharpest) - 1)])
    return [r for r in rows if len(r) < 4 or r[3] <= cut]


def pick_flash_shots(stats: list[tuple[float, float, float]], clips: Optional[list[dict]], duration: float,
                     count: int, shot: float, lo: float, hi: float, fps: float = 30) -> list[Cut]:
    """Spread `count` flash shots across the whole shoot, in order. Round-robin over clips so every
    clip shows up; within a clip prefer bright-enough, high-motion moments, spaced apart."""
    spans = _clip_spans(clips, duration)
    per_clip = [sorted(_usable(stats, lo, hi, sp), key=lambda r: -r[2]) for sp in spans]
    chosen: list[float] = []
    k = 0
    while len(chosen) < count and any(per_clip):
        bucket = per_clip[k % len(per_clip)]
        k += 1
        while bucket:
            t = bucket.pop(0)[0]
            if all(abs(t - c) >= 0.6 for c in chosen):
                chosen.append(t)
                break
    if len(chosen) < count:  # very little footage: evenly spaced fallback
        step = duration / (count + 1)
        chosen += [step * (i + 1) for i in range(count - len(chosen))]
    lens = flash_lengths(count, shot, fps)
    return [Cut(start=_snap(t, fps), end=round(_snap(t, fps) + d, 6), role="flash")
            for t, d in zip(sorted(chosen)[:count], lens)]


def montage_cuts(stats, clips: Optional[list[dict]], duration: float, target: float, shot: float,
                 lo: float, hi: float) -> list[Cut]:
    """Visual-only body (no talking): one best window per clip, chronological; fills to ~target."""
    spans = _clip_spans(clips, duration)
    per = max(1, int(round(target / (shot * len(spans))))) if spans else 1
    cuts: list[Cut] = []
    for sp in spans:
        L = min(shot, sp.duration - 0.2)
        if L < 0.5:
            continue
        rows = _usable(stats, lo, hi, sp, margin=0.1) or [(sp.start + sp.duration / 2, 128, 0)]
        # score windows by mean motion; take up to `per` non-overlapping windows
        cands = []
        for r in rows:
            a = max(sp.start + 0.1, min(r[0] - L / 2, sp.end - 0.1 - L))
            win = [x[2] for x in rows if a <= x[0] <= a + L]
            cands.append((sum(win) / max(1, len(win)), a))
        picked: list[float] = []
        for _, a in sorted(cands, reverse=True):
            if len(picked) >= per:
                break
            if all(abs(a - p) >= L for p in picked):
                picked.append(a)
        cuts += [Cut(start=round(a, 3), end=round(a + L, 3)) for a in sorted(picked)]
    # too long -> drop evenly
    while cuts and sum(c.duration for c in cuts) > target * 1.15 and len(cuts) > 3:
        cuts.pop(len(cuts) // 2)
    return cuts


def apply_format(plan: EditPlan, fmt, brand: BrandPreset, media: MediaInfo, transcript: Transcript,
                 stats: list, clips: Optional[list[dict]], max_duration: float) -> EditPlan:
    why = plan.rationale
    fps = plan.fps or 30
    plan.format = fmt.id
    plan.grade = fmt.grade or brand.grade
    plan.captions_enabled = fmt.captions and plan.captions_enabled
    if fmt.caption_style:
        plan.caption_style = fmt.caption_style
    plan.source_audio_db = fmt.source_audio_db
    lo = fmt.flash_intro.min_brightness if fmt.flash_intro else 28.0
    hi = fmt.flash_intro.max_brightness if fmt.flash_intro else 235.0
    has_speech = bool(transcript.all_words())
    why.append(f"Format '{fmt.id}': captions {'on' if plan.captions_enabled else 'off (voiceover first)'}, "
               f"clip audio {fmt.source_audio_db:+.0f} dB, grade {'on' if plan.grade else 'off'}.")

    if not has_speech and stats:
        plan.cuts = montage_cuts(stats, clips, media.duration, brand.pacing.target_duration,
                                 fmt.broll_shot_seconds, lo, hi)
        for i, c in enumerate(plan.cuts):
            c.zoom = 1.0  # no punch-ins on a visual montage; keep it clean
        plan.text_overlays = [o for o in plan.text_overlays if o.kind != "hook"]
        why.append(f"No speech: visual montage, {len(plan.cuts)} shots ({fmt.broll_shot_seconds}s, best motion per clip).")
    elif fmt.keep_broll and clips and stats:
        words = transcript.all_words()
        silent = [c for c in clips if not any(c["start"] <= w.start < c["end"] for w in words)]
        body = [c for c in plan.cuts]
        added = 0
        for c in silent:
            win = montage_cuts(stats, [c], media.duration, fmt.broll_shot_seconds, fmt.broll_shot_seconds, lo, hi)[:1]
            for b in win:
                idx = next((i for i, x in enumerate(body) if x.role != "hook" and x.start > b.start), len(body))
                body.insert(idx, b)
                added += 1
        plan.cuts = body
        if added:
            why.append(f"Kept {added} b-roll shot(s) from clips with no talking.")

    # trim body to the cap minus the flash intro, so intro + body never exceeds the platform cap
    flash_len = (sum(flash_lengths(fmt.flash_intro.count, fmt.flash_intro.shot_seconds, fps))
                 if fmt.flash_intro else 0.0)
    total, kept = 0.0, []
    for c in plan.cuts:
        if total + c.duration > max_duration - flash_len:
            break
        kept.append(c)
        total += c.duration
    plan.cuts = kept

    shift = 0.0
    if fmt.flash_intro and stats:
        fi = fmt.flash_intro
        flashes = pick_flash_shots(stats, clips, media.duration, fi.count, fi.shot_seconds, lo, hi, fps)
        plan.cuts = flashes + plan.cuts
        plan.flash_audio = "mute" if fi.mute else "source"
        shift = sum(c.duration for c in flashes)
        why.append(f"Flash intro: {len(flashes)} x {fi.shot_seconds}s shots ({shift:.1f}s) spread across the shoot.")
    for o in plan.text_overlays:
        o.start, o.end = round(o.start + shift, 3), round(o.end + shift, 3)
    if fmt.hook_text:
        plan.text_overlays = [o for o in plan.text_overlays if o.kind != "hook"]
        plan.text_overlays.insert(0, TextOverlay(text=fmt.hook_text, start=shift, end=shift + 2.5, kind="hook"))
    end = plan.output_duration
    if fmt.outro:
        plan.text_overlays = [o for o in plan.text_overlays if o.kind != "cta"]
        if fmt.outro.text:
            plan.text_overlays.append(TextOverlay(text=fmt.outro.text, start=max(shift, end - fmt.outro.seconds),
                                                  end=end, kind="cta"))
        plan.fade_out = fmt.outro.fade_out
    why.append(f"Final: {len(plan.cuts)} shots, {plan.output_duration:.1f}s.")
    return plan


# ------------------------------------------------------------------------- reframing
def _box(v: list[float], k: int) -> list[float]:
    out, acc = [], 0.0
    for i, x in enumerate(v):
        acc += x - (v[i - k] if i >= k else 0.0)
        out.append(acc / min(i + 1, k))
    return [out[min(len(v) - 1, i + k // 2)] for i in range(len(v))]


def _peak_region(e: list[float], frac: float = 0.4) -> tuple[float, float, float]:
    """Centroid, lo, hi (0..1) of the contiguous high-energy region around the strongest peak."""
    n = len(e)
    m = max(e) if e else 0.0
    if m <= 0:
        return 0.5, 0.0, 1.0
    p = e.index(m)
    lo = p
    while lo > 0 and e[lo - 1] >= frac * m:
        lo -= 1
    hi = p
    while hi < n - 1 and e[hi + 1] >= frac * m:
        hi += 1
    w = sum(e[lo:hi + 1])
    c = sum(i * e[i] for i in range(lo, hi + 1)) / w
    return (c + 0.5) / n, lo / n, (hi + 1) / n


def subject_focus(frames: list[bytes], w: int, h: int, min_zoom: float = 1.0, max_zoom: float = 1.8,
                  noise: int = 14) -> Optional[tuple[float, float, float, float]]:
    """Locate the moving subject on a locked-off (tripod) shot from frame differences and return
    (zoom, focus_x, focus_y, subject_x) that puts it in the centre of the 9:16 frame. Returns None
    when motion is everywhere (handheld/selfie: already framed by hand) or there is no motion."""
    if len(frames) < 3:
        return None
    col, row = [0.0] * w, [0.0] * h
    for a, b in zip(frames, frames[1:]):
        for y in range(h):
            o = y * w
            for x in range(w):
                d = a[o + x] - b[o + x]
                if d > noise or d < -noise:
                    col[x] += 1
                    row[y] += 1
    if sum(col) < 0.002 * w * h * (len(frames) - 1):
        return None
    col, row = _box(col, max(3, w // 12)), _box(row, max(3, h // 12))
    busy = sum(1 for v in col if v >= 0.4 * max(col)) / w
    if busy > 0.65:
        return None  # global motion: camera moving
    sx, _, _ = _peak_region(col)
    sy, ylo, yhi = _peak_region(row, 0.25)
    off = abs(sx - 0.5)
    z = max(min_zoom, 1.0 / max(0.2, 1.0 - 2.0 * off))
    z = min(max_zoom, z)
    fx = 0.5 if z <= 1.001 else min(1.0, max(0.0, (sx - 1 / (2 * z)) / (1 - 1 / z)))
    cy = 0.5 + 0.6 * (((ylo + yhi) / 2) - 0.5)          # follow the body vertically, gently
    fy = 0.5 if z <= 1.001 else min(1.0, max(0.0, (cy - 1 / (2 * z)) / (1 - 1 / z)))
    return round(z, 3), round(fx, 3), round(fy, 3), round(sx, 3)
