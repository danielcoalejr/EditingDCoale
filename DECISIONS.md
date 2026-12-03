# Decisions to review

Where something was unclear, I picked the most practical option and kept going. These are the
calls I'd like you to check, roughly in order of impact.

## Skills and integration

1. **None of the ten skills were available to inspect.** They weren't installed in the build
   environment. Each stage has a working builtin, and each skill attaches through one JSON-file
   command adapter (`docs/SKILLS.md`). Every skill reports `UNVERIFIED` until you set `verified: true`.
2. **Skill-to-stage mapping is partly inferred from names.** The firm mappings are YT-DLP (intake),
   Whisper (transcribe) and FFmpeg (render/export). The inferred ones are Claude Shorts (highlight and
   hook), Ghost Editor (dead-air/filler removal), Motion Clone (reference video → trend template),
   Hyperframes (HTML graphics overlays), Motion Skills (kinetic text), Three.js (3D bumpers), and
   Austin video skills (packaging: titles, copy, hashtags). **Austin is the least certain.** Re-key any
   of these in `config/settings.yaml`.
3. **Optional visual skills are disabled by default** (Hyperframes, Motion Skills, Three.js, Motion
   Clone-as-skill), so the base pipeline runs with only ffmpeg and Whisper.
4. **Planner builtins are deterministic heuristics, not an LLM.** That makes them reproducible, free
   and explainable (`rationale`). The intended upgrade is to delegate `highlight` and `packaging` to
   Claude Shorts / Claude once verified.

## Editing behaviour

5. **One finished short per raw clip.** For long uploads, it picks the single best window. If you want
   several shorts from one long video, that's the next feature: `pick_window` already scores every window.
6. **Cold open only when clearly better.** The strongest line moves to the front only if it scores ≥1.0
   and beats the natural opener by 0.5, and it's short enough (≤1.6× `max_hook_seconds`).
7. **Hook text** is the shortened strongest spoken line. A brand or trend template (e.g.
   "HOT TAKE: {topic}") is used only if the clip actually mentions that topic. A trending topic is never
   stamped onto an unrelated clip.
8. **Pacing on talking heads uses alternating punch-in zooms** (1.0× / 1.12×) every ~`avg_shot_length`
   seconds, split at word gaps. There is no face tracking: `center_crop` uses a fixed horizontal bias
   (`crop_x_bias`, default centre). Landscape sources use `blur_pad` for Sideline Summit so game footage
   isn't cropped away.
9. **Trends nudge, never override.** Pacing moves at most 60% toward the trend value and is clamped to
   the brand's `shot_length_range`. Caption-style overrides are limited to each brand's allowed list.
   Expired signals are dropped with a warning.
10. **Brand presets are my guess at the look.** Sideline Summit gets bold uppercase Inter Black, a yellow
    word-pop highlight, a red hook box, fast cuts and 1.05× speed. Danny Cole gets sentence-case phrase
    captions, a mint highlight, a white hook box and calmer pacing. Swap in your real brand kit (fonts in
    `assets/fonts/`, colours, logo watermark, stingers).

## Platform output

11. **Exported duration caps:** TikTok 60s, YouTube Shorts 60s, Reels 90s. These are deliberate choices,
    not platform limits: Shorts accepts up to 3 minutes and TikTok longer. The brand cap (59s) applies
    first. Safe-zone pixel values are approximations, so verify them against current app UI.
12. **All three platforms get burned-in captions** plus an `.srt` sidecar. The same edit goes to every
    platform; only caption placement, length cap and bitrate differ.
13. **Loudness is −14 LUFS, single-pass loudnorm.** A two-pass loudnorm would be more accurate but
    doubles audio processing time.
14. **No auto-publishing.** Platform upload APIs need app review and OAuth. Exports include metadata
    JSON to paste or to feed a future publisher.

## Infrastructure

15. **Python + FFmpeg CLI, filesystem job store, no database or queue.** That's enough for tens of clips
    a day on one machine. The upgrade path is Redis/RQ or Celery once you need multiple machines.
16. **The web uploader uses one shared token** and binds to localhost by default. Put it behind HTTPS
    before exposing it.
17. **Default Whisper is faster-whisper `small` on CPU.** I decode audio myself instead of using
    faster-whisper's PyAV decoder, because the current PyAV 19 release breaks faster-whisper 1.2.1.
18. **Dedupe is per brand by SHA-256.** The same clip can be made into both a Sideline Summit and a
    Danny Cole version, but not twice for the same brand unless you pass `--allow-duplicate`.
19. **URL intake (yt-dlp)** is meant for your own or licensed content: your long-form VODs, footage
    you have rights to. Clipping other creators' or leagues' videos raises copyright and platform
    policy issues that the tool can't judge.

## Picture and cut quality

20. **HDR phone footage is tone-mapped to Rec.709 at intake.** iPhones record HLG HDR by default.
    Squeezing it into 8-bit without conversion looks grey and washed out on every platform. Intake uses
    zscale with a `mobius` tone-map: hable was compared and ran too dark for a clean, bright look.
21. **The frame rate follows the source.** 24/25 fps footage stays 24/25 (`EditPlan.fps`), because
    converting 24 to 30 repeats every fourth frame and judders on pans. Flash-intro shots sit on that
    frame grid: at 24 fps, 0.1 s shots alternate 2 and 3 frames, so 30 shots still total 3.0 s.
22. **Shots are picked for sharpness, not just motion.** `frame_stats` includes ffmpeg's blurdetect.
    A frame must be under an absolute blur cap and among the sharpest 70% of its own clip. That drops
    whip pans, focus hunts and a hand over the lens.
23. **Speech cuts are snapped to measured silence.** Whisper's word end times are often 50–150 ms
    early. `snap_to_silence` uses a 10 ms loudness envelope. It starts in the quietest point before
    the first word and ends after the word's real tail plus breathing room, never into the next word.
    It also warns when a clip starts or ends mid-word. Exports are re-transcribed and diffed against
    the intended script to catch any clipped word.
24. **Mezzanine and exports favour quality.** Intake runs at x264 CRF 12. Exports use preset `slow`
    and CRF 17 with BT.709 tags, so the platforms' own re-encode starts from a clean file.
25. **Voiceover-first edits keep their quiet bed.** When a plan turns clip audio down, export loudness
    normalisation targets the platform level plus that offset, so the bed isn't pulled back up.
    Per-shot `gain_db` lets talking parts play at full level while b-roll sits under the voiceover.
26. **Reframing comes from a 4K selects conform.** `ingest_sequence(trims=..., size=(2160, 3840))`
    pulls only the moments used from the original clips. Per-cut `zoom` + `focus_x/focus_y` then centre
    the subject without upscaling. `subject_focus` (motion centroid) suggests framing on locked-off
    shots, but in a busy gym other people's motion fools it. Framing is set by eye and recorded in the
    plan rationale. Superseded by #27.
27. **Subject centring uses a pose model (MediaPipe, optional).** The subject is the largest person in
    frame. x comes from the torso (nose, shoulders, hips), so limbs and equipment don't drag the frame.
    y comes from head to feet, with headroom. Each exercise gets one zoom, capped at 1.5× and limited so
    the whole body fits. A beat whose subject jumps more than 0.25 from the set's median is treated as
    a lock onto someone else and uses the median. Handheld/selfie shots are left as framed.
28. **Exercise footage is cut on complete reps.** `reps.detect_reps` builds two arm signals from pose
    tracks: wrist–shoulder distance and wrist height. It picks the more periodic one and finds its
    period by autocorrelation. It splits the set at the "rest" extreme, where the lifter dwells
    (lockout on a press, bottom on a raise). One rep = rest → full range → rest. Slow reps get a
    per-shot speed ramp (`Cut.speed`, e.g. 1.3×) instead of being cut short.
29. **Blooper sounds are synthesised** (`sfx.py`: pop, boing, slide whistle, splat, ding) with ffmpeg
    expressions. There are no sample libraries and no licensing questions. `EditPlan.sfx` places them on
    the output timeline.
