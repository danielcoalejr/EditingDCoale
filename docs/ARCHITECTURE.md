# Architecture

```
            ┌──────────────┐  upload (web, token)   ┌──────────────────────────────────────────────┐
 raw clip ─▶│   INTAKE     │◀─ local file / inbox ──│ CLI · batch (cron) · Claude skill · web UI   │
            │ yt-dlp skill │◀─ URL                  └──────────────────────────────────────────────┘
            └──────┬───────┘  SourceAsset (source.<ext>, sha256, MediaInfo)
                   ▼
            ┌──────────────┐
            │ TRANSCRIBE   │  Whisper skill (faster-whisper / whisper / whisper.cpp / OpenAI API / sidecar)
            └──────┬───────┘  Transcript (segments + word timestamps)
                   ▼
            ┌──────────────┐
            │  ANALYZE     │  ffmpeg: silences, scene cuts, loudness; speech spans from words
            └──────┬───────┘  Analysis
                   ▼
  trends ──▶┌──────────────┐  TrendProvider.fetch(brand) -> TrendSnapshot (file / http / Motion Clone)
  brand  ──▶│    PLAN      │  highlight window ........ Claude Shorts skill
 platform──▶│              │  hook + cold open ........ Claude Shorts skill
            │              │  dead-air/filler cuts .... Ghost Editor skill
            │              │  pacing (punch-in shots)   builtin
            │              │  graphics overlays ....... Hyperframes skill   (optional)
            │              │  kinetic text ............ Motion Skills       (optional)
            │              │  3D intro/outro .......... Three.js skills     (optional, cached per brand)
            │              │  title/desc/hashtags ..... Austin video skills
            └──────┬───────┘  EditPlan (plan.json — hand-editable, includes rationale[])
                   ▼
            ┌──────────────┐
            │   RENDER     │  FFmpeg skill: per-cut seek+trim, punch-in zoom, concat, speed, 9:16 reframe
            └──────┬───────┘  work/master.mp4 (1080x1920, no text)
                   ▼
            ┌──────────────┐  per platform: ASS captions in that platform's safe zone, overlays,
            │   EXPORT     │  watermark, bumpers, ducked music, loudnorm -14 LUFS, H.264 encode, -t cap
            └──────────────┘  exports/<platform>.mp4 + .json (title/desc/hashtags) + .srt + _cover.jpg
```

## Stage contracts

All contracts are Pydantic models in `src/shortforge/models.py` and are persisted as JSON in the
job directory, so any stage can be re-run, inspected, or replaced by an external skill.

| Stage | Reads | Writes | Owner skill | Builtin implementation |
|---|---|---|---|---|
| intake | file / URL | `job.json` (`SourceAsset`), `source.*` | **YT-DLP** (URLs) | copy + ffprobe + sha256 dedupe |
| transcribe | `audio.wav` (16 kHz mono) | `transcript.json` (`Transcript`) | **Whisper** | faster-whisper w/ word timestamps |
| analyze | source, transcript | `analysis.json` (`Analysis`) | **FFmpeg** | silencedetect, scene select, volumedetect |
| plan | transcript, analysis, brand, platforms, trends | `trends.json`, `plan.json` (`EditPlan`) | **Claude Shorts**, **Ghost Editor**, **Austin**, (+ **Hyperframes**, **Motion Skills**, **Three.js**, **Motion Clone** via trends) | deterministic scoring heuristics |
| render | source, plan | `work/master.mp4` | **FFmpeg** | one ffmpeg graph |
| export | master, plan, transcript, brand, platform | `exports/*` (`ExportResult`) | **FFmpeg** | one ffmpeg graph per platform |

Times in `Transcript`, `Analysis` and `EditPlan.cuts` are on the **source** timeline.
`EditPlan.text_overlays` / `graphic_overlays` are on the **output** timeline (after cuts + speed,
before intro bumper). Captions are re-timed from source to output by `captions.remap_words`.

## Why the plan/render split matters

The planner makes every editorial decision and writes it down (`plan.json`, including a
`rationale` list). The renderer makes none. That gives you:

- **Reviewability** — read `rationale` to see why a cut/hook/style was chosen.
- **Manual override** — edit `plan.json`, then `shortforge run <job> --from render`.
- **Swappable brains** — replace the builtin heuristics with Claude Shorts / Ghost Editor without touching rendering.

## Trend layer

`TrendSignal` (models.py) is the single shape for "what's working now": topics, hashtags, hook
templates, target duration, average shot length, caption style, a weight, and an **expiry**.
Providers (`trends.py`) produce them; the planner applies them only inside each brand's
`trend_policy` guardrails (e.g. shot length clamped to `pacing.shot_length_range`, caption style
only from `allowed_caption_styles`, trends move pacing at most 60% of the way). An unrelated
trending topic is never stamped onto a clip that doesn't mention it.

## Batch / volume

- `data/inbox/<brand>/` drop folders → `shortforge batch` (cron-able) → files moved to `_done/` or `_failed/`, JSON report in `data/reports/`.
- Dedupe by `sha256` per brand, so re-running a batch or re-uploading is safe.
- Thread pool (`render.workers`) parallelises jobs; Whisper is serialised with a lock and the model is cached across jobs.
- Cost: the master render scales with kept footage (per-cut input seeking), each platform export is one extra encode.
