# ShortForge

Automated short-form editing for **Sideline Summit** and **Danny Cole**: drop in raw clips, get
finished 9:16 TikToks, YouTube Shorts and Instagram Reels, with captions, hooks, brand styling,
and trend-aware pacing. Works in batches for daily volume.

```
raw clip → intake → Whisper transcript → analysis → trend-aware edit plan → FFmpeg master → per-platform exports
```

Per job you get `exports/<platform>.mp4` (1080×1920, H.264, −14 LUFS), `<platform>.json` (title,
description, hashtags), `<platform>.srt`, and `<platform>_cover.jpg`. Every editing decision is
written to `plan.json → rationale`.

- Architecture, stage contracts and skill mapping: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Plugging in your ten Claude skills, plus the verification checklist: [docs/SKILLS.md](docs/SKILLS.md)
- Decisions for you to review: [DECISIONS.md](DECISIONS.md)

## Setup

Requirements: Python 3.10+, FFmpeg with libass (`ffmpeg -filters | grep ass`).

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[all,dev]"
```

```bash
shortforge doctor
```

On first use, the Whisper model (`small` by default) downloads from Hugging Face. For quick tests, set
`SHORTFORGE_WHISPER_MODEL=tiny.en`. On a GPU, set `transcription.device: cuda` in `config/settings.yaml`.

Brand fonts: the presets use **Inter** (Black / ExtraBold). Put any other `.ttf`/`.otf` files in
`assets/fonts/` and they'll be loaded for captions automatically.

## Use

Process clips end to end:

```bash
shortforge process clip1.mp4 clip2.mov -b sideline_summit
```

```bash
shortforge process gym.mp4 -b danny_cole -p tiktok,instagram_reels
```

Daily batch: drop files into `data/inbox/sideline_summit/` and `data/inbox/danny_cole/`, then run:

```bash
shortforge batch --workers 2
```

Cron example (06:15 every day):

```bash
15 6 * * * cd /path/to/EditingDCoale && .venv/bin/shortforge batch >> data/batch.log 2>&1
```

Private web upload (drag-and-drop page and JSON API):

```bash
export SHORTFORGE_UPLOAD_TOKEN="$(openssl rand -hex 24)"
```

```bash
shortforge serve --host 127.0.0.1 --port 8787
```

Expose it only over HTTPS through something like Tailscale, Cloudflare Tunnel or a reverse proxy.
The token is a single shared secret, not multi-user auth.

From Claude: the project skill in `.claude/skills/shortforge/` teaches Claude Code to run the
pipeline, read `plan.json` rationale, adjust edits, and re-render.

Fix an edit by hand: edit `data/jobs/<job>/plan.json` (cuts, hook text, caption style…), then:

```bash
shortforge run <job_id> --from render
```

Other commands:

```bash
shortforge status            # recent jobs
shortforge brands            # presets + missing asset warnings
shortforge skills            # stage → skill mapping, verification status
shortforge trends show -b danny_cole
```

## Trends

Trend data is never hardcoded. Signals come from a provider and always carry an expiry:

- **file** (default): YAML in `config/trends/` and `data/trends/`. The shipped `example_trends.yaml` is
  illustrative only and expires 2026-12-13. Replace it.
- **http**: set `trends.provider: file,http` and `SHORTFORGE_TRENDS_URL` (+ `SHORTFORGE_TRENDS_TOKEN`).
  It should return `{"signals": [TrendSignal…]}`.
- Add a signal manually:

  ```bash
  shortforge trends add nba-trade-deadline --brands sideline_summit --topics "trade,deadline" --hook "Nobody is talking about this {topic}" --shot 1.8 --days 10
  ```

- Clone the pacing of a reference short (the Motion Clone stage):

  ```bash
  shortforge trends clone reference.mp4 --brands danny_cole
  ```

A good daily routine is a scheduled Claude research task that writes `data/trends/*.yaml` each morning,
before the batch runs.

## Adding a new brand preset

1. Copy a preset:

   ```bash
   cp config/brands/danny_cole.yaml config/brands/my_brand.yaml
   ```

2. Set `id: my_brand` (it must match the filename) and `display_name`.
3. Tune the sections:
   - `topics`: keywords that raise a segment's score and decide which trend topics apply.
   - `reframe`: `center_crop` (talking head), `blur_pad` (keep the full landscape frame), or `fit`.
     Vertical sources always use `center_crop`.
   - `pacing`: `target_duration`, `max_pause` (dead air longer than this gets cut), `avg_shot_length`
     (punch-in cadence), `shot_length_range` (how far trends may push pacing), `speed`.
   - `hook`: `keywords` that mark a strong opener, `cold_open`, `templates` (`{topic}` is filled only if
     the clip actually mentions that topic).
   - `captions`: `style` (`word_pop` | `karaoke` | `phrase` | `minimal`), font, colors (`#RRGGBB`),
     `uppercase`, `words_per_chunk`, `position` (fraction of height; clamped to each platform's safe zone).
   - `overlay_text`: the hook/CTA box style.
   - `assets`: `intro_clip` / `outro_clip` (for example Three.js stingers), `watermark` PNG, `music_dir`.
     Paths are relative to the repo root.
   - `trend_policy`: whether trends may change caption style or duration, and the allowed styles.
   - `hashtags`, `cta`, `title_template` (`{hook}`, `{brand}`).
4. Check it:

   ```bash
   shortforge brands
   ```

5. Process a test clip with it:

   ```bash
   shortforge process test.mp4 -b my_brand
   ```

New platforms go in `config/platforms.yaml` the same way (canvas, max duration, bitrate, safe zone).

## Tests

```bash
pytest -q
```

The 22 tests cover captions, planner, trends, the skill adapter, the full FFmpeg pipeline, and the web
auth/upload. They need no Whisper model, because they use sidecar transcripts.

## Layout

```
config/brands/*.yaml       brand presets           config/platforms.yaml   export specs
config/settings.yaml       backends + skill map    config/trends/          trend signals
src/shortforge/
  models.py   stage contracts      intake.py     upload/file/URL intake
  transcribe.py Whisper backends   analyze.py    silence/scene analysis
  trends.py   trend providers      planner.py    edit decisions → EditPlan
  captions.py ASS caption styles   render.py     FFmpeg master + exports
  pipeline.py orchestration        batch.py      inbox batch runs
  web.py      private uploader     cli.py        CLI
  skills/registry.py               stage → skill mapping + command adapter
```

## Subject-centred reframing (optional)

`shortforge.reframe.auto_frame` finds the person in a shot and returns the zoom and crop that centre
them. `frame_group` keeps one zoom per exercise so jump cuts between beats stay seamless. It uses a
MediaPipe pose model and falls back to a motion centroid when MediaPipe isn't installed.

```bash
pip install -e ".[reframe]"          # Linux also needs: apt-get install -y libegl1 libgles2
curl -L -o assets/models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

For sharp crops, conform the selects at 4K first:
`ingest_sequence(..., trims=[(in, out), ...], size=(2160, 3840))`.
