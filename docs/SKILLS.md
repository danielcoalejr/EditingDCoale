# Skill integration and verification

Your ten skills were **not present in the build environment**, so none of their real interfaces
could be inspected. Every stage therefore ships with a working builtin, and each skill plugs in
through one generic adapter once you've confirmed how it is invoked. `shortforge skills` prints
the live mapping and verification status.

## Mapping (one skill per stage)

| Stage key | Skill | Role in the pipeline | Builtin today | Verify before relying on it |
|---|---|---|---|---|
| `intake_url` | YT-DLP | download source clips from URLs | `yt_dlp` Python API | Low risk: standard tool. Only use on content you own/licensed. |
| `transcribe` | Whisper | word-timestamped transcript | faster-whisper | Does your skill output **word-level** timestamps? Without them captions are evenly spread estimates. |
| `rough_cut` | Ghost Editor | dead air, filler, retake removal | word-gap + filler removal | **Assumed role from the name.** Confirm what it does and how it reports kept spans. |
| `highlight` | Claude Shorts | choose best moment + hook line | keyword/structure scorer | Confirm output format (timestamps? scores? hook text?). Likely needs `ANTHROPIC_API_KEY`. |
| `format_clone` | Motion Clone | reference video → reusable format template | scene-cut pacing analysis | Confirm what it emits (template JSON? code?) and map it onto `TrendSignal`. |
| `graphics` | Hyperframes | HTML-composed cards / lower thirds | disabled | Render command; does it output **alpha** (ProRes 4444 / VP9 WebM / PNG)? Flat MP4 can't overlay. |
| `motion_text` | Motion Skills | kinetic typography beyond ASS | disabled (ASS animated captions instead) | Renderer + output format; same alpha question. |
| `bumpers_3d` | Three.js skills | 3D logo intro/outro stingers | disabled | Three.js renders in a browser — needs headless capture (Playwright + ffmpeg) to become an MP4. Rendered once per brand and cached. |
| `render` | FFmpeg | all rendering/encoding | ffmpeg binary | Low risk. The skill is most useful to Claude for ad-hoc fixes. |
| `packaging` | Austin Claude video skills | titles, post copy, hashtags, QA | template-based | **Least certain mapping** — I couldn't determine this skill set's scope. Reassign the key if it fits elsewhere. |

## Delegating a stage to a skill

In `config/settings.yaml`:

```yaml
skills:
  highlight:
    skill: claude-shorts
    mode: command                      # builtin | command | disabled
    command: "python ~/.claude/skills/claude-shorts/run.py --in {input} --out {output}"
    fallback: builtin                  # on failure, use builtin (default) — or null to fail the job
    verified: true                     # set once you've checked the interface
    timeout: 900
```

Placeholders: `{input}` (JSON file ShortForge writes), `{output}` (JSON file the skill must write),
`{job_dir}`, `{source}`. If your skill isn't a CLI, wrap it in a ~10-line script that reads
`{input}`, calls the skill, and writes `{output}` in the shape below. Everything the adapter does
is logged to `data/jobs/<id>/work/skills/<stage>/`.

## JSON contracts

| Stage | `{input}` contains | `{output}` must contain |
|---|---|---|
| `transcribe` | `audio_path`, `language`, `model` | a `Transcript`: `{"backend": "...", "segments": [{"start","end","text","words":[{"start","end","text"}]}]}` |
| `highlight` | `transcript`, `brand`, `topics`, `target_duration` | `{"segments": [{"start": 12.3, "end": 41.0, "score": 0.9}]}` (highest score used) |
| `rough_cut` | `transcript`, `analysis`, `window`, `pacing` | `{"keep": [{"start": 12.3, "end": 15.1}, ...]}` |
| `packaging` | `plan`, `transcript_text`, `brand`, `hook`, `hashtags` | `{"title": "...", "description": "...", "hashtags": ["#..."]}` |
| `graphics` / `motion_text` | `plan`, `brand`, `transcript`, `canvas` | `{"overlays": [{"path": "/abs/card.mov", "start": 0.5, "end": 3.0, "x": 0, "y": 0}]}` (output timeline, 1080×1920 px) |
| `bumpers_3d` | `brand`, `out_dir`, `canvas` | `{"intro_clip": "/abs/intro.mp4", "outro_clip": "/abs/outro.mp4"}` |
| `format_clone` | `reference_path` | a `TrendSignal`: `{"avg_shot_length": 1.6, "target_duration": 24, "caption_style": "karaoke", ...}` |
| `intake_url` | `url`, `out_dir` | `{"path": "/abs/downloaded.mp4"}` |

## Credentials you may need to supply

| Variable | Needed for |
|---|---|
| `SHORTFORGE_UPLOAD_TOKEN` | **Required** to run the web uploader (`shortforge serve`). ≥16 chars. |
| `SHORTFORGE_TRENDS_URL`, `SHORTFORGE_TRENDS_TOKEN` | Only for the `http` trend provider (your trend service/aggregator). |
| `OPENAI_API_KEY` | Only if `transcription.backend: openai_api`. |
| `ANTHROPIC_API_KEY` | Only if a delegated skill (likely Claude Shorts / packaging) calls Claude itself. |
| `YTDLP_COOKIES` | Only for private / age-gated URL sources (path to a cookies.txt). |
| `HF_TOKEN` | Optional; faster-whisper model downloads from Hugging Face work without it (rate-limited). |

Publishing to TikTok / YouTube / Instagram is **not** implemented — each needs an app review and
OAuth credentials. Exports include ready-to-paste metadata JSON for now.
