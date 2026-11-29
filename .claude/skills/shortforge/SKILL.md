---
name: shortforge
description: Edit raw video clips into finished TikToks, YouTube Shorts and Instagram Reels for the Sideline Summit or Danny Cole brands using this repo's ShortForge pipeline. Use when asked to process/edit/cut a clip, run the daily batch, change an edit, check trends, or add a brand preset.
---

# ShortForge pipeline

Run from the repo root. `shortforge doctor` first if anything looks off.

## Process clips
- One-off: `shortforge process <file-or-url>... -b <sideline_summit|danny_cole> [-p tiktok,youtube_shorts,instagram_reels]`
- Daily batch: files in `data/inbox/<brand>/`, then `shortforge batch`
- Status: `shortforge status [job_id]`

## Review and adjust an edit
1. Read `data/jobs/<job>/plan.json`, especially `rationale` (why each decision was made), `cuts`, `text_overlays`, `caption_style`.
2. Edit plan.json directly (e.g. change hook text, drop a cut, switch caption style to word_pop|karaoke|phrase|minimal, set `reframe`, `crop_x_bias`).
3. `shortforge run <job> --from render`. Use `--from plan` to regenerate the plan (e.g. after a trend or brand change).
4. Show the user `exports/<platform>.mp4` and `<platform>.json` (title, description, hashtags).
To eyeball an export: `ffmpeg -i exports/tiktok.mp4 -vf "fps=1/3,scale=270:480,tile=4x2" -frames:v 1 /tmp/sheet.jpg`, then view the image.

## Trends
- `shortforge trends show -b <brand>` lists live signals (* = applied).
- Add researched trends: `shortforge trends add <id> --brands <b> --topics "a,b" --hashtags "#x" --hook "template with {topic}" --shot 1.8 --duration 25 --days 7`.
  Only add trends you actually found evidence for, and always give a short expiry.
- `shortforge trends clone <reference.mp4> --brands <b>` derives pacing from a reference video.

## Skills
`shortforge skills` shows which Claude skill owns each stage and whether its interface is verified. To delegate a stage, see docs/SKILLS.md (set `mode: command` in config/settings.yaml). Do not mark a skill `verified: true` without checking its real input/output.

## Brand presets
`config/brands/<id>.yaml`. See the README section "Adding a new brand preset". Keep the two brands visually distinct.
