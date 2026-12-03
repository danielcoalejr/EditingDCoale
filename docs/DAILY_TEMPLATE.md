# Daily gym "day in the life": template and how it compares

## How the 12.2 edit compares with creators who post every day

Daily fitness day-in-the-life accounts tend to share the same structure. These are patterns of the
genre, not measured stats for any one account.

| What daily creators do | Our 12.2 edit | Verdict |
|---|---|---|
| A visual hook in the first second: a fast montage, or a striking first frame with title text | 3 s flash montage through the whole day | ✅ strong. Your title text on frame 1 completes it |
| A short spoken intro, or voiceover over moving footage | 16.7 s car intro played in full | ⚠️ the biggest drop-off risk. Keep every word, but cut the gaps between sentences and cut to b-roll under the second half |
| One idea per shot, cut on the movement, 0.7–2 s per beat | Setup beat + 1–2 full reps per exercise | ✅ after the rep-based re-cut |
| Subject centred and filling the frame | Pose-tracked framing from 4K | ✅ |
| Bright, saturated, "fun" grade | Clean bright grade | ↗ push saturation and warmth (v3) |
| A human moment: blooper, laugh, mistake | Drink squirt blooper + sound effects | ✅ (v3). Bloopers drive comments and shares |
| Voiceover telling the day, burned-in captions | Your VO + CapCut auto-captions | ✅ your step |
| Trending sound added in the app at low volume | — | Add in TikTok/IG at post time. Licensed tracks can't be baked into the file |
| A series identity: "Day 12 of…", same structure and posting time every day | — | Biggest lever for growth from daily posting. See below |
| 25–45 s total | ~55 s | ⚠️ fine for Reels; for TikTok keep VO-driven pacing tight |

## The daily template (repeat every day)

**Title:** `Day N: <split> day` (e.g. "Day 12: chest day"), on frame 1, in white.
Posting at the same time every day trains your audience and the algorithm.

**Structure (≈40–55 s):**
1. Flash intro, 3 s: 30 × 0.1 s shots rotating through every clip of the day, in order.
2. Spoken intro (car / walk-in): every word kept, gaps cut.
3. Exercises in the order performed. Never jump back to an earlier exercise. For each exercise:
   the setup beat (getting into position), then 1–2 **complete reps**
   (start → full range → lockout), from the same set.
4. One human moment: a blooper, laugh or reaction, with a sound effect.
5. Cardio / finisher.
6. Spoken outro (walk-out), every word kept, then a fade.

**Post (you, in CapCut):** voiceover, auto-captions, title, Strava overlay, trending sound.

## Shooting checklist (what makes the automation work)

- **Car / walk-in intro:** one take, phone at eye level, under 15 s if you can.
- **Each exercise:** tripod, full body in frame, a ¾-front angle. Start recording *before* you set
  up, and get at least 3 reps. One clip per exercise (a second angle is a bonus).
- **One wide establishing shot** of the gym (2–3 s, slow pan).
- **Keep rolling on mistakes:** bloopers are content.
- **Cardio:** a selfie or tripod shot, 5–10 s.
- **Walk-out outro:** one take, recap the session.
- **Drop the clips** in Drive `TIKTOK/<date>`, one folder per day.

## What the pipeline does for you

`shortforge process --sequence <clips> -f lift`:

- tone-maps iPhone HDR so the colour isn't grey
- keeps the native frame rate
- builds the flash intro from sharp frames
- finds talking with Whisper and keeps it whole
- detects reps from pose tracking
- centres you with pose framing
- cuts on silence
- exports TikTok and Reels files

## Still to build into the automatic path (v3 work, Dec 3)

- Rep detection (`reps.py`): lockout-to-lockout cycles from pose tracks.
- Exercise grouping: one clip = one exercise, labelled, in recording order.
- Blooper sound effects: a small built-in library (boing, slide whistle, record scratch, pop),
  synthesised so there are no licensing issues.
- A `gym_day` format preset that encodes the structure above.
