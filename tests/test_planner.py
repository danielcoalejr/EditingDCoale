from pathlib import Path

from shortforge.config import get_brand, get_platform
from shortforge.models import Analysis, MediaInfo, TrendSignal
from shortforge.planner import build_plan, keep_spans

from .conftest import make_transcript

LAND = MediaInfo(duration=600, width=1920, height=1080, fps=30)


def test_keep_spans_removes_long_pauses_and_fillers():
    t = make_transcript([(0.0, "hello there"), (3.0, "um"), (5.0, "again")], word_dur=0.3, gap=0.0)
    spans = keep_spans(t.all_words(), max_pause=0.5, pad=0.05, clip_end=10)
    assert len(spans) == 2
    assert all(not (s.start <= 3.1 <= s.end) for s in spans)    # filler gone


def test_cold_open_moves_strongest_line_first(tmp_path):
    t = make_transcript([
        (0.0, "okay so let me set this up a little bit"),
        (4.0, "and then we went over the film from last week"),
        (8.0, "nobody is talking about the biggest trade of the year"),
        (12.0, "and that is what we will get into today"),
    ])
    plan = build_plan(get_brand("sideline_summit"), [get_platform("tiktok")], LAND, t, Analysis(), [], tmp_path)
    assert plan.cuts[0].role == "hook"
    assert 8.0 - 0.2 <= plan.cuts[0].start <= 8.2
    assert plan.text_overlays[0].kind == "hook"
    assert "nobody" in plan.text_overlays[0].text.lower()
    assert plan.reframe == "blur_pad"


def test_long_source_window_respects_cap(tmp_path):
    lines = [(i * 4.0, f"filler sentence number {i} with some words") for i in range(60)]
    lines[30] = (120.0, "the biggest trade nobody saw coming in the playoffs")
    t = make_transcript(lines)
    plat = get_platform("tiktok")
    plan = build_plan(get_brand("sideline_summit"), [plat], LAND, t, Analysis(), [], tmp_path)
    assert plan.output_duration <= min(plat.max_duration, 59) + 0.01
    starts = [c.start for c in plan.cuts]
    assert any(119 <= s <= 125 for s in starts)                 # window includes the strong moment


def test_unrelated_trend_topic_never_becomes_hook(tmp_path):
    t = make_transcript([(0.0, "this is a quiet clip about nothing in particular at all")])
    sig = TrendSignal(id="x", topics=["playoffs"], hook_templates=["Nobody is ready for this {topic} take"])
    plan = build_plan(get_brand("sideline_summit"), [get_platform("tiktok")], LAND, t, Analysis(), [sig], tmp_path)
    assert "playoffs" not in plan.text_overlays[0].text.lower()
    assert "x" in plan.applied_trends


def test_vertical_source_uses_center_crop_and_no_speech_disables_captions(tmp_path):
    from shortforge.models import Transcript
    media = MediaInfo(duration=20, width=1080, height=1920, fps=30)
    plan = build_plan(get_brand("danny_cole"), [get_platform("tiktok")], media, Transcript(backend="none"),
                      Analysis(), [], tmp_path)
    assert plan.reframe == "center_crop" and not plan.captions_enabled
    assert plan.output_duration <= get_brand("danny_cole").pacing.target_duration + 0.01


def _env(n, loud):
    """10 ms envelope: -60 dB room tone, -20 dB where (start, end) seconds in `loud`."""
    return [-20.0 if any(a <= i * 0.01 < b for a, b in loud) else -60.0 for i in range(n)]


def test_snap_to_silence_extends_early_word_end_and_keeps_breath():
    from shortforge.models import Span, Word
    from shortforge.planner import snap_to_silence
    env = _env(500, [(1.0, 2.4)])                 # speech really ends at 2.4 s
    words = [Word(text="hello", start=1.05, end=1.6), Word(text="there", start=1.7, end=2.2)]  # ASR: 2.2
    sp, warn = snap_to_silence(Span(start=1.05, end=2.2), env, words=words, tail=0.3)
    assert 0.6 <= sp.start <= 1.0                 # cut lands in silence before the first word
    assert sp.end >= 2.4 + 0.25                   # true tail kept plus breathing room
    assert not warn


def test_snap_to_silence_respects_clip_bounds_and_next_word():
    from shortforge.models import Span, Word
    from shortforge.planner import snap_to_silence
    env = _env(600, [(0.0, 1.5), (1.8, 3.0)])
    words = [Word(text="a", start=0.0, end=1.4), Word(text="b", start=1.8, end=2.9)]
    sp, warn = snap_to_silence(Span(start=0.0, end=1.4), env, bounds=Span(start=0.0, end=6.0), words=words)
    assert sp.start == 0.0 and sp.end <= 1.8 - 0.03     # stops before the next word
    assert any("mid-word" in w for w in warn)            # speech already under way at the clip start


def test_snap_to_silence_skips_previous_words_real_tail():
    from shortforge.models import Span, Word
    from shortforge.planner import snap_to_silence
    env = _env(500, [(1.0, 1.75), (2.0, 3.0)])     # previous word really rings until 1.75
    words = [Word(text="views", start=1.0, end=1.5), Word(text="but", start=2.0, end=2.9)]  # ASR end 1.5
    sp, _ = snap_to_silence(Span(start=2.0, end=2.9), env, words=words)
    assert 1.75 < sp.start < 2.0


def test_subject_focus_centres_a_mover_on_the_left():
    from shortforge.planner import subject_focus
    w, h = 48, 85
    frames = []
    for k in range(6):  # a block "person" at x 8..16 bobbing up and down; static background
        f = bytearray([60] * (w * h))
        for y in range(40 + (k % 2) * 4, 70 + (k % 2) * 4):
            for x in range(8, 16):
                f[y * w + x] = 200
        frames.append(bytes(f))
    z, fx, fy, sx = subject_focus(frames, w, h)
    assert sx < 0.4 and z > 1.2
    # crop centre lands on the subject
    centre = fx * (1 - 1 / z) + 1 / (2 * z)
    assert abs(centre - sx) < 0.05


def test_frame_group_one_zoom_per_set_and_rejects_outlier_lock():
    from shortforge.reframe import frame_group
    shots = [{"zoom": z, "focus_x": 0.5, "focus_y": 0.5, "subject": (x, 0.5), "height": 0.4, "by": "pose"}
             for z, x in ((1.2, 0.48), (1.4, 0.93), (1.3, 0.52))]
    out = frame_group(shots)
    assert len({s["zoom"] for s in out}) == 1               # seamless: same zoom across the set
    assert out[1]["subject"][0] == 0.52                    # locked onto someone else -> set median
