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
