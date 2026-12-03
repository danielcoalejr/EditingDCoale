from shortforge.captions import ass_color, ass_time, build_ass, chunk_words, remap_words, srt_time
from shortforge.config import get_brand, get_platform
from shortforge.models import Cut, EditPlan

from .conftest import make_transcript


def test_ass_color_is_bgr_with_alpha():
    assert ass_color("#FFC400") == "&H0000C4FF"
    assert ass_color("#000000", 0.5) == "&H80000000"


def test_time_formats():
    assert ass_time(3725.456) == "1:02:05.46"
    assert srt_time(3725.456) == "01:02:05,456"


def test_remap_words_follows_cut_order_and_speed():
    t = make_transcript([(0.0, "one two"), (10.0, "three four")], word_dur=0.4, gap=0.1)
    plan = EditPlan(brand="x", speed=2.0, cuts=[Cut(start=10.0, end=11.0), Cut(start=0.0, end=1.0)])
    out = remap_words(t.all_words(), plan)
    assert [w.text for w in out] == ["three", "four", "one", "two"]
    assert out[0].start == 0.0 and abs(out[2].start - 0.5) < 1e-6   # second cut starts at 1.0s/2


def test_chunks_break_on_reorder_jump():
    t = make_transcript([(0.0, "a b c d e f")], word_dur=0.2, gap=0.0)
    plan = EditPlan(brand="x", cuts=[Cut(start=0.6, end=1.2), Cut(start=0.0, end=0.6)])
    chunks = chunk_words(remap_words(t.all_words(), plan), 10, plan)
    assert len(chunks) == 2


def test_build_ass_respects_safe_zone_and_styles():
    brand, plat = get_brand("sideline_summit"), get_platform("tiktok")
    t = make_transcript([(0.0, "nobody is ready for this trade")])
    plan = EditPlan(brand=brand.id, cuts=[Cut(start=0.0, end=3.0)], caption_style="word_pop")
    ass = build_ass(plan, t, brand, plat)
    assert "PlayResY: 1920" in ass
    assert "NOBODY" in ass  # uppercase brand
    for line in ass.splitlines():
        if line.startswith("Dialogue") and "\\pos(" in line:
            y = int(line.split("\\pos(")[1].split(")")[0].split(",")[1])
            assert plat.safe_zone.top < y < plat.height - plat.safe_zone.bottom
    plan.caption_style = "karaoke"
    assert "\\kf" in build_ass(plan, t, brand, plat)


def test_stats_card_and_label_overlays():
    from shortforge.models import TextOverlay
    brand, plat = get_brand("danny_cole"), get_platform("tiktok")
    plan = EditPlan(brand=brand.id, cuts=[Cut(start=0.0, end=10.0)], captions_enabled=False, text_overlays=[
        TextOverlay(text="MILE 1", start=1, end=3, kind="label"),
        TextOverlay(text="3.00 mi\n9:00 /mi pace", start=6, end=10, kind="stats")])
    ass = build_ass(plan, make_transcript([(0.0, "hi")]), brand, plat)
    stats = next(l for l in ass.splitlines() if l.startswith("Dialogue: 3"))
    assert "3.00 mi\\N9:00 /mi pace" in stats
    y = int(stats.split("\\pos(")[1].split(")")[0].split(",")[1])
    assert y < plat.height * 0.4                       # card stays in the upper part of the frame
    assert any("\\fs" in l and "MILE 1" in l for l in ass.splitlines())


def test_no_captions_on_flash_shots_and_reveal_is_one_colour():
    brand, plat = get_brand("danny_cole"), get_platform("tiktok")
    t = make_transcript([(0.0, "hello there friend")], word_dur=0.3, gap=0.0)
    plan = EditPlan(brand=brand.id, caption_style="reveal",
                    cuts=[Cut(start=0.0, end=0.1, role="flash"), Cut(start=0.0, end=1.0)])
    words = remap_words(t.all_words(), plan)
    assert words and all(w.cut_index == 1 for w in words) and words[0].start >= 0.1
    ass = build_ass(plan, t, brand, plat)
    assert "\\alpha&HFF&" in ass and "\\c&" not in ass      # hidden-until-spoken, no colour switches
