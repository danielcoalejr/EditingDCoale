import sys

from shortforge.config import get_brand, get_platform
from shortforge.models import Analysis, MediaInfo
from shortforge.planner import build_plan
from shortforge.skills import registry

from .conftest import make_transcript


def test_every_stage_maps_to_a_distinct_skill():
    skills = [c.skill for c in registry.STAGE_CONTRACTS.values()]
    assert len(skills) == len(set(skills)) == 10


def test_command_mode_contract_roundtrip(tmp_path, monkeypatch):
    """A fake 'Claude Shorts' CLI picks 20-24s; the planner must honour it."""
    script = tmp_path / "fake_skill.py"
    script.write_text(
        "import json,sys\n"
        "inp=json.load(open(sys.argv[1]))\n"
        "assert 'transcript' in inp and 'target_duration' in inp\n"
        "json.dump({'segments':[{'start':20.0,'end':24.0,'score':9}]}, open(sys.argv[2],'w'))\n")
    settings = {"skills": {"highlight": {"skill": "claude-shorts", "mode": "command", "verified": True,
                                         "command": f"{sys.executable} {script} {{input}} {{output}}"}}}
    monkeypatch.setattr(registry, "load_settings", lambda: settings)
    t = make_transcript([(i * 4.0, f"line {i} has a few words here") for i in range(10)])
    media = MediaInfo(duration=60, width=1920, height=1080, fps=30)
    plan = build_plan(get_brand("sideline_summit"), [get_platform("tiktok")], media, t, Analysis(), [], tmp_path)
    assert min(c.start for c in plan.cuts) >= 19.5 and max(c.end for c in plan.cuts) <= 24.5
    assert any("claude-shorts" in r for r in plan.rationale)


def test_failed_skill_falls_back_to_builtin(tmp_path, monkeypatch):
    settings = {"skills": {"highlight": {"mode": "command", "command": "false"}}}
    monkeypatch.setattr(registry, "load_settings", lambda: settings)
    t = make_transcript([(0.0, "nobody saw this trade coming")])
    media = MediaInfo(duration=10, width=1920, height=1080, fps=30)
    plan = build_plan(get_brand("sideline_summit"), [get_platform("tiktok")], media, t, Analysis(), [], tmp_path)
    assert plan.cuts and any("builtin" in r for r in plan.rationale)
