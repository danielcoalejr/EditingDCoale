from datetime import timedelta

import yaml

from shortforge.config import get_brand, get_platform
from shortforge.models import TrendSignal, TrendSnapshot, utcnow
from shortforge.planner import effective_params
from shortforge.trends import FileProvider, select_signals


def _write(tmp_path, signals):
    (tmp_path / "t.yaml").write_text(yaml.safe_dump({"signals": signals}, default_flow_style=False))


def test_expired_signals_are_dropped_with_warning(tmp_path):
    now = utcnow()
    _write(tmp_path, [
        {"id": "live", "expires_at": (now + timedelta(days=1)).isoformat()},
        {"id": "stale", "expires_at": (now - timedelta(days=1)).isoformat()},
        {"id": "other-brand", "brands": ["danny_cole"], "expires_at": (now + timedelta(days=1)).isoformat()},
    ])
    snap = FileProvider([tmp_path]).fetch("sideline_summit")
    assert [s.id for s in snap.signals] == ["live"]
    assert any("stale" in w for w in snap.warnings)


def test_policy_limits_and_guardrails():
    brand = get_brand("sideline_summit")
    sigs = [TrendSignal(id=f"s{i}", weight=w, avg_shot_length=0.2) for i, w in enumerate([0.1, 0.9, 0.8, 0.7, 0.6])]
    chosen = select_signals(TrendSnapshot(provider="t", signals=sigs), brand)
    assert [s.id for s in chosen] == ["s1", "s2", "s3"]          # min_weight + max_signals
    p = effective_params(brand, [get_platform("tiktok")], chosen)
    lo, hi = brand.pacing.shot_length_range
    assert lo <= p.avg_shot_length <= hi                          # absurd trend clamped


def test_caption_override_only_if_allowed():
    brand = get_brand("sideline_summit")      # allowed: word_pop, karaoke
    p = effective_params(brand, [get_platform("tiktok")], [TrendSignal(id="x", caption_style="minimal")])
    assert p.caption_style == "word_pop"
    p = effective_params(brand, [get_platform("tiktok")], [TrendSignal(id="x", caption_style="karaoke")])
    assert p.caption_style == "karaoke"
