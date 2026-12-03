import math

from shortforge.models import Cut, EditPlan


def _frames(period=2.0, fps=12, secs=12.0, rest_high=True):
    """Synthetic press: wrists move away from / back to the shoulders, dwelling at lockout."""
    out = []
    for i in range(int(secs * fps)):
        t = i / fps
        ph = (t % period) / period
        ext = 0.9 if ph < 0.35 else 0.9 - 0.6 * math.sin(math.pi * (ph - 0.35) / 0.65)  # dwell at top
        if not rest_high:
            ext = 1.2 - ext
        P = [[0.5, 0.5, 0.0]] * 33
        P = [list(p) for p in P]
        P[11] = [0.45, 0.40, 0.9]; P[12] = [0.55, 0.40, 0.9]      # shoulders
        P[23] = [0.46, 0.70, 0.9]; P[24] = [0.54, 0.70, 0.9]      # hips (torso 0.30)
        P[15] = [0.45, 0.40 - ext * 0.30, 0.9]; P[16] = [0.55, 0.40 - ext * 0.30, 0.9]   # wrists
        out.append(P)
    return out


def test_detect_reps_finds_period_and_complete_reps():
    from shortforge.reps import detect_reps
    r = detect_reps(_frames(period=2.0), fps=12)
    assert r is not None and abs(r.period - 2.0) < 0.25
    assert r.rest_is_high                      # lockout is where the lifter dwells
    assert len(r.reps) >= 3
    for a, b in r.reps:
        assert 1.5 <= b - a <= 2.6             # one full cycle each


def test_cut_speed_changes_output_duration():
    p = EditPlan(brand="x", cuts=[Cut(start=0, end=3.0, speed=1.5), Cut(start=5, end=6)])
    assert abs(p.output_duration - 3.0) < 1e-6


def test_sfx_synthesised(tmp_path, monkeypatch):
    from shortforge import sfx
    monkeypatch.setattr(sfx, "SFX_DIR", tmp_path)
    for n in ("pop", "boing", "slide_down"):
        p = sfx.get(n)
        assert p.exists() and p.stat().st_size > 1000
