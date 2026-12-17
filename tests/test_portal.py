import math

from shortforge.portal import PortalStyle, window_scale


def test_window_shrinks_and_vanishes():
    st = PortalStyle()
    assert math.isclose(window_scale(0, st), st.first_scale)
    assert window_scale(0.5, st) < window_scale(0.1, st)
    linger = math.log(st.first_scale / st.min_scale) / st.decay
    assert window_scale(linger + 0.01, st) < st.min_scale


def test_still_reframe_places_focus_and_pulls_out(tmp_path):
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, _StillReader
    img = np.zeros((400, 600, 3), np.uint8)
    cv2.circle(img, (450, 200), 12, (255, 255, 255), -1)   # a bright dot at (0.75, 0.5)
    p = tmp_path / "dot.jpg"
    cv2.imwrite(str(p), img)
    st = PortalStyle(width=90, height=160, fps=10)
    r = _StillReader(Shot(p, 0, 1.0, focus_x=0.75, focus_y=0.5, push=-0.1, zoom=1.5,
                          place=(0.5, 0.5)), 1.0, st)
    first = r.next()
    ys, xs = np.nonzero(first.max(axis=2) > 128)
    assert abs(xs.mean() / 90 - 0.5) < 0.1 and abs(ys.mean() / 160 - 0.5) < 0.1
    for _ in range(12):
        last = r.next()
    assert (last.max(axis=2) > 128).sum() < (first.max(axis=2) > 128).sum()   # pulled out: dot shrinks


def test_flow_moves_vary_every_cut():
    from shortforge.portal import flow_moves
    m = flow_moves(27)
    assert len(m) == 27
    for a, b in zip(m, m[1:]):
        assert a["pan"] != b["pan"] and a["push"] != b["push"]


def test_still_reader_never_streaks_at_small_sizes(tmp_path):
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, _StillReader
    for w, h in ((3000, 4000), (4032, 3024), (1000, 1333)):
        img = np.repeat(np.linspace(0, 255, h, dtype=np.float32)[:, None, None], w, 1).repeat(3, 2).astype(np.uint8)
        p = tmp_path / f"{w}x{h}.jpg"
        cv2.imwrite(str(p), img)
        for face_y in (0.2, 0.5, 0.9):
            r = _StillReader(Shot(p, 0, 1, focus_y=face_y, push=0.07, place=(0.5, 0.62)), 1.0,
                             PortalStyle(width=216, height=384, fps=10))
            f = r.next()
            assert f.shape == (384, 216, 3)
            assert float(f[-1].mean()) - float(f[0].mean()) > 40   # a gradient, not one row stretched


def test_bloom_grows_and_blends(tmp_path):
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, render_bloom, bloom_mask
    m = bloom_mask(40, 60, 10)
    assert m[0, 0, 0] == 0 and m[20, 30, 0] == 1 and 0 < m[3, 30, 0] < 1   # soft edge, solid middle
    a = np.zeros((320, 180, 3), np.uint8); a[:] = (200, 60, 40)
    b = np.zeros((320, 180, 3), np.uint8); b[:] = (40, 80, 200)
    pa, pb = tmp_path / "a.png", tmp_path / "b.png"
    cv2.imwrite(str(pa), cv2.cvtColor(a, cv2.COLOR_RGB2BGR)); cv2.imwrite(str(pb), cv2.cvtColor(b, cv2.COLOR_RGB2BGR))
    st = PortalStyle(width=180, height=320, fps=10, grade="")
    out = render_bloom([Shot(pa, 0, 1.0), Shot(pb, 0, 1.0)], tmp_path / "o.mp4", st, grow=0.6)
    cap = cv2.VideoCapture(str(out)); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(int))
    early, mid, late = fr[11], fr[13], fr[18]
    assert abs(early[5, 5] - [200, 60, 40]).max() < 30           # corners still the old photo early on
    assert early[160, 90, 2] < 170                               # new window starts tinted toward the old colours
    assert mid[160, 90, 2] > early[160, 90, 2]                   # ...and its own colour returns as it grows
    assert abs(late[5, 5] - [40, 80, 200]).max() < 30            # fully grown: the new photo fills the frame


def test_nested_windows_leave_together(tmp_path):
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, render_portal
    cols = [(220, 30, 30), (30, 220, 30), (30, 30, 220)]
    paths = []
    for i, c in enumerate(cols):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), np.full((640, 360, 3), c[::-1], np.uint8)); paths.append(p)
    st = PortalStyle(width=360, height=640, fps=10, first_scale=0.6, decay=1.2, min_scale=0.07, depth=6, grade="")
    shots = [Shot(p, 0, 1.0, window=(0.5, 0.5)) for p in paths]

    def red_at(nested, t=2.9):
        out = render_portal(shots, tmp_path / f"o{nested}.mp4", st, nested=nested, vanish=0.004)
        cap = cv2.VideoCapture(str(out)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 10))
        f = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB).astype(int)
        green = ((f[..., 1] > 150) & (f[..., 0] < 100)).sum()
        red = ((f[..., 0] > 150) & (f[..., 1] < 100) & (f[..., 2] < 100)).sum()
        return red, green

    red_old, green_old = red_at(False)
    red_new, green_new = red_at(True)
    assert green_old > 0 and red_old == 0      # old rule: the inner photo already popped out
    assert green_new > 0 and red_new > 0       # nested: it is still inside its window


def test_window_holds_then_shrinks_to_nothing():
    st = PortalStyle(first_scale=0.6, life=1.6, shape=2.2)
    s = [window_scale(a, st) for a in (0, 0.4, 0.8, 1.2, 1.5, 1.6, 2.0)]
    assert s[1] > 0.55                                  # holds its size at first
    assert all(a > b for a, b in zip(s[:5], s[1:6]))    # always getting smaller
    assert (s[3] - s[4]) > (s[0] - s[1])                # and faster as it goes
    assert s[5] == 0 and s[6] == 0                      # shrinks all the way to nothing


def test_chained_windows_leave_at_the_same_moment(tmp_path):
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, render_portal
    cols = [(220, 30, 30), (30, 220, 30), (30, 30, 220), (220, 220, 30)]
    paths = []
    for i, c in enumerate(cols):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), np.full((640, 360, 3), c[::-1], np.uint8)); paths.append(p)
    st = PortalStyle(width=360, height=640, fps=20, first_scale=0.6, depth=6, life=1.0, shape=2.2, grade="")
    shots = [Shot(p, 0, 1.0, window=(0.5, 0.5)) for p in paths]
    out = render_portal(shots, tmp_path / "o.mp4", st, chain_life=1.8)
    cap = cv2.VideoCapture(str(out)); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(int))
    red = lambda f: ((f[..., 0] > 150) & (f[..., 1] < 100) & (f[..., 2] < 100)).sum()
    green = lambda f: ((f[..., 1] > 150) & (f[..., 0] < 100)).sum()
    # window A (red) opens at 1.0 s, window B (green, holding A) at 2.0 s; both share A's end at 2.8 s
    at = lambda s: fr[int(round(s * 20))]
    assert red(at(2.5)) > 0 and green(at(2.5)) > 0       # nested, both on screen
    assert red(at(2.7)) > 0 and green(at(2.7)) > 0       # inner still there right before the end
    assert red(at(2.9)) == 0 and green(at(2.9)) == 0     # ...and both gone together


def test_ride_inner_window_keeps_its_size_inside_the_outer():
    import cv2
    import numpy as np
    from shortforge.portal import Shot, PortalStyle, render_portal
    cols = [(220, 30, 30), (30, 220, 30), (30, 30, 220)]
    paths = []
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    for i, c in enumerate(cols):
        p = d / f"{i}.png"
        cv2.imwrite(str(p), np.full((640, 360, 3), c[::-1], np.uint8)); paths.append(p)
    st = PortalStyle(width=360, height=640, fps=20, first_scale=0.5, decay=1.0, depth=6, grade="")
    shots = [Shot(p, 0, 1.0, window=(0.5, 0.5)) for p in paths]
    out = render_portal(shots, d / "o.mp4", st, nested=True, ride=True, fade=False, vanish=0.002)
    cap = cv2.VideoCapture(str(out)); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(int))
    red = lambda f: ((f[..., 0] > 150) & (f[..., 1] < 100) & (f[..., 2] < 100)).sum()
    green = lambda f: ((f[..., 1] > 150) & (f[..., 0] < 100)).sum()
    a, b = fr[int(2.2 * 20)], fr[int(2.8 * 20)]
    # inner (red) shrinks only with its container (green): their area ratio stays the same
    ra, rb = red(a) / max(1, green(a) + red(a)), red(b) / max(1, green(b) + red(b))
    assert red(b) > 0 and abs(ra - rb) < 0.05
