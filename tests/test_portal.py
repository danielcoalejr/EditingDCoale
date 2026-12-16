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
