import math

from shortforge.portal import PortalStyle, window_scale


def test_window_shrinks_and_vanishes():
    st = PortalStyle()
    assert math.isclose(window_scale(0, st), st.first_scale)
    assert window_scale(0.5, st) < window_scale(0.1, st)
    linger = math.log(st.first_scale / st.min_scale) / st.decay
    assert window_scale(linger + 0.01, st) < st.min_scale
