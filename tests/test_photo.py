import numpy as np

from shortforge.photo import Look, enhance, fix


def test_fix_lifts_dark_photo_and_keeps_range():
    dark = np.full((64, 48, 3), 40, np.uint8)
    out = fix(dark)
    assert out.min() >= 0 and out.max() <= 1
    assert out.mean() > dark.mean() / 255


def test_enhance_shape_and_faded_blacks():
    rgb = np.zeros((60, 40, 3), np.uint8)
    rgb[:, 20:] = 255
    out = enhance(rgb, Look.warm_film())
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert out[:, :10].mean() > 5          # blacks lifted (faded film)


def test_neutral_look_keeps_greys_grey():
    grey = np.full((32, 32, 3), 128, np.uint8)
    out = enhance(grey, Look.neutral()).astype(int)
    assert abs(out[..., 0] - out[..., 2]).max() <= 3
