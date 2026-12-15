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


def test_match_grade_moves_towards_reference_without_banding():
    import numpy as np
    from shortforge.photo import RefGrade, match_grade
    rng = np.random.default_rng(0)
    warm = np.clip(rng.normal([170, 120, 80], 30, (64, 64, 3)), 0, 255).astype(np.uint8)
    ref = RefGrade.from_frames([warm])
    # a cool photo with a flat, near-white sky over the top half
    img = np.zeros((64, 64, 3), np.float32)
    img[:32] = 0.97
    img[32:] = np.clip(rng.normal([0.3, 0.4, 0.55], 0.08, (32, 64, 3)), 0, 1)
    out = match_grade(img, ref)
    assert out[32:, :, 0].mean() - out[32:, :, 2].mean() > img[32:, :, 0].mean() - img[32:, :, 2].mean()
    assert out[:32].mean() > out[32:].mean() + 0.2   # the white sky stays the brightest part
    assert out[:32].std(axis=(0, 1)).max() < 0.02          # and flat (no posterised bands)
