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


def test_clarity_sharpens_texture_not_sky():
    import cv2
    from shortforge.photo import clarity
    rng = np.random.default_rng(1)
    img = np.zeros((400, 400, 3), np.uint8)
    img[:200] = np.linspace(150, 200, 400, dtype=np.uint8)[None, :, None]      # smooth sky gradient
    img[200:] = cv2.GaussianBlur(rng.integers(0, 255, (200, 400, 3), dtype=np.uint8), (0, 0), 2)
    out = clarity(img)
    lap = lambda a: cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert lap(out[220:]) > lap(img[220:]) * 1.5            # texture got sharper
    assert abs(out[:180].astype(int) - img[:180].astype(int)).max() <= 4   # sky barely touched


def test_granola_is_warm_faded_and_keeps_detail():
    from shortforge.photo import RefGrade, enhance_granola
    rng = np.random.default_rng(3)
    img = (rng.random((120, 90, 3)) * 255).astype(np.uint8)
    img[:40] = (90, 140, 230)                                   # blue sky band
    ref = RefGrade.from_frames([np.full((64, 36, 3), (170, 150, 120), np.uint8)])
    out = enhance_granola(img, ref).astype(int)
    assert out.shape == img.shape
    assert out.min() > 5                                        # faded blacks
    assert out[60:, :, 0].mean() > out[60:, :, 2].mean()       # warm cast
    assert out[60:].std() > 30                                  # texture survives


def test_harmonize_pulls_a_set_together_and_calms_blue_sky():
    import cv2
    from shortforge.photo import harmonize, set_target, _set_stats
    rng = np.random.default_rng(5)
    warm = np.clip(rng.normal((170, 140, 100), 25, (80, 60, 3)), 0, 255).astype(np.uint8)
    cool = np.clip(rng.normal((110, 130, 160), 25, (80, 60, 3)), 0, 255).astype(np.uint8)
    cool[:25] = (60, 120, 235)                                  # deep blue sky
    T = set_target([warm, warm, cool])
    before = abs(_set_stats(cool)["b"] - T["b"])
    out = harmonize(cool, T)
    assert abs(_set_stats(out)["b"] - T["b"]) < before * 0.5    # cast moved most of the way
    lab = cv2.cvtColor(out[:25], cv2.COLOR_RGB2LAB).astype(float)
    assert np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean() < 25   # sky calmed
