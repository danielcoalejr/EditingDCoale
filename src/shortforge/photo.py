"""Photo editing for stills used in edits and carousels: per-photo fixes, then one shared look.

    out = enhance(rgb_uint8, Look.warm_film())

Per photo (fixes, so a set shot across a day cuts together):
  * exposure matched to a target mid-grey (gain clamped, never a blow-out)
  * highlight shoulder + shadow lift (recovers skies and shade)
  * colour cast: only the green/magenta axis is neutralised, so golden-hour warmth survives
  * clarity: CLAHE on lightness, blended in gently; light unsharp mask
Shared look (the vibe; parameters live in Look, not in code paths):
  * faded film curve (lifted blacks, rolled-off whites), split tone (teal shadows / warm highlights)
  * hue-targeted saturation (warmer oranges, calmer cyan skies) and overall saturation
Pure numpy + OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Look:
    black: float = 0.065           # lifted blacks (faded)
    white: float = 0.955           # rolled-off whites
    shadow_tint: tuple[float, float, float] = (-0.025, 0.012, 0.03)    # RGB push in shadows (teal)
    highlight_tint: tuple[float, float, float] = (0.055, 0.02, -0.05)  # RGB push in highlights (warm)
    saturation: float = 0.9
    warm_sat: float = 1.18         # oranges / yellows
    sky_sat: float = 0.62          # cyan / blue: calm the deep iPhone sky
    sky_hue_shift: float = -12.0   # degrees: blue sky leans teal
    contrast: float = 1.03
    green_sat: float = 1.0         # greens (foliage)
    green_hue_shift: float = 0.0   # degrees: negative pulls greens toward olive / yellow

    @classmethod
    def warm_film(cls) -> "Look":
        return cls()

    @classmethod
    def ref_finish(cls) -> "Look":
        """Light finish after match_grade: pale teal skies, richer golds, no extra fade."""
        return cls(black=0.02, white=0.97, shadow_tint=(0, 0.004, 0.008), highlight_tint=(0.015, 0.008, -0.012),
                   saturation=1.0, warm_sat=1.2, sky_sat=0.5, sky_hue_shift=-16.0, contrast=1.02)

    @classmethod
    def golden_finish(cls) -> "Look":
        """Gentle finish for golden-hour sets: keeps the natural pink/orange glow and skin tones."""
        return cls(black=0.025, white=0.975, shadow_tint=(0.0, 0.004, 0.014), highlight_tint=(0.03, 0.012, -0.012),
                   saturation=0.98, warm_sat=1.0, sky_sat=0.7, sky_hue_shift=-8.0, contrast=1.03)

    @classmethod
    def granola(cls) -> "Look":
        """Vintage hiking film: faded warm blacks, cream highlights, olive greens, dusty teal skies."""
        return cls(black=0.09, white=0.93, shadow_tint=(0.02, 0.01, -0.015), highlight_tint=(0.055, 0.035, -0.05),
                   saturation=0.85, warm_sat=1.15, sky_sat=0.5, sky_hue_shift=-16.0, contrast=1.08,
                   green_sat=0.72, green_hue_shift=-20.0)

    @classmethod
    def neutral(cls) -> "Look":
        return cls(black=0.0, white=1.0, shadow_tint=(0, 0, 0), highlight_tint=(0, 0, 0),
                   saturation=1.0, warm_sat=1.0, sky_sat=1.0, sky_hue_shift=0.0, contrast=1.0)


def _lum(x: np.ndarray) -> np.ndarray:
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def fix(rgb: np.ndarray, target_mid: float = 0.45, clarity: float = 0.35) -> np.ndarray:
    """Per-photo corrections. rgb: HxWx3 uint8 -> float32 0..1."""
    import cv2
    x = rgb.astype(np.float32) / 255.0
    # colour cast: neutralise green/magenta only, measured on mid-tones
    L = _lum(x)
    m = (L > 0.2) & (L < 0.8)
    if m.mean() > 0.05:
        r, g, b = (x[..., i][m].mean() for i in range(3))
        gm = g - (r + b) / 2                              # >0 green cast, <0 magenta
        x[..., 1] -= 0.6 * gm
    # exposure: scale so the median luminance lands on target (in a gamma-ish space)
    med = float(np.median(_lum(np.clip(x, 0, 1))))
    gain = float(np.clip((target_mid / max(med, 1e-3)) ** 0.8, 0.8, 1.35))
    x = x * gain
    # highlight shoulder (soft knee from 0.75) + shadow lift
    k = 0.75
    over = np.maximum(x - k, 0)
    x = np.where(x > k, k + (1 - k) * (1 - np.exp(-over / (1 - k))), x)
    x = x + 0.06 * (1 - x) * np.exp(-x / 0.12)          # lifts only the deepest shadows
    x = np.clip(x, 0, 1)
    # clarity: CLAHE on L of Lab, blended
    if clarity > 0:
        lab = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        cl = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[..., 0])
        lab[..., 0] = (lab[..., 0] * (1 - clarity) + cl * clarity).astype(np.uint8)
        x = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return x


def apply_look(x: np.ndarray, look: Look) -> np.ndarray:
    import cv2
    # hue-targeted saturation in HSV (OpenCV float HSV: H 0..360)
    hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    warm = np.exp(-((h - 32) / 22) ** 2)                  # oranges/yellows around 32 deg
    sky = np.exp(-((h - 205) / 30) ** 2)                  # cyan/blue around 205 deg
    green = np.exp(-((h - 100) / 35) ** 2)                # foliage around 100 deg
    hsv[..., 0] = np.mod(h + look.sky_hue_shift * sky + look.green_hue_shift * green, 360)
    hsv[..., 1] = np.clip(s * look.saturation * (1 + (look.warm_sat - 1) * warm) * (1 + (look.sky_sat - 1) * sky)
                          * (1 + (look.green_sat - 1) * green), 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    # contrast around mid-grey, then the faded film curve
    x = np.clip((x - 0.5) * look.contrast + 0.5, 0, 1)
    x = look.black + (look.white - look.black) * x
    # split tone weighted by luminance
    L = _lum(x)[..., None]
    sh = np.clip(1 - L / 0.5, 0, 1)
    hi = np.clip((L - 0.5) / 0.5, 0, 1)
    x = x + sh * np.array(look.shadow_tint, np.float32) + hi * np.array(look.highlight_tint, np.float32)
    return np.clip(x, 0, 1)


def sharpen(x: np.ndarray, amount: float = 0.35, radius: float = 1.4) -> np.ndarray:
    import cv2
    blur = cv2.GaussianBlur(x, (0, 0), radius)
    return np.clip(x + amount * (x - blur), 0, 1)


def enhance(rgb: np.ndarray, look: Look | None = None) -> np.ndarray:
    x = fix(rgb)
    x = apply_look(x, look or Look.warm_film())
    x = sharpen(x, radius=max(1.0, rgb.shape[1] / 2600))
    return (x * 255 + 0.5).astype(np.uint8)


def enhance_file(src: Path, dst: Path, look: Look | None = None, quality: int = 95) -> Path:
    import cv2
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {src}")
    out = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), look)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return dst


@dataclass
class RefGrade:
    """A reference edit's colour, measured from its frames, so a set of photos can be graded to match it.

    L_q: lightness quantiles (0..100 percent, 101 values) — the tone curve to match.
    ab: mean a/b in shadow / mid / highlight bands — the split tone.
    chroma: mean chroma — overall saturation."""
    L_q: list
    ab: list
    chroma: float

    @classmethod
    def from_frames(cls, frames: list[np.ndarray]) -> "RefGrade":
        """frames: RGB uint8."""
        L, A, B = _lab_stack(frames)
        q = np.percentile(L, np.arange(101)).tolist()
        ab = [[float((w * A).sum() / w.sum()), float((w * B).sum() / w.sum())] for w in _soft_bands(L)]
        return cls(q, ab, float(np.hypot(A, B).mean()))


def _lab_stack(frames: list[np.ndarray]):
    import cv2
    labs = [cv2.cvtColor(f.astype(np.float32) / 255.0 if f.dtype == np.uint8 else f, cv2.COLOR_RGB2LAB).reshape(-1, 3)
            for f in frames]
    lab = np.concatenate(labs)
    return lab[:, 0], lab[:, 1], lab[:, 2]


def _soft_bands(L: np.ndarray):
    """Shadow / mid / highlight weights (sum to 1) centred on L = 17, 50, 83."""
    w = [np.exp(-((L - c) / 20.0) ** 2) for c in (17.0, 50.0, 83.0)]
    tot = w[0] + w[1] + w[2] + 1e-6
    return [x / tot for x in w]


def match_grade(x: np.ndarray, ref: RefGrade, strength: float = 0.85, tone: float = 0.6) -> np.ndarray:
    """Grade float RGB (0..1) towards a reference: tone curve by quantile mapping, then each tonal band's
    colour cast and the overall chroma. strength blends with the input."""
    import cv2
    lab = cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    src_q = np.percentile(L, np.arange(101))
    # tied quantiles (a blown sky, a black night) map to the mean of the reference values they span,
    # so a flat white sky stays bright instead of landing on the first tied quantile
    xs, inv = np.unique(np.round(src_q, 2), return_inverse=True)
    ys = np.array([np.mean(np.asarray(ref.L_q)[inv == i]) for i in range(len(xs))])
    g = np.linspace(0.0, 100.0, 201)
    f = np.interp(g, xs, ys) if len(xs) > 1 else g.copy()
    # limit the curve's slope: stretching a narrow range (a hazy white sky) posterises into bands
    d = np.clip(np.diff(f), 0.4 * 0.5, 1.6 * 0.5)
    f2 = np.concatenate([[0.0], np.cumsum(d)])
    f2 = np.clip(f2 + float(np.mean(f - f2)), 0.0, 100.0)
    L2 = np.interp(L, g, f2)
    # night / very dark photos keep their mood: don't stretch them to the reference's daylight curve
    dark = float(np.clip((src_q[50] - 12.0) / 25.0, 0.0, 1.0))
    tone = tone * dark
    strength = strength * (0.3 + 0.7 * dark)
    c = np.hypot(A, B).mean()
    k = float(np.clip(ref.chroma / max(c, 1e-3), 0.7, 1.4))
    A2, B2 = A * k, B * k
    # split tone: soft tonal weights so the shift varies smoothly with lightness (no banding)
    W = _soft_bands(L2)
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    for w, (ra, rb) in zip(W, ref.ab):
        sw = w.sum()
        if sw > 1:
            dA += w * (ra - float((w * A2).sum() / sw))
            dB += w * (rb - float((w * B2).sum() / sw))
    dA, dB = (A2 - A) + dA, (B2 - B) + dB
    out = np.dstack([L + tone * (L2 - L), A + strength * dA, B + strength * dB]).astype(np.float32)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1)


def vintage(x: np.ndarray, vignette: float = 0.32, halation: float = 0.22, fade: float = 0.05,
            warmth: float = 0.03, soften: float = 0.25) -> np.ndarray:
    """Rustic vintage finish on float RGB: warm halation glow around highlights, brown-lifted blacks,
    a slightly soft lens and a vignette. Grain is added on the video encode."""
    import cv2
    H, W = x.shape[:2]
    r = max(2.0, W / 120)
    # halation: blurred highlights bleed back warm (red/orange) like film
    L = _lum(x)
    hi = np.clip((L - 0.7) / 0.3, 0, 1)[..., None] * x
    glow = cv2.GaussianBlur(hi, (0, 0), r * 2)
    x = x + halation * glow * np.array([1.0, 0.55, 0.25], np.float32)
    # soft vintage lens
    x = x * (1 - soften) + cv2.GaussianBlur(x, (0, 0), max(0.8, W / 2400)) * soften
    # brown lifted blacks and a warm cast
    x = fade * np.array([1.0, 0.82, 0.62], np.float32) + (1 - fade) * x
    x = x + warmth * np.array([1.0, 0.35, -0.6], np.float32) * (1 - np.abs(L[..., None] - 0.5) * 2)
    # vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = ((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) / 0.5
    x = x * (1 - vignette * np.clip(d, 0, 1) ** 1.3)[..., None]
    return np.clip(x, 0, 1)


def enhance_golden(rgb: np.ndarray, ref: RefGrade) -> np.ndarray:
    """A lighter take on the reference: a third of its grade, a golden finish and a soft vintage
    film feel, so sunset light and skin stay natural."""
    x = fix(rgb, clarity=0.2)
    x = match_grade(x, ref, strength=0.35, tone=0.3)
    x = apply_look(x, Look.golden_finish())
    x = vintage(sharpen(x, amount=0.2, radius=max(1.0, rgb.shape[1] / 2600)),
                vignette=0.28, halation=0.25, fade=0.04, warmth=0.015, soften=0.15)
    return (x * 255 + 0.5).astype(np.uint8)


def enhance_granola(rgb: np.ndarray, ref: RefGrade) -> np.ndarray:
    """Vintage hiking / 'granola' film look that keeps detail: clarity first, a light pull toward the
    reference, then faded warm film colour, olive greens, halation, a soft vignette and a final crisp-up."""
    x = fix(rgb, clarity=0.3)
    x = match_grade(x, ref, strength=0.3, tone=0.25)
    x = apply_look(x, Look.granola())
    x = vintage(x, vignette=0.36, halation=0.32, fade=0.06, warmth=0.045, soften=0.08)
    x = sharpen(x, amount=0.35, radius=max(1.0, rgb.shape[1] / 2400))
    return (x * 255 + 0.5).astype(np.uint8)


def enhance_to_ref(rgb: np.ndarray, ref: RefGrade, strength: float = 0.85,
                   look: Look | None = None, rustic: bool = False) -> np.ndarray:
    """Fix, match the reference's tone and colour, then an optional finishing look (e.g. calmer skies)."""
    x = fix(rgb, clarity=0.25)
    x = match_grade(x, ref, strength)
    if look is not None:
        x = apply_look(x, look)
    if rustic:
        x = vintage(sharpen(x, amount=0.2, radius=max(1.0, rgb.shape[1] / 2600)))
    else:
        x = sharpen(x, radius=max(1.0, rgb.shape[1] / 2600))
    return (x * 255 + 0.5).astype(np.uint8)


def clarity(bgr: np.ndarray, long_side: int = 2000) -> np.ndarray:
    """Crisp up a soft photo (hair, eyes, rock) without banding smooth sky.

    Downsizes to ``long_side`` (still above the 1080px output), sharpens at two
    radii only where there is texture, and dithers the flat areas so a later
    grade can't posterise them.
    """
    import cv2

    h, w = bgr.shape[:2]
    k = min(1.0, long_side / max(h, w))
    x = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else bgr
    f = x.astype(np.float32)
    g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 6) - cv2.GaussianBlur(g, (0, 0), 6) ** 2, 0))
    m = np.clip((sd - 2) / 6, 0, 1)[..., None]
    d = 0.8 * (f - cv2.GaussianBlur(f, (0, 0), 1.3)) + 0.25 * (f - cv2.GaussianBlur(f, (0, 0), 5))
    n = np.random.default_rng(0).normal(0, 0.8, f.shape).astype(np.float32)
    return np.clip(f + m * d + (1 - m) * n + 0.5, 0, 255).astype(np.uint8)


def _set_stats(rgb: np.ndarray) -> dict:
    import cv2
    small = cv2.resize(rgb, (240, int(240 * rgb.shape[0] / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    ch = np.hypot(lab[:, 1] - 128, lab[:, 2] - 128)
    return {"L": float(lab[:, 0].mean()), "a": float(lab[:, 1].mean()), "b": float(lab[:, 2].mean()),
            "chroma": float(ch.mean()), "sd": float(lab[:, 0].std())}


def harmonize(rgb: np.ndarray, target: dict, colour: float = 0.7, light: float = 0.6,
              sky_cap: float = 22.0) -> np.ndarray:
    """Pull one graded photo toward a shared palette so a set reads as one roll of film: overall
    warmth/tint (a, b), colourfulness (chroma), brightness and contrast all move part way to the
    set's target, and any deep blue sky is calmed to the set's dusty sky (chroma capped at sky_cap)."""
    import cv2
    st = _set_stats(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    # colourfulness, then cast
    k = 1 + colour * (target["chroma"] / max(1e-3, st["chroma"]) - 1)
    a, b = a * k, b * k
    a += colour * (target["a"] - st["a"]) 
    b += colour * (target["b"] - st["b"])
    # deep blue sky -> dusty sky
    hue = np.degrees(np.arctan2(b, a)) % 360
    blue = np.exp(-((hue - 270) / 35) ** 2) * np.clip((L - 90) / 60, 0, 1)
    c = np.hypot(a, b)
    cap = np.where(c > sky_cap, sky_cap / np.maximum(c, 1e-3), 1.0)
    f = 1 - blue * (1 - cap)
    a, b = a * f, b * f
    # brightness and contrast around the mean
    sd_k = 1 + light * (target["sd"] / max(1e-3, st["sd"]) - 1)
    L = (L - st["L"]) * sd_k + st["L"] + light * (target["L"] - st["L"])
    out = np.stack([np.clip(L, 0, 255), np.clip(a + 128, 0, 255), np.clip(b + 128, 0, 255)], -1)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2RGB)


def set_target(images: list) -> dict:
    """The shared palette for a set: the median of each photo's stats."""
    stats = [_set_stats(x) for x in images]
    return {k: float(np.median([s[k] for s in stats])) for k in stats[0]}
