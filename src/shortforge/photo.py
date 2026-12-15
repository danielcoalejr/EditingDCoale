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

    @classmethod
    def warm_film(cls) -> "Look":
        return cls()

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
    hsv[..., 0] = np.mod(h + look.sky_hue_shift * sky, 360)
    hsv[..., 1] = np.clip(s * look.saturation * (1 + (look.warm_sat - 1) * warm) * (1 + (look.sky_sat - 1) * sky), 0, 1)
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
