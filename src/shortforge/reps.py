"""Rep detection from pose tracks: cut exercise footage on COMPLETE repetitions.

Input: per-frame landmarks (MediaPipe 33-point layout, [x, y, visibility]) of the main person.
We build two arm signals, normalised by torso length:
  ext   wrist-to-shoulder distance  (presses, pushdowns, extensions)
  lift  wrist height above shoulder (raises, overhead work)
then pick whichever is most periodic, find its period by autocorrelation, and split the set at the
"rest" extreme — the end of the range where the lifter dwells (lockout on a press, bottom on a
raise). One rep = rest -> full range -> rest, which is what reads as a complete movement on screen.
Pure numpy; planner-side editorial choice of WHICH reps lives in the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24


@dataclass
class RepSet:
    signal: str                 # "ext" or "lift"
    period: float               # seconds per rep
    strength: float             # autocorrelation at the period (0..1; > ~0.3 is a clear rhythm)
    reps: list[tuple[float, float]]   # (start, end) seconds, clip-relative, rest -> rest
    rest_is_high: bool


def arm_signals(frames: list[Optional[list]]) -> dict[str, np.ndarray]:
    ext, lift = [], []
    for r in frames:
        if not r:
            ext.append(np.nan)
            lift.append(np.nan)
            continue
        P = np.asarray(r, dtype=float)
        sh = (P[L_SH, :2] + P[R_SH, :2]) / 2
        hp = (P[L_HIP, :2] + P[R_HIP, :2]) / 2
        tl = float(np.linalg.norm(sh - hp)) + 1e-3
        e = [np.linalg.norm(P[w, :2] - P[s, :2]) / tl for w, s in ((L_WR, L_SH), (R_WR, R_SH)) if P[w, 2] > 0.3]
        y = [(P[s, 1] - P[w, 1]) / tl for w, s in ((L_WR, L_SH), (R_WR, R_SH)) if P[w, 2] > 0.3]
        ext.append(float(np.mean(e)) if e else np.nan)
        lift.append(float(np.mean(y)) if y else np.nan)
    return {"ext": np.array(ext), "lift": np.array(lift)}


def _clean(x: np.ndarray, k: int = 3) -> np.ndarray:
    x = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() < 4:
        return np.zeros_like(x)
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    lo, hi = np.percentile(x, [2, 98])          # clip landmark glitches (spikes)
    x = np.clip(x, lo, hi)
    pad = np.pad(x, k, mode="edge")
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(x))])
    return np.convolve(np.pad(med, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def _period(x: np.ndarray, fps: float, lo: float, hi: float) -> tuple[float, float]:
    x = x - x.mean()
    if not np.any(x):
        return 0.0, 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / ac[0]
    a, b = int(lo * fps), min(len(ac) - 1, int(hi * fps))
    if b <= a:
        return 0.0, 0.0
    # first strong local max in range (avoids picking 2x the period)
    best = None
    for i in range(a + 1, b):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and (best is None or ac[i] > ac[best] + 0.05):
            best = i
    if best is None:
        return 0.0, 0.0
    return best / fps, float(ac[best])


def detect_reps(frames: list[Optional[list]], fps: float, window: Optional[tuple[float, float]] = None,
                period_range: tuple[float, float] = (1.0, 5.0)) -> Optional[RepSet]:
    """Reps inside `window` (clip seconds; default whole clip). None when no clear rhythm."""
    sigs = arm_signals(frames)
    a = int((window[0] if window else 0) * fps)
    b = int((window[1] if window else len(frames) / fps) * fps)
    best: Optional[tuple] = None
    for name, raw in sigs.items():
        seg = raw[a:b]
        if np.isnan(seg).mean() > 0.4:
            continue
        x = _clean(seg)
        per, strength = _period(x, fps, *period_range)
        if per and (best is None or strength > best[2]):
            best = (name, x, strength, per)
    if not best or best[2] < 0.15:
        return None
    name, x, strength, per = best
    # rest extreme = where the signal dwells: compare time spent in the top vs bottom quartile band
    q1, q3 = np.percentile(x, [25, 75])
    span = max(q3 - q1, 1e-6)
    high_dwell = np.mean(x > q3 - 0.25 * span)
    low_dwell = np.mean(x < q1 + 0.25 * span)
    rest_high = high_dwell >= low_dwell
    y = x if rest_high else -x
    # rest points = local maxima of y at least 0.6 period apart, prominent enough
    min_gap = int(0.6 * per * fps)
    thr = np.percentile(y, 60)
    cand = [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] >= thr]
    peaks: list[int] = []
    for i in sorted(cand, key=lambda i: -y[i]):
        if all(abs(i - p) >= min_gap for p in peaks):
            peaks.append(i)
    peaks.sort()
    reps = []
    for p, q in zip(peaks, peaks[1:]):
        d = (q - p) / fps
        dip = y[p:q + 1].min()
        if 0.5 * per <= d <= 1.8 * per and (min(y[p], y[q]) - dip) >= 0.5 * span:   # a real full range
            reps.append((round((a + p) / fps, 3), round((a + q) / fps, 3)))
    return RepSet(signal=name, period=round(per, 3), strength=round(strength, 3), reps=reps,
                  rest_is_high=bool(rest_high))
