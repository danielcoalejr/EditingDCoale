"""Portal montage: every new shot cuts in full screen while the previous frame, with its own window,
shrinks into a box that keeps receding, so the trip builds a tunnel of earlier shots.

    render_portal(shots, out, beats=...)   # shots: [Shot(path, start, dur), ...]

Frames are composited in numpy/OpenCV (the recursion is awkward to express as one ffmpeg graph):
each source is decoded by its own ffmpeg reader (tone-mapped, cropped to 9:16), and the result is
piped to one ffmpeg encode that also applies the grade. Editorial choices (which shots, how long,
the grade) belong to the caller; this module only executes them.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import ffmpeg


@dataclass
class Shot:
    path: Path
    start: float          # source seconds
    dur: float            # seconds on screen as the full-frame shot
    focus_x: float = 0.5  # where to centre the 9:16 crop in a landscape / wider source
    focus_y: float = 0.5
    push: float = 0.08    # stills only: slow push-in over the time the shot is visible (0 = static,
                          # negative = pull-out)
    zoom: float = 1.0     # stills only: reframe tighter than a plain fill (1.5 = crop to two thirds)
    place: tuple[float, float] = (0.5, 0.5)   # where (focus_x, focus_y) lands in the frame (thirds etc.)
    pan: tuple[float, float] = (0.0, 0.0)     # stills only: camera travel over the shot (fraction of frame)
    drift: Optional[tuple[float, float]] = None   # how this shot's window travels as it recedes
    window_size: float = 1.0      # scales the window that opens on this shot (smaller keeps a face clear)
                                                  # (default: PortalStyle.drift)
    window: Optional[tuple[float, float]] = None   # where the previous shot's window sits on THIS shot
                                                   # (put it over sky / background, never a face)


@dataclass
class PortalStyle:
    width: int = 1080
    height: int = 1920
    fps: int = 30
    first_scale: float = 0.86      # the window's size the frame after the cut
    decay: float = 0.95            # per second: scale = first_scale * exp(-decay * age)
    min_scale: float = 0.10        # windows smaller than this are dropped
    depth: int = 4                 # how many nested windows can be visible at once
    centre: tuple[float, float] = (0.5, 0.52)   # where a fresh window sits
    drift: tuple[float, float] = (0.0, 0.14)    # how far it travels as it shrinks (fraction of frame)
    grade: str = ""                # ffmpeg filter chain applied on encode
    life: float = 0.0              # >0: a window holds near first_scale, then shrinks to nothing at this age (s)
    shape: float = 2.2             # with life: how long it holds before collapsing (higher = holds longer)
    step: int = 1                  # hold each composited frame this many frames (3 at 30fps = 10fps stop-motion)


def window_scale(age: float, st: PortalStyle) -> float:
    if st.life > 0:
        u = max(0.0, age) / st.life
        return st.first_scale * max(0.0, 1.0 - u ** st.shape)
    return st.first_scale * math.exp(-st.decay * max(0.0, age))


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


class _StillReader:
    """A photo as a shot: cropped to fill 9:16 around (focus_x, focus_y) placed at `place`, with a
    camera move (push in or out, plus a pan) eased over the shot's life so the still reads as footage.
    EXIF orientation is applied by OpenCV on load."""

    def __init__(self, shot: Shot, dur: float, st: PortalStyle):
        import cv2
        img = cv2.imread(str(shot.path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read image {shot.path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        W, H = st.width, st.height
        h, w = img.shape[:2]
        z = 1.0 + abs(shot.push)
        px, py = shot.pan
        # the largest view (scale z) plus the pan travel must fit inside the photo
        k = max((W * z + abs(px) * W) / w, (H * z + abs(py) * H) / h) * max(1.0, shot.zoom)
        self.big = cv2.resize(img, (max(2, math.ceil(w * k) + 1), max(2, math.ceil(h * k) + 1)),
                              interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        bh, bw = self.big.shape[:2]
        # centre of the view so the focus lands at `place` (at the mid-point of the move)
        zm = 0.5 * (1.0 + z)
        self.cx = shot.focus_x * bw - (shot.place[0] - 0.5) * W * zm
        self.cy = shot.focus_y * bh - (shot.place[1] - 0.5) * H * zm
        self.W, self.H, self.z, self.pan = W, H, z, (px * W, py * H)
        self.pull = shot.push < 0
        self.frames = max(1, int(round(dur * st.fps)))
        self.i = 0

    def next(self) -> np.ndarray:
        import cv2
        u = min(1.0, self.i / self.frames)
        e = 1 - (1 - u) ** 1.7                        # eased: moves first, keeps drifting, settles
        s = (1.0 + (self.z - 1.0) * e) if self.pull else (self.z - (self.z - 1.0) * e)
        cw, ch = self.W * s, self.H * s
        bh, bw = self.big.shape[:2]
        cx = self.cx + (e - 0.5) * self.pan[0]
        cy = self.cy + (e - 0.5) * self.pan[1]
        cw, ch = min(cw, bw), min(ch, bh)           # never ask for more than the photo has
        x0 = int(max(0.0, min(cx - cw / 2, bw - cw)))
        y0 = int(max(0.0, min(cy - ch / 2, bh - ch)))
        self.i += 1
        crop = self.big[y0:y0 + int(round(ch)), x0:x0 + int(round(cw))]
        return cv2.resize(crop, (self.W, self.H), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        pass


def flow_moves(n: int, start_deg: float = 20.0, turn_deg: float = 67.0, pan: float = 0.07,
               push: float = 0.09) -> list[dict]:
    """A varied but continuous set of camera moves for n shots: the pan direction turns a little
    each cut (never the same move twice in a row), push alternates in/out with an occasional pure
    drift, and each window recedes along the direction the next shot is moving, so motion hands
    off from one shot to the next instead of restarting."""
    out = []
    for i in range(n):
        a = math.radians(start_deg + i * turn_deg)
        dx, dy = math.cos(a), math.sin(a) * 0.8
        kind = i % 3
        p = push if kind == 0 else (-push if kind == 1 else 0.035)
        out.append({"pan": (round(pan * dx, 4), round(pan * dy, 4)), "push": p,
                    "drift": (round(-0.10 * dx, 4), round(-0.12 * dy, 4))})
    return out


def _reader(shot: Shot, dur: float, st: PortalStyle):
    return (_StillReader if Path(shot.path).suffix.lower() in IMAGE_EXT else _Reader)(shot, dur, st)


class _Reader:
    """Sequential RGB frames of one shot's source, from `start`, for `dur` seconds (padded with the
    last frame), tone-mapped and cropped/scaled to fill the output frame."""

    def __init__(self, shot: Shot, dur: float, st: PortalStyle):
        info = ffmpeg.probe(shot.path)
        W, H = st.width, st.height
        sdr = ffmpeg.sdr_chain(info.color_transfer)
        vf = ",".join(x for x in [
            sdr,
            f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos",
            f"crop={W}:{H}:(iw-{W})*{shot.focus_x}:(ih-{H})/2",
            f"fps={st.fps}", "format=rgb24"] if x)
        self.n = W * H * 3
        self.shape = (H, W, 3)
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", f"{shot.start:.3f}", "-t", f"{dur:.3f}", "-i", str(shot.path),
             "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.last: Optional[np.ndarray] = None

    def next(self) -> np.ndarray:
        buf = self.p.stdout.read(self.n) if self.p.stdout else b""
        if len(buf) == self.n:
            self.last = np.frombuffer(buf, np.uint8).reshape(self.shape)
        if self.last is None:
            self.last = np.zeros(self.shape, np.uint8)
        return self.last

    def close(self) -> None:
        if self.p.stdout:
            self.p.stdout.close()
        self.p.wait()


def _paste(dst: np.ndarray, src: np.ndarray, s: float, age: float, st: PortalStyle,
           centre: Optional[tuple[float, float]] = None,
           drift: Optional[tuple[float, float]] = None, alpha: float = 1.0) -> None:
    import cv2
    H, W = dst.shape[:2]
    w, h = max(2, int(W * s)), max(2, int(H * s))
    small = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    k = 1.0 - s / st.first_scale                      # 0 fresh -> 1 tiny
    c = centre or st.centre
    if drift is not None:
        dx, dy = drift
    else:
        dx = st.drift[0]
        dy = st.drift[1] if c[1] >= 0.45 else -0.5 * st.drift[1]   # high windows drift up, not into faces
    cx = (c[0] + dx * k) * W
    cy = (c[1] + dy * k) * H
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0 = min(max(0, x0), W - w), min(max(0, y0), H - h)
    if alpha >= 0.999:
        dst[y0:y0 + h, x0:x0 + w] = small
    elif alpha > 0.001:
        roi = dst[y0:y0 + h, x0:x0 + w].astype(np.float32)
        dst[y0:y0 + h, x0:x0 + w] = (roi + (small.astype(np.float32) - roi) * alpha).astype(np.uint8)


def render_portal(shots: list[Shot], out: Path, st: Optional[PortalStyle] = None,
                  audio: Optional[Path] = None, audio_start: float = 0.0, crf: int = 18,
                  match: float = 0.0, nested: bool = False, vanish: float = 0.012,
                  fade: bool = True, ride: bool = False, chain_life: float = 0.0, chain_min: float = 0.6) -> Path:
    """`nested`: a window inside a window is kept for as long as it is visible on screen (its size
    times the size of every window around it) and fades out below `vanish`, so a photo and the
    photos nested in it shrink away together instead of the inner one popping out first.
    `ride` (with nested): once a newer window wraps a window, the inner one stops shrinking on its
    own and only shrinks with its container, so every window recedes at the same steady rate.
    `match` > 0 shifts each receding window's colours toward the shot that replaced it (up to
    that fraction, eased in over 0.4 s), so the tunnel of old photos blends with the new one."""
    st = st or PortalStyle()
    cuts = np.cumsum([0.0] + [s.dur for s in shots])
    # chain_life > 0: windows that are on screen together leave together. A window opened while
    # the previous one is still visible wraps it (the inner one stops shrinking on its own and just
    # rides inside) and inherits its end time, so the pair shrinks off screen at the same moment.
    n_w = len(shots) - 1
    w_open = [float(cuts[j + 1]) for j in range(n_w)]
    w_end: list = []
    for j in range(n_w):
        if j and w_end[j - 1] > w_open[j]:
            w_end.append(max(w_end[j - 1], w_open[j] + chain_min))
        else:
            w_end.append(w_open[j] + chain_life)

    def _wrapped(j: int) -> bool:
        return j + 1 < n_w and w_end[j] > w_open[j + 1]

    def _alive(j: int, t: float) -> bool:
        if t < w_open[j]:
            return False
        if _wrapped(j) and t >= w_open[j + 1]:
            return _alive(j + 1, t)
        return t < w_end[j]

    def _chain_scale(j: int, t: float) -> float:
        tt = min(t, w_open[j + 1]) if _wrapped(j) else t
        u = (tt - w_open[j]) / max(1e-6, w_end[j] - w_open[j])
        return st.first_scale * max(0.0, 1.0 - max(0.0, u) ** st.shape)
    stats = []
    if match > 0:
        for s in shots:
            r = _reader(s, 0.04, st)
            stats.append(_lab_stats(r.next()))
            r.close()
    total = float(cuts[-1])
    # how long each shot stays visible: its own time plus the time its window takes to vanish
    linger = math.log(st.first_scale / st.min_scale) / st.decay
    readers: dict = {}
    enc = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{st.width}x{st.height}", "-r", str(st.fps), "-i", "-"]
    if audio:
        enc += ["-ss", f"{audio_start:.3f}", "-i", str(audio)]
    vf = ",".join(x for x in [st.grade, "format=yuv420p"] if x)
    enc += ["-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-maxrate", "40M", "-bufsize", "80M",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart"]
    enc += (["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"] if audio else [])
    enc += ["-t", f"{total:.3f}", str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    pe = subprocess.Popen(enc, stdin=subprocess.PIPE)
    W_ = st.width
    prev, prev_k = None, -1
    try:
        for f in range(int(round(total * st.fps))):
            t = f / st.fps
            k = int(np.searchsorted(cuts, t, side="right") - 1)
            k = min(k, len(shots) - 1)
            scale_of = {}
            if chain_life > 0:
                live, fade = [k], {}
                j = k - 1
                while j >= 0 and len(live) <= st.depth and _alive(j, t):
                    scale_of[j + 1] = _chain_scale(j, t) * shots[j + 1].window_size
                    live.insert(0, j)
                    j -= 1
            elif nested:
                eff, live, fade = 1.0, [k], {}
                for j in range(k - 1, max(-1, k - 1 - st.depth), -1):
                    age = t - cuts[j + 1]
                    if ride and j + 1 < k:          # wrapped by a newer window: stop shrinking, ride inside it
                        age = cuts[j + 2] - cuts[j + 1]
                    sc = window_scale(age, st) * shots[j + 1].window_size
                    eff *= sc
                    if eff < vanish:
                        break
                    if ride:
                        scale_of[j + 1] = sc
                    live.insert(0, j)
                    if fade:
                        fade[j + 1] = min(1.0, (eff - vanish) / (1.5 * vanish))
            else:
                fade = {}
                live = [j for j in range(max(0, k - st.depth), k + 1)
                        if j == k or window_scale(t - cuts[j + 1], st) >= st.min_scale]
                fade = {}
            for j in live:
                if j not in readers:
                    readers[j] = _reader(shots[j], shots[j].dur + linger + 0.5, st)
            frames = {j: readers[j].next() for j in live}
            if st.step > 1 and f % st.step and f > 0 and prev is not None and k == prev_k:
                pe.stdin.write(prev)
                for j in [j for j in readers if j not in live]:
                    readers.pop(j).close()
                continue
            for j in [j for j in readers if j not in live]:
                readers.pop(j).close()
            img = frames[live[0]].copy()
            for a, b in zip(live, live[1:]):
                nxt = frames[b].copy()
                # window b-1 opened at the cut into b
                age = t - cuts[b]
                if match > 0:
                    img = _toward(img, stats[b - 1], stats[b], match * min(1.0, age / 0.4))
                sc = scale_of.get(b, window_scale(age, st) * shots[b].window_size)
                if sc * W_ < 2:
                    img = nxt
                    continue
                _paste(nxt, img, sc, age, st, shots[b].window, shots[b].drift,
                       alpha=fade.get(b, 1.0))
                img = nxt
            prev, prev_k = img.tobytes(), k
            pe.stdin.write(prev)
    finally:
        for r in readers.values():
            r.close()
        pe.stdin.close()
        pe.wait()
    if pe.returncode:
        raise RuntimeError(f"portal encode failed ({pe.returncode})")
    return out


# --- bloom: the next photo opens small, takes on the current photo's colours, and grows to fill
# the frame while its edges blend in and its own colours return; then it keeps pushing in slowly.

def _lab_stats(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    small = cv2.resize(rgb, (180, 320), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return lab.mean(0), lab.std(0) + 1e-3


def _toward(rgb: np.ndarray, src: tuple, dst: tuple, w: float, keep_light: float = 0.5) -> np.ndarray:
    """Shift rgb's colour statistics from `src` toward `dst` by w (0 = unchanged, 1 = full match).
    Lightness moves only `keep_light` as far, so a bright photo isn't crushed to match a dark one."""
    import cv2
    if w <= 0.01:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = (lab - src[0]) / src[1] * dst[1] + dst[0]
    ww = np.array([w * keep_light, w, w], np.float32)
    lab = lab + (m - lab) * ww
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def bloom_mask(h: int, w: int, feather: float) -> np.ndarray:
    """Alpha for a window: 1 inside, ramping to 0 over `feather` pixels at every edge."""
    if feather < 1:
        return np.ones((h, w, 1), np.float32)
    y = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    x = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    a = np.minimum(y[:, None], x[None, :]) / feather
    a = np.clip(a, 0, 1)
    return (a * a * (3 - 2 * a))[..., None]


def render_bloom(shots: list[Shot], out: Path, st: Optional[PortalStyle] = None,
                 audio: Optional[Path] = None, audio_start: float = 0.0, crf: int = 18,
                 grow: float = 0.6, start_scale: float = 0.28, match: float = 0.85) -> Path:
    """Each shot opens on its cut as a small soft-edged window (at shot.window, default centre),
    colour-matched to the shot underneath, and grows to fill the frame over `grow` seconds while
    the edge feather, opacity and colour match all ease off. The outgoing shot meanwhile drifts a
    little toward the incoming colours, so every hand-off blends. Shots keep their own camera move
    (set push > 0 for a slow push-in)."""
    import cv2
    st = st or PortalStyle()
    W, H = st.width, st.height
    cuts = np.cumsum([0.0] + [s.dur for s in shots])
    total = float(cuts[-1])
    stats = []
    for s in shots:
        r = _reader(s, 0.04, st)
        stats.append(_lab_stats(r.next()))
        r.close()
    enc = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(st.fps), "-i", "-"]
    if audio:
        enc += ["-ss", f"{audio_start:.3f}", "-i", str(audio)]
    vf = ",".join(x for x in [st.grade, "format=yuv420p"] if x)
    enc += ["-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-maxrate", "40M", "-bufsize", "80M",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart"]
    enc += (["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"] if audio else [])
    enc += ["-t", f"{total:.3f}", str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    pe = subprocess.Popen(enc, stdin=subprocess.PIPE)
    readers: dict = {}
    ease = lambda u: 1 - (1 - u) ** 3
    try:
        for f in range(int(round(total * st.fps))):
            t = f / st.fps
            k = min(int(np.searchsorted(cuts, t, side="right") - 1), len(shots) - 1)
            u = (t - cuts[k]) / grow if k > 0 else 1.0
            live = [k - 1, k] if u < 1.0 else [k]
            for j in live:
                if j not in readers:
                    readers[j] = _reader(shots[j], shots[j].dur + grow + 0.2, st)
            frames = {j: readers[j].next() for j in live}
            for j in [j for j in readers if j not in live]:
                readers.pop(j).close()
            if len(live) == 1:
                img = frames[k]
            else:
                e = ease(max(0.0, u))
                base = _toward(frames[k - 1], stats[k - 1], stats[k], 0.35 * e)
                s = start_scale + (1 - start_scale) * e
                w, h = max(2, int(W * s)), max(2, int(H * s))
                inc = cv2.resize(frames[k], (w, h), interpolation=cv2.INTER_AREA)
                inc = _toward(inc, stats[k], stats[k - 1], match * (1 - e))
                ox, oy = shots[k].window or (0.5, 0.5)
                cx = (ox + (0.5 - ox) * e) * W
                cy = (oy + (0.5 - oy) * e) * H
                x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
                x0, y0 = max(0, min(W - w, x0)), max(0, min(H - h, y0))
                a = bloom_mask(h, w, (1 - e) ** 0.5 * 0.2 * min(w, h)) * (0.55 + 0.45 * e)
                img = base.copy()
                roi = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
                img[y0:y0 + h, x0:x0 + w] = (roi + (inc.astype(np.float32) - roi) * a).astype(np.uint8)
            pe.stdin.write(np.ascontiguousarray(img).tobytes())
    finally:
        for r in readers.values():
            r.close()
        pe.stdin.close()
        pe.wait()
    if pe.returncode:
        raise RuntimeError(f"bloom encode failed ({pe.returncode})")
    return out
