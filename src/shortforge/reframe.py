"""Subject-centred reframing: find the person in a shot and return the crop that centres them.

Primary: MediaPipe pose landmarker (optional dependency + model file at
`assets/models/pose_landmarker_lite.task`). The subject is the largest person in frame (you are
usually closest to the camera); their centre is the torso (nose, shoulders, hips), not the bounding
box, so outstretched legs on a bench or a cable rope don't drag the frame off you.
Fallback: motion centroid (planner.subject_focus) for locked-off shots when MediaPipe is missing.
"""
from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Optional

from . import ffmpeg
from .config import ROOT
from .planner import subject_focus

log = logging.getLogger(__name__)
MODEL = ROOT / "assets" / "models" / "pose_landmarker_lite.task"
_TORSO = (0, 11, 12, 23, 24)   # nose, shoulders, hips


@lru_cache(maxsize=1)
def _detector():
    try:
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
    except Exception as e:  # noqa: BLE001
        log.info("mediapipe unavailable (%s); motion-centroid fallback", e)
        return None
    if not MODEL.exists():
        log.info("pose model missing at %s; motion-centroid fallback", MODEL)
        return None
    try:
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.IMAGE, num_poses=4, min_pose_detection_confidence=0.4))
    except Exception as e:  # noqa: BLE001  (e.g. missing libEGL)
        log.warning("pose landmarker failed to start (%s); motion-centroid fallback", e)
        return None


def pose_centre(path: Path, start: float, dur: float, fps: float = 4.0) -> Optional[tuple[float, float, float]]:
    """Median (x, y, body height) of the main subject over a window, as 0..1 fractions."""
    det = _detector()
    if det is None:
        return None
    import mediapipe as mp
    import numpy as np
    W, H = 540, 960
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
                          "-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    n = W * H * 3
    pts = []
    for k in range(len(raw) // n):
        img = np.frombuffer(raw[k * n:(k + 1) * n], np.uint8).reshape(H, W, 3)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        best = None
        for lm in res.pose_landmarks:
            vis = [p for p in lm if p.visibility > 0.3]
            if len(vis) < 5:
                continue
            ys = [p.y for p in vis]
            area = (max(p.x for p in vis) - min(p.x for p in vis)) * (max(ys) - min(ys))
            torso = [lm[i] for i in _TORSO if lm[i].visibility > 0.3] or vis
            # x: torso (limbs and kit don't drag it); y: whole body (head to feet) less a little headroom
            c = (sum(p.x for p in torso) / len(torso), (min(ys) + max(ys)) / 2 - 0.02, max(ys) - min(ys))
            if best is None or area > best[0]:
                best = (area, c)
        if best:
            pts.append(best[1])
    if not pts:
        return None
    return median(p[0] for p in pts), median(p[1] for p in pts), median(p[2] for p in pts)


def crop_for(cx: float, cy: float, zoom: float) -> tuple[float, float]:
    """focus_x/focus_y that put (cx, cy) at the centre of a crop of 1/zoom size (clamped to frame)."""
    if zoom <= 1.001:
        return 0.5, 0.5
    f = lambda c: min(1.0, max(0.0, (c - 1 / (2 * zoom)) / (1 - 1 / zoom)))  # noqa: E731
    return round(f(cx), 3), round(f(cy), 3)


def auto_frame(path: Path, start: float, dur: float, target_height: float = 0.6, min_zoom: float = 1.0,
               max_zoom: float = 1.8, fit: float = 0.8) -> Optional[dict]:
    """Zoom so the subject fills about `target_height` of the frame (and can be centred), plus the
    focus point. None when nobody is found (keep the shot as framed)."""
    pc = pose_centre(path, start, dur)
    if pc:
        cx, cy, bh = pc
        z = max(min_zoom, 1.0 / max(0.2, 1.0 - 2.0 * abs(cx - 0.5)), target_height / max(bh, 0.05))
        z = round(max(1.0, min(max_zoom, z, fit / max(bh, 0.05))), 3)   # never crop off head or feet
        fx, fy = crop_for(cx, cy, z)
        return {"zoom": z, "focus_x": fx, "focus_y": fy, "subject": (round(cx, 3), round(cy, 3)),
                "height": round(bh, 3), "by": "pose"}
    frames, w, h = ffmpeg.gray_frames(path, start, dur)
    mc = subject_focus(frames, w, h, min_zoom, max_zoom)
    if mc:
        z, fx, fy, sx = mc
        return {"zoom": z, "focus_x": fx, "focus_y": fy, "subject": (sx, 0.5), "by": "motion"}
    return None


def frame_group(shots: list[Optional[dict]], max_zoom: float = 1.5) -> list[Optional[dict]]:
    """One zoom per exercise (shots cut from the same set): the median, so jump cuts between beats
    stay seamless; each beat keeps its own focus so the subject stays centred."""
    zs = sorted(s["zoom"] for s in shots if s)
    if not zs:
        return shots
    z = min(max_zoom, zs[len(zs) // 2])
    tallest = max((s.get("height", 0.0) for s in shots if s), default=0.0)
    if tallest:
        z = max(1.0, min(z, 0.8 / tallest))   # whole body fits in every beat of the set
    # a beat whose subject jumps far from the rest of the set locked onto someone else: use the median
    xs = sorted(s["subject"][0] for s in shots if s)
    ys = sorted(s["subject"][1] for s in shots if s)
    mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
    shots = [({**s, "subject": (mx, my), "by": s["by"] + " (outlier -> set median)"}
              if s and len(xs) >= 3 and abs(s["subject"][0] - mx) > 0.25 else s) for s in shots]
    out = []
    for s in shots:
        if not s:
            out.append(None)
            continue
        fx, fy = crop_for(*s["subject"], z)
        out.append({**s, "zoom": z, "focus_x": fx, "focus_y": fy})
    return out
