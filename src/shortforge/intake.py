"""Stage 1 — intake. Accepts a local file, an uploaded file, or a URL (yt-dlp skill),
copies it into a new job dir, probes it and dedupes by content hash."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from . import ffmpeg
from .config import get_brand, get_platform
from .models import Job, SourceAsset, StageStatus, utcnow
from .skills.registry import run_skill_command, stage_config
from .storage import JobStore

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".3gp"}


class IntakeError(ValueError):
    pass


class DuplicateSource(Exception):
    def __init__(self, job_id: str):
        super().__init__(f"Already ingested as job {job_id}")
        self.job_id = job_id


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while (b := fh.read(chunk)):
            h.update(b)
    return h.hexdigest()


def _validate_targets(brand: str, platforms: Optional[list[str]]) -> list[str]:
    preset = get_brand(brand)
    plats = platforms or preset.default_platforms
    for p in plats:
        get_platform(p)
    return list(dict.fromkeys(plats))


def ingest_file(store: JobStore, path: Path, brand: str, platforms: Optional[list[str]] = None,
                origin: str = "local", original_name: Optional[str] = None, origin_url: Optional[str] = None,
                move: bool = False, allow_duplicate: bool = False) -> Job:
    path = Path(path)
    if not path.is_file():
        raise IntakeError(f"No such file: {path}")
    if path.suffix.lower() not in VIDEO_EXTS:
        raise IntakeError(f"Unsupported file type '{path.suffix}'. Allowed: {', '.join(sorted(VIDEO_EXTS))}")
    plats = _validate_targets(brand, platforms)
    media = ffmpeg.probe(path)  # raises if not a real video
    if media.duration < 1.0:
        raise IntakeError(f"Clip too short ({media.duration:.2f}s)")

    digest = sha256_file(path)
    if not allow_duplicate and (existing := store.find_by_hash(digest, brand)):
        raise DuplicateSource(existing)

    job = store.new_job(brand, plats)
    job.stages["intake"] = StageStatus(status="running", started_at=utcnow(), handled_by="builtin")
    dst = store.path(job.id, f"source{path.suffix.lower()}")
    (shutil.move if move else shutil.copy2)(str(path), str(dst))
    job.source = SourceAsset(path=str(dst), original_name=original_name or path.name, sha256=digest,
                             origin=origin, origin_url=origin_url, media=media)
    job.stages["intake"] = StageStatus(status="done", started_at=job.stages["intake"].started_at,
                                       finished_at=utcnow(), handled_by="builtin")
    store.save(job)
    store.register_hash(digest, brand, job.id)
    log.info("ingested %s -> job %s (%.1fs %dx%d)", job.source.original_name, job.id,
             media.duration, *media.display_size)
    return job


def download_url(url: str, out_dir: Path) -> Path:
    """yt-dlp skill stage. Builtin uses the yt-dlp Python package."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = stage_config("intake_url")
    if cfg.mode == "command":
        result = run_skill_command(cfg, out_dir, {"url": url, "out_dir": str(out_dir)})
        return Path(result["path"])
    try:
        import yt_dlp  # type: ignore
    except ImportError as e:
        raise IntakeError("URL intake needs yt-dlp: pip install 'shortforge[ingest]'") from e
    import os
    opts = {
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "merge_output_format": "mp4",
        "quiet": True,
        "noplaylist": True,
    }
    if cookies := os.environ.get("YTDLP_COOKIES"):
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        fn = Path(ydl.prepare_filename(info))
    if not fn.exists():
        fn = fn.with_suffix(".mp4")
    if not fn.exists():
        raise IntakeError(f"yt-dlp finished but no file found for {url}")
    return fn


def ingest_url(store: JobStore, url: str, brand: str, platforms: Optional[list[str]] = None) -> Job:
    tmp = store.root / "downloads"
    path = download_url(url, tmp)
    return ingest_file(store, path, brand, platforms, origin="url", origin_url=url, move=True)


_ROTATE = {90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}


def ingest_sequence(store: JobStore, paths: list[Path], brand: str, platforms: Optional[list[str]] = None,
                    rotate: Optional[dict[str, int]] = None, name: Optional[str] = None,
                    allow_duplicate: bool = False, fps: Optional[int] = None,
                    trims: Optional[list[Optional[tuple[float, float]]]] = None,
                    size: tuple[int, int] = (1080, 1920)) -> Job:
    """Multi-clip intake: normalise each clip (orientation, HDR->SDR, 1080x1920, fps, stereo 48 kHz) and join
    them in the given order into ONE source, so a run/vlog shot as many phone clips becomes one job.

    `rotate` fixes clips whose orientation metadata is missing: {"IMG_1110.MOV": 90} (degrees clockwise).
    `trims` (aligned with `paths`; a path may repeat) keeps only (in, out) seconds of each entry — a
    "selects" conform. `size` (2160x3840) gives 4K headroom so reframing crops stay sharp.
    Clip boundaries are written to clips.json in the job dir (source-timeline seconds)."""
    paths = [Path(p) for p in paths]
    trims = trims or [None] * len(paths)
    if len(trims) != len(paths):
        raise IntakeError("trims must align with paths")
    W, H = size
    if len(paths) < 2:
        raise IntakeError("a sequence needs at least two clips")
    for p in paths:
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            raise IntakeError(f"not a supported video: {p}")
    rotate = rotate or {}
    probes = [ffmpeg.probe(p) for p in paths]
    if fps is None:  # one rate for the whole sequence: the most common source rate
        rates = [ffmpeg.output_fps(m.fps) for m in probes]
        fps = max(set(rates), key=rates.count)
    tmp = Path(tempfile.mkdtemp(dir=store.root))
    try:
        parts, clips, offset = [], [], 0.0
        for i, p in enumerate(paths):
            media = probes[i]
            rot = rotate.get(p.name, rotate.get(p.stem, 0)) % 360
            tone = ffmpeg.sdr_chain(media.color_transfer)
            vf = ([_ROTATE[rot]] if rot else []) + [
                # downscale first (cheap), then tone-map at 1080p
                f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos",
                *([tone] if tone else []),
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2", "setsar=1", f"fps={fps}", "format=yuv420p"]
            out = tmp / f"{i:03d}.mkv"
            tr = trims[i]
            seek = ["-ss", f"{tr[0]:.3f}", "-t", f"{tr[1] - tr[0]:.3f}"] if tr else []
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *seek, "-i", str(p)]
            if not media.has_audio:
                cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            cmd += ["-map", "0:v:0", "-map", "0:a:0" if media.has_audio else "1:a:0", "-vf", ",".join(vf),
                    # near-lossless mezzanine: this is the source every later stage cuts from
                    "-c:v", "libx264", "-preset", "medium", "-crf", "12",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                    # PCM: no AAC priming delay, so 20+ joined clips don't drift out of sync
                    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", "-shortest", str(out)]
            ffmpeg.run(cmd)
            d = ffmpeg.probe(out).duration
            clips.append({"file": p.name, "start": round(offset, 3), "end": round(offset + d, 3), "rotate": rot,
                          "hdr": media.is_hdr, "src_in": tr[0] if tr else 0.0})
            offset += d
            parts.append(out)
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{x.name}'\n" for x in parts))
        seq = tmp / "sequence.mkv"
        ffmpeg.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", str(seq)])
        label = name or f"{paths[0].stem}…{paths[-1].stem} ({len(paths)} clips)"
        job = ingest_file(store, seq, brand, platforms, origin="local", original_name=label, move=True,
                          allow_duplicate=allow_duplicate)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (store.dir(job.id) / "clips.json").write_text(json.dumps(clips, indent=2))
    job.notes = (f"sequence of {len(paths)} clips at {fps} fps"
                 f"{'; HDR tone-mapped to SDR' if any(m.is_hdr for m in probes) else ''}; boundaries in clips.json")
    store.save(job)
    return job
