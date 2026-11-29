"""Stage 1 — intake. Accepts a local file, an uploaded file, or a URL (yt-dlp skill),
copies it into a new job dir, probes it and dedupes by content hash."""
from __future__ import annotations

import hashlib
import logging
import shutil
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
