"""Filesystem job store.

data/
  inbox/<brand>/            drop folder for batch mode
  jobs/<job_id>/
    job.json                Job (status of every stage)
    source.<ext>            intake copy of the raw clip
    audio.wav               16 kHz mono for Whisper
    transcript.json         Transcript
    analysis.json           Analysis
    trends.json             TrendSnapshot used for this job (audit trail)
    plan.json               EditPlan (hand-editable; re-run `render` after editing)
    work/                   intermediates (cut master, .ass files, ffmpeg.log)
    exports/<platform>.mp4  finished outputs + <platform>.json metadata
  index.json                sha256 -> job_id (dedupe for batch runs)
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, TypeVar

from pydantic import BaseModel

from .config import data_dir
from .models import Job

T = TypeVar("T", bound=BaseModel)
_lock = threading.RLock()


class JobStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else data_dir()
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    # ---- jobs
    def new_job(self, brand: str, platforms: list[str]) -> Job:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job = Job(id=f"{stamp}-{brand}-{uuid.uuid4().hex[:6]}", brand=brand, platforms=platforms)
        self.dir(job.id).mkdir(parents=True, exist_ok=True)
        self.save(job)
        return job

    def dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def save(self, job: Job) -> None:
        with _lock:
            self.write_model(job.id, "job.json", job)

    def load(self, job_id: str) -> Job:
        return self.read_model(job_id, "job.json", Job)

    def list(self) -> list[Job]:
        jobs = []
        for p in sorted(self.jobs_dir.glob("*/job.json"), reverse=True):
            try:
                jobs.append(Job.model_validate_json(p.read_text()))
            except Exception:  # noqa: BLE001 - a corrupt job shouldn't break listing
                continue
        return jobs

    # ---- artifacts
    def path(self, job_id: str, name: str) -> Path:
        return self.dir(job_id) / name

    def write_model(self, job_id: str, name: str, model: BaseModel) -> Path:
        p = self.path(job_id, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(model.model_dump_json(indent=2))
        tmp.replace(p)
        return p

    def read_model(self, job_id: str, name: str, cls: type[T]) -> T:
        return cls.model_validate_json(self.path(job_id, name).read_text())

    def has(self, job_id: str, name: str) -> bool:
        return self.path(job_id, name).exists()

    # ---- dedupe index (sha256+brand -> job id)
    def _index(self) -> dict:
        return json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def find_by_hash(self, sha256: str, brand: str) -> Optional[str]:
        with _lock:
            jid = self._index().get(f"{brand}:{sha256}")
        return jid if jid and self.dir(jid).exists() else None

    def register_hash(self, sha256: str, brand: str, job_id: str) -> None:
        with _lock:
            idx = self._index()
            idx[f"{brand}:{sha256}"] = job_id
            self.index_path.write_text(json.dumps(idx, indent=2))
