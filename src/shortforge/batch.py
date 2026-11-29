"""Batch mode for daily volume.

Drop raw clips in data/inbox/<brand>/ and run `shortforge batch` (cron it). Each new file
is ingested (deduped by hash), processed with a worker pool, then moved to
data/inbox/<brand>/_done/ (or _failed/). A JSON report is written to data/reports/.
"""
from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import load_brands, load_settings
from .intake import VIDEO_EXTS, DuplicateSource, ingest_file
from .pipeline import run_job
from .storage import JobStore

log = logging.getLogger(__name__)


def inbox_dir(store: JobStore, brand: str) -> Path:
    d = store.root / "inbox" / brand
    d.mkdir(parents=True, exist_ok=True)
    return d


def pending_files(store: JobStore, brand: str) -> list[Path]:
    d = inbox_dir(store, brand)
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))


def _process(store: JobStore, path: Path, brand: str, platforms: Optional[list[str]]) -> dict:
    rec = {"file": path.name, "brand": brand}
    try:
        job = ingest_file(store, path, brand, platforms)
        rec["job_id"] = job.id
        job = run_job(store, job.id)
        rec.update(status=job.status, exports=[e.path for e in job.exports],
                   warnings=[w for e in job.exports for w in e.warnings])
        dest = "_done"
    except DuplicateSource as d:
        rec.update(status="duplicate", job_id=d.job_id)
        dest = "_done"
    except Exception as e:  # noqa: BLE001
        log.exception("batch item failed: %s", path)
        rec.update(status="failed", error=str(e))
        dest = "_failed"
    target = path.parent / dest
    target.mkdir(exist_ok=True)
    shutil.move(str(path), str(target / path.name))
    return rec


def run_batch(store: JobStore, brands: Optional[list[str]] = None, platforms: Optional[list[str]] = None,
              workers: Optional[int] = None, limit: Optional[int] = None) -> dict:
    brands = brands or list(load_brands())
    workers = workers or int((load_settings().get("render") or {}).get("workers", 2))
    todo = [(b, p) for b in brands for p in pending_files(store, b)]
    if limit:
        todo = todo[:limit]
    started = datetime.now()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process, store, p, b, platforms): p for b, p in todo}
        for f in as_completed(futs):
            r = f.result()
            log.info("%s [%s] %s", r["file"], r["brand"], r["status"])
            results.append(r)
    report = {
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "processed": len(results),
        "ok": sum(r["status"] == "done" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
        "duplicates": sum(r["status"] == "duplicate" for r in results),
        "items": results,
    }
    rd = store.root / "reports"
    rd.mkdir(exist_ok=True)
    (rd / f"batch-{started:%Y%m%d-%H%M%S}.json").write_text(json.dumps(report, indent=2))
    return report
