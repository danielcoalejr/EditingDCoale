"""Trend layer — a clean interface for live trend data instead of hardcoded assumptions.

    TrendProvider.fetch(brand_id) -> TrendSnapshot

Providers (settings.yaml trends.provider, comma-separate to combine e.g. "file,http"):
  file   YAML/JSON signals in config/trends/ and data/trends/ (curated by you, or written
         by a scheduled Claude research task / `shortforge trends add`).
  http   GET {SHORTFORGE_TRENDS_URL}?brand=<id> -> {"signals": [TrendSignal, ...]}
         Bearer token from SHORTFORGE_TRENDS_TOKEN. Use this to plug in any trend
         service or your own scraper/aggregator. CREDENTIAL: you supply both.
  none   no trend influence.

Every signal carries an expiry; expired ones are dropped with a warning so stale
"trends" never silently drive edits. The Motion Clone skill (or the builtin scene-cut
analyser) turns a reference video into a TrendSignal via `signal_from_reference()`.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional, Protocol

import yaml

from . import ffmpeg
from .config import BrandPreset, data_dir, load_settings, resolve_path
from .models import TrendSignal, TrendSnapshot, utcnow
from .skills.registry import run_skill_command, stage_config

log = logging.getLogger(__name__)


class TrendProvider(Protocol):
    name: str

    def fetch(self, brand_id: str) -> TrendSnapshot: ...


def _applies(sig: TrendSignal, brand_id: str) -> bool:
    return not sig.brands or brand_id in sig.brands


class NullProvider:
    name = "none"

    def fetch(self, brand_id: str) -> TrendSnapshot:
        return TrendSnapshot(provider=self.name)


class FileProvider:
    name = "file"

    def __init__(self, dirs: list[Path]):
        self.dirs = dirs

    def _load(self, p: Path) -> list[dict]:
        raw = yaml.safe_load(p.read_text()) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text())
        if isinstance(raw, list):
            return raw
        return (raw or {}).get("signals", [])

    def fetch(self, brand_id: str) -> TrendSnapshot:
        snap = TrendSnapshot(provider=self.name)
        now = utcnow()
        for d in self.dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob("*")):
                if p.suffix not in (".yaml", ".yml", ".json"):
                    continue
                try:
                    items = self._load(p)
                except Exception as e:  # noqa: BLE001
                    snap.warnings.append(f"{p.name}: unreadable ({e})")
                    continue
                for item in items:
                    try:
                        sig = TrendSignal.model_validate(item)
                    except Exception as e:  # noqa: BLE001
                        snap.warnings.append(f"{p.name}: invalid signal ({e})")
                        continue
                    if not _applies(sig, brand_id):
                        continue
                    if not sig.is_live(now):
                        snap.warnings.append(f"signal '{sig.id}' expired {sig.expires_at:%Y-%m-%d}; ignored")
                        continue
                    if sig.expires_at is None:
                        snap.warnings.append(f"signal '{sig.id}' has no expires_at; set one to avoid stale trends")
                    snap.signals.append(sig)
        return snap


class HttpProvider:
    name = "http"

    def __init__(self, url: str, token: Optional[str], cache_minutes: int = 60):
        self.url, self.token, self.cache_minutes = url, token, cache_minutes
        self.cache_dir = data_dir() / "cache" / "trends"

    def fetch(self, brand_id: str) -> TrendSnapshot:
        cache = self.cache_dir / f"{brand_id}.json"
        if cache.exists() and time.time() - cache.stat().st_mtime < self.cache_minutes * 60:
            return TrendSnapshot.model_validate_json(cache.read_text())
        import httpx  # type: ignore
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = httpx.get(self.url, params={"brand": brand_id}, headers=headers, timeout=20)
            r.raise_for_status()
            body = r.json()
        except Exception as e:  # noqa: BLE001 — trend outage must never block a render
            snap = TrendSnapshot(provider=self.name, warnings=[f"trend endpoint unavailable: {e}"])
            if cache.exists():
                old = TrendSnapshot.model_validate_json(cache.read_text())
                old.warnings.append(f"using cached trends from {old.fetched_at:%Y-%m-%d %H:%M}: {e}")
                old.signals = [s for s in old.signals if s.is_live()]
                return old
            return snap
        sigs = []
        for item in body.get("signals", body if isinstance(body, list) else []):
            sig = TrendSignal.model_validate({"source": "http", **item})
            if _applies(sig, brand_id) and sig.is_live():
                sigs.append(sig)
        snap = TrendSnapshot(provider=self.name, signals=sigs)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(snap.model_dump_json(indent=2))
        return snap


class CompositeProvider:
    def __init__(self, providers: list[TrendProvider]):
        self.providers = providers
        self.name = "+".join(p.name for p in providers)

    def fetch(self, brand_id: str) -> TrendSnapshot:
        out = TrendSnapshot(provider=self.name)
        seen = set()
        for p in self.providers:
            s = p.fetch(brand_id)
            out.warnings += s.warnings
            for sig in s.signals:
                if sig.id not in seen:
                    seen.add(sig.id)
                    out.signals.append(sig)
        return out


def get_provider() -> TrendProvider:
    s = load_settings().get("trends") or {}
    names = [n.strip() for n in os.environ.get("SHORTFORGE_TRENDS_PROVIDER", s.get("provider", "file")).split(",")]
    provs: list[TrendProvider] = []
    for n in names:
        if n == "file":
            provs.append(FileProvider([resolve_path(s.get("file_dir", "config/trends")), data_dir() / "trends"]))
        elif n == "http":
            url = os.environ.get("SHORTFORGE_TRENDS_URL") or s.get("http_url")
            if not url:
                log.warning("trends provider 'http' configured but SHORTFORGE_TRENDS_URL not set; skipping")
                continue
            provs.append(HttpProvider(url, os.environ.get("SHORTFORGE_TRENDS_TOKEN"), int(s.get("cache_minutes", 60))))
        elif n in ("none", ""):
            continue
        else:
            raise ValueError(f"Unknown trends provider '{n}'")
    if not provs:
        return NullProvider()
    return provs[0] if len(provs) == 1 else CompositeProvider(provs)


def select_signals(snapshot: TrendSnapshot, brand: BrandPreset) -> list[TrendSignal]:
    pol = brand.trend_policy
    if not pol.enabled:
        return []
    sigs = [s for s in snapshot.signals if s.weight >= pol.min_weight]
    sigs.sort(key=lambda s: s.weight, reverse=True)
    return sigs[: pol.max_signals]


def add_manual_signal(sig: TrendSignal, days_valid: int = 14) -> Path:
    if sig.expires_at is None:
        sig.expires_at = utcnow() + timedelta(days=days_valid)
    if sig.observed_at is None:
        sig.observed_at = utcnow()
    p = data_dir() / "trends" / "manual.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = (yaml.safe_load(p.read_text()) or {}).get("signals", []) if p.exists() else []
    existing = [e for e in existing if e.get("id") != sig.id]
    existing.append(json.loads(sig.model_dump_json(exclude_none=True)))
    p.write_text(yaml.safe_dump({"signals": existing}, sort_keys=False))
    return p


def signal_from_reference(reference: Path, signal_id: Optional[str] = None, brands: Optional[list[str]] = None,
                          days_valid: int = 14) -> TrendSignal:
    """Format clone: turn a reference short into a pacing template.

    Delegates to the Motion Clone skill when settings.skills.format_clone.mode=command;
    the builtin measures duration and average shot length via scene-cut detection."""
    cfg = stage_config("format_clone")
    sid = signal_id or "ref-" + re.sub(r"[^a-z0-9]+", "-", reference.stem.lower()).strip("-")
    if cfg.mode == "command":
        out = run_skill_command(cfg, data_dir() / "trends", {"reference_path": str(reference)}, source=reference)
        out.setdefault("id", sid)
        out.setdefault("source", f"skill:{cfg.skill}")
        sig = TrendSignal.model_validate(out)
    else:
        info = ffmpeg.probe(reference)
        cuts = ffmpeg.detect_scenes(reference, threshold=0.3)
        shots = len(cuts) + 1
        sig = TrendSignal(
            id=sid, label=f"Format cloned from {reference.name}", source="builtin:scene-analysis",
            target_duration=round(info.duration, 1), avg_shot_length=round(info.duration / shots, 2),
            weight=0.7, notes=f"{shots} shots over {info.duration:.1f}s",
        )
    sig.brands = brands or sig.brands
    sig.observed_at = sig.observed_at or utcnow()
    sig.expires_at = sig.expires_at or utcnow() + timedelta(days=days_valid)
    return sig
