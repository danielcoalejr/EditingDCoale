"""Command line interface. Also the integration surface for Claude (see .claude/skills/shortforge)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import ffmpeg
from .config import load_brands, load_platforms
from .models import TrendSignal
from .storage import JobStore


def _store(args) -> JobStore:
    return JobStore(Path(args.data)) if args.data else JobStore()


def _plats(s):
    return [p.strip() for p in s.split(",")] if s else None


def cmd_process(args):
    from .intake import DuplicateSource, ingest_file, ingest_sequence, ingest_url
    from .pipeline import run_job
    store = _store(args)
    rc = 0
    rotate = {}
    for r in args.rotate or []:
        k, _, v = r.rpartition("=")
        rotate[k] = int(v)
    inputs = [args.inputs] if args.sequence else args.inputs
    for src in inputs:
        try:
            if args.sequence:
                job = ingest_sequence(store, [Path(x) for x in src], args.brand, _plats(args.platforms),
                                      rotate=rotate, name=args.name, allow_duplicate=args.allow_duplicate)
            elif src.startswith(("http://", "https://")):
                job = ingest_url(store, src, args.brand, _plats(args.platforms))
            else:
                job = ingest_file(store, Path(src), args.brand, _plats(args.platforms),
                                  allow_duplicate=args.allow_duplicate)
        except DuplicateSource as d:
            print(f"skip {src}: duplicate of job {d.job_id} (use --allow-duplicate or `run {d.job_id} --force`)")
            continue
        if args.format:
            from .config import get_format
            get_format(args.format)
            job.format = args.format
            store.save(job)
        if args.transcript:
            dst = store.dir(job.id) / f"transcript.sidecar{Path(args.transcript).suffix}"
            dst.write_bytes(Path(args.transcript).read_bytes())
        print(f"job {job.id}: ingested {job.source.original_name}")
        try:
            job = run_job(store, job.id, until=args.until)
        except Exception as e:  # noqa: BLE001
            print(f"job {job.id}: FAILED — {e}", file=sys.stderr)
            rc = 1
            continue
        _print_job(store, job.id)
    return rc


def cmd_ingest(args):
    from .intake import ingest_file, ingest_url
    store = _store(args)
    for src in args.inputs:
        job = (ingest_url(store, src, args.brand, _plats(args.platforms)) if src.startswith("http")
               else ingest_file(store, Path(src), args.brand, _plats(args.platforms)))
        print(job.id)


def cmd_run(args):
    from .pipeline import run_job
    store = _store(args)
    run_job(store, args.job_id, force=args.force, from_stage=args.from_stage, until=args.until)
    _print_job(store, args.job_id)


def _print_job(store: JobStore, job_id: str):
    job = store.load(job_id)
    print(f"\n{job.id}  [{job.status}]  brand={job.brand}")
    for name, st in job.stages.items():
        extra = f" ({st.handled_by})" if st.handled_by else ""
        err = f"  ERROR: {st.error}" if st.error else ""
        print(f"  {name:<10} {st.status}{extra}{err}")
    for e in job.exports:
        print(f"  -> {e.platform:<16} {e.duration:5.1f}s {e.width}x{e.height} {e.size_bytes / 1e6:.1f}MB  {e.path}")
        for w in e.warnings:
            print(f"     ! {w}")
    plan = store.path(job.id, "plan.json")
    if plan.exists():
        print("  decisions:")
        for r in json.loads(plan.read_text()).get("rationale", []):
            print(f"    - {r}")


def cmd_status(args):
    store = _store(args)
    if args.job_id:
        _print_job(store, args.job_id)
        return
    for j in store.list()[: args.limit]:
        name = j.source.original_name if j.source else "-"
        print(f"{j.id:<40} {j.status:<8} {j.brand:<16} {name}")


def cmd_batch(args):
    from .batch import run_batch
    store = _store(args)
    rep = run_batch(store, brands=_plats(args.brands), platforms=_plats(args.platforms),
                    workers=args.workers, limit=args.limit)
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}, indent=2))
    for r in rep["items"]:
        print(f"  {r['status']:<10} {r['brand']:<16} {r['file']}  {r.get('error', '')}")
    return 1 if rep["failed"] else 0


def cmd_brands(args):
    from .pipeline import asset_check
    for b in load_brands().values():
        print(f"{b.id:<18} {b.display_name:<18} captions={b.captions.style:<9} reframe={b.reframe:<11} "
              f"target={b.pacing.target_duration:.0f}s shot={b.pacing.avg_shot_length}s")
        for issue in asset_check(b.id):
            print(f"   ! {issue}")


def cmd_platforms(args):
    for p in load_platforms().values():
        print(f"{p.id:<16} {p.width}x{p.height}@{p.fps} max {p.max_duration:.0f}s  {p.video_bitrate}  "
              f"{p.loudness_lufs} LUFS  safe={p.safe_zone.model_dump()}")


def cmd_formats(args):
    from .config import load_formats
    for f in load_formats().values():
        fi = f.flash_intro
        flash = f"flash {fi.count}x{fi.shot_seconds}s" if fi else "no flash intro"
        print(f"{f.id:<8} {f.display_name:<28} {flash:<18} captions={'on' if f.captions else 'off (VO)'}  "
              f"clip audio {f.source_audio_db:+.0f} dB")


def cmd_skills(args):
    from .skills.registry import describe
    for r in describe():
        flag = "verified" if r["verified"] else "UNVERIFIED"
        print(f"{r['stage']:<12} {r['skill']:<20} mode={r['mode']:<9} {flag}")
        print(f"   role: {r['role']}")
        if r["credentials"] != "-":
            print(f"   credentials: {r['credentials']}")
        print(f"   verify: {r['verify']}")


def cmd_trends(args):
    from . import trends
    if args.trends_cmd == "show":
        snap = trends.get_provider().fetch(args.brand)
        brand = load_brands()[args.brand]
        chosen = {s.id for s in trends.select_signals(snap, brand)}
        print(f"provider={snap.provider}")
        for s in snap.signals:
            mark = "*" if s.id in chosen else " "
            exp = f"{s.expires_at:%Y-%m-%d}" if s.expires_at else "never"
            print(f" {mark} {s.id:<32} w={s.weight:<4} expires={exp}  {s.label}")
        for w in snap.warnings:
            print(f"   ! {w}")
        print("(* = applied to new plans)")
    elif args.trends_cmd == "add":
        sig = TrendSignal(id=args.id, label=args.label or args.id, source="manual",
                          brands=_plats(args.brands) or [], topics=_plats(args.topics) or [],
                          hashtags=_plats(args.hashtags) or [], hook_templates=args.hook or [],
                          target_duration=args.duration, avg_shot_length=args.shot,
                          caption_style=args.caption_style, weight=args.weight)
        print(f"saved to {trends.add_manual_signal(sig, days_valid=args.days)}")
    elif args.trends_cmd == "clone":
        sig = trends.signal_from_reference(Path(args.reference), args.id, _plats(args.brands), args.days)
        p = trends.add_manual_signal(sig, args.days)
        print(sig.model_dump_json(indent=2, exclude_none=True))
        print(f"saved to {p}")


def cmd_serve(args):
    import uvicorn
    from .web import create_app
    uvicorn.run(create_app(_store(args)), host=args.host, port=args.port)


def cmd_doctor(args):
    import importlib.util
    import shutil
    ok = True
    for b in ("ffmpeg", "ffprobe"):
        print(f"{b:<16} {'ok' if shutil.which(b) else 'MISSING'}")
        ok &= bool(shutil.which(b))
    try:
        out = ffmpeg.run(["ffmpeg", "-hide_banner", "-filters"])
        has_ass = " ass " in out
        print(f"{'libass (ass)':<16} {'ok' if has_ass else 'MISSING — captions will fail'}")
        ok &= has_ass
    except Exception:  # noqa: BLE001
        pass
    for mod, why in (("faster_whisper", "local transcription"), ("whisper", "alt local transcription"),
                     ("yt_dlp", "URL intake"), ("fastapi", "web upload"), ("httpx", "http trends / openai_api")):
        print(f"{mod:<16} {'ok' if importlib.util.find_spec(mod) else 'not installed'}  ({why})")
    import os
    for env, why in (("SHORTFORGE_UPLOAD_TOKEN", "required for `serve`"),
                     ("SHORTFORGE_TRENDS_URL", "only for http trend provider"),
                     ("OPENAI_API_KEY", "only for transcription.backend=openai_api"),
                     ("ANTHROPIC_API_KEY", "only if a delegated skill calls Claude directly")):
        print(f"{env:<24} {'set' if os.environ.get(env) else 'unset'}  ({why})")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="shortforge", description="Automated short-form editing pipeline")
    ap.add_argument("--data", help="data dir (default ./data or $SHORTFORGE_DATA)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="ingest + run full pipeline for files or URLs")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-b", "--brand", required=True)
    p.add_argument("-p", "--platforms", help="comma list (default: brand defaults)")
    p.add_argument("--transcript", help="existing .srt/.json transcript to use instead of Whisper")
    p.add_argument("--until", choices=["transcribe", "analyze", "plan", "render", "export"])
    p.add_argument("--allow-duplicate", action="store_true")
    p.add_argument("--sequence", action="store_true",
                   help="join all inputs (in the order given) into ONE edit, e.g. a run shot as many clips")
    p.add_argument("--rotate", action="append", metavar="FILE=DEG",
                   help="fix a clip with missing orientation metadata, e.g. IMG_1110.MOV=90 (repeatable)")
    p.add_argument("--name", help="display name for a --sequence job")
    p.add_argument("-f", "--format", help="format recipe from config/formats/ (e.g. lift, run)")
    p.set_defaults(fn=cmd_process)

    p = sub.add_parser("ingest", help="intake only; prints job ids")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-b", "--brand", required=True)
    p.add_argument("-p", "--platforms")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("run", help="(re)run stages for an existing job")
    p.add_argument("job_id")
    p.add_argument("--from", dest="from_stage", choices=["transcribe", "analyze", "plan", "render", "export"])
    p.add_argument("--until", choices=["transcribe", "analyze", "plan", "render", "export"])
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="list jobs or show one")
    p.add_argument("job_id", nargs="?")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("batch", help="process everything in data/inbox/<brand>/")
    p.add_argument("--brands")
    p.add_argument("-p", "--platforms")
    p.add_argument("-w", "--workers", type=int)
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_batch)

    sub.add_parser("brands", help="list brand presets").set_defaults(fn=cmd_brands)
    sub.add_parser("platforms", help="list platform specs").set_defaults(fn=cmd_platforms)
    sub.add_parser("formats", help="list format recipes (lift, run, ...)").set_defaults(fn=cmd_formats)
    sub.add_parser("skills", help="stage -> skill mapping + verification status").set_defaults(fn=cmd_skills)
    sub.add_parser("doctor", help="check dependencies and credentials").set_defaults(fn=cmd_doctor)

    t = sub.add_parser("trends", help="inspect / add trend signals")
    ts = t.add_subparsers(dest="trends_cmd", required=True)
    x = ts.add_parser("show")
    x.add_argument("-b", "--brand", required=True)
    x = ts.add_parser("add")
    x.add_argument("id")
    x.add_argument("--label")
    x.add_argument("--brands")
    x.add_argument("--topics")
    x.add_argument("--hashtags")
    x.add_argument("--hook", action="append", help="hook template, may use {topic}; repeatable")
    x.add_argument("--duration", type=float)
    x.add_argument("--shot", type=float, help="avg shot length seconds")
    x.add_argument("--caption-style")
    x.add_argument("--weight", type=float, default=1.0)
    x.add_argument("--days", type=int, default=14, help="days until the signal expires")
    x = ts.add_parser("clone", help="derive a pacing template from a reference video (Motion Clone stage)")
    x.add_argument("reference")
    x.add_argument("--id")
    x.add_argument("--brands")
    x.add_argument("--days", type=int, default=14)
    t.set_defaults(fn=cmd_trends)

    p = sub.add_parser("serve", help="private web upload UI + JSON API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.set_defaults(fn=cmd_serve)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.data:
        import os
        os.environ["SHORTFORGE_DATA"] = str(Path(args.data).resolve())
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return args.fn(args) or 0
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
