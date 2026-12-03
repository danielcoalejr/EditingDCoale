"""Stages 5-6 — FFmpeg rendering + per-platform export (builtin "FFmpeg skill").

render_master():   source + EditPlan.cuts -> work/master.mp4
                   (trim/concat, per-shot punch-in, 9:16 reframe, speed; no text yet)
export_platform(): master -> exports/<platform>.mp4
                   (captions/overlays in that platform's safe zone, graphic overlays,
                    watermark, intro/outro bumpers, music bed w/ ducking, loudnorm, encode)
The master is rendered once per job; each platform export is a cheap second pass.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from . import ffmpeg
from .captions import write_ass, write_srt
from .config import ROOT, BrandPreset, PlatformSpec, load_settings, resolve_path
from .models import EditPlan, ExportResult, MediaInfo, Transcript

log = logging.getLogger(__name__)

CANVAS_W, CANVAS_H, FPS = 1080, 1920, 30


def _reframe_chain(mode: str, src_w: int, src_h: int, bias: float, inp: str, out: str) -> str:
    W, H = CANVAS_W, CANVAS_H
    if mode == "center_crop":
        if src_w / src_h > W / H:   # wider than 9:16 -> crop width
            cw = int(src_h * W / H) // 2 * 2
            x = int((src_w - cw) * min(1.0, max(0.0, bias)))
            crop = f"crop={cw}:{src_h}:{x}:0"
        else:                       # taller/narrower -> crop height centred
            ch = int(src_w * H / W) // 2 * 2
            crop = f"crop={src_w}:{ch}:0:{(src_h - ch) // 2}"
        return f"[{inp}]{crop},scale={W}:{H}:flags=lanczos,setsar=1[{out}]"
    if mode == "fit":
        return (f"[{inp}]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[{out}]")
    # blur_pad: full frame centred over a blurred, zoomed copy of itself
    return (f"[{inp}]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
            f"boxblur=12:3,scale={W}:{H},eq=brightness=-0.06[bg];"
            f"[fgsrc]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]")


def _atempo_chain(speed: float) -> str:
    parts, s = [], speed
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def render_master(source: Path, media: MediaInfo, plan: EditPlan, out: Path, log_file: Optional[Path] = None) -> Path:
    if not plan.cuts:
        raise ValueError("EditPlan has no cuts")
    w, h = media.display_size
    w, h = w // 2 * 2, h // 2 * 2
    parts: list[str] = []
    labels: list[str] = []
    seek_inputs: list[str] = []
    fps = plan.fps or FPS
    tone = ffmpeg.sdr_chain(media.color_transfer)  # HDR single-file sources; sequences are already SDR
    tone = f"{tone}," if tone else ""
    # One input per cut with fast+accurate input seeking: cost scales with kept footage,
    # not with (number of cuts x source length) as a trim-filter graph would.
    for k, c in enumerate(plan.cuts):
        seek_inputs += ["-ss", f"{c.start:.3f}", "-t", f"{c.duration:.3f}", "-i", str(source)]
        z = max(1.0, c.zoom)
        fx, fy = min(1.0, max(0.0, c.focus_x)), min(1.0, max(0.0, c.focus_y))
        zoom = (f"crop=iw/{z:.4f}:ih/{z:.4f}:(iw-iw/{z:.4f})*{fx:.4f}:(ih-ih/{z:.4f})*{fy:.4f},"
                if z > 1.001 else "")
        csp = c.speed if abs(c.speed - 1.0) > 1e-3 else None
        vpts = f"setpts=(PTS-STARTPTS)/{csp:.4f}" if csp else "setpts=PTS-STARTPTS"
        parts.append(f"[{k}:v]{vpts},{zoom}scale={w}:{h}:flags=lanczos,{tone}setsar=1,fps={fps}[v{k}]")
        if media.has_audio:
            mute = ",volume=0" if (c.role == "flash" and plan.flash_audio == "mute") else (
                f",volume={c.gain_db}dB" if abs(c.gain_db) > 0.01 else "")
            od = c.out_duration
            tempo = f"{_atempo_chain(c.speed)}," if csp else ""
            parts.append(f"[{k}:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,"
                         f"apad,atrim=duration={c.duration:.3f},{tempo}apad,atrim=duration={od:.3f},"
                         f"afade=t=in:d=0.012,afade=t=out:st={max(0.0, od - 0.012):.3f}:d=0.012{mute}[a{k}]")
            labels.append(f"[v{k}][a{k}]")
        else:
            labels.append(f"[v{k}]")
    n = len(plan.cuts)
    a_flag = 1 if media.has_audio else 0
    parts.append(f"{''.join(labels)}concat=n={n}:v=1:a={a_flag}[vcat]" + ("[acat]" if a_flag else ""))
    sp = plan.speed if abs(plan.speed - 1.0) > 1e-3 else None
    parts.append(f"[vcat]setpts=PTS/{sp}[vsp]" if sp else "[vcat]null[vsp]")
    parts.append(_reframe_chain(plan.reframe, w, h, plan.crop_x_bias, "vsp", "vre"))
    total = plan.output_duration
    post = [plan.grade] if plan.grade else []
    if plan.fade_out > 0:
        post.append(f"fade=t=out:st={max(0.0, total - plan.fade_out):.3f}:d={plan.fade_out:.3f}")
    parts.append(f"[vre]{','.join(post) or 'null'}[vout]")
    if a_flag:
        apost = [_atempo_chain(sp)] if sp else []
        if abs(plan.source_audio_db) > 0.01:
            apost.append(f"volume={plan.source_audio_db}dB")
        if plan.fade_out > 0:
            apost.append(f"afade=t=out:st={max(0.0, total - plan.fade_out):.3f}:d={plan.fade_out:.3f}")
        if plan.sfx:
            parts.append(f"[acat]{','.join(apost) or 'anull'}[amain]")
            mix = ["[amain]"]
            for j, cue in enumerate(plan.sfx):
                idx = n + j
                ms = int(round(cue.at * 1000))
                parts.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                             f"volume={cue.gain_db}dB,adelay={ms}|{ms}[sfx{j}]")
                mix.append(f"[sfx{j}]")
            parts.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0[aout]")
        else:
            parts.append(f"[acat]{','.join(apost) or 'anull'}[aout]")

    sfx_inputs = [x for cue in (plan.sfx if a_flag else []) for x in ("-i", str(resolve_path(cue.path)))]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *seek_inputs, *sfx_inputs]
    if not a_flag:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]" if a_flag else f"{n}:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    if not a_flag:
        cmd += ["-shortest"]
    cmd += [str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(cmd, log_file=log_file)
    return out


def _norm_clip(idx: int, label: str, has_audio: bool, dur: float, fps: int = FPS) -> list[str]:
    W, H = CANVAS_W, CANVAS_H
    f = [f"[{idx}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
         f"setsar=1,fps={fps},format=yuv420p[{label}v]"]
    if has_audio:
        f.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo[{label}a]")
    else:
        f.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={dur:.3f}[{label}a]")
    return f


_WM_POS = {"top_left": ("{l}", "{t}"), "top_right": ("W-w-{r}", "{t}"),
           "bottom_left": ("{l}", "H-h-{b}"), "bottom_right": ("W-w-{r}", "H-h-{b}")}


def export_platform(master: Path, plan: EditPlan, transcript: Transcript, brand: BrandPreset,
                    plat: PlatformSpec, export_dir: Path, work_dir: Path) -> ExportResult:
    rs = load_settings().get("render") or {}
    log_file = work_dir / "ffmpeg.log"
    ass = write_ass(work_dir / f"captions_{plat.id}.ass", plan, transcript, brand, plat)
    fonts_dir = ROOT / "assets" / "fonts"

    inputs: list[str] = ["-i", str(master)]
    f: list[str] = []
    nxt = 1
    ass_opt = f"ass='{ffmpeg.escape_filter_path(ass)}'"
    if fonts_dir.is_dir():
        ass_opt += f":fontsdir='{ffmpeg.escape_filter_path(fonts_dir)}'"
    cur = "0:v"
    # graphic overlays (Hyperframes / Motion Skills output), under the captions
    for k, g in enumerate(plan.graphic_overlays):
        gp = Path(g.path)
        if not gp.exists():
            log.warning("graphic overlay missing, skipped: %s", gp)
            continue
        loop = ["-loop", "1"] if gp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else []
        inputs += [*loop, "-i", str(gp)]
        f.append(f"[{nxt}:v]format=rgba,setpts=PTS-STARTPTS+{g.start:.3f}/TB[g{k}]")
        f.append(f"[{cur}][g{k}]overlay={g.x}:{g.y}:enable='between(t,{g.start:.3f},{g.end:.3f})':eof_action=pass[gv{k}]")
        cur = f"gv{k}"
        nxt += 1
    f.append(f"[{cur}]{ass_opt}[cap]")
    cur = "cap"
    wm = resolve_path(brand.assets.watermark)
    if wm and wm.exists():
        inputs += ["-i", str(wm)]
        sz = plat.safe_zone
        x, y = (s.format(l=sz.left, r=sz.right, t=sz.top, b=sz.bottom) for s in _WM_POS[brand.assets.watermark_position])
        f.append(f"[{nxt}:v]scale=180:-1,format=rgba,colorchannelmixer=aa=0.85[wm]")
        f.append(f"[{cur}][wm]overlay={x}:{y}[wmv]")
        cur = "wmv"
        nxt += 1
    f.append(f"[{cur}]format=yuv420p[main_v]")

    # audio: dialogue + optional ducked music bed
    a_cur = "0:a"
    if plan.music_bed and Path(plan.music_bed).exists():
        inputs += ["-stream_loop", "-1", "-i", plan.music_bed]
        f.append(f"[{nxt}:a]aresample=48000,aformat=channel_layouts=stereo,volume={plan.music_volume_db}dB[mus]")
        f.append("[0:a]asplit=2[dlg][key]")
        f.append("[mus][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[duck]")
        f.append("[dlg][duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[main_a]")
        nxt += 1
    else:
        f.append(f"[{a_cur}]anull[main_a]")

    # bumpers (Three.js skill output)
    seq = []
    for kind, clip in (("intro", plan.intro_clip), ("outro", plan.outro_clip)):
        if clip and Path(clip).exists():
            info = ffmpeg.probe(Path(clip))
            inputs += ["-i", clip]
            f += _norm_clip(nxt, kind, info.has_audio, info.duration, plan.fps or plat.fps)
            seq.append((kind, f"[{kind}v][{kind}a]"))
            nxt += 1
    order = [s for k, s in seq if k == "intro"] + ["[main_v][main_a]"] + [s for k, s in seq if k == "outro"]
    if len(order) > 1:
        f.append(f"{''.join(order)}concat=n={len(order)}:v=1:a=1[cv][ca]")
        v_out, a_pre = "cv", "ca"
    else:
        v_out, a_pre = "main_v", "main_a"
    # A plan that turns clip audio down (voiceover-first edits) keeps that offset after loudness
    # normalisation; otherwise loudnorm would pull the quiet bed straight back up to full level.
    lufs = plat.loudness_lufs + min(0.0, plan.source_audio_db) if not plan.music_bed else plat.loudness_lufs
    f.append(f"[{a_pre}]loudnorm=I={max(lufs, -40.0):.1f}:TP=-1.5:LRA=11,aresample=48000[aout]")

    export_dir.mkdir(parents=True, exist_ok=True)
    out = export_dir / f"{plat.id}.mp4"
    bufsize = plat.max_bitrate
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs,
           "-filter_complex", ";".join(f), "-map", f"[{v_out}]", "-map", "[aout]",
           "-t", f"{plat.max_duration:.3f}",
           "-c:v", "libx264", "-preset", rs.get("preset", "medium"), "-crf", str(rs.get("crf", 19)),
           "-maxrate", plat.max_bitrate, "-bufsize", bufsize, "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-r", str(plan.fps or plat.fps), "-g", str((plan.fps or plat.fps) * 2),
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", plat.audio_bitrate, "-ar", "48000",
           "-movflags", "+faststart", str(out)]
    ffmpeg.run(cmd, log_file=log_file)

    info = ffmpeg.probe(out)
    warnings = []
    if info.duration > plat.max_duration + 0.1:
        warnings.append(f"duration {info.duration:.1f}s exceeds {plat.max_duration}s")
    if plan.output_duration > plat.max_duration:
        warnings.append(f"plan was {plan.output_duration:.1f}s; hard-trimmed to {plat.max_duration:.0f}s")
    cover = export_dir / f"{plat.id}_cover.jpg"
    ffmpeg.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{min(0.8, info.duration / 3):.2f}",
                "-i", str(out), "-frames:v", "1", "-q:v", "3", str(cover)])
    srt = write_srt(export_dir / f"{plat.id}.srt", plan, transcript)

    tags = plan.hashtags[: plat.hashtag_limit]
    desc = (plan.description + ("\n\n" + " ".join(tags) if tags else ""))[: plat.caption_char_limit]
    meta = {
        "platform": plat.id, "brand": brand.id, "file": out.name, "cover": cover.name, "srt": srt.name,
        "title": plan.title, "description": desc, "hashtags": tags,
        "duration": round(info.duration, 2), "width": info.width, "height": info.height,
        "applied_trends": plan.applied_trends, "warnings": warnings,
    }
    meta_path = export_dir / f"{plat.id}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return ExportResult(platform=plat.id, path=str(out), metadata_path=str(meta_path), duration=info.duration,
                        width=info.width, height=info.height, size_bytes=out.stat().st_size, warnings=warnings)
