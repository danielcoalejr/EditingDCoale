"""Caption + on-screen text generation as ASS subtitles (burned by libass in ffmpeg).

Caption styles (brand captions.style, or a trend override):
  word_pop  short chunks, the spoken word highlighted and popped (classic short-form look)
  karaoke   chunk shown whole, colour sweeps across words as they are spoken
  phrase    clean 1-2 line phrases, fade in; most readable
  minimal   smaller, lower, no highlight
  reveal    words appear one at a time as they're spoken, one solid colour (layout never jumps)
All placement is clamped inside the platform safe zone.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import BrandPreset, PlatformSpec
from .models import EditPlan, TextOverlay, Transcript, Word

STYLES = ("word_pop", "karaoke", "phrase", "minimal", "reveal")


def ass_color(hex_color: str, alpha: float = 0.0) -> str:
    """'#RRGGBB' -> '&HAABBGGRR' (alpha 0 = opaque)."""
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    a = f"{int(round(alpha * 255)):02X}"
    return f"&H{a}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


# ---------------------------------------------------------------- timeline remapping
@dataclass
class OutWord:
    start: float
    end: float
    text: str
    cut_index: int


def remap_words(words: list[Word], plan: EditPlan) -> list[OutWord]:
    """Map source-timeline words onto the output timeline defined by plan.cuts."""
    out: list[OutWord] = []
    offset = 0.0
    sp = max(plan.speed, 0.01)
    for ci, c in enumerate(plan.cuts):
        csp = sp * max(c.speed, 0.01)
        if c.role == "flash":          # no captions over the 0.1 s flash-intro shots
            offset += c.duration / csp
            continue
        for w in words:
            mid = (w.start + w.end) / 2
            if c.start <= mid < c.end:
                s = offset + (max(w.start, c.start) - c.start) / csp
                e = offset + (min(w.end, c.end) - c.start) / csp
                out.append(OutWord(round(s, 3), round(max(e, s + 0.05), 3), w.text.strip(), ci))
        offset += c.duration / csp
    out.sort(key=lambda w: w.start)
    return out


def chunk_words(words: list[OutWord], per_chunk: int, plan: EditPlan, max_gap: float = 0.6) -> list[list[OutWord]]:
    chunks: list[list[OutWord]] = []
    cur: list[OutWord] = []
    for w in words:
        jump = bool(cur) and (w.cut_index != cur[-1].cut_index and
                              abs(plan.cuts[w.cut_index].start - plan.cuts[cur[-1].cut_index].end) > 0.3)
        if cur and (len(cur) >= per_chunk or w.start - cur[-1].end > max_gap or jump
                    or cur[-1].text.endswith((".", "?", "!", ","))):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


# ------------------------------------------------------------------------ rendering
def _y_for(position: float, font_size: int, plat: PlatformSpec) -> int:
    y = int(position * plat.height)
    lo = plat.safe_zone.top + font_size
    hi = plat.height - plat.safe_zone.bottom - font_size
    return max(lo, min(hi, y))


def _x_center(plat: PlatformSpec) -> int:
    return (plat.safe_zone.left + plat.width - plat.safe_zone.right) // 2


def build_ass(plan: EditPlan, transcript: Transcript, brand: BrandPreset, plat: PlatformSpec) -> str:
    c, o = brand.captions, brand.overlay_text
    style = plan.caption_style if plan.caption_style in STYLES else "phrase"
    size = int(c.font_size * (0.8 if style == "minimal" else 1.0))
    bold = -1 if c.bold else 0
    ml, mr = plat.safe_zone.left + 20, plat.safe_zone.right + 20
    if o.box_opacity > 0:
        hook_style = (f"Style: Hook,{o.font},{o.font_size},{ass_color(o.color)},{ass_color(o.color)},"
                      f"{ass_color(o.box_color, 1 - o.box_opacity)},{ass_color(o.box_color, 1 - o.box_opacity)},"
                      f"-1,0,0,0,100,100,0,0,3,18,0,5,{ml},{mr},0,1")
    else:  # clean look: plain text, thin dark edge + soft drop shadow for legibility, no box
        hook_style = (f"Style: Hook,{o.font},{o.font_size},{ass_color(o.color)},{ass_color(o.color)},"
                      f"{ass_color('#000000', 0.55)},{ass_color('#000000', 0.6)},"
                      f"-1,0,0,0,100,100,0,0,1,1.5,3,5,{ml},{mr},0,1")
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {plat.width}
PlayResY: {plat.height}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{c.font},{size},{ass_color(c.primary_color)},{ass_color(c.highlight_color)},{ass_color(c.outline_color)},{ass_color('#000000', 0.5)},{bold},0,0,0,100,100,0,0,1,{c.outline},{c.shadow},5,{ml},{mr},0,1
Style: Kara,{c.font},{size},{ass_color(c.highlight_color)},{ass_color(c.primary_color)},{ass_color(c.outline_color)},{ass_color('#000000', 0.5)},{bold},0,0,0,100,100,0,0,1,{c.outline},{c.shadow},5,{ml},{mr},0,1
{hook_style}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    x = _x_center(plat)
    y = _y_for(c.position + (0.06 if style == "minimal" else 0), size, plat)
    hi = ass_color(c.highlight_color)
    up = (lambda s: s.upper()) if c.uppercase else (lambda s: s)

    if plan.captions_enabled and plat.burn_captions:
        words = remap_words(transcript.all_words(), plan)
        for ch in chunk_words(words, c.words_per_chunk, plan):
            start, end = ch[0].start, ch[-1].end + 0.08
            texts = [_esc(up(w.text)) for w in ch]
            pos = f"\\pos({x},{y})"
            if style == "word_pop":
                for k, w in enumerate(ch):
                    w_end = ch[k + 1].start if k + 1 < len(ch) else end
                    parts = [f"{{\\c{hi}\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)}}{t}{{\\r}}" if i == k else t
                             for i, t in enumerate(texts)]
                    lines.append(f"Dialogue: 1,{ass_time(w.start)},{ass_time(w_end)},Cap,,0,0,0,,{{{pos}}}" + " ".join(parts))
            elif style == "reveal":
                for k, w in enumerate(ch):
                    w_end = ch[k + 1].start if k + 1 < len(ch) else end
                    shown = " ".join(texts[: k + 1])
                    hidden = " ".join(texts[k + 1:])
                    body = shown + (f" {{\\alpha&HFF&}}{hidden}" if hidden else "")
                    lines.append(f"Dialogue: 1,{ass_time(w.start)},{ass_time(w_end)},Cap,,0,0,0,,{{{pos}}}" + body)
            elif style == "karaoke":
                ks = []
                for k, w in enumerate(ch):
                    nxt = ch[k + 1].start if k + 1 < len(ch) else w.end
                    ks.append(f"{{\\kf{max(1, int(round((nxt - w.start) * 100)))}}}{texts[k]}")
                lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Kara,,0,0,0,,{{{pos}}}" + " ".join(ks))
            else:  # phrase / minimal
                fade = "\\fad(80,60)" if style == "phrase" else ""
                lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{{pos}{fade}}}" + " ".join(texts))

    for ov in plan.text_overlays:
        lines.append(_overlay_line(ov, brand, plat))
    return head + "\n".join(lines) + "\n"


def _overlay_line(ov: TextOverlay, brand: BrandPreset, plat: PlatformSpec) -> str:
    o = brand.overlay_text
    raw = ov.text.upper() if o.uppercase else ov.text
    x = _x_center(plat)
    if ov.kind == "stats":
        # end card: one line per stat, centred in the frame, bigger box
        lines = [_esc(l.strip()) for l in raw.split("\n") if l.strip()]
        y = _y_for(0.27, o.font_size, plat)   # upper third: clear of faces in selfie footage and of captions
        anim = "\\fad(120,0)\\fscx80\\fscy80\\t(0,180,\\fscx100\\fscy100)"
        return (f"Dialogue: 3,{ass_time(ov.start)},{ass_time(ov.end)},Hook,,0,0,0,,"
                f"{{\\pos({x},{y}){anim}}}" + "\\N".join(lines))
    text = _esc(raw)
    if ov.kind == "label":
        size = int(o.font_size * 0.9)
        y = _y_for(o.position, o.font_size, plat) + int(o.font_size * 1.35)
        bord = "\\bord10" if o.box_opacity > 0 else ""
        anim = f"\\fs{size}{bord}\\fad(150,150)"
        return f"Dialogue: 2,{ass_time(ov.start)},{ass_time(ov.end)},Hook,,0,0,0,,{{\\pos({x},{y}){anim}}}{text}"
    if ov.kind == "cta":
        y = _y_for(o.position, o.font_size, plat)   # hook slot is free by the end; never collides with captions
        anim = "\\fad(150,0)\\fscx85\\fscy85"
    else:
        y = _y_for(o.position, o.font_size, plat)
        anim = "\\fad(60,200)\\fscx70\\fscy70\\t(0,140,\\fscx104\\fscy104)\\t(140,220,\\fscx100\\fscy100)"
    return f"Dialogue: 2,{ass_time(ov.start)},{ass_time(ov.end)},Hook,,0,0,0,,{{\\pos({x},{y}){anim}}}{text}"


def write_ass(path: Path, plan: EditPlan, transcript: Transcript, brand: BrandPreset, plat: PlatformSpec) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_ass(plan, transcript, brand, plat), encoding="utf-8")
    return path


def write_srt(path: Path, plan: EditPlan, transcript: Transcript, per_chunk: int = 6) -> Path:
    """Plain SRT sidecar (for platforms/uploads that accept separate caption files)."""
    words = remap_words(transcript.all_words(), plan)
    rows = []
    for i, ch in enumerate(chunk_words(words, per_chunk, plan), 1):
        rows.append(f"{i}\n{srt_time(ch[0].start)} --> {srt_time(ch[-1].end)}\n{' '.join(w.text for w in ch)}\n")
    path.write_text("\n".join(rows), encoding="utf-8")
    return path
