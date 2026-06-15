"""Captions — word-level animated ASS subtitles (+ an SRT sidecar).

Builds a TikTok-style caption track where the currently-spoken word is
highlighted. Words are expected to be CLIP-RELATIVE (start at t=0); render.py
burns the .ass via libass. See approach.md stage [6] / captions.
"""

from __future__ import annotations

from pathlib import Path

from ltr.types import Word

# &HAABBGGRR colours
_WHITE = "&H00FFFFFF"
_HIGHLIGHT = "&H0000FFFF"  # yellow
_OUTLINE = "&H00000000"

_ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Reel,Arial,{fs},{white},{white},{outline},&H64000000,-1,0,0,0,100,100,0,0,1,5,2,2,80,80,{mv},1

[Events]
Format: Layer, Start, End, Style, MarginL, MarginR, Effect, Text
"""


def build_ass(
    words: list[Word],
    out_path: Path,
    *,
    video_w: int = 1080,
    video_h: int = 1920,
    max_words: int = 5,
    max_gap: float = 0.8,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = _ASS_HEADER.format(
        w=video_w, h=video_h, fs=round(video_h * 0.045), white=_WHITE,
        outline=_OUTLINE, mv=round(video_h * 0.22),
    )
    lines = [header]
    for chunk in _chunk_words(words, max_words, max_gap):
        chunk_end = chunk[-1].end
        for i, w in enumerate(chunk):
            start = w.start
            end = chunk[i + 1].start if i + 1 < len(chunk) else chunk_end
            if end <= start:
                continue
            text = _render_chunk(chunk, active=i)
            lines.append(
                f"Dialogue: 0,{_ass_ts(start)},{_ass_ts(end)},Reel,,0,0,0,,{text}"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_srt(words: list[Word], out_path: Path, *, max_words: int = 8) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, chunk in enumerate(_chunk_words(words, max_words, max_gap=1.0), start=1):
        text = " ".join(w.text.strip() for w in chunk).strip()
        blocks.append(f"{idx}\n{_srt_ts(chunk[0].start)} --> {_srt_ts(chunk[-1].end)}\n{text}\n")
    out_path.write_text("\n".join(blocks), encoding="utf-8")
    return out_path


# --- helpers ----------------------------------------------------------------

def _render_chunk(chunk: list[Word], *, active: int) -> str:
    parts = []
    for i, w in enumerate(chunk):
        token = w.text.strip().replace("{", "(").replace("}", ")")
        if i == active:
            parts.append(f"{{\\c{_HIGHLIGHT}\\b1}}{token}{{\\r}}")
        else:
            parts.append(token)
    return " ".join(parts)


def _chunk_words(words: list[Word], max_words: int, max_gap: float) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (len(cur) >= max_words or w.start - cur[-1].end > max_gap):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _ass_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _srt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
