"""Word-highlighted ASS subtitle generation using pysubs2 and real Whisper timestamps."""

from __future__ import annotations

import re
from pathlib import Path

import pysubs2

from clipdev.config import CaptionStyleConfig
from clipdev.models import TARGET_HEIGHT, TARGET_WIDTH, WordTiming

_EMPHASIS_STOPWORDS = {
    "THE",
    "AND",
    "BUT",
    "FOR",
    "NOT",
    "YOU",
    "ARE",
    "THIS",
    "THAT",
    "WITH",
    "FROM",
    "HAVE",
    "WAS",
    "WERE",
    "WILL",
    "WHAT",
    "WHEN",
    "WHERE",
    "JUST",
    "LIKE",
    "ABOUT",
}
_NUMBER_RE = re.compile(r"\d")


def hex_to_pysubs_color(hex_color: str, alpha: int = 0) -> pysubs2.Color:
    """Convert #RRGGBB to pysubs2.Color(r, g, b, a) where a=0 is opaque."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return pysubs2.Color(255, 255, 255, alpha)
    return pysubs2.Color(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def hex_to_ass_bgr(hex_color: str) -> str:
    """Convert #RRGGBB to ASS inline override color string &HBBGGRR&."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return "&HFFFFFF&"
    r, g, b = h[0:2].upper(), h[2:4].upper(), h[4:6].upper()
    return f"&H{b}{g}{r}&"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def is_emphasis_word(word: str) -> bool:
    """Highlight genuinely notable words (numbers, strong punctuation, ALL-CAPS words)."""
    cleaned = word.strip().strip(".,!?;:\"'()[]")
    if not cleaned:
        return False
    if _NUMBER_RE.search(cleaned):
        return True
    if len(cleaned) >= 3 and cleaned.isupper() and cleaned.isalpha() and cleaned not in _EMPHASIS_STOPWORDS:
        return True
    return False


def group_words_into_lines(
    words: list[WordTiming],
    max_words: int = 3,
    pause_gap_sec: float = 0.65,
) -> list[list[WordTiming]]:
    """Group chronologically ordered word timings into readable 2-4 word caption phrases."""
    max_words = max(2, min(4, int(max_words)))
    groups: list[list[WordTiming]] = []
    current: list[WordTiming] = []

    for w in words:
        text = w.word.strip()
        if not text:
            continue
        if current:
            gap = w.start - current[-1].end
            prev_ends_sentence = current[-1].word.strip().endswith((".", "!", "?"))
            if len(current) >= max_words or gap > pause_gap_sec or prev_ends_sentence:
                groups.append(current)
                current = []
        current.append(w)

    if current:
        groups.append(current)
    return groups


def generate_ass_captions(
    words: list[WordTiming],
    clip_start_sec: float,
    clip_end_sec: float,
    output_path: Path,
    style_cfg: CaptionStyleConfig | None = None,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
) -> Path | None:
    """Generate a word-highlighted ASS file from real Whisper word timestamps.

    Returns output_path if at least one caption event was created, or None if there is no speech.
    """
    cfg = style_cfg or CaptionStyleConfig()

    # Keep only words intersecting [clip_start_sec, clip_end_sec] and rebase to clip-local time.
    local_words: list[WordTiming] = []
    clip_dur = max(0.0, clip_end_sec - clip_start_sec)
    for w in sorted(words, key=lambda x: (x.start, x.end)):
        if w.end <= clip_start_sec or w.start >= clip_end_sec:
            continue
        text = w.word.strip()
        if not text:
            continue
        ls = max(0.0, w.start - clip_start_sec)
        le = min(clip_dur, max(ls + 0.04, w.end - clip_start_sec))
        local_words.append(WordTiming(word=text, start=ls, end=le, probability=w.probability))

    if not local_words:
        return None

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(width)
    subs.info["PlayResY"] = str(height)
    subs.info["ScaledBorderAndShadow"] = "yes"
    subs.info["WrapStyle"] = "2"

    margin_v = int(round(height * max(0.18, min(0.38, cfg.margin_bottom_pct))))
    style = pysubs2.SSAStyle(
        fontname=cfg.font_name,
        fontsize=float(cfg.font_size),
        primarycolor=hex_to_pysubs_color(cfg.primary_color),
        secondarycolor=hex_to_pysubs_color(cfg.highlight_color),
        outlinecolor=hex_to_pysubs_color(cfg.outline_color),
        backcolor=pysubs2.Color(0, 0, 0, 140),
        bold=True,
        outline=float(cfg.outline_width),
        shadow=float(cfg.shadow_depth),
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=70,
        marginr=70,
        marginv=margin_v,
    )
    subs.styles["Default"] = style

    primary_bgr = hex_to_ass_bgr(cfg.primary_color)
    highlight_bgr = hex_to_ass_bgr(cfg.highlight_color)
    emphasis_bgr = hex_to_ass_bgr(cfg.emphasis_color)

    groups = group_words_into_lines(local_words, max_words=cfg.max_words_per_line)
    last_end_ms = 0

    for group in groups:
        for active_idx, active_word in enumerate(group):
            start_ms = max(last_end_ms, int(round(active_word.start * 1000)))
            # Hold active word until next word in group starts, or its own end time
            if active_idx + 1 < len(group):
                next_start_ms = int(round(group[active_idx + 1].start * 1000))
                end_ms = max(start_ms + 40, min(next_start_ms, int(round(active_word.end * 1000)) + 180))
            else:
                end_ms = max(start_ms + 40, int(round(active_word.end * 1000)))
            if end_ms > int(round(clip_dur * 1000)):
                end_ms = max(start_ms + 20, int(round(clip_dur * 1000)))
            if end_ms <= start_ms:
                continue

            parts: list[str] = []
            for idx, w in enumerate(group):
                escaped = _escape_ass_text(w.word.strip())
                if idx == active_idx:
                    color = emphasis_bgr if is_emphasis_word(w.word) else highlight_bgr
                    parts.append(f"{{\\c{color}\\fscx108\\fscy108}}{escaped}{{\\c{primary_bgr}\\fscx100\\fscy100}}")
                elif is_emphasis_word(w.word):
                    parts.append(f"{{\\c{emphasis_bgr}}}{escaped}{{\\c{primary_bgr}}}")
                else:
                    parts.append(escaped)

            subs.events.append(
                pysubs2.SSAEvent(
                    start=start_ms,
                    end=end_ms,
                    text=" ".join(parts),
                    style="Default",
                )
            )
            last_end_ms = end_ms

    if not subs.events:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(output_path), encoding="utf-8")
    return output_path
