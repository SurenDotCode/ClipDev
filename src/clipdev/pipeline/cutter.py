"""Word- and sentence-safe clip boundary refinement."""

from __future__ import annotations

from clipdev.models import ContentProfile, TranscriptResult, WordTiming


def _ends_sentence(word: str) -> bool:
    stripped = word.strip().rstrip('"\')]}')
    return stripped.endswith((".", "!", "?"))


def refine_boundaries(
    raw_start: float,
    raw_end: float,
    window_start: float,
    window_end: float,
    transcript: TranscriptResult | None,
    profile: ContentProfile,
) -> tuple[float, float]:
    """Refine candidate boundaries without cutting mid-word, preserving source timeline.

    Adds configured padding and clamps strictly inside [window_start, window_end].
    """
    start = max(window_start, raw_start)
    end = min(window_end, raw_end)
    if end <= start:
        return start, min(window_end, start + 1.0)

    padding = max(0.0, profile.padding_sec)
    words: list[WordTiming] = transcript.all_words() if transcript else []

    if words:
        # Snap start backwards to the beginning of the enclosing or nearest sentence start
        # without cutting through a spoken word.
        enclosing_start = [w for w in words if w.start <= start < w.end]
        if enclosing_start:
            start = enclosing_start[0].start

        # Prefer natural sentence boundary within 3 seconds before start
        prev_words = [w for w in words if w.end <= start and (start - w.end) <= 3.0]
        sentence_breaks = [w for w in prev_words if _ends_sentence(w.word)]
        if sentence_breaks:
            last_break = sentence_breaks[-1]
            # Start at the word immediately after the sentence break
            idx = words.index(last_break)
            if idx + 1 < len(words) and words[idx + 1].start >= window_start:
                start = min(start, words[idx + 1].start)

        # Snap end forward to finish enclosing spoken word
        enclosing_end = [w for w in words if w.start < end <= w.end]
        if enclosing_end:
            end = enclosing_end[-1].end

        # Prefer finishing the current sentence if it ends within 5 seconds
        next_words = [w for w in words if end <= w.start <= end + 5.0]
        for w in next_words:
            if _ends_sentence(w.word):
                end = w.end
                break

    # Apply breathing padding and clamp strictly inside the downloaded segment window
    start = max(window_start, start - padding)
    end = min(window_end, end + padding)

    # Guarantee minimum valid span if window allows
    if end <= start:
        end = min(window_end, start + 1.0)

    return round(start, 3), round(end, 3)
