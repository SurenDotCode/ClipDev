"""Multi-signal 1-second-bin candidate discovery with deduplication and batch ownership."""

from __future__ import annotations

import logging
import math
import re
import struct
import subprocess
from pathlib import Path

from clipdev.integrations.media_tools import resolve_ffmpeg
from clipdev.models import BatchWindow, CandidateClip, ContentProfile, TranscriptResult

logger = logging.getLogger(__name__)

_QUESTION_RE = re.compile(r"\?")
_EXCLAMATION_RE = re.compile(r"!")
_HOOK_TERMS = {
    "wait",
    "secret",
    "never",
    "always",
    "crazy",
    "unbelievable",
    "actually",
    "honestly",
    "insane",
    "mistake",
    "truth",
    "reason",
    "biggest",
    "shocking",
    "wtf",
    "omg",
    "literally",
}


def compute_audio_rms_bins(media_path: Path, duration_sec: float) -> list[float]:
    """Stream 16kHz mono PCM via FFmpeg and compute 1-second RMS energy bins without loading full video."""
    n_bins = max(1, int(math.ceil(duration_sec)))
    bins = [0.0] * n_bins
    try:
        ffmpeg = resolve_ffmpeg()
        proc = subprocess.Popen(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        bytes_per_sec = 8000 * 2  # 16-bit mono
        idx = 0
        assert proc.stdout is not None
        while idx < n_bins:
            chunk = proc.stdout.read(bytes_per_sec)
            if not chunk:
                break
            n_samples = len(chunk) // 2
            if n_samples == 0:
                break
            samples = struct.unpack(f"<{n_samples}h", chunk[: n_samples * 2])
            mean_sq = sum(s * s for s in samples) / n_samples
            bins[idx] = math.sqrt(mean_sq) / 32768.0
            idx += 1
        proc.stdout.close()
        proc.wait(timeout=10)
    except Exception as exc:
        logger.debug("Audio RMS analysis skipped: %s", exc)
    return bins


def compute_transcript_bins(
    transcript: TranscriptResult | None,
    origin_sec: float,
    duration_sec: float,
) -> tuple[list[float], list[list[str]]]:
    """Compute per-second speech activity and hook signal bins from transcript."""
    n_bins = max(1, int(math.ceil(duration_sec)))
    scores = [0.0] * n_bins
    tags: list[list[str]] = [[] for _ in range(n_bins)]
    if transcript is None:
        return scores, tags

    for seg in transcript.segments:
        local_s = max(0, int(math.floor(seg.start - origin_sec)))
        local_e = min(n_bins - 1, int(math.floor(seg.end - origin_sec)))
        text_lower = seg.text.lower()
        word_count = len(seg.text.split())
        seg_dur = max(0.5, seg.end - seg.start)
        speech_rate = word_count / seg_dur  # words/sec

        bonus = 0.0
        seg_tags: list[str] = []
        if speech_rate >= 2.8:
            bonus += 0.6
            seg_tags.append("fast_speech")
        if _QUESTION_RE.search(seg.text):
            bonus += 0.5
            seg_tags.append("question")
        if _EXCLAMATION_RE.search(seg.text):
            bonus += 0.5
            seg_tags.append("exclamation")
        if any(term in text_lower for term in _HOOK_TERMS):
            bonus += 0.7
            seg_tags.append("hook_phrase")
        if word_count >= 12:
            bonus += 0.4
            seg_tags.append("speech")

        for b in range(local_s, local_e + 1):
            scores[b] += 0.5 + bonus
            for t in seg_tags:
                if t not in tags[b]:
                    tags[b].append(t)
    return scores, tags


def deduplicate_peaks(
    scored_peaks: list[tuple[float, float, list[str]]],
    min_gap_sec: float,
    max_candidates: int,
) -> list[tuple[float, list[str]]]:
    """Select highest-salience peaks enforcing minimum separation between centers."""
    ordered = sorted(scored_peaks, key=lambda x: x[0], reverse=True)
    selected: list[tuple[float, list[str]]] = []
    for _, center_sec, tags in ordered:
        if any(abs(center_sec - existing_c) < min_gap_sec for existing_c, _ in selected):
            continue
        selected.append((center_sec, tags))
        if len(selected) >= max_candidates:
            break
    selected.sort(key=lambda x: x[0])
    return selected


def discover_candidates(
    media_path: Path,
    media_duration_sec: float,
    batch_window: BatchWindow,
    transcript: TranscriptResult | None,
    profile: ContentProfile,
    has_audio: bool = True,
) -> list[CandidateClip]:
    """Discover candidate windows inside `batch_window` using audio + transcript signals.

    Candidates whose midpoints fall outside the batch's logical ownership window are excluded
    so overlapping 2-minute regions never produce duplicate clips across batches.
    """
    origin = batch_window.download_start_sec
    n_bins = max(1, int(math.ceil(media_duration_sec)))

    audio_bins = compute_audio_rms_bins(media_path, media_duration_sec) if has_audio else [0.0] * n_bins
    # Normalize audio RMS by mean/std so loudness spikes are relative to this video
    mean_rms = sum(audio_bins) / len(audio_bins)
    var_rms = sum((v - mean_rms) ** 2 for v in audio_bins) / len(audio_bins)
    std_rms = math.sqrt(var_rms) or 1.0

    tr_bins, tr_tags = compute_transcript_bins(transcript, origin, media_duration_sec)

    combined: list[tuple[float, float, list[str]]] = []
    target_window = max(profile.min_duration_sec, min(profile.max_duration_sec, 35.0))
    half_win = target_window / 2.0

    for i in range(n_bins):
        z_audio = max(0.0, (audio_bins[i] - mean_rms) / std_rms) if i < len(audio_bins) else 0.0
        tags = list(tr_tags[i])
        if z_audio >= 1.5:
            tags.append("audio_peak")
        # Require meaningful combined signal; transcript carries higher weight than raw loudness
        score = tr_bins[i] * 1.4 + min(z_audio, 3.0) * 0.7
        center_source_sec = origin + i + 0.5
        if batch_window.own_start_sec <= center_source_sec < batch_window.own_end_sec or (
            batch_window.batch_index == 1 and center_source_sec <= batch_window.own_end_sec
        ):
            combined.append((score, center_source_sec, tags))

    if not combined:
        return []

    peaks = deduplicate_peaks(
        combined,
        min_gap_sec=profile.min_candidate_gap_sec,
        max_candidates=profile.max_candidates,
    )

    # Short video fallback: ensure at least 1 candidate for videos shorter than the gap
    if not peaks and media_duration_sec >= 5.0:
        center = (batch_window.own_start_sec + batch_window.own_end_sec) / 2.0
        peaks = [(center, ["fallback_window"])]

    candidates: list[CandidateClip] = []
    for idx, (center, tags) in enumerate(peaks, start=1):
        start_sec = max(batch_window.download_start_sec, center - half_win)
        end_sec = min(batch_window.download_end_sec, center + half_win)
        if end_sec <= start_sec:
            continue
        if not batch_window.contains_midpoint(start_sec, end_sec):
            continue

        excerpt = transcript.text_in_range(start_sec, end_sec) if transcript else ""
        ctx_before = transcript.text_in_range(max(batch_window.download_start_sec, start_sec - 10.0), start_sec) if transcript else ""
        ctx_after = transcript.text_in_range(end_sec, min(batch_window.download_end_sec, end_sec + 10.0)) if transcript else ""

        candidates.append(
            CandidateClip(
                id=f"batch_{batch_window.batch_index}_cand_{idx:03d}",
                batch_index=batch_window.batch_index,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                signals=tags[:6],
                transcript_excerpt=excerpt,
                context_before=ctx_before,
                context_after=ctx_after,
            )
        )

    return candidates
