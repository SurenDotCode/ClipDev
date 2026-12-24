"""Chunked faster-whisper transcription with word-level timestamps and overlap reconciliation."""

from __future__ import annotations

import logging
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from clipdev.config import ClipDevConfig
from clipdev.exceptions import CancelledError, TranscriptionError
from clipdev.integrations.media_tools import resolve_ffmpeg, run_subprocess
from clipdev.models import TranscriptResult, TranscriptSegment, WordTiming

logger = logging.getLogger(__name__)


def merge_transcript_chunks(
    chunks: list[tuple[float, list[TranscriptSegment]]],
    dedupe_tolerance_sec: float = 0.25,
) -> list[TranscriptSegment]:
    """Merge overlapping transcript chunks using original source timeline offsets.

    `chunks` is a list of `(chunk_origin_sec, segments_in_source_time)`.
    Deduplicates overlapping words while keeping chronological order.
    """
    all_segments: list[TranscriptSegment] = []
    for _, segs in chunks:
        all_segments.extend(segs)
    all_segments.sort(key=lambda s: (s.start, s.end))

    merged: list[TranscriptSegment] = []
    last_word_end = -1.0
    last_word_norm = ""

    for seg in all_segments:
        if not seg.words:
            # Segment without word timings: deduplicate by overlap
            if merged and seg.start < merged[-1].end - dedupe_tolerance_sec and seg.text.strip() == merged[-1].text.strip():
                continue
            merged.append(seg)
            continue

        clean_words: list[WordTiming] = []
        for w in sorted(seg.words, key=lambda x: (x.start, x.end)):
            norm = w.word.strip().lower().strip(".,!?;:\"'")
            if w.start < last_word_end - dedupe_tolerance_sec:
                # Overlapping region: skip exact duplicate word
                if norm == last_word_norm:
                    continue
                # Or skip word fully inside already-emitted span
                if w.end <= last_word_end + 0.05:
                    continue
            clean_words.append(w)
            last_word_end = max(last_word_end, w.end)
            last_word_norm = norm

        if clean_words:
            text = " ".join(w.word.strip() for w in clean_words if w.word.strip())
            merged.append(
                TranscriptSegment(
                    start=clean_words[0].start,
                    end=clean_words[-1].end,
                    text=text,
                    words=clean_words,
                )
            )

    return merged


def compute_speech_ratio(segments: list[TranscriptSegment], total_duration_sec: float) -> float:
    if total_duration_sec <= 0.0 or not segments:
        return 0.0
    # Merge overlapping intervals
    intervals = sorted((max(0.0, s.start), max(0.0, s.end)) for s in segments if s.end > s.start)
    if not intervals:
        return 0.0
    covered = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
    covered += cur_e - cur_s
    return max(0.0, min(1.0, covered / total_duration_sec))


def _extract_audio_chunk_wav(
    media_path: Path,
    start_sec: float,
    duration_sec: float,
    out_wav: Path,
    cancel_event: Any | None = None,
) -> bool:
    """Extract a 16kHz mono PCM WAV chunk for faster-whisper. Returns False if no audio."""
    ffmpeg = resolve_ffmpeg()
    proc = run_subprocess(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-t",
            f"{max(0.1, duration_sec):.3f}",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        timeout_sec=120,
        cancel_event=cancel_event,
    )
    if proc.returncode != 0:
        logger.warning("Audio extraction failed at %.2fs: %s", start_sec, proc.stderr.strip()[:200])
        return False
    return out_wav.is_file() and out_wav.stat().st_size > 100


def _load_pcm16_wav_float32(wav_path: Path) -> np.ndarray:
    """Load a 16kHz mono s16le WAV into a float32 array in [-1, 1], bypassing PyAV."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def transcribe_media_chunked(
    media_path: Path,
    media_duration_sec: float,
    source_offset_sec: float,
    cfg: ClipDevConfig,
    has_audio: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: Any | None = None,
) -> TranscriptResult:
    """Transcribe a media file in overlapping chunks with original source timeline offsets."""
    if not has_audio or media_duration_sec <= 0.1:
        return TranscriptResult(language="none", segments=[], speech_ratio=0.0, model_name=cfg.whisper_model)

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except Exception as exc:
        raise TranscriptionError(f"faster-whisper is unavailable: {exc}") from exc

    chunk_sec = max(60.0, cfg.whisper_chunk_sec)
    overlap_sec = max(0.0, min(30.0, cfg.whisper_overlap_sec))
    step_sec = max(30.0, chunk_sec - overlap_sec)

    starts: list[float] = []
    pos = 0.0
    while pos < media_duration_sec:
        starts.append(pos)
        if pos + chunk_sec >= media_duration_sec:
            break
        pos += step_sec

    try:
        model = WhisperModel(
            cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            cpu_threads=max(1, int(cfg.whisper_cpu_threads)),
        )
    except Exception as exc:
        raise TranscriptionError(
            f"Failed to load Whisper model '{cfg.whisper_model}' ({cfg.whisper_device}/{cfg.whisper_compute_type}): {exc}"
        ) from exc

    chunk_results: list[tuple[float, list[TranscriptSegment]]] = []
    detected_lang = "unknown"

    with tempfile.TemporaryDirectory(prefix="clipdev_asr_") as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, local_start in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Transcription cancelled by user.")

            local_dur = min(chunk_sec, media_duration_sec - local_start)
            chunk_origin_source_sec = source_offset_sec + local_start
            wav_path = tmp_root / f"chunk_{idx:03d}.wav"

            if progress_cb:
                progress_cb(idx, len(starts), f"Transcribing chunk {idx + 1}/{len(starts)}")

            if not _extract_audio_chunk_wav(media_path, local_start, local_dur, wav_path, cancel_event):
                continue

            audio_array = _load_pcm16_wav_float32(wav_path)
            if audio_array.size == 0:
                continue

            segments_gen, info = model.transcribe(
                audio_array,
                word_timestamps=True,
                vad_filter=True,
                beam_size=1,
            )
            if detected_lang == "unknown" and getattr(info, "language", None):
                detected_lang = str(info.language)

            segs: list[TranscriptSegment] = []
            for seg in segments_gen:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Transcription cancelled by user.")
                words: list[WordTiming] = []
                for w in getattr(seg, "words", None) or []:
                    w_text = str(w.word).strip()
                    if not w_text:
                        continue
                    words.append(
                        WordTiming(
                            word=w_text,
                            start=chunk_origin_source_sec + float(w.start),
                            end=chunk_origin_source_sec + float(w.end),
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                    )
                segs.append(
                    TranscriptSegment(
                        start=chunk_origin_source_sec + float(seg.start),
                        end=chunk_origin_source_sec + float(seg.end),
                        text=str(seg.text).strip(),
                        words=words,
                    )
                )
            chunk_results.append((chunk_origin_source_sec, segs))
            wav_path.unlink(missing_ok=True)

            if progress_cb:
                progress_cb(idx + 1, len(starts), f"Completed chunk {idx + 1}/{len(starts)}")

    merged_segments = merge_transcript_chunks(chunk_results)
    speech_ratio = compute_speech_ratio(merged_segments, media_duration_sec)
    return TranscriptResult(
        language=detected_lang,
        segments=merged_segments,
        speech_ratio=speech_ratio,
        model_name=cfg.whisper_model,
    )
