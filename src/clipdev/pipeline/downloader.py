"""Source metadata inspection, 1-hour batch math with 2-minute overlap, and selected-batch downloading."""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from clipdev.exceptions import CancelledError, DownloadError, SourceError
from clipdev.integrations.media_tools import (
    ffprobe_json,
    find_executable,
    probe_local_source,
    resolve_ffmpeg,
    run_subprocess,
    run_subprocess_streaming,
)
from clipdev.models import (
    BATCH_DURATION_SEC,
    BATCH_OVERLAP_SEC,
    BatchWindow,
    SourceInfo,
    TranscriptResult,
    TranscriptSegment,
)
from clipdev.storage.paths import make_source_id

logger = logging.getLogger(__name__)


def _format_hms(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_batch_windows(
    duration_sec: float,
    batch_duration_sec: float = BATCH_DURATION_SEC,
    overlap_sec: float = BATCH_OVERLAP_SEC,
) -> list[BatchWindow]:
    """Divide a source into logical 1-hour batches with 2-minute context overlap on internal edges."""
    if duration_sec <= 0.0:
        raise SourceError("Cannot compute batches for a video with zero or unknown duration.")
    n_batches = max(1, int(math.ceil(duration_sec / batch_duration_sec)))
    windows: list[BatchWindow] = []
    for idx in range(1, n_batches + 1):
        own_start = (idx - 1) * batch_duration_sec
        own_end = min(duration_sec, idx * batch_duration_sec)
        dl_start = max(0.0, own_start - overlap_sec) if idx > 1 else 0.0
        dl_end = min(duration_sec, own_end + overlap_sec) if idx < n_batches else duration_sec
        windows.append(
            BatchWindow(
                batch_index=idx,
                own_start_sec=round(own_start, 3),
                own_end_sec=round(own_end, 3),
                download_start_sec=round(dl_start, 3),
                download_end_sec=round(dl_end, 3),
            )
        )
    return windows


def _yt_dlp_base_cmd() -> list[str]:
    exe = find_executable("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def _yt_dlp_js_runtime_args() -> list[str]:
    """Explicitly pass an installed JS runtime (deno preferred, node fallback) to yt-dlp."""
    deno = find_executable("deno")
    if deno:
        return ["--js-runtimes", f"deno:{deno}", "--remote-components", "ejs:github"]
    node = find_executable("node")
    if node:
        return ["--js-runtimes", f"node:{node}", "--remote-components", "ejs:github"]
    return []


def inspect_source(locator: str) -> SourceInfo:
    """Inspect a URL (yt-dlp --dump-json --no-download) or local file (ffprobe) without downloading."""
    stripped = locator.strip()
    if not stripped:
        raise SourceError("Source URL or file path is empty.")

    lower = stripped.lower()
    if lower.startswith(("http://", "https://")):
        return inspect_url_source(stripped)

    local_path = Path(stripped)
    return probe_local_source(local_path)


def inspect_url_source(url: str) -> SourceInfo:
    cmd = [*_yt_dlp_base_cmd(), *_yt_dlp_js_runtime_args()]
    try:
        cmd.extend(["--ffmpeg-location", resolve_ffmpeg()])
    except Exception:
        pass
    cmd.extend(
        [
            "-f",
            "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
            "--dump-json",
            "--no-download",
            "--no-playlist",
            url,
        ]
    )
    try:
        proc = run_subprocess(cmd, timeout_sec=60)
    except Exception as exc:
        raise SourceError(f"Failed to inspect URL metadata: {exc}") from exc

    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise SourceError(f"Could not inspect URL '{url}': {err[:400]}")

    try:
        data = json.loads(proc.stdout.splitlines()[0])
    except (IndexError, json.JSONDecodeError) as exc:
        raise SourceError(f"yt-dlp returned invalid metadata JSON: {exc}") from exc

    is_live = bool(data.get("is_live", False))
    duration_raw = data.get("duration")
    if is_live or not duration_raw or float(duration_raw) <= 0:
        raise SourceError(
            "This URL appears to be a live stream without a fixed duration. "
            "Fixed-duration batch selection requires an available VOD or local file."
        )

    external_id = str(data.get("id") or "")
    categories = data.get("categories") or []
    category = str(categories[0]) if isinstance(categories, list) and categories else ""
    return SourceInfo(
        source_id=make_source_id("url", url, external_id=external_id),
        source_type="url",
        source_locator=url,
        title=str(data.get("title") or external_id or "Untitled Stream"),
        duration_sec=float(duration_raw),
        width=int(data.get("width") or 0),
        height=int(data.get("height") or 0),
        fps=float(data.get("fps") or 30.0),
        has_audio=data.get("acodec") != "none",
        category=category,
        is_live=False,
        extra={
            "extractor": str(data.get("extractor") or ""),
            "uploader": str(data.get("uploader") or ""),
        },
    )


def _validate_media_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        info = ffprobe_json(path)
        streams = info.get("streams", [])
        fmt = info.get("format", {})
        has_video = any(s.get("codec_type") == "video" for s in streams)
        dur = float(fmt.get("duration") or 0.0)
        return has_video and dur > 0.0
    except Exception:
        return False


import re

_VTT_TIME_RE = re.compile(
    r"(?P<sh>\d+):(?P<sm>\d{2}):(?P<ss>\d{2})\.(?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d+):(?P<em>\d{2}):(?P<es>\d{2})\.(?P<ems>\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def _vtt_ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_vtt_to_transcript(
    vtt_text: str,
    window_start_sec: float,
    window_end_sec: float,
) -> TranscriptResult:
    """Parse WebVTT subtitles into deduplicated TranscriptSegments within [window_start_sec, window_end_sec]."""
    segments: list[TranscriptSegment] = []
    lines = vtt_text.replace("\r\n", "\n").splitlines()
    i = 0
    last_text = ""

    while i < len(lines):
        m = _VTT_TIME_RE.search(lines[i])
        if not m:
            i += 1
            continue
        start_sec = _vtt_ts_to_sec(m.group("sh"), m.group("sm"), m.group("ss"), m.group("sms"))
        end_sec = _vtt_ts_to_sec(m.group("eh"), m.group("em"), m.group("es"), m.group("ems"))
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            cleaned = _VTT_TAG_RE.sub("", lines[i]).strip()
            if cleaned and not cleaned.isdigit():
                cue_lines.append(cleaned)
            i += 1
        if end_sec < window_start_sec or start_sec > window_end_sec:
            continue
        if not cue_lines:
            continue
        # YouTube auto-subs repeat the previous line on top of the new line; take only new text
        text = " ".join(cue_lines).strip()
        if last_text and text.startswith(last_text):
            new_part = text[len(last_text) :].strip()
            if not new_part:
                continue
            text = new_part
        elif text == last_text:
            continue
        if not text:
            continue
        last_text = text
        clamped_s = max(window_start_sec, start_sec)
        clamped_e = min(window_end_sec, max(clamped_s + 0.1, end_sec))
        segments.append(TranscriptSegment(start=round(clamped_s, 3), end=round(clamped_e, 3), text=text, words=[]))

    total_dur = max(1.0, window_end_sec - window_start_sec)
    speech_dur = sum(max(0.0, s.end - s.start) for s in segments)
    speech_ratio = min(1.0, speech_dur / total_dur)
    return TranscriptResult(language="en", segments=segments, speech_ratio=speech_ratio, model_name="youtube-captions")


def download_youtube_transcript(
    source: SourceInfo,
    window: BatchWindow,
    batch_cache_dir: Path,
    cancel_event: Any | None = None,
    timeout_sec: float = 60.0,
) -> TranscriptResult | None:
    """Fetch YouTube auto/manual subtitles (~3-5s, no video/audio download). Returns None if unavailable."""
    if source.source_type != "url":
        return None
    batch_cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_stem = f".subs_b{window.batch_index}"
    tmp_template = str(batch_cache_dir / f"{tmp_stem}.%(ext)s")

    cmd = [
        *_yt_dlp_base_cmd(),
        *_yt_dlp_js_runtime_args(),
        "--no-playlist",
        "--skip-download",
        "--write-sub",
        "--write-auto-sub",
        "--sub-lang",
        "en,en-US,en-GB,en-orig",
        "--sub-format",
        "vtt",
        "-o",
        tmp_template,
        source.source_locator,
    ]
    try:
        proc = run_subprocess(cmd, timeout_sec=timeout_sec, cancel_event=cancel_event)
    except CancelledError:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            leftover.unlink(missing_ok=True)
        raise
    except Exception as exc:
        logger.debug("YouTube caption fetch skipped: %s", exc)
        return None

    vtt_files = sorted(batch_cache_dir.glob(f"{tmp_stem}*.vtt"))
    try:
        if proc.returncode != 0 and not vtt_files:
            return None
        if not vtt_files:
            return None
        raw = vtt_files[0].read_text(encoding="utf-8", errors="ignore")
        result = parse_vtt_to_transcript(raw, window.download_start_sec, window.download_end_sec)
        if not result.segments:
            return None
        return result
    finally:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            leftover.unlink(missing_ok=True)


def _validate_audio_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        info = ffprobe_json(path)
        streams = info.get("streams", [])
        fmt = info.get("format", {})
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        dur = float(fmt.get("duration") or 0.0)
        return has_audio and dur > 0.0
    except Exception:
        return False


def download_batch_audio(
    source: SourceInfo,
    window: BatchWindow,
    batch_cache_dir: Path,
    cancel_event: Any | None = None,
    progress_cb: Callable[[str], None] | None = None,
    timeout_sec: float = 1800.0,
    concurrent_fragments: int = 4,
) -> Path:
    """Download ONLY the audio track for the selected YouTube batch window.

    Audio-only batches are ~20-30x smaller than 1080p video, so transcription,
    candidate discovery, and Ollama evaluation run first, and video is fetched
    only for the selected candidate slices.
    """
    batch_cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = batch_cache_dir / f"audio_b{window.batch_index}.m4a"
    if target_path.exists():
        if _validate_audio_file(target_path):
            logger.info("Reusing validated cached audio segment: %s", target_path)
            return target_path
        logger.warning("Removing corrupt/incomplete cached audio: %s", target_path)
        target_path.unlink(missing_ok=True)

    start_ts = _format_hms(window.download_start_sec)
    end_ts = _format_hms(window.download_end_sec)
    tmp_stem = f".audio_b{window.batch_index}.downloading"
    tmp_template = str(batch_cache_dir / f"{tmp_stem}.%(ext)s")

    cmd = [
        *_yt_dlp_base_cmd(),
        *_yt_dlp_js_runtime_args(),
        "--ffmpeg-location",
        resolve_ffmpeg(),
        "--no-playlist",
        "--continue",
        "--newline",
        "-N",
        str(max(1, int(concurrent_fragments))),
        "--download-sections",
        f"*{start_ts}-{end_ts}",
        "-f",
        "bestaudio[ext=m4a]/bestaudio/best",
        "-x",
        "--audio-format",
        "m4a",
        "-o",
        tmp_template,
        source.source_locator,
    ]
    last_emit = [0.0]

    def _on_line(line: str) -> None:
        if progress_cb is None:
            return
        if line.startswith("[download]") or "time=" in line or line.startswith("[ExtractAudio]"):
            now = time.monotonic()
            if now - last_emit[0] >= 1.0 or "100%" in line or line.startswith("[ExtractAudio]"):
                last_emit[0] = now
                progress_cb(line[:140])

    try:
        proc = run_subprocess_streaming(cmd, on_line=_on_line, timeout_sec=timeout_sec, cancel_event=cancel_event)
    except CancelledError:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(
            f"Audio download timed out after {int(timeout_sec)}s for {window.label} "
            f"({start_ts}–{end_ts}). Partial files were kept so retry can resume."
        ) from exc
    except Exception:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise

    if proc.returncode != 0:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        err_text = proc.stderr.strip()
        err_lines = [ln for ln in err_text.splitlines() if ln.strip().startswith("ERROR:")]
        summary = " | ".join(err_lines) if err_lines else err_text[-500:]
        raise DownloadError(f"yt-dlp audio download failed for {window.label}: {summary[:500]}")

    candidates = [p for p in batch_cache_dir.glob(f"{tmp_stem}.*") if p.is_file() and ".part" not in p.name]
    for cand in candidates:
        if _validate_audio_file(cand):
            cand.replace(target_path)
            return target_path
        cand.unlink(missing_ok=True)

    raise DownloadError(f"Downloaded audio for {window.label} is missing or unreadable.")


def download_clip_slice(
    source: SourceInfo,
    start_sec: float,
    end_sec: float,
    target_path: Path,
    cancel_event: Any | None = None,
    progress_cb: Callable[[str], None] | None = None,
    timeout_sec: float = 600.0,
    concurrent_fragments: int = 4,
) -> Path:
    """Download a single candidate clip video slice (stream copy) for audio-first YouTube batches."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        if _validate_media_file(target_path):
            return target_path
        target_path.unlink(missing_ok=True)

    start_ts = _format_hms(max(0.0, start_sec))
    end_ts = _format_hms(max(start_sec + 1.0, end_sec))
    tmp_stem = f".{target_path.stem}.downloading"
    tmp_template = str(target_path.parent / f"{tmp_stem}.%(ext)s")

    cmd = [
        *_yt_dlp_base_cmd(),
        *_yt_dlp_js_runtime_args(),
        "--ffmpeg-location",
        resolve_ffmpeg(),
        "--no-playlist",
        "--continue",
        "--newline",
        "-N",
        str(max(1, int(concurrent_fragments))),
        "--download-sections",
        f"*{start_ts}-{end_ts}",
        "--merge-output-format",
        "mp4",
        "-f",
        "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "-o",
        tmp_template,
        source.source_locator,
    ]
    last_emit = [0.0]

    def _on_line(line: str) -> None:
        if progress_cb is None:
            return
        if line.startswith("[download]") or "time=" in line or line.startswith("[Merger]"):
            now = time.monotonic()
            if now - last_emit[0] >= 1.0 or "100%" in line or line.startswith("[Merger]"):
                last_emit[0] = now
                progress_cb(line[:140])

    try:
        proc = run_subprocess_streaming(cmd, on_line=_on_line, timeout_sec=timeout_sec, cancel_event=cancel_event)
    except CancelledError:
        for leftover in target_path.parent.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(
            f"Clip slice download timed out after {int(timeout_sec)}s ({start_ts}–{end_ts})."
        ) from exc
    except Exception:
        for leftover in target_path.parent.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise

    if proc.returncode != 0:
        for leftover in target_path.parent.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        err_text = proc.stderr.strip()
        err_lines = [ln for ln in err_text.splitlines() if ln.strip().startswith("ERROR:")]
        summary = " | ".join(err_lines) if err_lines else err_text[-500:]
        raise DownloadError(f"yt-dlp clip slice download failed ({start_ts}–{end_ts}): {summary[:500]}")

    candidates = [p for p in target_path.parent.glob(f"{tmp_stem}.*") if p.is_file() and ".part" not in p.name]
    for cand in candidates:
        if _validate_media_file(cand):
            cand.replace(target_path)
            return target_path
        cand.unlink(missing_ok=True)

    raise DownloadError(f"Downloaded clip slice ({start_ts}–{end_ts}) is missing or unreadable.")


def download_batch_segment(
    source: SourceInfo,
    window: BatchWindow,
    batch_cache_dir: Path,
    cancel_event: Any | None = None,
    progress_cb: Callable[[str], None] | None = None,
    timeout_sec: float = 3600.0,
    concurrent_fragments: int = 4,
) -> Path:
    """Download or extract ONLY the selected batch time window.

    For local files, extracts the required window only when it is a subset of a longer file,
    or returns the original local file directly when the whole file fits in a single batch.
    Never modifies or deletes the original local source file.
    """
    batch_cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = batch_cache_dir / f"segment_b{window.batch_index}.mp4"

    # Reuse validated cached download; remove corrupt/incomplete leftovers safely
    if target_path.exists():
        if _validate_media_file(target_path):
            logger.info("Reusing validated cached segment: %s", target_path)
            return target_path
        logger.warning("Removing corrupt/incomplete cached segment: %s", target_path)
        target_path.unlink(missing_ok=True)

    # Clean up stale partial files from previously interrupted downloads
    for stale in batch_cache_dir.glob(f"*segment_b{window.batch_index}*.part*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    if source.source_type == "local":
        src_path = Path(source.source_locator).resolve()
        if not src_path.is_file():
            raise SourceError(f"Original local file is no longer accessible: {src_path}")

        is_full_file = window.download_start_sec <= 0.1 and window.download_end_sec >= source.duration_sec - 0.1
        if is_full_file:
            return src_path

        ffmpeg = resolve_ffmpeg()
        seg_dur = max(0.5, window.download_end_sec - window.download_start_sec)
        tmp_path = batch_cache_dir / f".segment_b{window.batch_index}.part.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{window.download_start_sec:.3f}",
            "-t",
            f"{seg_dur:.3f}",
            "-i",
            str(src_path),
            "-c",
            "copy",
            str(tmp_path),
        ]
        proc = run_subprocess(cmd, timeout_sec=600, cancel_event=cancel_event)
        if proc.returncode != 0 or not _validate_media_file(tmp_path):
            tmp_path.unlink(missing_ok=True)
            raise DownloadError(f"Failed to extract local batch segment: {proc.stderr.strip()[:400]}")
        tmp_path.replace(target_path)
        return target_path

    # URL source: download ONLY the selected window via yt-dlp --download-sections
    # Uses stream copy (no --force-keyframes-at-cuts) so 1-hour batches don't re-encode on CPU.
    # Keeps partial `.part` fragments across timeouts so `--continue` can resume.
    start_ts = _format_hms(window.download_start_sec)
    end_ts = _format_hms(window.download_end_sec)
    tmp_stem = f".segment_b{window.batch_index}.downloading"
    tmp_template = str(batch_cache_dir / f"{tmp_stem}.%(ext)s")

    cmd = [
        *_yt_dlp_base_cmd(),
        *_yt_dlp_js_runtime_args(),
        "--ffmpeg-location",
        resolve_ffmpeg(),
        "--no-playlist",
        "--continue",
        "--newline",
        "-N",
        str(max(1, int(concurrent_fragments))),
        "--download-sections",
        f"*{start_ts}-{end_ts}",
        "--merge-output-format",
        "mp4",
        "-f",
        "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "-o",
        tmp_template,
        source.source_locator,
    ]
    last_emit = [0.0]

    def _on_line(line: str) -> None:
        if progress_cb is None:
            return
        if line.startswith("[download]") or "time=" in line or line.startswith("[Merger]"):
            now = time.monotonic()
            if now - last_emit[0] >= 1.0 or "100%" in line or line.startswith("[Merger]"):
                last_emit[0] = now
                progress_cb(line[:140])

    try:
        proc = run_subprocess_streaming(cmd, on_line=_on_line, timeout_sec=timeout_sec, cancel_event=cancel_event)
    except CancelledError:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(
            f"Section download timed out after {int(timeout_sec)}s for {window.label} "
            f"({start_ts}–{end_ts}). Partial files were kept so retry can resume."
        ) from exc
    except Exception:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        raise

    if proc.returncode != 0:
        for leftover in batch_cache_dir.glob(f"{tmp_stem}*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        err_text = proc.stderr.strip()
        err_lines = [ln for ln in err_text.splitlines() if ln.strip().startswith("ERROR:")]
        summary = " | ".join(err_lines) if err_lines else err_text[-500:]
        raise DownloadError(f"yt-dlp section download failed for {window.label}: {summary[:500]}")

    candidates = [p for p in batch_cache_dir.glob(f"{tmp_stem}.*") if p.is_file() and ".part" not in p.name]
    for cand in candidates:
        if _validate_media_file(cand):
            cand.replace(target_path)
            return target_path
        cand.unlink(missing_ok=True)

    raise DownloadError(f"Downloaded segment for {window.label} is missing or unreadable.")
