"""FFmpeg, FFprobe, and yt-dlp discovery, safe subprocess execution, and media verification."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipdev.exceptions import CancelledError, RenderError, SourceError, ToolMissingError
from clipdev.models import SourceInfo, TARGET_HEIGHT, TARGET_WIDTH
from clipdev.storage.paths import make_source_id

logger = logging.getLogger(__name__)


def _common_tool_paths(name: str) -> list[Path]:
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates: list[Path] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        user_prof = os.environ.get("USERPROFILE", "")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe)
            candidates.append(Path(local_app) / "Programs" / "Ollama" / exe)
        if user_prof:
            candidates.append(Path(user_prof) / ".local" / "bin" / exe)
            candidates.append(Path(user_prof) / "scoop" / "shims" / exe)
    else:
        candidates.extend([Path("/opt/homebrew/bin") / exe, Path("/usr/local/bin") / exe, Path("/usr/bin") / exe])
    return candidates


def find_executable(name: str) -> str | None:
    """Find an executable in PATH or common user-level installation locations."""
    found = shutil.which(name)
    if found:
        return found
    for cand in _common_tool_paths(name):
        if cand.is_file():
            return str(cand)
    return None


def resolve_ffmpeg() -> str:
    """Resolve FFmpeg binary, falling back to imageio-ffmpeg if available."""
    found = find_executable("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass
    raise ToolMissingError(
        "FFmpeg was not found. Install FFmpeg (e.g. `winget install Gyan.FFmpeg` on Windows) or reinstall ClipDev dependencies."
    )


def resolve_ffprobe() -> str:
    """Resolve FFprobe binary."""
    found = find_executable("ffprobe")
    if found:
        return found
    # Check beside resolved ffmpeg
    try:
        ffmpeg_path = Path(resolve_ffmpeg())
        sibling = ffmpeg_path.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return str(sibling)
    except ToolMissingError:
        pass
    raise ToolMissingError(
        "FFprobe was not found. Install FFmpeg/FFprobe (e.g. `winget install Gyan.FFmpeg` on Windows)."
    )


def resolve_ollama() -> str | None:
    return find_executable("ollama")


def get_tool_version(binary: str, flag: str = "-version") -> str:
    try:
        proc = subprocess.run([binary, flag], capture_output=True, text=True, timeout=10, check=False)
        line = (proc.stdout or proc.stderr or "").strip().splitlines()
        return line[0] if line else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and any child processes (Windows process tree / POSIX process group)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            proc.wait(timeout=5)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        import signal

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=3)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def run_subprocess(
    args: list[str],
    timeout_sec: float | None = None,
    cancel_event: Any | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an external command safely as a structured arg list (never shell=True)."""
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Operation cancelled before subprocess started.")

    logger.debug("Running subprocess: %s", args)
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, **popen_kwargs)
    elapsed = 0.0
    poll_interval = 0.2
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_tree(proc)
                raise CancelledError("Operation cancelled by user.")
            if timeout_sec is not None and elapsed >= timeout_sec:
                _terminate_process_tree(proc)
                raise subprocess.TimeoutExpired(args, timeout_sec)
            try:
                stdout, stderr = proc.communicate(timeout=poll_interval)
                return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                elapsed += poll_interval
        stdout, stderr = proc.communicate()
        return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)
    except CancelledError:
        raise
    except subprocess.TimeoutExpired:
        raise


def run_subprocess_streaming(
    args: list[str],
    on_line: Any | None = None,
    timeout_sec: float | None = None,
    cancel_event: Any | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess while streaming merged stdout/stderr lines to `on_line`."""
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Operation cancelled before subprocess started.")

    logger.debug("Running streaming subprocess: %s", args)
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(args, **popen_kwargs)
    lines: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if line:
                lines.append(line)
                if len(lines) > 400:
                    del lines[:100]
                if on_line is not None:
                    try:
                        on_line(line)
                    except Exception:
                        pass

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    start_t = time.monotonic()
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_tree(proc)
                reader_thread.join(timeout=2)
                raise CancelledError("Operation cancelled by user.")
            if timeout_sec is not None and (time.monotonic() - start_t) >= timeout_sec:
                _terminate_process_tree(proc)
                reader_thread.join(timeout=2)
                raise subprocess.TimeoutExpired(args, timeout_sec)
            time.sleep(0.2)
        reader_thread.join(timeout=3)
        return subprocess.CompletedProcess(args, proc.returncode, "", "\n".join(lines))
    except (CancelledError, subprocess.TimeoutExpired):
        raise


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            n, d = float(num), float(den)
            return round(n / d, 3) if d > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def ffprobe_json(media_path: Path) -> dict[str, Any]:
    if not media_path.exists():
        raise SourceError(f"Media file does not exist: {media_path}")
    ffprobe = resolve_ffprobe()
    proc = run_subprocess(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        timeout_sec=30,
    )
    if proc.returncode != 0:
        raise SourceError(f"FFprobe failed for {media_path}: {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise SourceError(f"FFprobe returned invalid JSON for {media_path}: {exc}") from exc


def probe_local_source(path: Path) -> SourceInfo:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise SourceError(f"Local video file not found: {resolved}")
    data = ffprobe_json(resolved)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise SourceError(f"No readable video stream found in {resolved}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration_raw = fmt.get("duration") or video_stream.get("duration") or 0.0
    try:
        duration_sec = float(duration_raw)
    except (TypeError, ValueError):
        duration_sec = 0.0
    if duration_sec <= 0.0:
        raise SourceError(f"Local video has invalid or zero duration: {resolved}")

    return SourceInfo(
        source_id=make_source_id("local", str(resolved)),
        source_type="local",
        source_locator=str(resolved),
        title=resolved.stem,
        duration_sec=duration_sec,
        width=int(video_stream.get("width", 0)),
        height=int(video_stream.get("height", 0)),
        fps=_parse_fps(str(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1")),
        has_audio=audio_stream is not None,
        audio_sample_rate=int(audio_stream.get("sample_rate", 48000)) if audio_stream else 0,
        audio_channels=int(audio_stream.get("channels", 2)) if audio_stream else 0,
    )


@dataclass
class VerificationResult:
    valid: bool
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    has_audio: bool = False
    file_size_bytes: int = 0
    error: str = ""


def verify_rendered_clip(
    clip_path: Path,
    expect_audio: bool = True,
    expected_width: int = TARGET_WIDTH,
    expected_height: int = TARGET_HEIGHT,
    min_duration_sec: float = 0.5,
    max_duration_sec: float | None = None,
) -> VerificationResult:
    """Thoroughly verify a rendered clip using FFprobe and a quick decode pass."""
    if not clip_path.is_file():
        return VerificationResult(valid=False, error=f"Output file missing: {clip_path}")
    size = clip_path.stat().st_size
    if size <= 0:
        return VerificationResult(valid=False, error=f"Output file is empty: {clip_path}")

    try:
        info = ffprobe_json(clip_path)
    except Exception as exc:
        return VerificationResult(valid=False, file_size_bytes=size, error=str(exc))

    streams = info.get("streams", [])
    fmt = info.get("format", {})
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if vstream is None:
        return VerificationResult(valid=False, file_size_bytes=size, error="Missing video stream.")

    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    if width != expected_width or height != expected_height:
        return VerificationResult(
            valid=False,
            width=width,
            height=height,
            file_size_bytes=size,
            error=f"Unexpected resolution {width}x{height}; expected {expected_width}x{expected_height}.",
        )

    if expect_audio and astream is None:
        return VerificationResult(
            valid=False,
            width=width,
            height=height,
            has_audio=False,
            file_size_bytes=size,
            error="Expected audio stream is missing.",
        )

    try:
        duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    if duration < min_duration_sec:
        return VerificationResult(
            valid=False,
            width=width,
            height=height,
            duration_sec=duration,
            has_audio=astream is not None,
            file_size_bytes=size,
            error=f"Duration {duration:.2f}s below minimum {min_duration_sec:.2f}s.",
        )

    if max_duration_sec is not None and duration > max_duration_sec:
        return VerificationResult(
            valid=False,
            width=width,
            height=height,
            duration_sec=duration,
            has_audio=astream is not None,
            file_size_bytes=size,
            error=f"Duration {duration:.2f}s exceeds maximum {max_duration_sec:.2f}s.",
        )

    # Confirm video/audio actually decode cleanly
    ffmpeg = resolve_ffmpeg()
    decode_proc = run_subprocess(
        [ffmpeg, "-v", "error", "-i", str(clip_path), "-f", "null", "-"],
        timeout_sec=60,
    )
    if decode_proc.returncode != 0:
        return VerificationResult(
            valid=False,
            width=width,
            height=height,
            duration_sec=duration,
            has_audio=astream is not None,
            file_size_bytes=size,
            error=f"Decode verification failed: {decode_proc.stderr.strip()[:300]}",
        )

    return VerificationResult(
        valid=True,
        width=width,
        height=height,
        duration_sec=duration,
        has_audio=astream is not None,
        file_size_bytes=size,
    )
