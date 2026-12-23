"""Domain exception hierarchy for ClipDev."""

from __future__ import annotations


class ClipDevError(Exception):
    """Base error for all ClipDev failures."""


class CancelledError(ClipDevError):
    """Raised when the user cancels a running operation."""


class SourceError(ClipDevError):
    """Invalid, unavailable, unsupported, or corrupt source media."""


class ToolMissingError(ClipDevError):
    """Required external executable (FFmpeg, FFprobe, Ollama, yt-dlp) is unavailable."""


class DiskSpaceError(ClipDevError):
    """Insufficient disk space for the requested operation."""


class DownloadError(ClipDevError):
    """Failed or interrupted batch download."""


class TranscriptionError(ClipDevError):
    """Whisper transcription failure."""


class OllamaError(ClipDevError):
    """Ollama server unavailable, model missing, or inference error."""


class LLMValidationError(ClipDevError):
    """LLM returned malformed JSON or invalid enum fields."""


class RenderError(ClipDevError):
    """FFmpeg rendering or verification failure."""


class ManifestError(ClipDevError):
    """Corrupt or unwritable manifest/cache state."""


def format_actionable_error(exc: Exception) -> str:
    """Format an exception into a concise user-facing message without exposing raw tracebacks."""
    detail = str(exc).strip() or exc.__class__.__name__
    if isinstance(exc, CancelledError):
        return (
            f"Operation paused: {detail}\n"
            "Your data is safe — completed checkpoints and original media were preserved.\n"
            "Next step: Click Retry / Resume when ready."
        )
    if isinstance(exc, DiskSpaceError):
        return (
            f"Insufficient disk space: {detail}\n"
            "Your existing projects and original videos were not modified.\n"
            "Next step: Free disk space on your ClipDev data drive or set CLIPDEV_HOME to a larger drive."
        )
    if isinstance(exc, ToolMissingError):
        return (
            f"Required tool missing: {detail}\n"
            "Your existing data is safe.\n"
            "Next step: Install the missing tool and run `start.bat doctor` (or `./start.sh doctor`) to verify."
        )
    if isinstance(exc, OllamaError):
        return (
            f"Local AI (Ollama) unavailable: {detail}\n"
            "Completed downloads and transcripts are preserved.\n"
            "Next step: Start Ollama (`ollama serve`), verify your model with `ollama list`, then retry."
        )
    if isinstance(exc, LLMValidationError):
        return (
            f"Ollama returned an invalid response: {detail}\n"
            "Completed work was preserved; the candidate was NOT marked KEEP.\n"
            "Next step: Retry evaluation or try a different local model (e.g. llama3.2:3b or qwen2.5:3b)."
        )
    if isinstance(exc, DownloadError):
        return (
            f"Download failed or was interrupted: {detail}\n"
            "Incomplete temporary files were cleaned safely.\n"
            "Next step: Check your connection and retry the selected batch."
        )
    if isinstance(exc, SourceError):
        return (
            f"Source media error: {detail}\n"
            "No source files were modified.\n"
            "Next step: Verify the file path or URL is accessible and supported."
        )
    if isinstance(exc, TranscriptionError):
        return (
            f"Transcription failed: {detail}\n"
            "Downloaded media and prior checkpoints remain intact.\n"
            "Next step: Check available RAM/disk space or switch to a smaller Whisper model (`base`)."
        )
    if isinstance(exc, RenderError):
        return (
            f"Video rendering failed: {detail}\n"
            "Existing valid clips and transcripts were preserved.\n"
            "Next step: Check logs under <CLIPDEV_HOME>/logs/clipdev.log and retry."
        )
    if isinstance(exc, ManifestError):
        return (
            f"Project manifest error: {detail}\n"
            "Previous valid files were not deleted.\n"
            "Next step: Inspect the manifest path in logs or restore from backup."
        )
    return (
        f"Unexpected error: {detail}\n"
        "Completed checkpoints remain saved on disk.\n"
        "Next step: Check <CLIPDEV_HOME>/logs/clipdev.log for technical details and retry."
    )
