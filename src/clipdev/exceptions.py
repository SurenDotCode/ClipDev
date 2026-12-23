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
