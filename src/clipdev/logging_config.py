"""Rotating logging configuration for ClipDev."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

from clipdev.storage.paths import get_paths

_SECRET_PATTERN = re.compile(
    r"(?i)(api[_-]?key|authorization|bearer|cookie|token)\s*[:=]\s*['\"]?([^\s'\"]+)"
)


class RedactingFormatter(logging.Formatter):
    """Formats log records while redacting obvious credential patterns."""

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        return _SECRET_PATTERN.sub(r"\1=[REDACTED]", msg)


def setup_logging(level: int = logging.INFO, log_dir: Path | None = None) -> Path:
    """Configure rotating file logging under ~/.clipdev/logs/clipdev.log."""
    paths = get_paths()
    target_dir = log_dir or paths.logs
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "clipdev.log"

    root = logging.getLogger("clipdev")
    root.setLevel(level)

    # Avoid adding duplicate handlers pointing to the same file
    for existing in list(root.handlers):
        if isinstance(existing, RotatingFileHandler) and Path(existing.baseFilename) == log_path:
            return log_path

    handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    formatter = RedactingFormatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    root.addHandler(handler)
    return log_path
