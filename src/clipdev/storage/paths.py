"""Platform-appropriate directory layout, path safety, and filename sanitization."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_UNSAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
MOOD_FOLDERS: tuple[str, ...] = ("hype", "funny", "tense", "chill")


@dataclass(frozen=True)
class ClipDevPaths:
    root: Path

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def music(self) -> Path:
        return self.root / "music"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def tmp(self) -> Path:
        return self.root / "tmp"

    @property
    def hf_cache(self) -> Path:
        return self.models / "hf"

    @property
    def config_file(self) -> Path:
        return self.config / "settings.yaml"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.cache,
            self.output,
            self.logs,
            self.music,
            self.models,
            self.hf_cache,
            self.config,
            self.tmp,
        ):
            d.mkdir(parents=True, exist_ok=True)
        for mood in MOOD_FOLDERS:
            (self.music / mood).mkdir(parents=True, exist_ok=True)

    def source_cache_dir(self, source_id: str) -> Path:
        safe = sanitize_slug(source_id, fallback="source")
        p = self.cache / safe
        p.mkdir(parents=True, exist_ok=True)
        return p

    def batch_cache_dir(self, source_id: str, batch_index: int) -> Path:
        p = self.source_cache_dir(source_id) / f"batch_{int(batch_index)}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def source_output_dir(self, source_id: str) -> Path:
        safe = sanitize_slug(source_id, fallback="source")
        p = self.output / safe
        p.mkdir(parents=True, exist_ok=True)
        return p

    def batch_output_dir(self, source_id: str, batch_index: int) -> Path:
        p = self.source_output_dir(source_id) / f"batch_{int(batch_index)}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def batch_clips_dir(self, source_id: str, batch_index: int) -> Path:
        p = self.batch_output_dir(source_id, batch_index) / "clips"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def batch_manifest_path(self, source_id: str, batch_index: int) -> Path:
        return self.batch_output_dir(source_id, batch_index) / "manifest.json"

    def source_meta_path(self, source_id: str) -> Path:
        return self.source_output_dir(source_id) / "source.json"


def default_platform_data_root(
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
    windows_d_exists: bool | None = None,
) -> Path:
    """Resolve the default platform-appropriate ClipDev data directory."""
    environ = env if env is not None else dict(os.environ)
    plat = (platform_name or sys.platform).lower()
    home = home_dir or Path.home()

    if plat.startswith("win"):
        d_ok = windows_d_exists if windows_d_exists is not None else Path("D:\\").exists()
        if d_ok:
            return Path(r"D:\ClipDevData")
        local_app = environ.get("LOCALAPPDATA")
        if local_app:
            return Path(local_app) / "ClipDev"
        return home / ".clipdev"

    if plat == "darwin":
        return home / "Library" / "Application Support" / "ClipDev"

    # Linux / POSIX: respect XDG Base Directory specification
    xdg_data = environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "clipdev"
    return home / ".local" / "share" / "clipdev"


def get_paths(override_root: Path | None = None) -> ClipDevPaths:
    if override_root is not None:
        return ClipDevPaths(root=Path(override_root).resolve())
    env_home = os.environ.get("CLIPDEV_HOME")
    if env_home:
        return ClipDevPaths(root=Path(env_home).expanduser().resolve())
    return ClipDevPaths(root=default_platform_data_root().resolve())


def configure_runtime_env(paths: ClipDevPaths | None = None) -> ClipDevPaths:
    """Direct model caches and temporary files into the ClipDev data directory."""
    target = paths or get_paths()
    target.ensure_dirs()
    os.environ.setdefault("HF_HOME", str(target.hf_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(target.hf_cache))
    os.environ.setdefault("TEMP", str(target.tmp))
    os.environ.setdefault("TMP", str(target.tmp))
    return target


def sanitize_slug(value: str, max_len: int = 64, fallback: str = "clip") -> str:
    """Sanitize arbitrary text into a safe, cross-platform filename stem."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", value.strip().lower()).strip("._-")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"{cleaned}_file"
    return cleaned or fallback


def safe_resolve_within(base_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside base_dir, preventing path traversal."""
    if "/" in filename or "\\" in filename or ".." in Path(filename).parts:
        raise ValueError(f"Unsafe filename rejected: {filename!r}")
    base = base_dir.resolve()
    target = (base / filename).resolve()
    if base not in target.parents and target != base:
        raise ValueError(f"Path escapes target directory: {filename!r}")
    return target


def make_source_id(source_type: str, locator: str, external_id: str = "") -> str:
    """Create a stable, filesystem-safe identifier for a URL or local video."""
    if external_id:
        return sanitize_slug(external_id, max_len=48, fallback="video")
    if source_type == "local":
        p = Path(locator).resolve()
        digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:10]
        return f"{sanitize_slug(p.stem, max_len=32, fallback='local')}_{digest}"
    digest = hashlib.sha256(locator.strip().encode("utf-8")).hexdigest()[:12]
    return f"url_{digest}"


def escape_ffmpeg_subtitle_path(path: Path) -> str:
    """Escape a filesystem path for use inside FFmpeg's libass `ass=` filter."""
    # FFmpeg filtergraph syntax requires forward slashes, escaped drive colon,
    # and escaped special filter characters (single quotes, brackets, commas, semicolons).
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    s = s.replace("[", "\\[").replace("]", "\\]")
    s = s.replace(",", "\\,").replace(";", "\\;")
    return s
