"""Authoritative system-dependency, storage, and local-model readiness checks."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from clipdev.config import ClipDevConfig, load_config
from clipdev.exceptions import CancelledError, DiskSpaceError, OllamaError
from clipdev.hardware import ensure_disk_space, inspect_hardware
from clipdev.integrations.media_tools import (
    find_executable,
    get_tool_version,
    resolve_ffmpeg,
    resolve_ffprobe,
    resolve_ollama,
)
from clipdev.integrations.ollama_client import OllamaClient
from clipdev.pipeline.face_detector import resolve_yunet_model
from clipdev.storage.paths import ClipDevPaths, get_paths

SUPPORTED_PYTHON_MIN = (3, 11)
SUPPORTED_PYTHON_MAX = (3, 15)  # exclusive


@dataclass(frozen=True)
class DependencyStatus:
    """Structured readiness status for a single runtime tool, model, or prerequisite."""

    name: str
    installed: bool
    executable_path: str = ""
    version: str = ""
    required: bool = True
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_python_compatible(version_info: tuple[int, ...] | None = None) -> bool:
    v = version_info or (sys.version_info.major, sys.version_info.minor)
    return SUPPORTED_PYTHON_MIN <= (v[0], v[1]) < SUPPORTED_PYTHON_MAX


def check_whisper_model_cached(model_name: str, paths: ClipDevPaths) -> tuple[bool, Path | None]:
    """Check whether a faster-whisper HuggingFace model cache already exists without downloading."""
    repo_dir_name = f"models--Systran--faster-whisper-{model_name}"
    for base in (paths.hf_cache / "hub", paths.hf_cache):
        candidate = base / repo_dir_name
        if candidate.is_dir():
            snapshots = list(candidate.glob("snapshots/*"))
            if any(s.is_dir() and any(s.iterdir()) for s in snapshots):
                return True, candidate
    return False, None


def check_storage_writable(paths: ClipDevPaths) -> DependencyStatus:
    try:
        paths.ensure_dirs()
        probe = paths.tmp / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        free_gb = shutil.disk_usage(paths.root).free / (1024**3)
        msg = f"{paths.root} ({free_gb:.1f} GB free)"
        if free_gb < 1.0:
            return DependencyStatus(
                name="storage",
                installed=True,
                executable_path=str(paths.root),
                required=True,
                message=f"LOW DISK SPACE: {msg}",
            )
        return DependencyStatus(name="storage", installed=True, executable_path=str(paths.root), required=True, message=msg)
    except OSError as exc:
        return DependencyStatus(
            name="storage",
            installed=False,
            executable_path=str(paths.root),
            required=True,
            message=f"Data directory not writable ({paths.root}): {exc}",
        )


def check_all_dependencies(
    cfg: ClipDevConfig | None = None,
    paths: ClipDevPaths | None = None,
) -> list[DependencyStatus]:
    """Inspect all required and optional dependencies without triggering downloads."""
    target_paths = paths or get_paths()
    config = cfg or load_config(target_paths)
    results: list[DependencyStatus] = []

    # Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = is_python_compatible()
    results.append(
        DependencyStatus(
            name="python",
            installed=py_ok,
            executable_path=sys.executable,
            version=py_ver,
            required=True,
            message=f"Python {py_ver}" if py_ok else f"Python {py_ver} unsupported (requires >=3.11,<3.15).",
        )
    )

    # uv
    uv_exe = find_executable("uv")
    results.append(
        DependencyStatus(
            name="uv",
            installed=bool(uv_exe),
            executable_path=uv_exe or "",
            version=get_tool_version(uv_exe, "--version") if uv_exe else "",
            required=True,
            message=uv_exe or "uv not found. Install from https://docs.astral.sh/uv/.",
        )
    )

    # Writable storage
    results.append(check_storage_writable(target_paths))

    # FFmpeg & FFprobe checked independently
    for name, resolver, hint in (
        ("ffmpeg", resolve_ffmpeg, "Install FFmpeg (winget install Gyan.FFmpeg / brew install ffmpeg / apt install ffmpeg)."),
        ("ffprobe", resolve_ffprobe, "Install FFprobe alongside FFmpeg."),
    ):
        try:
            exe = resolver()
            ver = get_tool_version(exe, "-version")
            results.append(DependencyStatus(name=name, installed=True, executable_path=exe, version=ver, required=True, message=ver))
        except Exception as exc:
            results.append(DependencyStatus(name=name, installed=False, required=True, message=f"{exc} {hint}"))

    # yt-dlp
    ytdlp_exe = find_executable("yt-dlp")
    results.append(
        DependencyStatus(
            name="yt-dlp",
            installed=bool(ytdlp_exe),
            executable_path=ytdlp_exe or "",
            version=get_tool_version(ytdlp_exe, "--version") if ytdlp_exe else "",
            required=True,
            message=ytdlp_exe or "yt-dlp executable missing from venv (run `uv sync`).",
        )
    )

    # Optional JS runtime for YouTube EJS
    js_exe = find_executable("deno") or find_executable("node")
    results.append(
        DependencyStatus(
            name="js_runtime",
            installed=bool(js_exe),
            executable_path=js_exe or "",
            version=get_tool_version(js_exe, "--version") if js_exe else "",
            required=False,
            message=js_exe or "Optional: install Node.js or Deno for full YouTube format extraction.",
        )
    )

    # Ollama: explicitly distinguish executable presence from running service & model availability
    ollama_exe = resolve_ollama()
    llm_status = OllamaClient(config).check_status(executable_found=bool(ollama_exe))
    results.append(
        DependencyStatus(
            name="ollama",
            installed=llm_status.executable_found and llm_status.server_reachable and llm_status.model_available,
            executable_path=ollama_exe or "",
            version=config.ollama_model if llm_status.model_available else "",
            required=False,
            message=llm_status.message,
        )
    )

    # Whisper model cache (never auto-downloads)
    whisper_cached, whisper_path = check_whisper_model_cached(config.whisper_model, target_paths)
    results.append(
        DependencyStatus(
            name="whisper_model",
            installed=whisper_cached,
            executable_path=str(whisper_path) if whisper_path else "",
            version=f"{config.whisper_model} ({config.whisper_compute_type}, {config.whisper_device})",
            required=False,
            message=(
                f"Cached: {config.whisper_model} ({config.whisper_compute_type}, {config.whisper_device})"
                if whisper_cached
                else f"Model '{config.whisper_model}' will download to {target_paths.hf_cache} on first transcription."
            ),
        )
    )

    # YuNet face detector model (never auto-downloads here)
    yunet = resolve_yunet_model(paths=target_paths, allow_download=False)
    results.append(
        DependencyStatus(
            name="yunet_model",
            installed=yunet is not None,
            executable_path=str(yunet) if yunet else "",
            version="yunet_2023mar" if yunet else "",
            required=False,
            message=str(yunet) if yunet else f"Not cached yet; will download (~227 KB) to {target_paths.models / 'vision'} when needed.",
        )
    )

    return results


def hardware_summary_line(paths: ClipDevPaths | None = None) -> str:
    hw = inspect_hardware((paths or get_paths()).root)
    return f"{hw.os_name} | {hw.logical_cores} threads | {hw.available_ram_gb:.1f}/{hw.total_ram_gb:.1f} GB RAM | {hw.free_disk_gb:.1f} GB free"


def ollama_install_instructions(platform_name: str | None = None) -> str:
    """Return official, non-privileged installation guidance for Ollama on the given OS."""
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        return (
            "Install Ollama on Windows:\n"
            "  winget install Ollama.Ollama\n"
            "Or download the official installer from https://ollama.com/download/windows\n"
            "Then start Ollama and pull the default model: ollama pull llama3.2:3b"
        )
    if plat == "darwin":
        return (
            "Install Ollama on macOS:\n"
            "  brew install ollama\n"
            "Or download from https://ollama.com/download/mac\n"
            "Then run: ollama serve  (and)  ollama pull llama3.2:3b"
        )
    return (
        "Install Ollama on Linux:\n"
        "  curl -fsSL https://ollama.com/install.sh | sh\n"
        "See official docs: https://ollama.com/download/linux\n"
        "Then run: ollama serve  (and)  ollama pull llama3.2:3b"
    )


def pull_ollama_model_with_progress(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    paths: ClipDevPaths | None = None,
    min_free_mb: float = 2500.0,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: Any | None = None,
    timeout_sec: float = 900.0,
) -> bool:
    """Pull an Ollama model with real streaming progress (only call after explicit user consent)."""
    target_paths = paths or get_paths()
    ensure_disk_space(target_paths.root, required_mb=min_free_mb)
    url = f"{base_url.rstrip('/')}/api/pull"
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=10.0)) as client:
            with client.stream("POST", url, json={"name": model, "stream": True}) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError("Ollama model download cancelled by user.")
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        raise OllamaError(f"Ollama pull error: {chunk['error']}")
                    status = str(chunk.get("status", "Downloading..."))
                    completed = int(chunk.get("completed") or 0)
                    total = int(chunk.get("total") or 0)
                    if progress_cb:
                        progress_cb(completed, total, status)
        return True
    except (CancelledError, DiskSpaceError, OllamaError):
        raise
    except httpx.HTTPError as exc:
        raise OllamaError(f"Failed to pull Ollama model '{model}': {exc}") from exc


def verify_ollama_generation(cfg: ClipDevConfig | None = None) -> tuple[bool, str]:
    """Perform a minimal real generation check to confirm Ollama can load and respond."""
    config = cfg or load_config()
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{config.ollama_base_url.rstrip('/')}/api/generate",
                json={
                    "model": config.ollama_model,
                    "prompt": "Reply with the single word OK.",
                    "stream": False,
                    "options": {"num_predict": 4, "temperature": 0.0},
                },
            )
            resp.raise_for_status()
            text = str(resp.json().get("response", "")).strip()
            if text:
                return True, f"Ollama model '{config.ollama_model}' responded successfully."
            return False, f"Ollama model '{config.ollama_model}' returned an empty response."
    except Exception as exc:
        return False, f"Ollama generation check failed: {exc}"
