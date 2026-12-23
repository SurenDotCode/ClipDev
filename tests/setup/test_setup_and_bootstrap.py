"""Setup, bootstrap, platform-path, config-recovery, and dependency-check tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

_BOOT_PATH = Path(__file__).resolve().parents[2] / "bootstrap.py"
_BOOT_SPEC = importlib.util.spec_from_file_location("clipdev_bootstrap", _BOOT_PATH)
assert _BOOT_SPEC is not None and _BOOT_SPEC.loader is not None
bootstrap = importlib.util.module_from_spec(_BOOT_SPEC)
_BOOT_SPEC.loader.exec_module(bootstrap)
from clipdev.config import ClipDevConfig, load_config, save_config
from clipdev.integrations.ollama_client import LLMStatus
from clipdev.setup_checks import (
    check_all_dependencies,
    check_storage_writable,
    check_whisper_model_cached,
    is_python_compatible,
)
from clipdev.storage.paths import ClipDevPaths, default_platform_data_root, get_paths


def test_platform_path_resolution_windows_macos_linux() -> None:
    home = Path("/home/tester")
    # Windows with D:
    assert default_platform_data_root("win32", {}, home, windows_d_exists=True) == Path(r"D:\ClipDevData")
    # Windows without D: uses LOCALAPPDATA
    assert default_platform_data_root("win32", {"LOCALAPPDATA": r"C:\Users\t\AppData\Local"}, home, windows_d_exists=False) == Path(r"C:\Users\t\AppData\Local\ClipDev")
    # macOS uses Library/Application Support
    assert default_platform_data_root("darwin", {}, home) == home / "Library" / "Application Support" / "ClipDev"
    # Linux respects XDG_DATA_HOME and defaults to ~/.local/share/clipdev
    assert default_platform_data_root("linux", {"XDG_DATA_HOME": "/custom/data"}, home) == Path("/custom/data/clipdev")
    assert default_platform_data_root("linux", {}, home) == home / ".local" / "share" / "clipdev"


def test_clipdev_home_override_wins(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path / "custom_root"))
    assert get_paths().root == (tmp_path / "custom_root").resolve()


def test_python_compatibility_check() -> None:
    assert is_python_compatible((3, 11)) is True
    assert is_python_compatible((3, 12)) is True
    assert is_python_compatible((3, 14)) is True
    assert is_python_compatible((3, 10)) is False
    assert is_python_compatible((3, 15)) is False


def test_corrupt_config_is_backed_up_and_preserved(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    paths.config_file.write_text(":::invalid: [yaml", encoding="utf-8")

    cfg = load_config(paths)
    assert isinstance(cfg, ClipDevConfig)
    backups = list(paths.config.glob("settings.corrupt.*.bak"))
    assert len(backups) == 1
    assert ":::invalid" in backups[0].read_text(encoding="utf-8")

    # Atomic save writes valid YAML
    cfg.ollama_model = "qwen2.5:3b"
    save_config(cfg, paths)
    reloaded = load_config(paths)
    assert reloaded.ollama_model == "qwen2.5:3b"


def test_whisper_cache_detection_without_downloading(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    ok, p = check_whisper_model_cached("base", paths)
    assert ok is False and p is None

    snap = paths.hf_cache / "hub" / "models--Systran--faster-whisper-base" / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.bin").write_bytes(b"weights")
    ok2, p2 = check_whisper_model_cached("base", paths)
    assert ok2 is True and p2 is not None


def test_storage_writable_and_low_disk_warning(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    st = check_storage_writable(paths)
    assert st.installed is True

    class _FakeUsage:
        free = 100 * 1024 * 1024  # 100 MB

    with patch("clipdev.setup_checks.shutil.disk_usage", return_value=_FakeUsage()):
        low = check_storage_writable(paths)
    assert "LOW DISK SPACE" in low.message


def test_check_all_dependencies_distinguishes_ollama_installed_vs_running(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    offline_llm = LLMStatus(
        executable_found=True,
        server_reachable=False,
        model_available=False,
        available_models=[],
        message="Ollama server is not reachable.",
    )
    with (
        patch("clipdev.setup_checks.resolve_ollama", return_value="/usr/bin/ollama"),
        patch("clipdev.setup_checks.OllamaClient.check_status", return_value=offline_llm),
    ):
        statuses = {s.name: s for s in check_all_dependencies(cfg=ClipDevConfig(), paths=paths)}

    assert "ollama" in statuses
    assert statuses["ollama"].installed is False
    assert statuses["ollama"].executable_path == "/usr/bin/ollama"
    assert statuses["ollama"].required is False
    assert "not reachable" in statuses["ollama"].message.lower()


def test_bootstrap_handles_missing_uv_and_preserves_data(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path / "data"))
    with patch.object(bootstrap, "find_uv", return_value=None):
        rc = bootstrap.main(["doctor"])
    assert rc == 1
    assert (tmp_path / "data" / "output").is_dir()


def test_bootstrap_repair_preserves_user_output_on_failure(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    out_file = data_dir / "output" / "proj" / "clip.mp4"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(b"important user clip")
    monkeypatch.setenv("CLIPDEV_HOME", str(data_dir))

    with (
        patch.object(bootstrap, "find_uv", return_value="/fake/uv"),
        patch.object(bootstrap, "sync_environment", return_value=2),
    ):
        rc = bootstrap.main(["repair"])
    assert rc == 2
    assert out_file.is_file() and out_file.read_bytes() == b"important user clip"
