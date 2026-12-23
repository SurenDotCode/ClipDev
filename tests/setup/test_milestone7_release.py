"""Milestone 7 release-readiness tests: actionable errors, Ollama consent/pull, FirstRunScreen, Unicode paths, doctor exit codes."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from unittest.mock import patch

from clipdev.cli import _cmd_doctor
from clipdev.exceptions import (
    CancelledError,
    DiskSpaceError,
    DownloadError,
    LLMValidationError,
    ManifestError,
    OllamaError,
    RenderError,
    SourceError,
    ToolMissingError,
    TranscriptionError,
    format_actionable_error,
)
from clipdev.setup_checks import (
    DependencyStatus,
    ollama_install_instructions,
    pull_ollama_model_with_progress,
)
from clipdev.storage.paths import ClipDevPaths, escape_ffmpeg_subtitle_path
from clipdev.tui.app import ClipDevApp
from clipdev.tui.screens import FirstRunScreen, HomeScreen


def test_format_actionable_error_covers_all_domain_exceptions() -> None:
    cases = [
        CancelledError("stopped"),
        DiskSpaceError("100 MB free"),
        ToolMissingError("ffmpeg missing"),
        OllamaError("connection refused"),
        LLMValidationError("bad json"),
        DownloadError("timeout"),
        SourceError("404"),
        TranscriptionError("oom"),
        RenderError("exit 1"),
        ManifestError("corrupt"),
        RuntimeError("unexpected"),
    ]
    for exc in cases:
        msg = format_actionable_error(exc)
        assert "Traceback" not in msg
        assert "Next step:" in msg
        assert len(msg.splitlines()) >= 3


def test_ollama_install_instructions_per_os() -> None:
    assert "winget install Ollama.Ollama" in ollama_install_instructions("win32")
    assert "brew install ollama" in ollama_install_instructions("darwin")
    assert "ollama.com/install.sh" in ollama_install_instructions("linux")


def test_pull_ollama_model_with_progress_streams_and_cancels(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    lines = [
        json.dumps({"status": "pulling manifest", "completed": 0, "total": 0}),
        json.dumps({"status": "downloading", "completed": 500, "total": 1000}),
        json.dumps({"status": "success", "completed": 1000, "total": 1000}),
    ]

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter(lines)

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            return _FakeResp()

    seen: list[tuple[int, int, str]] = []
    with (
        patch("clipdev.setup_checks.ensure_disk_space"),
        patch("clipdev.setup_checks.httpx.Client", _FakeClient),
    ):
        ok = pull_ollama_model_with_progress("llama3.2:3b", paths=paths, progress_cb=lambda c, t, s: seen.append((c, t, s)))
    assert ok is True
    assert seen[-1] == (1000, 1000, "success")

    # Cancellation during stream raises CancelledError
    cancel = threading.Event()
    cancel.set()
    with (
        patch("clipdev.setup_checks.ensure_disk_space"),
        patch("clipdev.setup_checks.httpx.Client", _FakeClient),
    ):
        try:
            pull_ollama_model_with_progress("llama3.2:3b", paths=paths, cancel_event=cancel)
            assert False, "Expected CancelledError"
        except CancelledError:
            pass


def test_unicode_and_spaces_paths_and_subtitle_escaping(tmp_path: Path) -> None:
    special_dir = tmp_path / "My Videos — Café"
    paths = ClipDevPaths(root=special_dir)
    paths.ensure_dirs()
    assert paths.output.is_dir()
    sub = paths.tmp / "sub title [v1].ass"
    sub.write_text("", encoding="utf-8")
    escaped = escape_ffmpeg_subtitle_path(sub)
    assert "\\[" in escaped and "\\]" in escaped


def test_first_run_screen_blocks_missing_required_and_enters_home_when_ok(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path))

    missing_statuses = [
        DependencyStatus(name="ffmpeg", installed=False, required=True, message="FFmpeg missing"),
        DependencyStatus(name="ollama", installed=False, required=False, message="Ollama offline"),
    ]
    ok_statuses = [
        DependencyStatus(name="ffmpeg", installed=True, required=True, message="OK"),
        DependencyStatus(name="ollama", installed=True, required=False, message="OK"),
    ]

    async def scenario() -> None:
        # Missing required dep -> lands on FirstRunScreen with Continue disabled
        app1 = ClipDevApp()
        with patch("clipdev.tui.app.check_all_dependencies", return_value=missing_statuses):
            async with app1.run_test() as pilot:
                await pilot.pause()
                assert isinstance(app1.screen, FirstRunScreen)
                assert app1.screen.query_one("#btn-continue-home").disabled is True

        # Healthy deps -> lands directly on HomeScreen
        app2 = ClipDevApp()
        with patch("clipdev.tui.app.check_all_dependencies", return_value=ok_statuses):
            async with app2.run_test() as pilot:
                await pilot.pause()
                assert isinstance(app2.screen, HomeScreen)

    asyncio.run(scenario())


def test_doctor_exit_codes_for_missing_required_vs_ok(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path))
    with patch(
        "clipdev.cli.check_all_dependencies",
        return_value=[DependencyStatus(name="ffmpeg", installed=False, required=True, message="missing")],
    ):
        rc_bad = _cmd_doctor(as_json=True)
    assert rc_bad == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["dependencies"][0]["name"] == "ffmpeg"

    with patch(
        "clipdev.cli.check_all_dependencies",
        return_value=[DependencyStatus(name="ffmpeg", installed=True, required=True, message="ok")],
    ):
        rc_ok = _cmd_doctor(as_json=True)
    assert rc_ok == 0
