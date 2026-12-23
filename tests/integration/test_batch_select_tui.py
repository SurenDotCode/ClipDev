"""Regression tests for BatchSelectScreen lifecycle and duplicate-ID prevention."""

from __future__ import annotations

import asyncio
from pathlib import Path

from clipdev.models import BatchStatus, CandidateClip, SourceInfo
from clipdev.pipeline.downloader import build_batch_windows
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths
from clipdev.tui.app import ClipDevApp
from clipdev.tui.screens import BatchSelectScreen, ProfileConfirmScreen
from clipdev.tui.widgets import BatchButton


def test_batch_select_screen_resume_and_repeated_refresh(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path))
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)

    src = SourceInfo(
        source_id="url_regression_001",
        source_type="url",
        source_locator="https://example.com/stream",
        title="Three Hour Stream",
        duration_sec=3 * 3600.0,
    )
    store.save_source(src)
    windows = build_batch_windows(src.duration_sec)
    assert len(windows) == 3

    async def run_scenario() -> None:
        app = ClipDevApp()
        async with app.run_test() as pilot:
            batch_screen = BatchSelectScreen(src)
            await app.push_screen(batch_screen)
            await pilot.pause()

            # Initial mount + on_screen_resume must produce exactly 3 unique deterministic buttons
            buttons = list(batch_screen.query(BatchButton))
            assert [b.id for b in buttons] == ["batch-1", "batch-2", "batch-3"]

            # Repeated manual refreshes must not raise DuplicateIds or duplicate widgets
            for _ in range(3):
                await pilot.click("#btn-refresh")
                await pilot.pause()
            buttons = list(batch_screen.query(BatchButton))
            assert [b.id for b in buttons] == ["batch-1", "batch-2", "batch-3"]

            # Clicking batch-1 navigates to ProfileConfirmScreen
            await pilot.click("#batch-1")
            await pilot.pause()
            assert isinstance(app.screen, ProfileConfirmScreen)

            # Update batch-1 manifest on disk while away from BatchSelectScreen
            mf = BatchManifest(
                source_id=src.source_id,
                batch_index=1,
                window=windows[0],
                status=BatchStatus.DONE.value,
            )
            mf.upsert_clip(
                CandidateClip(id="c1", batch_index=1, start_sec=10.0, end_sec=30.0, decision="keep", title="Highlight")
            )
            store.save_batch(mf)

            # Navigate back (triggers on_screen_resume again)
            await pilot.click("#btn-back")
            await pilot.pause()
            assert isinstance(app.screen, BatchSelectScreen)

            buttons = list(batch_screen.query(BatchButton))
            assert [b.id for b in buttons] == ["batch-1", "batch-2", "batch-3"]
            b1 = batch_screen.query_one("#batch-1", BatchButton)
            assert "DONE — 1 KEEP / 0 SKIPPED" in str(b1.label)
            assert b1.variant == "success"

    asyncio.run(run_scenario())
