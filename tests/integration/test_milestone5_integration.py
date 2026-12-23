"""Milestone 5 tests: orchestration contracts, state transitions, execution lock, stale recovery, and full TUI flow."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from clipdev.exceptions import ClipDevError
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    DetectionResult,
    SourceInfo,
    Stage,
)
from clipdev.orchestration import (
    BatchController,
    DuplicateJobError,
    ProcessingRequest,
    ProcessingResult,
    can_transition,
    reconcile_stale_batches,
)
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths
from clipdev.tui.app import ClipDevApp
from clipdev.tui.screens import (
    BatchSelectScreen,
    DetectedProfileModal,
    ProcessingScreen,
    ProfileConfirmScreen,
    ProjectsScreen,
    ResultsScreen,
)


def test_state_transition_table_enforces_valid_and_invalid() -> None:
    assert can_transition(BatchStatus.NOT_STARTED, BatchStatus.PROCESSING) is True
    assert can_transition(BatchStatus.NOT_STARTED, BatchStatus.DONE) is False
    assert can_transition(BatchStatus.PROCESSING, BatchStatus.PAUSED) is True
    assert can_transition(BatchStatus.PROCESSING, BatchStatus.FAILED) is True
    assert can_transition(BatchStatus.PROCESSING, BatchStatus.DONE) is True
    assert can_transition(BatchStatus.PAUSED, BatchStatus.PROCESSING) is True
    assert can_transition(BatchStatus.PAUSED, BatchStatus.DONE) is False
    assert can_transition(BatchStatus.FAILED, BatchStatus.PROCESSING) is True
    assert can_transition(BatchStatus.DONE, BatchStatus.PROCESSING) is True


def test_processing_request_validation() -> None:
    src = SourceInfo(source_id="s1", source_type="local", source_locator="a.mp4", title="A", duration_sec=60.0)
    ok_req = ProcessingRequest(source=src, window=BatchWindow(1, 0.0, 60.0, 0.0, 60.0))
    ok_req.validate()

    with pytest.raises(ClipDevError):
        ProcessingRequest(source=src, window=BatchWindow(0, 0.0, 60.0, 0.0, 60.0)).validate()
    with pytest.raises(ClipDevError):
        ProcessingRequest(source=src, window=BatchWindow(1, 60.0, 60.0, 60.0, 60.0)).validate()


def test_processing_result_excludes_failed_and_keeps_mutual_exclusivity() -> None:
    w = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    mf = BatchManifest(source_id="s1", batch_index=1, window=w, status=BatchStatus.FAILED.value)
    mf.upsert_clip(CandidateClip(id="c1", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", verified=True, title="K1"))
    mf.upsert_clip(CandidateClip(id="c2", batch_index=1, start_sec=12.0, end_sec=20.0, decision="skip", verified=True, title="S1"))
    mf.upsert_clip(CandidateClip(id="c3", batch_index=1, start_sec=25.0, end_sec=35.0, decision="keep", verified=False, error="render failed"))

    res = ProcessingResult.from_manifest(mf)
    assert [c.id for c in res.keep_clips] == ["c1"]
    assert [c.id for c in res.skipped_clips] == ["c2"]
    assert [c.id for c in res.all_completed_clips] == ["c1", "c2"]
    assert [c.id for c in res.failed_candidates] == ["c3"]
    assert res.resumable is True


def test_duplicate_job_lock_and_cancel_all(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    ctrl = BatchController(paths=paths)
    src = SourceInfo(source_id="lock_src", source_type="local", source_locator="x.mp4", title="X", duration_sec=60.0)
    req = ProcessingRequest(source=src, window=BatchWindow(1, 0.0, 60.0, 0.0, 60.0))

    started = threading.Event()
    release = threading.Event()

    class _BlockingRunner:
        def run_batch(self, source, window, profile_override="", progress_cb=None, profile_confirm_cb=None, cancel_event=None):
            started.set()
            while not release.is_set() and not (cancel_event and cancel_event.is_set()):
                time.sleep(0.02)
            return BatchManifest(source_id=source.source_id, batch_index=window.batch_index, window=window, status=BatchStatus.PAUSED.value)

    t = threading.Thread(
        target=lambda: ctrl.run_request(req, runner_factory=lambda c, p: _BlockingRunner()),  # type: ignore[arg-type,return-value]
        daemon=True,
    )
    t.start()
    assert started.wait(timeout=3.0)
    assert ctrl.is_running("lock_src", 1) is True

    with pytest.raises(DuplicateJobError):
        ctrl.run_request(req, runner_factory=lambda c, p: _BlockingRunner())  # type: ignore[arg-type,return-value]

    assert ctrl.cancel_all() == 1
    t.join(timeout=3.0)
    assert ctrl.is_running("lock_src", 1) is False


def test_stale_processing_reconciled_to_paused_preserving_checkpoints(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    src = SourceInfo(source_id="stale_1", source_type="local", source_locator="s.mp4", title="Stale", duration_sec=120.0)
    store.save_source(src)
    mf = BatchManifest(source_id="stale_1", batch_index=1, window=BatchWindow(1, 0.0, 120.0, 0.0, 120.0), status=BatchStatus.PROCESSING.value)
    mf.set_checkpoint(Stage.TRANSCRIPTION.value, True, "abc123")
    store.save_batch(mf)

    reconciled = reconcile_stale_batches(store)
    assert reconciled == [("stale_1", 1)]
    reloaded = store.load_batch("stale_1", 1)
    assert reloaded is not None
    assert reloaded.status == BatchStatus.PAUSED.value
    assert reloaded.checkpoints[Stage.TRANSCRIPTION.value].completed is True


def test_full_tui_workflow_and_restart_restores_results(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path))
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)

    src = SourceInfo(source_id="tui_e2e", source_type="local", source_locator=str(tmp_path / "demo.mp4"), title="Demo Local Video", duration_sec=90.0, width=1280, height=720)
    win = BatchWindow(1, 0.0, 90.0, 0.0, 90.0)

    def _fake_runner_factory(cfg, paths):
        class _FakeRunner:
            def run_batch(self, source, window, profile_override="", progress_cb=None, profile_confirm_cb=None, cancel_event=None):
                det = DetectionResult(profile="talking_head", confidence=0.85, reason="Centered face (yunet)", speech_ratio=0.7)
                if not profile_override and profile_confirm_cb is not None:
                    chosen = profile_confirm_cb(det)
                else:
                    chosen = profile_override or det.profile
                mf = BatchManifest(source_id=source.source_id, batch_index=window.batch_index, window=window, status=BatchStatus.DONE.value, profile=str(chosen))
                mf.upsert_clip(CandidateClip(id="k1", batch_index=1, start_sec=5.0, end_sec=25.0, decision="keep", mood="hype", title="Great Moment", filename="great.mp4", verified=True))
                mf.upsert_clip(CandidateClip(id="s1", batch_index=1, start_sec=40.0, end_sec=60.0, decision="skip", mood="chill", title="Filler Talk", filename="filler.mp4", verified=True))
                mf.upsert_clip(CandidateClip(id="f1", batch_index=1, start_sec=70.0, end_sec=85.0, decision="keep", mood="tense", title="Broken Render", filename="broken.mp4", verified=False, error="encode error"))
                store.save_source(source)
                store.save_batch(mf)
                return mf

        return _FakeRunner()

    async def scenario_run_and_restart() -> None:
        # Session 1: Home -> Local -> Inspect -> BatchSelect -> ProfileConfirm -> Processing -> DetectedProfileModal -> Results
        app1 = ClipDevApp()
        with (
            patch("clipdev.tui.screens.inspect_source", return_value=src),
            patch("clipdev.orchestration.BatchRunner", side_effect=_fake_runner_factory),
        ):
            async with app1.run_test() as pilot:
                await pilot.click("#btn-local")
                await pilot.pause()
                await pilot.click("#locator-input")
                await pilot.press(*list("demo.mp4"))
                await pilot.click("#btn-inspect")
                await pilot.pause()
                await pilot.pause()
                assert isinstance(app1.screen, BatchSelectScreen)

                await pilot.click("#batch-1")
                await pilot.pause()
                assert isinstance(app1.screen, ProfileConfirmScreen)

                await pilot.click("#btn-start")
                await pilot.pause()
                # Wait briefly for DetectedProfileModal to appear from worker thread
                for _ in range(20):
                    if isinstance(app1.screen, DetectedProfileModal):
                        break
                    await pilot.pause(0.05)
                assert isinstance(app1.screen, DetectedProfileModal)
                await pilot.click("#btn-confirm-profile")

                # Wait for processing to finish and enable View Results
                for _ in range(30):
                    if isinstance(app1.screen, ProcessingScreen) and not app1.screen.query_one("#btn-results").disabled:
                        break
                    await pilot.pause(0.05)
                await pilot.click("#btn-results")
                await pilot.pause()
                assert isinstance(app1.screen, ResultsScreen)
                res = ProcessingResult.from_manifest(app1.screen.manifest)
                assert [c.id for c in res.keep_clips] == ["k1"]
                assert [c.id for c in res.skipped_clips] == ["s1"]
                assert [c.id for c in res.all_completed_clips] == ["k1", "s1"]
                assert [c.id for c in res.failed_candidates] == ["f1"]

        # Session 2: fresh ClipDevApp restart -> ProjectsScreen restores project & results
        app2 = ClipDevApp()
        async with app2.run_test() as pilot:
            await pilot.click("#btn-projects")
            await pilot.pause()
            assert isinstance(app2.screen, ProjectsScreen)
            await pilot.click("#proj-0")
            await pilot.pause()
            assert isinstance(app2.screen, BatchSelectScreen)
            await pilot.click("#batch-1")
            await pilot.pause()
            assert isinstance(app2.screen, ResultsScreen)
            assert app2.screen.manifest.status == BatchStatus.DONE.value

    asyncio.run(scenario_run_and_restart())
