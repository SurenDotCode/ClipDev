"""Milestone 5.1.1 tests: ActiveJob survival across navigation, CANCELLING state machine, transactional update_batch, and 9-case results matrix."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import patch

from clipdev.exceptions import CancelledError
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    ProgressEvent,
    SourceInfo,
    Stage,
)
from clipdev.orchestration import (
    BatchController,
    JobEvent,
    JobState,
    ProcessingRequest,
    ProcessingResult,
)
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths
from clipdev.tui.app import ClipDevApp
from clipdev.tui.screens import BatchSelectScreen, ProcessingScreen


def test_active_job_survives_navigation_and_reconnects(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPDEV_HOME", str(tmp_path))
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    src = SourceInfo(source_id="nav_src", source_type="local", source_locator=str(tmp_path / "v.mp4"), title="Nav Test", duration_sec=60.0)
    win = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    store.save_source(src)

    started = threading.Event()
    release = threading.Event()

    def _runner_factory(cfg, paths):
        class _SlowRunner:
            def run_batch(self, source, window, profile_override="", progress_cb=None, profile_confirm_cb=None, cancel_event=None):
                started.set()
                if progress_cb:
                    progress_cb(ProgressEvent(stage=Stage.TRANSCRIPTION, message="Working...", completed=1, total=2))
                release.wait(timeout=5.0)
                mf = BatchManifest(source_id=source.source_id, batch_index=window.batch_index, window=window, status=BatchStatus.DONE.value)
                clip_file = tmp_path / "ok.mp4"
                clip_file.write_bytes(b"mp4bytes")
                mf.upsert_clip(CandidateClip(id="c1", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", title="Done", filename="ok.mp4", output_path=str(clip_file), verified=True))
                store.save_batch(mf)
                return mf

        return _SlowRunner()

    async def scenario() -> None:
        app = ClipDevApp()
        with patch("clipdev.orchestration.BatchRunner", side_effect=_runner_factory):
            async with app.run_test() as pilot:
                bs = BatchSelectScreen(src)
                await app.push_screen(bs)
                await pilot.pause()

                await app.push_screen(ProcessingScreen(src, win, profile_override="gameplay"))
                await pilot.pause()
                assert started.wait(timeout=3.0)
                job_before = app.controller.get_active_job(src.source_id, 1)
                assert job_before is not None
                orig_job_id = job_before.job_id

                # Navigate away from ProcessingScreen while job is still active
                await pilot.click("#btn-back")
                await pilot.pause()
                assert isinstance(app.screen, BatchSelectScreen)
                job_while_away = app.controller.get_active_job(src.source_id, 1)
                assert job_while_away is not None and job_while_away.job_id == orig_job_id

                # Reconnect via BatchSelectScreen -> must attach to SAME job_id (no duplicate!)
                await pilot.click("#batch-1")
                await pilot.pause()
                assert isinstance(app.screen, ProcessingScreen)
                assert app.screen._job is not None and app.screen._job.job_id == orig_job_id

                # Release worker and confirm DONE result arrives
                release.set()
                for _ in range(40):
                    if isinstance(app.screen, ProcessingScreen) and not app.screen.query_one("#btn-results").disabled:
                        break
                    await pilot.pause(0.05)
                assert app.controller.get_active_job(src.source_id, 1) is None
                assert app.screen._result is not None and app.screen._result.status == BatchStatus.DONE

    asyncio.run(scenario())


def test_cancellation_state_machine_running_cancelling_paused(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    ctrl = BatchController(paths=paths)
    src = SourceInfo(source_id="cancel_sm", source_type="local", source_locator="c.mp4", title="Cancel SM", duration_sec=60.0)
    req = ProcessingRequest(source=src, window=BatchWindow(1, 0.0, 60.0, 0.0, 60.0))

    started = threading.Event()
    cleanup_allow = threading.Event()
    seen_states: list[JobState] = []

    def _runner_factory(cfg, paths):
        class _CancelRunner:
            def run_batch(self, source, window, profile_override="", progress_cb=None, profile_confirm_cb=None, cancel_event=None):
                started.set()
                if progress_cb:
                    progress_cb(ProgressEvent(stage=Stage.DOWNLOAD, message="Downloading"))
                while not (cancel_event and cancel_event.is_set()):
                    time.sleep(0.01)
                # Simulate cleanup taking a moment before PAUSED persistence completes
                cleanup_allow.wait(timeout=3.0)
                raise CancelledError("cancelled after cleanup")

        return _CancelRunner()

    job = ctrl.start_job(req, runner_factory=_runner_factory)  # type: ignore[arg-type]
    ctrl.subscribe(job.job_id, lambda env: seen_states.append(env.state))

    assert started.wait(timeout=3.0)
    assert ctrl.cancel("cancel_sm", 1) is True
    # Must be CANCELLING (not PAUSED yet!) while cleanup_allow is still unset
    assert job.state == JobState.CANCELLING
    cleanup_allow.set()
    assert job.thread is not None
    job.thread.join(timeout=3.0)

    assert job.state == JobState.PAUSED
    assert ctrl.is_running("cancel_sm", 1) is False
    assert JobState.CANCELLING in seen_states
    assert seen_states[-1] == JobState.PAUSED


def test_manifest_update_batch_barrier_no_lost_updates(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    w = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    store.save_batch(BatchManifest(source_id="tx", batch_index=1, window=w))

    barrier = threading.Barrier(2)

    def update_cand(cid: str) -> None:
        barrier.wait(timeout=3.0)

        def _mutate(mf: BatchManifest | None) -> BatchManifest:
            assert mf is not None
            mf.upsert_clip(CandidateClip(id=cid, batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", title=cid))
            return mf

        store.update_batch("tx", 1, _mutate)

    t1 = threading.Thread(target=update_cand, args=("cand_a",))
    t2 = threading.Thread(target=update_cand, args=("cand_b",))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    final_mf = store.load_batch("tx", 1)
    assert final_mf is not None
    assert sorted(c.id for c in final_mf.clips) == ["cand_a", "cand_b"]


def test_processing_result_all_nine_manifest_fixtures(tmp_path: Path) -> None:
    f_keep = tmp_path / "k.mp4"
    f_skip = tmp_path / "s.mp4"
    f_zero = tmp_path / "zero.mp4"
    f_missing = tmp_path / "missing.mp4"
    f_keep.write_bytes(b"ok")
    f_skip.write_bytes(b"ok")
    f_zero.write_bytes(b"")  # zero-byte invalid output

    w = BatchWindow(1, 0.0, 120.0, 0.0, 120.0)
    mf = BatchManifest(source_id="m9", batch_index=1, window=w, status=BatchStatus.PAUSED.value)
    mf.clips = [
        CandidateClip(id="keep_ok", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", verified=True, output_path=str(f_keep)),
        CandidateClip(id="keep_ok", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", verified=True, output_path=str(f_keep)),  # duplicate
        CandidateClip(id="skip_ok", batch_index=1, start_sec=12.0, end_sec=20.0, decision="skip", verified=True, output_path=str(f_skip)),
        CandidateClip(id="render_fail", batch_index=1, start_sec=25.0, end_sec=35.0, decision="keep", verified=False, error="ffmpeg failed"),
        CandidateClip(id="missing_out", batch_index=1, start_sec=40.0, end_sec=50.0, decision="keep", verified=True, output_path=str(f_missing)),
        CandidateClip(id="zero_out", batch_index=1, start_sec=55.0, end_sec=65.0, decision="skip", verified=True, output_path=str(f_zero)),
    ]

    r1 = ProcessingResult.from_manifest(mf)
    assert [c.id for c in r1.keep_clips] == ["keep_ok"]
    assert [c.id for c in r1.skipped_clips] == ["skip_ok"]
    assert [c.id for c in r1.all_completed_clips] == ["keep_ok", "skip_ok"]
    assert sorted(c.id for c in r1.failed_candidates) == ["missing_out", "render_fail", "zero_out"]
    assert r1.resumable is True

    # Reload from disk yields identical result
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    store.save_batch(mf)
    reloaded = store.load_batch("m9", 1)
    assert reloaded is not None
    r2 = ProcessingResult.from_manifest(reloaded)
    assert [c.id for c in r2.all_completed_clips] == ["keep_ok", "skip_ok"]
