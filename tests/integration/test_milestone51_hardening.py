"""Milestone 5.1 hardening tests: subprocess cancellation, manifest concurrency, lock release, and result integrity."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from clipdev.exceptions import CancelledError
from clipdev.integrations.media_tools import resolve_ffmpeg, run_subprocess
from clipdev.models import BatchStatus, BatchWindow, CandidateClip, SourceInfo
from clipdev.orchestration import BatchController, ProcessingRequest, ProcessingResult
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths


def test_real_ffmpeg_subprocess_cancellation_terminates_cleanly(tmp_path: Path) -> None:
    ffmpeg = resolve_ffmpeg()
    out = tmp_path / "never_finished.mp4"
    cancel = threading.Event()
    timer = threading.Timer(0.6, cancel.set)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(CancelledError):
            run_subprocess(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=640x360:rate=30:duration=60",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "slow",
                    str(out),
                ],
                timeout_sec=30.0,
                cancel_event=cancel,
            )
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"Subprocess cancellation took too long: {elapsed:.2f}s"


def test_processing_result_integrity_matrix_with_missing_and_duplicate_records(tmp_path: Path) -> None:
    keep_file = tmp_path / "keep.mp4"
    skip_file = tmp_path / "skip.mp4"
    keep_file.write_bytes(b"valid_mock_bytes")
    skip_file.write_bytes(b"valid_mock_bytes")
    missing_file = tmp_path / "deleted.mp4"  # intentionally absent

    w = BatchWindow(1, 0.0, 120.0, 0.0, 120.0)
    mf = BatchManifest(source_id="mat", batch_index=1, window=w, status=BatchStatus.FAILED.value)
    mf.clips = [
        CandidateClip(id="c_keep", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", verified=True, output_path=str(keep_file)),
        # Duplicate candidate ID should collapse to one record
        CandidateClip(id="c_keep", batch_index=1, start_sec=1.0, end_sec=10.0, decision="keep", verified=True, output_path=str(keep_file)),
        CandidateClip(id="c_skip", batch_index=1, start_sec=15.0, end_sec=25.0, decision="skip", verified=True, output_path=str(skip_file)),
        CandidateClip(id="c_fail", batch_index=1, start_sec=30.0, end_sec=40.0, decision="keep", verified=False, error="encode error"),
        CandidateClip(id="c_missing", batch_index=1, start_sec=50.0, end_sec=60.0, decision="keep", verified=True, output_path=str(missing_file)),
    ]

    res = ProcessingResult.from_manifest(mf)
    assert [c.id for c in res.keep_clips] == ["c_keep"]
    assert [c.id for c in res.skipped_clips] == ["c_skip"]
    assert [c.id for c in res.all_completed_clips] == ["c_keep", "c_skip"]
    assert sorted(c.id for c in res.failed_candidates) == ["c_fail", "c_missing"]


def test_manifest_concurrent_writes_stay_valid(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    w = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    errors: list[Exception] = []

    def writer(tid: int) -> None:
        try:
            for i in range(10):
                mf = BatchManifest(source_id="conc", batch_index=1, window=w, status=BatchStatus.PROCESSING.value)
                mf.last_error = f"t{tid}-{i}"
                store.save_batch(mf)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, f"Concurrent manifest writes raised errors: {errors}"
    loaded = store.load_batch("conc", 1)
    assert loaded is not None


def test_controller_releases_lock_on_exception(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    ctrl = BatchController(paths=paths)
    src = SourceInfo(source_id="err_src", source_type="local", source_locator="e.mp4", title="E", duration_sec=30.0)
    req = ProcessingRequest(source=src, window=BatchWindow(1, 0.0, 30.0, 0.0, 30.0))

    class _ExplodingRunner:
        def run_batch(self, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        ctrl.run_request(req, runner_factory=lambda c, p: _ExplodingRunner())  # type: ignore[arg-type,return-value]

    assert ctrl.is_running("err_src", 1) is False
