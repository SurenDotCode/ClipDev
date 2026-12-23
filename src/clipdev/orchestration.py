"""Application-level orchestration, typed contracts, ActiveJob ownership, cancellation state machine, and locking."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

from clipdev.config import ClipDevConfig, load_config
from clipdev.exceptions import CancelledError, ClipDevError, format_actionable_error
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    Decision,
    DetectionResult,
    ProgressEvent,
    SourceInfo,
)
from clipdev.pipeline.runner import BatchRunner
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths, get_paths

logger = logging.getLogger(__name__)

# Authoritative persisted batch status transition table
VALID_TRANSITIONS: dict[BatchStatus, frozenset[BatchStatus]] = {
    BatchStatus.NOT_STARTED: frozenset({BatchStatus.PROCESSING}),
    BatchStatus.PROCESSING: frozenset({BatchStatus.PAUSED, BatchStatus.FAILED, BatchStatus.DONE}),
    BatchStatus.PAUSED: frozenset({BatchStatus.PROCESSING, BatchStatus.FAILED}),
    BatchStatus.FAILED: frozenset({BatchStatus.PROCESSING, BatchStatus.PAUSED}),
    BatchStatus.DONE: frozenset({BatchStatus.PROCESSING}),
}


class JobState(str, Enum):
    """Runtime execution state (distinguishes CANCELLING from terminal PAUSED)."""

    RUNNING = "running"
    CANCELLING = "cancelling"
    PAUSED = "paused"
    FAILED = "failed"
    DONE = "done"


def can_transition(current: BatchStatus | str, target: BatchStatus | str) -> bool:
    cur = current if isinstance(current, BatchStatus) else BatchStatus(str(current))
    tgt = target if isinstance(target, BatchStatus) else BatchStatus(str(target))
    return tgt in VALID_TRANSITIONS.get(cur, frozenset())


class DuplicateJobError(ClipDevError):
    """Raised when a batch job is already executing for the same (source_id, batch_index)."""


@dataclass(frozen=True)
class ProcessingRequest:
    """Typed request submitted by the TUI or CLI to execute one selected batch."""

    source: SourceInfo
    window: BatchWindow
    profile_override: str = ""
    cfg: ClipDevConfig | None = None

    def validate(self) -> None:
        if not self.source.source_id.strip():
            raise ClipDevError("ProcessingRequest missing source_id.")
        if self.window.batch_index < 1:
            raise ClipDevError(f"Invalid batch index: {self.window.batch_index}")
        if self.window.download_end_sec <= self.window.download_start_sec:
            raise ClipDevError("Batch window has zero or negative duration.")


@dataclass(frozen=True)
class JobEvent:
    """Sequenced progress/state envelope bound to a specific job_id and batch."""

    job_id: str
    source_id: str
    batch_index: int
    seq: int
    state: JobState
    event: ProgressEvent | None = None
    result: ProcessingResult | None = None
    error: str = ""


@dataclass
class ProcessingResult:
    """Typed outcome derived strictly from the authoritative persisted BatchManifest."""

    source_id: str
    batch_index: int
    status: BatchStatus
    completed_stages: list[str]
    keep_clips: list[CandidateClip]
    skipped_clips: list[CandidateClip]
    all_completed_clips: list[CandidateClip]
    failed_candidates: list[CandidateClip]
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    resumable: bool = False
    manifest: BatchManifest | None = None

    @property
    def status_display(self) -> str:
        if self.status == BatchStatus.DONE:
            return f"DONE — {len(self.keep_clips)} KEEP / {len(self.skipped_clips)} SKIPPED"
        return self.status.value.upper().replace("_", " ")

    @classmethod
    def from_manifest(cls, manifest: BatchManifest) -> ProcessingResult:
        # Deduplicate strictly by stable candidate id (latest record wins)
        deduped_by_id: dict[str, CandidateClip] = {}
        for clip in manifest.all_clips_chronological:
            deduped_by_id[clip.id] = clip
        unique_clips = sorted(deduped_by_id.values(), key=lambda c: (c.start_sec, c.end_sec, c.id))

        completed: list[CandidateClip] = []
        failed: list[CandidateClip] = []
        for c in unique_clips:
            output_missing = bool(c.output_path) and (
                not Path(c.output_path).is_file() or Path(c.output_path).stat().st_size == 0
            )
            if c.verified and not output_missing:
                completed.append(c)
            else:
                failed.append(c)

        keep = [c for c in completed if c.decision == Decision.KEEP.value]
        skipped = [c for c in completed if c.decision != Decision.KEEP.value]
        done_stages = sorted(k for k, cp in manifest.checkpoints.items() if cp.completed)
        status = BatchStatus(manifest.status)
        resumable = status in {BatchStatus.PAUSED, BatchStatus.FAILED, BatchStatus.NOT_STARTED}
        return cls(
            source_id=manifest.source_id,
            batch_index=manifest.batch_index,
            status=status,
            completed_stages=done_stages,
            keep_clips=keep,
            skipped_clips=skipped,
            all_completed_clips=completed,
            failed_candidates=failed,
            warnings=list(manifest.warnings),
            error=manifest.last_error,
            resumable=resumable,
            manifest=manifest,
        )


@dataclass
class ActiveJob:
    """Controller-owned execution record that outlives temporary Textual screens."""

    job_id: str
    source_id: str
    batch_index: int
    cancel_event: threading.Event
    state: JobState = JobState.RUNNING
    started_at: float = field(default_factory=time.monotonic)
    last_event: ProgressEvent | None = None
    last_seq: int = 0
    error: str = ""
    result: ProcessingResult | None = None
    thread: threading.Thread | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in {JobState.PAUSED, JobState.FAILED, JobState.DONE}


def reconcile_stale_batches(store: ManifestStore) -> list[tuple[str, int]]:
    """Convert any stale PROCESSING batch left after an unclean exit into resumable PAUSED state.

    Single-process model: called at application startup before any worker can be active.
    """
    reconciled: list[tuple[str, int]] = []
    for src in store.list_sources():
        for mf in store.list_batches(src.source_id):
            if mf.status == BatchStatus.PROCESSING.value:
                mf.status = BatchStatus.PAUSED.value
                mf.last_error = "Previous session ended before completion; safe to resume from last valid checkpoint."
                store.save_batch(mf)
                reconciled.append((src.source_id, mf.batch_index))
                logger.info("Reconciled stale PROCESSING batch %s / batch_%d -> PAUSED", src.source_id, mf.batch_index)
    return reconciled


class BatchController:
    """Owns job lifecycle, per-(source_id, batch_index) locks, cancel signals, and listener dispatch."""

    def __init__(self, paths: ClipDevPaths | None = None) -> None:
        self.paths = paths or get_paths()
        self.store = ManifestStore(self.paths)
        self._lock = threading.RLock()
        self._active_jobs: dict[tuple[str, int], ActiveJob] = {}
        self._last_jobs: dict[tuple[str, int], ActiveJob] = {}
        self._listeners: dict[str, list[Callable[[JobEvent], None]]] = {}

    def _job_key(self, source_id: str, batch_index: int) -> tuple[str, int]:
        return (source_id, int(batch_index))

    def is_running(self, source_id: str, batch_index: int) -> bool:
        with self._lock:
            return self._job_key(source_id, batch_index) in self._active_jobs

    def get_active_job(self, source_id: str, batch_index: int) -> ActiveJob | None:
        with self._lock:
            return self._active_jobs.get(self._job_key(source_id, batch_index))

    def get_job_snapshot(self, source_id: str, batch_index: int) -> ActiveJob | None:
        with self._lock:
            key = self._job_key(source_id, batch_index)
            return self._active_jobs.get(key) or self._last_jobs.get(key)

    def subscribe(self, job_id: str, callback: Callable[[JobEvent], None]) -> None:
        with self._lock:
            lst = self._listeners.setdefault(job_id, [])
            if callback not in lst:
                lst.append(callback)

    def unsubscribe(self, job_id: str, callback: Callable[[JobEvent], None]) -> None:
        with self._lock:
            lst = self._listeners.get(job_id)
            if lst and callback in lst:
                lst.remove(callback)

    def _emit(
        self,
        job: ActiveJob,
        event: ProgressEvent | None = None,
        result: ProcessingResult | None = None,
        error: str = "",
    ) -> None:
        with self._lock:
            job.last_seq += 1
            if event is not None:
                job.last_event = event
            env = JobEvent(
                job_id=job.job_id,
                source_id=job.source_id,
                batch_index=job.batch_index,
                seq=job.last_seq,
                state=job.state,
                event=event,
                result=result,
                error=error,
            )
            callbacks = list(self._listeners.get(job.job_id, ()))
        for cb in callbacks:
            try:
                cb(env)
            except Exception as exc:
                logger.debug("Job listener failed for %s: %s", job.job_id, exc)

    def cancel(self, source_id: str, batch_index: int) -> bool:
        with self._lock:
            job = self._active_jobs.get(self._job_key(source_id, batch_index))
            if job is None:
                return False
            if job.state == JobState.RUNNING:
                job.state = JobState.CANCELLING
            job.cancel_event.set()
        self._emit(job, error="Cancelling safely and preserving completed checkpoints...")
        return True

    def cancel_all(self) -> int:
        with self._lock:
            jobs = list(self._active_jobs.values())
            for job in jobs:
                if job.state == JobState.RUNNING:
                    job.state = JobState.CANCELLING
                job.cancel_event.set()
        return len(jobs)

    def wait_for_all(self, timeout_sec: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        with self._lock:
            threads = [j.thread for j in self._active_jobs.values() if j.thread is not None]
        for t in threads:
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)

    def start_job(
        self,
        request: ProcessingRequest,
        profile_confirm_cb: Callable[[DetectionResult], str | None] | None = None,
        runner_factory: Callable[[ClipDevConfig, ClipDevPaths], BatchRunner] | None = None,
    ) -> ActiveJob:
        """Start a controller-owned background job that survives screen navigation."""
        request.validate()
        key = self._job_key(request.source.source_id, request.window.batch_index)
        job = ActiveJob(
            job_id=uuid.uuid4().hex[:12],
            source_id=request.source.source_id,
            batch_index=request.window.batch_index,
            cancel_event=threading.Event(),
            state=JobState.RUNNING,
        )
        with self._lock:
            if key in self._active_jobs:
                raise DuplicateJobError(
                    f"Batch {request.window.batch_index} for '{request.source.title}' is already running."
                )
            self._active_jobs[key] = job
            self._last_jobs[key] = job

        def _worker() -> None:
            cfg = request.cfg or load_config(self.paths)
            runner = (
                runner_factory(cfg, self.paths)
                if runner_factory is not None
                else BatchRunner(cfg=cfg, paths=self.paths)
            )
            try:
                manifest = runner.run_batch(
                    source=request.source,
                    window=request.window,
                    profile_override=request.profile_override,
                    progress_cb=lambda ev: self._emit(job, event=ev),
                    profile_confirm_cb=profile_confirm_cb,  # type: ignore[arg-type]
                    cancel_event=job.cancel_event,
                )
                result = ProcessingResult.from_manifest(manifest)
                with self._lock:
                    job.result = result
                    job.error = result.error
                    if result.status == BatchStatus.DONE:
                        job.state = JobState.DONE
                    elif result.status == BatchStatus.PAUSED:
                        job.state = JobState.PAUSED
                    else:
                        job.state = JobState.FAILED
                self._emit(job, result=result, error=result.error)
            except CancelledError:
                with self._lock:
                    job.state = JobState.PAUSED
                    job.error = "Paused by user. Completed checkpoints were preserved for resume."
                self._emit(job, error=job.error)
            except Exception as exc:
                msg = format_actionable_error(exc)
                logger.exception("Job %s failed for %s/batch_%d", job.job_id, job.source_id, job.batch_index)
                with self._lock:
                    job.state = JobState.FAILED
                    job.error = msg
                self._emit(job, error=msg)
            finally:
                with self._lock:
                    if self._active_jobs.get(key) is job:
                        self._active_jobs.pop(key, None)

        thread = threading.Thread(target=_worker, name=f"clipdev-job-{job.job_id}", daemon=True)
        job.thread = thread
        thread.start()
        return job

    def run_request(
        self,
        request: ProcessingRequest,
        progress_cb: Callable[[ProgressEvent], None] | None = None,
        profile_confirm_cb: Callable[[DetectionResult], str | None] | None = None,
        cancel_event: threading.Event | None = None,
        runner_factory: Callable[[ClipDevConfig, ClipDevPaths], BatchRunner] | None = None,
    ) -> ProcessingResult:
        """Synchronous convenience wrapper preserving existing callers while using ActiveJob lifecycle."""
        request.validate()
        key = self._job_key(request.source.source_id, request.window.batch_index)
        ev = cancel_event or threading.Event()
        job = ActiveJob(
            job_id=uuid.uuid4().hex[:12],
            source_id=request.source.source_id,
            batch_index=request.window.batch_index,
            cancel_event=ev,
            state=JobState.RUNNING,
        )
        with self._lock:
            if key in self._active_jobs:
                raise DuplicateJobError(
                    f"Batch {request.window.batch_index} for '{request.source.title}' is already running."
                )
            self._active_jobs[key] = job
            self._last_jobs[key] = job

        cfg = request.cfg or load_config(self.paths)
        runner = (
            runner_factory(cfg, self.paths)
            if runner_factory is not None
            else BatchRunner(cfg=cfg, paths=self.paths)
        )
        try:
            manifest = runner.run_batch(
                source=request.source,
                window=request.window,
                profile_override=request.profile_override,
                progress_cb=progress_cb,
                profile_confirm_cb=profile_confirm_cb,  # type: ignore[arg-type]
                cancel_event=ev,
            )
            res = ProcessingResult.from_manifest(manifest)
            with self._lock:
                job.result = res
                job.state = JobState.DONE if res.status == BatchStatus.DONE else (JobState.PAUSED if res.status == BatchStatus.PAUSED else JobState.FAILED)
            return res
        except CancelledError:
            with self._lock:
                job.state = JobState.PAUSED
            raise
        except Exception as exc:
            with self._lock:
                job.state = JobState.FAILED
                job.error = str(exc)
            raise
        finally:
            with self._lock:
                if self._active_jobs.get(key) is job:
                    self._active_jobs.pop(key, None)
