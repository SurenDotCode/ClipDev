"""Milestone 3 persistence, corruption recovery, cancellation, and retry tests."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from clipdev.config import ClipDevConfig
from clipdev.exceptions import CancelledError, ManifestError
from clipdev.integrations.media_tools import resolve_ffmpeg, verify_rendered_clip
from clipdev.integrations.ollama_client import EvaluationDecision
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    Stage,
    TranscriptResult,
    TranscriptSegment,
    WordTiming,
)
from clipdev.pipeline.downloader import _validate_media_file, build_batch_windows, download_batch_segment, inspect_source
from clipdev.pipeline.runner import BatchRunner
from clipdev.storage.manifest import BatchManifest, ManifestStore, atomic_write_json
from clipdev.storage.paths import ClipDevPaths


class _StubOllama:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate_candidate(self, **kwargs) -> EvaluationDecision:
        self.calls += 1
        return EvaluationDecision(decision="keep", title=f"Clip {self.calls}", mood="hype")


def _make_local_video(path: Path, duration_sec: float = 6.0) -> None:
    ffmpeg = resolve_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=640x360:rate=24",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _seed_transcript(runner: BatchRunner, paths: ClipDevPaths, source_id: str, window: BatchWindow, profile: str = "gameplay") -> Path:
    hashes = runner._stage_hashes(profile)
    cache_dir = paths.batch_cache_dir(source_id, window.batch_index)
    tr_path = cache_dir / "transcript.json"
    tr = TranscriptResult(
        language="en",
        speech_ratio=0.70,
        model_name=runner.cfg.whisper_model,
        segments=[
            TranscriptSegment(
                start=0.5,
                end=4.5,
                text="Wait this recovery test works!",
                words=[
                    WordTiming("Wait", 0.5, 1.1),
                    WordTiming("this", 1.2, 1.8),
                    WordTiming("recovery", 1.9, 2.6),
                    WordTiming("test", 2.7, 3.3),
                    WordTiming("works!", 3.4, 4.2),
                ],
            )
        ],
    )
    atomic_write_json(tr_path, tr.to_dict())
    mf = BatchManifest(source_id=source_id, batch_index=window.batch_index, window=window)
    mf.set_checkpoint(Stage.TRANSCRIPTION.value, True, hashes[Stage.TRANSCRIPTION], str(tr_path))
    runner.store.save_batch(mf)
    return tr_path


def test_corrupted_manifest_raises_clean_error_and_atomic_write_protects_previous(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    window = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    mf = BatchManifest(source_id="s1", batch_index=1, window=window, status=BatchStatus.DONE.value)
    saved_path = store.save_batch(mf)

    # Write invalid JSON to manifest -> must raise ManifestError (not silent pass)
    saved_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ManifestError):
        store.load_batch("s1", 1)

    # Valid manifest write restores cleanly
    store.save_batch(mf)
    assert store.load_batch("s1", 1) is not None


def test_corrupt_cached_segment_is_rejected_and_removed(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    vid = tmp_path / "orig.mp4"
    _make_local_video(vid, duration_sec=6.0)
    src = inspect_source(str(vid))
    window = BatchWindow(1, 0.0, 4.0, 0.0, 4.0)
    cache_dir = paths.batch_cache_dir(src.source_id, 1)

    corrupt_seg = cache_dir / "segment_b1.mp4"
    corrupt_seg.write_bytes(b"NOT A VALID MP4 FILE")
    assert _validate_media_file(corrupt_seg) is False

    stale_part = cache_dir / "segment_b1.mp4.part"
    stale_part.write_bytes(b"partial")

    # download_batch_segment must discard corrupt file + stale part and re-extract cleanly
    recovered = download_batch_segment(src, window, cache_dir)
    assert recovered.is_file()
    assert _validate_media_file(recovered) is True
    assert not stale_part.exists()


def test_corrupt_transcript_cache_is_regenerated(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    vid = tmp_path / "src_tr.mp4"
    _make_local_video(vid, duration_sec=6.0)
    src = inspect_source(str(vid))
    window = build_batch_windows(src.duration_sec)[0]

    cfg = ClipDevConfig()
    cfg.enable_llm_evaluation = True
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    stub = _StubOllama()
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=stub)  # type: ignore[arg-type]

    tr_path = _seed_transcript(runner, paths, src.source_id, window)
    # Corrupt transcript.json after checkpointing it
    tr_path.write_text("{bad json", encoding="utf-8")

    fresh_tr = TranscriptResult(
        language="en",
        speech_ratio=0.65,
        model_name="base",
        segments=[
            TranscriptSegment(
                start=0.5,
                end=4.0,
                text="Regenerated transcript works!",
                words=[
                    WordTiming("Regenerated", 0.5, 1.3),
                    WordTiming("transcript", 1.4, 2.3),
                    WordTiming("works!", 2.4, 3.2),
                ],
            )
        ],
    )
    with patch("clipdev.pipeline.runner.transcribe_media_chunked", return_value=fresh_tr) as mock_tr:
        mf = runner.run_batch(source=src, window=window, profile_override="gameplay")
        assert mock_tr.call_count == 1
    assert mf.status == BatchStatus.DONE.value
    assert "Regenerated" in tr_path.read_text(encoding="utf-8")


def test_corrupt_rendered_output_rerenders_without_rerunning_whisper_or_ollama(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    vid = tmp_path / "src_rerender.mp4"
    _make_local_video(vid, duration_sec=6.0)
    src = inspect_source(str(vid))
    window = build_batch_windows(src.duration_sec)[0]

    cfg = ClipDevConfig()
    cfg.enable_llm_evaluation = True
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    stub = _StubOllama()
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=stub)  # type: ignore[arg-type]
    _seed_transcript(runner, paths, src.source_id, window)

    mf1 = runner.run_batch(source=src, window=window, profile_override="gameplay")
    assert mf1.status == BatchStatus.DONE.value
    assert stub.calls == 1
    out_file = Path(mf1.clips[0].output_path)
    assert out_file.is_file()

    # Corrupt the rendered MP4 output on disk
    out_file.write_bytes(b"CORRUPTED OUTPUT BYTES")
    assert verify_rendered_clip(out_file, expect_audio=True).valid is False

    # Re-run: Whisper and Ollama MUST NOT re-run; only corrupted clip is re-rendered!
    with (
        patch("clipdev.pipeline.runner.transcribe_media_chunked", side_effect=AssertionError("Whisper must not rerun")),
        patch("clipdev.pipeline.runner.evaluate_candidates", side_effect=AssertionError("Ollama must not rerun")),
    ):
        mf2 = runner.run_batch(source=src, window=window, profile_override="gameplay")

    assert mf2.status == BatchStatus.DONE.value
    assert verify_rendered_clip(out_file, expect_audio=True).valid is True


def test_cancellation_preserves_checkpoints_and_marks_paused(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    vid = tmp_path / "src_cancel.mp4"
    _make_local_video(vid, duration_sec=6.0)
    src = inspect_source(str(vid))
    window = build_batch_windows(src.duration_sec)[0]

    cfg = ClipDevConfig()
    cfg.enable_llm_evaluation = True
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=_StubOllama())  # type: ignore[arg-type]
    _seed_transcript(runner, paths, src.source_id, window)

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        runner.run_batch(source=src, window=window, profile_override="gameplay", cancel_event=cancel)

    saved = runner.store.load_batch(src.source_id, window.batch_index)
    assert saved is not None
    assert saved.status == BatchStatus.PAUSED.value
    assert saved.checkpoints[Stage.TRANSCRIPTION.value].completed is True


def test_failed_render_is_never_marked_done_and_retry_reuses_whisper_ollama(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    vid = tmp_path / "src_retry.mp4"
    _make_local_video(vid, duration_sec=6.0)
    src = inspect_source(str(vid))
    window = build_batch_windows(src.duration_sec)[0]

    cfg = ClipDevConfig()
    cfg.enable_llm_evaluation = True
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    stub = _StubOllama()
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=stub)  # type: ignore[arg-type]
    _seed_transcript(runner, paths, src.source_id, window)

    # First run: force render_clip to fail
    with patch("clipdev.pipeline.runner.render_clip", side_effect=RuntimeError("simulated encoder crash")):
        mf1 = runner.run_batch(source=src, window=window, profile_override="gameplay")
    assert mf1.status == BatchStatus.FAILED.value
    assert mf1.clips[0].verified is False
    assert mf1.clips[0].render_status == "failed"
    assert stub.calls == 1

    # Retry: render succeeds without re-running Whisper or Ollama
    with (
        patch("clipdev.pipeline.runner.transcribe_media_chunked", side_effect=AssertionError("Whisper must not rerun")),
        patch("clipdev.pipeline.runner.evaluate_candidates", side_effect=AssertionError("Ollama must not rerun")),
    ):
        mf2 = runner.run_batch(source=src, window=window, profile_override="gameplay")
    assert mf2.status == BatchStatus.DONE.value
    assert mf2.clips[0].verified is True
    assert Path(mf2.clips[0].output_path).is_file()
