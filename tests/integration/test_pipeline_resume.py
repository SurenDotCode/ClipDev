"""Integration test for BatchRunner checkpointing, resume, and duplicate prevention."""

from __future__ import annotations

import subprocess
from pathlib import Path

from clipdev.config import ClipDevConfig
from clipdev.integrations.media_tools import resolve_ffmpeg
from clipdev.integrations.ollama_client import EvaluationDecision
from clipdev.models import (
    BatchStatus,
    Stage,
    TranscriptResult,
    TranscriptSegment,
    WordTiming,
)
from clipdev.pipeline.downloader import build_batch_windows, inspect_source
from clipdev.pipeline.runner import BatchRunner
from clipdev.storage.manifest import atomic_write_json
from clipdev.storage.paths import ClipDevPaths


class _StubOllamaClient:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate_candidate(self, **kwargs) -> EvaluationDecision:
        self.calls += 1
        return EvaluationDecision(decision="keep", title=f"Demo Clip {self.calls}", mood="hype")


def _make_local_video(path: Path, duration_sec: float = 8.0) -> None:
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
            f"testsrc=duration={duration_sec}:size=1280x720:rate=24",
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


def test_local_batch_pipeline_end_to_end_and_resume(tmp_path: Path) -> None:
    home_dir = tmp_path / "clipdev_home"
    paths = ClipDevPaths(root=home_dir)
    paths.ensure_dirs()

    video = tmp_path / "local_sample.mp4"
    _make_local_video(video, duration_sec=8.0)
    original_size = video.stat().st_size

    source = inspect_source(str(video))
    assert source.source_type == "local"
    assert source.width == 1280 and source.height == 720
    assert source.has_audio is True

    windows = build_batch_windows(source.duration_sec)
    assert len(windows) == 1
    window = windows[0]

    # Pre-seed a realistic transcript checkpoint so this test stays fast & offline
    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    cfg.enable_llm_evaluation = True
    stub_llm = _StubOllamaClient()
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=stub_llm)  # type: ignore[arg-type]

    hashes = runner._stage_hashes("gameplay")
    batch_cache = paths.batch_cache_dir(source.source_id, window.batch_index)
    tr_path = batch_cache / "transcript.json"
    tr = TranscriptResult(
        language="en",
        speech_ratio=0.75,
        model_name=cfg.whisper_model,
        segments=[
            TranscriptSegment(
                start=1.0,
                end=5.0,
                text="Wait, this 100 percent works!",
                words=[
                    WordTiming("Wait,", 1.0, 1.6),
                    WordTiming("this", 1.7, 2.2),
                    WordTiming("100", 2.3, 3.0),
                    WordTiming("percent", 3.1, 3.8),
                    WordTiming("works!", 3.9, 4.8),
                ],
            )
        ],
    )
    atomic_write_json(tr_path, tr.to_dict())

    from clipdev.storage.manifest import BatchManifest

    pre = BatchManifest(source_id=source.source_id, batch_index=window.batch_index, window=window)
    pre.set_checkpoint(Stage.TRANSCRIPTION.value, True, hashes[Stage.TRANSCRIPTION], str(tr_path))
    runner.store.save_batch(pre)

    # First run: executes all downstream stages including REAL FFmpeg render & FFprobe verify
    mf1 = runner.run_batch(source=source, window=window, profile_override="gameplay")
    assert mf1.status == BatchStatus.DONE.value
    assert len(mf1.keep_clips) == 1
    assert len(mf1.skipped_clips) == 0
    assert mf1.clips[0].verified is True
    assert Path(mf1.clips[0].output_path).is_file()
    assert stub_llm.calls == 1

    # Original local source video MUST remain untouched
    assert video.is_file() and video.stat().st_size == original_size

    # Second run (resume): completed checkpoints MUST be reused without re-calling Ollama
    mf2 = runner.run_batch(source=source, window=window, profile_override="gameplay")
    assert mf2.status == BatchStatus.DONE.value
    assert stub_llm.calls == 1
    assert len(mf2.all_clips_chronological) == 1
