"""Milestone 2 tests: YuNet detector, scenedetect, speech-ratio ordering, and TUI profile confirmation."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from unittest.mock import patch

from clipdev.config import ClipDevConfig
from clipdev.integrations.media_tools import resolve_ffmpeg
from clipdev.integrations.ollama_client import EvaluationDecision
from clipdev.models import (
    BatchStatus,
    DetectionResult,
    Stage,
    TranscriptResult,
    TranscriptSegment,
    WordTiming,
)
from clipdev.pipeline.detector import _analyze_frames_opencv, detect_scene_boundaries, resolve_yunet_model
from clipdev.pipeline.downloader import build_batch_windows, inspect_source
from clipdev.pipeline.runner import BatchRunner
from clipdev.storage.manifest import BatchManifest, atomic_write_json
from clipdev.storage.paths import ClipDevPaths
from clipdev.tui.app import ClipDevApp
from clipdev.tui.screens import DetectedProfileModal


class _StubOllama:
    def evaluate_candidate(self, **kwargs) -> EvaluationDecision:
        return EvaluationDecision(decision="keep", title="Speech Ratio Check", mood="chill")


def _make_two_scene_video(out_path: Path) -> None:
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
            "color=c=red:s=640x360:d=2.0:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=640x360:d=2.0:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_scenedetect_finds_real_hard_cut(tmp_path: Path) -> None:
    vid = tmp_path / "two_scenes.mp4"
    _make_two_scene_video(vid)
    scenes = detect_scene_boundaries(vid)
    assert len(scenes) >= 2, f"Expected >=2 scenes for hard cut video, got {scenes}"
    first_end = scenes[0][1]
    assert 1.5 <= first_end <= 2.5, f"Expected scene cut near 2.0s, got {first_end}"


def test_yunet_face_detector_initializes_on_opencv5(tmp_path: Path) -> None:
    model_path = resolve_yunet_model(allow_download=False)
    if model_path is None:
        # Check the default D:\ClipDevData path directly if running under overridden env
        candidate = Path(r"D:\ClipDevData\models\vision\face_detection_yunet_2023mar.onnx")
        if candidate.is_file():
            model_path = candidate
    assert model_path is not None and model_path.is_file(), "YuNet ONNX model should exist in D:\\ClipDevData\\models\\vision\\"

    vid = tmp_path / "sample_yunet.mp4"
    _make_two_scene_video(vid)
    paths = ClipDevPaths(root=model_path.parent.parent.parent)
    result = _analyze_frames_opencv(vid, sample_count=6, paths=paths)
    assert result["available"] is True
    assert result["face_detector_available"] is True
    assert result["detector_backend"] == "yunet"


def test_runner_passes_real_speech_ratio_and_confirm_callback(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path / "data")
    paths.ensure_dirs()
    vid = tmp_path / "speech_order.mp4"
    _make_two_scene_video(vid)

    source = inspect_source(str(vid))
    window = build_batch_windows(source.duration_sec)[0]

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    runner = BatchRunner(cfg=cfg, paths=paths, ollama_client=_StubOllama())  # type: ignore[arg-type]

    # Seed transcript with real speech_ratio=0.72
    hashes = runner._stage_hashes("")
    batch_cache = paths.batch_cache_dir(source.source_id, window.batch_index)
    tr_path = batch_cache / "transcript.json"
    tr = TranscriptResult(
        language="en",
        speech_ratio=0.72,
        model_name="base",
        segments=[
            TranscriptSegment(
                start=0.5,
                end=3.4,
                text="Wait this works cleanly!",
                words=[
                    WordTiming("Wait", 0.5, 1.0),
                    WordTiming("this", 1.1, 1.6),
                    WordTiming("works", 1.7, 2.3),
                    WordTiming("cleanly!", 2.4, 3.2),
                ],
            )
        ],
    )
    atomic_write_json(tr_path, tr.to_dict())
    pre = BatchManifest(source_id=source.source_id, batch_index=window.batch_index, window=window)
    pre.set_checkpoint(Stage.TRANSCRIPTION.value, True, hashes[Stage.TRANSCRIPTION], str(tr_path))
    runner.store.save_batch(pre)

    captured: dict[str, float] = {}

    def fake_detect(media_path, src, speech_ratio=0.0, paths=None):
        captured["speech_ratio"] = speech_ratio
        return DetectionResult(profile="gameplay", confidence=0.7, reason="Test detect", speech_ratio=speech_ratio)

    with patch("clipdev.pipeline.runner.detect_content_profile", side_effect=fake_detect):
        mf = runner.run_batch(
            source=source,
            window=window,
            profile_override="",
            profile_confirm_cb=lambda det: "podcast",
        )

    assert captured["speech_ratio"] == 0.72
    assert mf.profile == "podcast"
    assert mf.status == BatchStatus.DONE.value
    assert mf.checkpoints[Stage.CONTENT_DETECTION.value].details.get("scene_count", 0) >= 2


def test_detected_profile_modal_confirm_and_cancel() -> None:
    det = DetectionResult(profile="gameplay", confidence=0.8, reason="No faces detected", speech_ratio=0.45, motion_score=0.09)

    async def run() -> None:
        app = ClipDevApp()
        results: list[str | None] = []
        async with app.run_test() as pilot:
            await app.push_screen(DetectedProfileModal(det), callback=results.append)
            await pilot.pause()
            await pilot.click("#btn-confirm-profile")
            await pilot.pause()

            await app.push_screen(DetectedProfileModal(det), callback=results.append)
            await pilot.pause()
            await pilot.click("#btn-cancel-profile")
            await pilot.pause()

        assert results == ["gameplay", None]

    asyncio.run(run())
