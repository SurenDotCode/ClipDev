"""Real FFmpeg end-to-end rendering smoke test (NO mocks)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from clipdev.config import ClipDevConfig
from clipdev.integrations.media_tools import resolve_ffmpeg, verify_rendered_clip
from clipdev.models import WordTiming
from clipdev.pipeline.captions import generate_ass_captions
from clipdev.pipeline.renderer import render_clip


def _generate_synthetic_video(out_path: Path, duration_sec: float = 4.0) -> None:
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
            f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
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
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Synthetic video creation failed: {proc.stderr}"


def _generate_synthetic_music(out_path: Path, duration_sec: float = 6.0) -> None:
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
            f"sine=frequency=220:duration={duration_sec}",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Synthetic music creation failed: {proc.stderr}"


def test_real_ffmpeg_render_blur_captions_and_ducked_music(tmp_path: Path) -> None:
    src = tmp_path / "source_16x9.mp4"
    bgm = tmp_path / "bgm.wav"
    ass = tmp_path / "captions.ass"
    out = tmp_path / "rendered_vertical.mp4"

    _generate_synthetic_video(src, duration_sec=4.0)
    _generate_synthetic_music(bgm, duration_sec=6.0)

    words = [
        WordTiming("Testing", 0.2, 0.7),
        WordTiming("CLIPDEV", 0.8, 1.4),
        WordTiming("1080", 1.5, 2.1),
        WordTiming("vertical!", 2.2, 2.9),
    ]
    created_ass = generate_ass_captions(words, 0.0, 3.0, ass)
    assert created_ass is not None and created_ass.is_file()

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    ver, _warnings = render_clip(
        source_video=src,
        output_path=out,
        clip_start_in_source_sec=0.0,
        duration_sec=3.0,
        layout_mode="blur_background",
        subtitle_path=created_ass,
        music_path=bgm,
        music_offset_sec=0.5,
        cfg=cfg,
    )
    assert ver.valid is True, f"Verification failed: {ver.error}"
    assert out.is_file() and out.stat().st_size > 0
    assert ver.width == 1080
    assert ver.height == 1920
    assert ver.has_audio is True
    assert 2.5 <= ver.duration_sec <= 3.5

    # Double-check independently via verify_rendered_clip
    recheck = verify_rendered_clip(out, expect_audio=True, expected_width=1080, expected_height=1920)
    assert recheck.valid is True


def test_real_ffmpeg_render_facecam_stack(tmp_path: Path) -> None:
    src = tmp_path / "source_cam.mp4"
    out = tmp_path / "rendered_stack.mp4"
    _generate_synthetic_video(src, duration_sec=3.0)

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    ver, _warnings = render_clip(
        source_video=src,
        output_path=out,
        clip_start_in_source_sec=0.0,
        duration_sec=2.5,
        layout_mode="facecam_stack",
        webcam_box=(960, 40, 140, 140),
        facecam_ratio=0.40,
        cfg=cfg,
    )
    assert ver.valid is True, f"Facecam stack render failed: {ver.error}"
    assert ver.width == 1080
    assert ver.height == 1920
    assert ver.has_audio is True


def test_real_ffmpeg_render_face_crop_positions_offcenter_marker(tmp_path: Path) -> None:
    import cv2

    ffmpeg = resolve_ffmpeg()
    src = tmp_path / "source_offcenter.mp4"
    out = tmp_path / "rendered_face_crop.mp4"

    # Blue 1280x720 frame with a bright red marker at left off-center face position (180, 140, 160, 180)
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
            "color=c=blue:s=1280x720:d=2.5:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.5",
            "-vf",
            "drawbox=x=180:y=140:w=160:h=180:color=red@1.0:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    ver, _warnings = render_clip(
        source_video=src,
        output_path=out,
        clip_start_in_source_sec=0.0,
        duration_sec=2.0,
        layout_mode="face_crop",
        face_box=(180, 140, 160, 180),
        cfg=cfg,
    )
    assert ver.valid is True, f"face_crop render failed: {ver.error}"
    assert ver.width == 1080
    assert ver.height == 1920
    assert ver.has_audio is True
    assert 1.5 <= ver.duration_sec <= 2.5

    # Verify crop actually centered on the off-center red marker rather than center blue background
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    # Sample upper-center region where headroom-biased face center (~38% height, 50% width) should sit
    sample = frame[int(1920 * 0.30) : int(1920 * 0.45), int(1080 * 0.38) : int(1080 * 0.62)]
    mean_b, mean_g, mean_r = sample.mean(axis=(0, 1))
    assert mean_r > 150 and mean_r > mean_b + 80, f"Expected red face marker in crop center, got BGR=({mean_b:.1f}, {mean_g:.1f}, {mean_r:.1f})"


def test_real_ffmpeg_render_face_crop_no_face_fallback(tmp_path: Path) -> None:
    src = tmp_path / "source_nofaces.mp4"
    out = tmp_path / "rendered_face_crop_fallback.mp4"
    _generate_synthetic_video(src, duration_sec=2.5)

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    ver, warnings = render_clip(
        source_video=src,
        output_path=out,
        clip_start_in_source_sec=0.0,
        duration_sec=2.0,
        layout_mode="face_crop",
        face_box=None,
        cfg=cfg,
    )
    assert ver.valid is True, f"face_crop fallback render failed: {ver.error}"
    assert ver.width == 1080
    assert ver.height == 1920
    assert ver.has_audio is True
    assert any("fallback" in w.lower() for w in warnings)
