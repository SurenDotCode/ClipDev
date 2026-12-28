"""Structured FFmpeg 9:16 clip renderer with atomic output and FFprobe verification."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from clipdev.config import ClipDevConfig
from clipdev.exceptions import CancelledError, RenderError
from clipdev.integrations.media_tools import (
    VerificationResult,
    ffprobe_json,
    resolve_ffmpeg,
    run_subprocess,
    verify_rendered_clip,
)
from clipdev.models import TARGET_HEIGHT, TARGET_WIDTH
from clipdev.pipeline.audio import build_audio_filtergraph, choose_music_offset
from clipdev.pipeline.crop_planner import CropPlan
from clipdev.pipeline.layout import build_video_filtergraph, choose_layout_mode
from clipdev.storage.paths import escape_ffmpeg_subtitle_path

logger = logging.getLogger(__name__)

_AMF_PROBE_CACHE: dict[str, bool] = {}


def _can_use_h264_amf(ffmpeg: str) -> bool:
    """Probe once per FFmpeg binary whether AMD AMF hardware H.264 encoding actually works."""
    if ffmpeg in _AMF_PROBE_CACHE:
        return _AMF_PROBE_CACHE[ffmpeg]
    try:
        proc = run_subprocess(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.2",
                "-c:v",
                "h264_amf",
                "-quality",
                "speed",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            timeout_sec=10,
        )
        ok = proc.returncode == 0
    except Exception:
        ok = False
    _AMF_PROBE_CACHE[ffmpeg] = ok
    logger.info("Hardware encoder probe h264_amf: %s", "available" if ok else "unavailable (falling back to libx264)")
    return ok


def _video_encoder_args(ffmpeg: str, config: ClipDevConfig) -> tuple[str, list[str]]:
    """Return (encoder_name, ffmpeg_codec_args) honoring config.video_encoder with safe CPU fallback."""
    pref = (config.video_encoder or "auto").strip().lower()
    if pref in ("auto", "h264_amf") and _can_use_h264_amf(ffmpeg):
        qp = max(16, min(35, int(config.video_crf)))
        return "h264_amf", [
            "-c:v",
            "h264_amf",
            "-quality",
            "speed",
            "-rc",
            "cqp",
            "-qp_i",
            str(qp),
            "-qp_p",
            str(qp),
        ]
    return "libx264", [
        "-c:v",
        "libx264",
        "-preset",
        config.video_preset,
        "-crf",
        str(config.video_crf),
    ]


def _probe_video_dims_and_audio(media_path: Path) -> tuple[int, int, bool]:
    info = ffprobe_json(media_path)
    streams = info.get("streams", [])
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vs is None:
        raise RenderError(f"Input media has no video stream: {media_path}")
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    w = int(vs.get("width", 0))
    h = int(vs.get("height", 0))
    if w <= 0 or h <= 0:
        raise RenderError(f"Input media has invalid dimensions ({w}x{h}): {media_path}")
    return w, h, aus is not None


def render_clip(
    source_video: Path,
    output_path: Path,
    clip_start_in_source_sec: float,
    duration_sec: float,
    layout_mode: str = "blur_background",
    face_box: tuple[int, int, int, int] | None = None,
    webcam_box: tuple[int, int, int, int] | None = None,
    facecam_ratio: float = 0.40,
    subtitle_path: Path | None = None,
    music_path: Path | None = None,
    music_offset_sec: float | None = None,
    cfg: ClipDevConfig | None = None,
    clip_fade_sec: float = 0.10,
    cancel_event: Any | None = None,
    timeout_sec: float = 300.0,
    crop_plan: CropPlan | None = None,
) -> tuple[VerificationResult, list[str]]:
    """Render a single 1080x1920 MP4 clip atomically and verify it with FFprobe.

    Returns (VerificationResult, warnings).
    """
    config = cfg or ClipDevConfig()
    warnings: list[str] = []

    if duration_sec <= 0.1:
        raise RenderError(f"Invalid clip duration: {duration_sec:.3f}s")

    src_w, src_h, has_source_audio = _probe_video_dims_and_audio(source_video)
    if layout_mode == "face_crop" and crop_plan is not None and crop_plan.keyframes:
        chosen_layout, fallback_note = "face_crop", ""
    else:
        chosen_layout, fallback_note = choose_layout_mode(layout_mode, face_box, webcam_box)
    if fallback_note:
        warnings.append(fallback_note)

    sub_filter_path: str | None = None
    if subtitle_path is not None and subtitle_path.is_file() and subtitle_path.stat().st_size > 0:
        sub_filter_path = escape_ffmpeg_subtitle_path(subtitle_path)

    ffmpeg = resolve_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.stem}_", suffix=".mp4", dir=output_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, clip_start_in_source_sec):.3f}",
        "-i",
        str(source_video),
    ]

    music_input_index: int | None = None
    if music_path is not None and music_path.is_file() and config.music.enabled:
        offset = music_offset_sec if music_offset_sec is not None else choose_music_offset(music_path, duration_sec)
        music_input_index = 1
        cmd.extend(["-stream_loop", "-1", "-ss", f"{offset:.2f}", "-i", str(music_path)])
    elif music_path is not None and not music_path.is_file():
        warnings.append(f"Music track not found ({music_path}); rendering without music.")

    v_fg, v_label = build_video_filtergraph(
        layout_mode=chosen_layout,
        src_w=src_w,
        src_h=src_h,
        face_box=face_box,
        webcam_box=webcam_box,
        facecam_ratio=facecam_ratio,
        subtitle_filter_path=sub_filter_path,
        target_w=TARGET_WIDTH,
        target_h=TARGET_HEIGHT,
        crop_plan=crop_plan,
    )
    a_fg, a_label = build_audio_filtergraph(
        duration_sec=duration_sec,
        has_source_audio=has_source_audio,
        music_input_index=music_input_index,
        music_cfg=config.music,
        clip_fade_sec=clip_fade_sec,
    )

    filter_complex = f"{v_fg};{a_fg}" if a_fg else v_fg
    cmd.extend(["-t", f"{duration_sec:.3f}", "-filter_complex", filter_complex, "-map", v_label])
    if a_label:
        cmd.extend(["-map", a_label, "-c:a", "aac", "-b:a", config.audio_bitrate])
    else:
        cmd.append("-an")

    encoder_name, encoder_args = _video_encoder_args(ffmpeg, config)
    cmd.extend(
        [
            *encoder_args,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    )

    try:
        proc = run_subprocess(cmd, timeout_sec=timeout_sec, cancel_event=cancel_event)
        if proc.returncode != 0 and encoder_name == "h264_amf":
            warnings.append("h264_amf encode failed; fell back to libx264 CPU encoding.")
            logger.warning("h264_amf failed (%s); retrying with libx264.", proc.stderr.strip()[:200])
            fallback_cmd = [
                *cmd[: cmd.index("-c:v")],
                "-c:v",
                "libx264",
                "-preset",
                config.video_preset,
                "-crf",
                str(config.video_crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
            proc = run_subprocess(fallback_cmd, timeout_sec=timeout_sec, cancel_event=cancel_event)
        if proc.returncode != 0:
            raise RenderError(f"FFmpeg render failed (code {proc.returncode}): {proc.stderr.strip()[:500]}")

        expect_audio = a_label is not None
        ver = verify_rendered_clip(
            tmp_path,
            expect_audio=expect_audio,
            expected_width=TARGET_WIDTH,
            expected_height=TARGET_HEIGHT,
            min_duration_sec=min(0.5, duration_sec * 0.5),
            max_duration_sec=duration_sec + 2.5,
        )
        if not ver.valid:
            raise RenderError(f"Rendered clip failed verification: {ver.error}")

        os.replace(tmp_path, output_path)
        return ver, warnings
    except CancelledError:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, RenderError):
            raise
        raise RenderError(f"Unexpected render failure: {exc}") from exc
