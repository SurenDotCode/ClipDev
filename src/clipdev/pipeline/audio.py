"""Optional mood-matched background music selection and FFmpeg audio mixing/ducking."""

from __future__ import annotations

import random
from pathlib import Path

from clipdev.config import MusicConfig
from clipdev.integrations.media_tools import ffprobe_json
from clipdev.storage.paths import ClipDevPaths, get_paths

SUPPORTED_MUSIC_EXTS = {".mp3", ".wav"}


def select_music_track(
    mood: str,
    paths: ClipDevPaths | None = None,
    rng: random.Random | None = None,
) -> Path | None:
    """Pick an available user-provided instrumental track matching `mood`."""
    p = paths or get_paths()
    mood_dir = p.music / mood.strip().lower()
    if not mood_dir.is_dir():
        return None
    tracks = [
        f
        for f in sorted(mood_dir.iterdir())
        if f.is_file() and f.suffix.lower() in SUPPORTED_MUSIC_EXTS and f.stat().st_size > 0
    ]
    if not tracks:
        return None
    chooser = rng or random.Random()
    return chooser.choice(tracks)


def choose_music_offset(track_path: Path, clip_duration_sec: float, rng: random.Random | None = None) -> float:
    """Choose a random start offset within the track when it is longer than the clip."""
    try:
        info = ffprobe_json(track_path)
        dur = float(info.get("format", {}).get("duration", 0.0))
    except Exception:
        return 0.0
    if dur <= clip_duration_sec + 2.0:
        return 0.0
    chooser = rng or random.Random()
    return round(chooser.uniform(0.0, max(0.0, dur - clip_duration_sec - 1.0)), 2)


def build_audio_filtergraph(
    duration_sec: float,
    has_source_audio: bool,
    music_input_index: int | None,
    music_cfg: MusicConfig | None = None,
    clip_fade_sec: float = 0.10,
) -> tuple[str, str | None]:
    """Build an FFmpeg audio filtergraph returning (filtergraph_segment, output_audio_label).

    Handles:
    - source audio only (gentle start/end fade)
    - source audio + background music with sidechain ducking
    - no source audio + optional background music
    - no audio at all
    """
    cfg = music_cfg or MusicConfig()
    fade_out_start = max(0.0, duration_sec - clip_fade_sec)
    music_fade_out_start = max(0.0, duration_sec - cfg.fade_sec)

    if has_source_audio and music_input_index is not None:
        gain_db = cfg.volume_db
        parts = [
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"afade=t=in:st=0:d={clip_fade_sec:.3f},afade=t=out:st={fade_out_start:.3f}:d={clip_fade_sec:.3f}[voice_raw]",
            f"[{music_input_index}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"volume={gain_db:.1f}dB,atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={cfg.fade_sec:.3f},afade=t=out:st={music_fade_out_start:.3f}:d={cfg.fade_sec:.3f}[bgm_raw]",
        ]
        if cfg.ducking_enabled:
            parts.append("[voice_raw]asplit=2[voice_sc][voice_mix]")
            parts.append(
                "[bgm_raw][voice_sc]sidechaincompress=threshold=0.03:ratio=6:attack=25:release=300:makeup=1[bgm_duck]"
            )
            parts.append("[voice_mix][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]")
        else:
            parts.append("[voice_raw][bgm_raw]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]")
        return ";".join(parts), "[aout]"

    if has_source_audio:
        fg = (
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"afade=t=in:st=0:d={clip_fade_sec:.3f},afade=t=out:st={fade_out_start:.3f}:d={clip_fade_sec:.3f}[aout]"
        )
        return fg, "[aout]"

    if music_input_index is not None:
        gain_db = cfg.volume_db
        fg = (
            f"[{music_input_index}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"volume={gain_db:.1f}dB,atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={cfg.fade_sec:.3f},afade=t=out:st={music_fade_out_start:.3f}:d={cfg.fade_sec:.3f}[aout]"
        )
        return fg, "[aout]"

    return "", None
