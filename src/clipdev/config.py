"""Application configuration and YAML content profile loader."""

from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from clipdev.models import ContentProfile
from clipdev.storage.paths import ClipDevPaths, get_paths

logger = logging.getLogger(__name__)

_PROFILES_DIR = Path(__file__).parent / "profiles"


@dataclass
class CaptionStyleConfig:
    font_name: str = "Arial"
    font_size: int = 62
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFD400"
    emphasis_color: str = "#00E676"
    outline_color: str = "#000000"
    outline_width: float = 4.0
    shadow_depth: float = 2.0
    margin_bottom_pct: float = 0.27
    max_words_per_line: int = 3


@dataclass
class MusicConfig:
    enabled: bool = True
    volume_db: float = -23.0
    fade_sec: float = 0.5
    ducking_enabled: bool = True


@dataclass
class VisionConfig:
    analysis_fps: float = 1.0
    analysis_width: int = 640
    detection_confidence: float = 0.6
    maximum_faces: int = 4
    tracker_max_age: int = 3
    smoothing_strength: float = 0.35
    scene_detector: str = "adaptive"


@dataclass
class ClipDevConfig:
    whisper_model: str = "base"
    whisper_compute_type: str = "int8"
    whisper_device: str = "cpu"
    whisper_chunk_sec: float = 600.0
    whisper_overlap_sec: float = 10.0
    whisper_cpu_threads: int = 4

    llm_provider: str = "ollama"  # "ollama" or opt-in "openai_compat"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_sec: float = 120.0
    ollama_keep_alive: str = "15m"
    openai_compat_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    openai_compat_model: str = "gemini-3.5-flash-lite"
    openai_compat_api_key_env: str = "GEMINI_API_KEY"
    remote_privacy_accepted: bool = False

    max_keep_per_batch: int = 100
    keep_all_valuable: bool = True
    enable_llm_evaluation: bool = False
    default_max_candidates: int = 14
    min_candidate_gap_sec: float = 120.0

    keep_temp_batch: bool = False
    render_skipped: bool = True
    transcript_first_llm: bool = True
    audio_first_youtube: bool = False
    yt_dlp_concurrent_fragments: int = 4
    video_encoder: str = "auto"  # "auto" (prefers h264_amf if available) | "h264_amf" | "libx264"
    video_crf: int = 23
    video_preset: str = "superfast"
    audio_bitrate: str = "192k"

    caption_style: CaptionStyleConfig = None  # type: ignore[assignment]
    music: MusicConfig = None  # type: ignore[assignment]
    vision: VisionConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.caption_style is None:
            self.caption_style = CaptionStyleConfig()
        elif isinstance(self.caption_style, dict):
            self.caption_style = CaptionStyleConfig(**self.caption_style)
        if self.music is None:
            self.music = MusicConfig()
        elif isinstance(self.music, dict):
            self.music = MusicConfig(**self.music)
        if self.vision is None:
            self.vision = VisionConfig()
        elif isinstance(self.vision, dict):
            self.vision = VisionConfig(**self.vision)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipDevConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def load_config(paths: ClipDevPaths | None = None) -> ClipDevConfig:
    p = paths or get_paths()
    if not p.config_file.exists():
        return ClipDevConfig()
    try:
        raw = yaml.safe_load(p.config_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return ClipDevConfig.from_dict(raw)
        raise ValueError("Configuration root must be a YAML mapping.")
    except Exception as exc:
        # Preserve corrupt config file as a timestamped backup rather than silently overwriting it
        backup = p.config_file.with_suffix(f".corrupt.{int(time.time())}.bak")
        try:
            backup.write_bytes(p.config_file.read_bytes())
            logger.warning("Corrupt config at %s backed up to %s: %s", p.config_file, backup, exc)
        except OSError:
            logger.warning("Corrupt config at %s could not be backed up: %s", p.config_file, exc)
    return ClipDevConfig()


def save_config(cfg: ClipDevConfig, paths: ClipDevPaths | None = None) -> Path:
    p = paths or get_paths()
    p.ensure_dirs()
    content = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".settings_", suffix=".tmp", dir=p.config)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, p.config_file)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return p.config_file


def load_profiles(profiles_dir: Path | None = None) -> dict[str, ContentProfile]:
    target = profiles_dir or _PROFILES_DIR
    profiles: dict[str, ContentProfile] = {}
    for yf in sorted(target.glob("*.yaml")):
        raw = yaml.safe_load(yf.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "name" not in raw:
            continue
        profiles[raw["name"]] = ContentProfile(
            name=str(raw["name"]),
            label=str(raw.get("label", raw["name"])),
            description=str(raw.get("description", "")),
            layout_mode=str(raw.get("layout_mode", "blur_background")),
            facecam_ratio=float(raw.get("facecam_ratio", 0.40)),
            min_duration_sec=float(raw.get("min_duration_sec", 15.0)),
            max_duration_sec=float(raw.get("max_duration_sec", 60.0)),
            padding_sec=float(raw.get("padding_sec", 0.30)),
            audio_fade_sec=float(raw.get("audio_fade_sec", 0.10)),
            speech_ratio_min=float(raw.get("speech_ratio_min", 0.0)),
            max_candidates=int(raw.get("max_candidates", 14)),
            min_candidate_gap_sec=float(raw.get("min_candidate_gap_sec", 120.0)),
            caption_max_words=int(raw.get("caption_max_words", 3)),
            caption_margin_pct=float(raw.get("caption_margin_pct", 0.27)),
        )
    return profiles


def get_profile(name: str) -> ContentProfile:
    profiles = load_profiles()
    if name in profiles:
        return profiles[name]
    return profiles.get("gameplay") or next(iter(profiles.values()))
