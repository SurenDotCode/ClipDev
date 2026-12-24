"""Canonical data models shared across the ClipDev pipeline, storage, and TUI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class BatchStatus(str, Enum):
    NOT_STARTED = "not_started"
    PROCESSING = "processing"
    PAUSED = "paused"
    FAILED = "failed"
    DONE = "done"


class Decision(str, Enum):
    KEEP = "keep"
    SKIP = "skip"


class Mood(str, Enum):
    FUNNY = "funny"
    HYPE = "hype"
    TENSE = "tense"
    CHILL = "chill"


class Stage(str, Enum):
    METADATA = "metadata"
    DOWNLOAD = "download"
    CONTENT_DETECTION = "content_detection"
    TRANSCRIPTION = "transcription"
    CANDIDATE_DISCOVERY = "candidate_discovery"
    LLM_EVALUATION = "llm_evaluation"
    BOUNDARY_REFINEMENT = "boundary_refinement"
    LAYOUT = "layout"
    CAPTIONS = "captions"
    MUSIC = "music"
    RENDERING = "rendering"
    VERIFICATION = "verification"
    SAVING = "saving"


PIPELINE_STAGES: tuple[Stage, ...] = (
    Stage.DOWNLOAD,
    Stage.CONTENT_DETECTION,
    Stage.TRANSCRIPTION,
    Stage.CANDIDATE_DISCOVERY,
    Stage.LLM_EVALUATION,
    Stage.BOUNDARY_REFINEMENT,
    Stage.LAYOUT,
    Stage.CAPTIONS,
    Stage.MUSIC,
    Stage.RENDERING,
    Stage.VERIFICATION,
    Stage.SAVING,
)

MAX_KEEP_PER_BATCH = 8
BATCH_DURATION_SEC = 1200.0  # 20 minutes per batch
BATCH_OVERLAP_SEC = 120.0
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920


@dataclass
class SourceInfo:
    source_id: str
    source_type: str  # "url" or "local"
    source_locator: str  # original URL or absolute local path
    title: str
    duration_sec: float
    width: int = 0
    height: int = 0
    fps: float = 30.0
    has_audio: bool = True
    audio_sample_rate: int = 48000
    audio_channels: int = 2
    category: str = ""
    is_live: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceInfo:
        return cls(
            source_id=str(data["source_id"]),
            source_type=str(data["source_type"]),
            source_locator=str(data["source_locator"]),
            title=str(data.get("title", "Untitled")),
            duration_sec=float(data.get("duration_sec", 0.0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            fps=float(data.get("fps", 30.0)),
            has_audio=bool(data.get("has_audio", True)),
            audio_sample_rate=int(data.get("audio_sample_rate", 48000)),
            audio_channels=int(data.get("audio_channels", 2)),
            category=str(data.get("category", "")),
            is_live=bool(data.get("is_live", False)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class BatchWindow:
    batch_index: int  # 1-indexed
    own_start_sec: float
    own_end_sec: float
    download_start_sec: float
    download_end_sec: float

    @property
    def label(self) -> str:
        return f"Batch {self.batch_index}"

    def contains_midpoint(self, start_sec: float, end_sec: float) -> bool:
        mid = (start_sec + end_sec) / 2.0
        # Final batch includes exact end_sec
        return self.own_start_sec <= mid < self.own_end_sec or (
            mid == self.own_end_sec and self.own_end_sec == self.download_end_sec
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchWindow:
        return cls(
            batch_index=int(data["batch_index"]),
            own_start_sec=float(data["own_start_sec"]),
            own_end_sec=float(data["own_end_sec"]),
            download_start_sec=float(data["download_start_sec"]),
            download_end_sec=float(data["download_end_sec"]),
        )


@dataclass
class WordTiming:
    word: str
    start: float  # original source timeline seconds
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WordTiming:
        return cls(
            word=str(data["word"]),
            start=float(data["start"]),
            end=float(data["end"]),
            probability=float(data.get("probability", 1.0)),
        )


@dataclass
class TranscriptSegment:
    start: float  # original source timeline seconds
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data.get("text", "")),
            words=[WordTiming.from_dict(w) for w in data.get("words", [])],
        )


@dataclass
class TranscriptResult:
    language: str
    segments: list[TranscriptSegment]
    speech_ratio: float = 0.0
    model_name: str = ""

    def all_words(self) -> list[WordTiming]:
        words: list[WordTiming] = []
        for seg in self.segments:
            words.extend(seg.words)
        return words

    def text_in_range(self, start_sec: float, end_sec: float) -> str:
        parts: list[str] = []
        for seg in self.segments:
            if seg.end >= start_sec and seg.start <= end_sec:
                parts.append(seg.text.strip())
        return " ".join(p for p in parts if p)

    def words_in_range(self, start_sec: float, end_sec: float) -> list[WordTiming]:
        result: list[WordTiming] = []
        for seg in self.segments:
            for w in seg.words:
                if w.end > start_sec and w.start < end_sec:
                    result.append(w)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "speech_ratio": round(self.speech_ratio, 4),
            "model_name": self.model_name,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptResult:
        return cls(
            language=str(data.get("language", "unknown")),
            speech_ratio=float(data.get("speech_ratio", 0.0)),
            model_name=str(data.get("model_name", "")),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
        )


@dataclass
class DetectionResult:
    profile: str
    confidence: float  # internal only, never displayed as a clip score
    reason: str
    webcam_box: tuple[int, int, int, int] | None = None  # x, y, w, h
    primary_face_box: tuple[int, int, int, int] | None = None
    speech_ratio: float = 0.0
    motion_score: float = 0.0
    needs_confirmation: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.webcam_box is not None:
            d["webcam_box"] = list(self.webcam_box)
        if self.primary_face_box is not None:
            d["primary_face_box"] = list(self.primary_face_box)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectionResult:
        wb = data.get("webcam_box")
        fb = data.get("primary_face_box")
        return cls(
            profile=str(data["profile"]),
            confidence=float(data.get("confidence", 0.0)),
            reason=str(data.get("reason", "")),
            webcam_box=tuple(int(v) for v in wb) if wb else None,
            primary_face_box=tuple(int(v) for v in fb) if fb else None,
            speech_ratio=float(data.get("speech_ratio", 0.0)),
            motion_score=float(data.get("motion_score", 0.0)),
            needs_confirmation=bool(data.get("needs_confirmation", False)),
        )


@dataclass
class CandidateClip:
    id: str
    batch_index: int
    start_sec: float  # original source timeline
    end_sec: float
    title: str = ""
    decision: str = ""  # "keep" | "skip" | ""
    mood: str = "chill"  # "funny" | "hype" | "tense" | "chill"
    signals: list[str] = field(default_factory=list)
    transcript_excerpt: str = ""
    context_before: str = ""
    context_after: str = ""
    layout_mode: str = ""
    face_box: tuple[int, int, int, int] | None = None
    webcam_box: tuple[int, int, int, int] | None = None
    caption_path: str = ""
    music_path: str = ""
    filename: str = ""
    output_path: str = ""
    verified: bool = False
    render_status: str = "pending"  # pending | rendered | verified | failed
    error: str = ""
    capped_from_keep: bool = False

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_manifest_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "batch_index": self.batch_index,
            "filename": self.filename,
            "decision": self.decision or Decision.SKIP.value,
            "title": self.title or self.id,
            "mood": self.mood or Mood.CHILL.value,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "signals": list(self.signals),
            "transcript_excerpt": self.transcript_excerpt,
            "layout_mode": self.layout_mode,
            "face_box": list(self.face_box) if self.face_box else None,
            "webcam_box": list(self.webcam_box) if self.webcam_box else None,
            "caption_path": self.caption_path,
            "music_path": self.music_path,
            "output_path": self.output_path,
            "verified": self.verified,
            "render_status": self.render_status,
            "error": self.error,
            "capped_from_keep": self.capped_from_keep,
        }
        return d

    @classmethod
    def from_manifest_dict(cls, data: dict[str, Any]) -> CandidateClip:
        fb = data.get("face_box")
        wb = data.get("webcam_box")
        return cls(
            id=str(data["id"]),
            batch_index=int(data.get("batch_index", 1)),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            title=str(data.get("title", "")),
            decision=str(data.get("decision", "")),
            mood=str(data.get("mood", Mood.CHILL.value)),
            signals=list(data.get("signals", [])),
            transcript_excerpt=str(data.get("transcript_excerpt", "")),
            layout_mode=str(data.get("layout_mode", "")),
            face_box=tuple(int(v) for v in fb) if fb else None,
            webcam_box=tuple(int(v) for v in wb) if wb else None,
            caption_path=str(data.get("caption_path", "")),
            music_path=str(data.get("music_path", "")),
            filename=str(data.get("filename", "")),
            output_path=str(data.get("output_path", "")),
            verified=bool(data.get("verified", False)),
            render_status=str(data.get("render_status", "pending")),
            error=str(data.get("error", "")),
            capped_from_keep=bool(data.get("capped_from_keep", False)),
        )


@dataclass
class StageCheckpoint:
    stage: str
    completed: bool = False
    config_hash: str = ""
    artifact_path: str = ""
    updated_at: str = ""
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageCheckpoint:
        return cls(
            stage=str(data["stage"]),
            completed=bool(data.get("completed", False)),
            config_hash=str(data.get("config_hash", "")),
            artifact_path=str(data.get("artifact_path", "")),
            updated_at=str(data.get("updated_at", "")),
            error=str(data.get("error", "")),
            details=dict(data.get("details", {})),
        )


@dataclass
class ProgressEvent:
    stage: Stage
    message: str
    completed: int = 0
    total: int = 0
    current_item: str = ""
    warning: str = ""
    eta_sec: float | None = None

    @property
    def fraction(self) -> float | None:
        if self.total > 0:
            return max(0.0, min(1.0, self.completed / self.total))
        return None


@dataclass
class ContentProfile:
    name: str
    label: str
    description: str
    layout_mode: str  # face_crop | facecam_stack | blur_background
    facecam_ratio: float = 0.40
    min_duration_sec: float = 15.0
    max_duration_sec: float = 60.0
    padding_sec: float = 0.30
    audio_fade_sec: float = 0.10
    speech_ratio_min: float = 0.0
    max_candidates: int = 14
    min_candidate_gap_sec: float = 120.0
    caption_max_words: int = 3
    caption_margin_pct: float = 0.27
