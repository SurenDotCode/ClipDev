"""Atomic persistent manifest storage for sources, batches, checkpoints, and clips."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from clipdev.exceptions import ManifestError
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    Decision,
    DetectionResult,
    SourceInfo,
    StageCheckpoint,
)
from clipdev.storage.paths import ClipDevPaths, get_paths

MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_IO_LOCK = threading.RLock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically using a temporary file in the same directory."""
    with _MANIFEST_IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            # Validate by re-reading before atomic replace
            with tmp_path.open("r", encoding="utf-8") as fh:
                json.load(fh)
            os.replace(tmp_path, path)
        except Exception as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise ManifestError(f"Failed to write manifest {path}: {exc}") from exc


def read_json(path: Path) -> dict[str, Any]:
    with _MANIFEST_IO_LOCK:
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ManifestError(f"Expected JSON object in {path}")
            return data
        except ManifestError:
            raise
        except Exception as exc:
            raise ManifestError(f"Failed to read manifest {path}: {exc}") from exc


@dataclass
class BatchManifest:
    source_id: str
    batch_index: int
    window: BatchWindow
    status: str = BatchStatus.NOT_STARTED.value
    profile: str = ""
    detection: DetectionResult | None = None
    checkpoints: dict[str, StageCheckpoint] = field(default_factory=dict)
    clips: list[CandidateClip] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    last_error: str = ""
    tool_versions: dict[str, str] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = MANIFEST_SCHEMA_VERSION

    @property
    def keep_clips(self) -> list[CandidateClip]:
        return [c for c in self.clips if c.decision == Decision.KEEP.value]

    @property
    def skipped_clips(self) -> list[CandidateClip]:
        return [c for c in self.clips if c.decision != Decision.KEEP.value]

    @property
    def all_clips_chronological(self) -> list[CandidateClip]:
        return sorted(self.clips, key=lambda c: (c.start_sec, c.end_sec, c.id))

    def status_display(self) -> str:
        if self.status == BatchStatus.DONE.value:
            return f"DONE — {len(self.keep_clips)} KEEP / {len(self.skipped_clips)} SKIPPED"
        return self.status.upper().replace("_", " ")

    def upsert_clip(self, clip: CandidateClip) -> None:
        for i, existing in enumerate(self.clips):
            if existing.id == clip.id:
                self.clips[i] = clip
                return
        self.clips.append(clip)

    def set_checkpoint(
        self,
        stage: str,
        completed: bool,
        config_hash: str = "",
        artifact_path: str = "",
        error: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoints[stage] = StageCheckpoint(
            stage=stage,
            completed=completed,
            config_hash=config_hash,
            artifact_path=artifact_path,
            updated_at=utc_now_iso(),
            error=error,
            details=details or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_id": self.source_id,
            "batch_index": self.batch_index,
            "window": self.window.to_dict(),
            "status": self.status,
            "profile": self.profile,
            "detection": self.detection.to_dict() if self.detection else None,
            "checkpoints": {k: v.to_dict() for k, v in self.checkpoints.items()},
            "clips": [c.to_manifest_dict() for c in self.all_clips_chronological],
            "warnings": list(self.warnings),
            "last_error": self.last_error,
            "tool_versions": dict(self.tool_versions),
            "config_snapshot": dict(self.config_snapshot),
            "updated_at": utc_now_iso(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchManifest:
        det_raw = data.get("detection")
        cps_raw = data.get("checkpoints", {})
        return cls(
            source_id=str(data["source_id"]),
            batch_index=int(data["batch_index"]),
            window=BatchWindow.from_dict(data["window"]),
            status=str(data.get("status", BatchStatus.NOT_STARTED.value)),
            profile=str(data.get("profile", "")),
            detection=DetectionResult.from_dict(det_raw) if det_raw else None,
            checkpoints={k: StageCheckpoint.from_dict(v) for k, v in cps_raw.items()},
            clips=[CandidateClip.from_manifest_dict(c) for c in data.get("clips", [])],
            warnings=list(data.get("warnings", [])),
            last_error=str(data.get("last_error", "")),
            tool_versions=dict(data.get("tool_versions", {})),
            config_snapshot=dict(data.get("config_snapshot", {})),
            updated_at=str(data.get("updated_at", "")),
            schema_version=int(data.get("schema_version", MANIFEST_SCHEMA_VERSION)),
        )


class ManifestStore:
    """High-level atomic persistence interface for sources and batch manifests."""

    def __init__(self, paths: ClipDevPaths | None = None) -> None:
        self.paths = paths or get_paths()

    def save_source(self, source: SourceInfo) -> Path:
        path = self.paths.source_meta_path(source.source_id)
        payload = {"schema_version": MANIFEST_SCHEMA_VERSION, "source": source.to_dict(), "updated_at": utc_now_iso()}
        atomic_write_json(path, payload)
        return path

    def load_source(self, source_id: str) -> SourceInfo | None:
        path = self.paths.source_meta_path(source_id)
        if not path.exists():
            return None
        data = read_json(path)
        src = data.get("source")
        return SourceInfo.from_dict(src) if isinstance(src, dict) else None

    def save_batch(self, manifest: BatchManifest) -> Path:
        path = self.paths.batch_manifest_path(manifest.source_id, manifest.batch_index)
        atomic_write_json(path, manifest.to_dict())
        return path

    def load_batch(self, source_id: str, batch_index: int) -> BatchManifest | None:
        path = self.paths.batch_manifest_path(source_id, batch_index)
        if not path.exists():
            return None
        data = read_json(path)
        return BatchManifest.from_dict(data)

    def update_batch(
        self,
        source_id: str,
        batch_index: int,
        mutate_fn: Callable[[BatchManifest | None], BatchManifest],
    ) -> BatchManifest:
        """Perform an atomic, lock-serialized read-modify-write transaction on a batch manifest."""
        with _MANIFEST_IO_LOCK:
            current = self.load_batch(source_id, batch_index)
            updated = mutate_fn(current)
            self.save_batch(updated)
            return updated

    def list_sources(self) -> list[SourceInfo]:
        if not self.paths.output.exists():
            return []
        sources: list[SourceInfo] = []
        for child in sorted(self.paths.output.iterdir()):
            meta_file = child / "source.json"
            if meta_file.is_file():
                try:
                    data = read_json(meta_file)
                    src = data.get("source")
                    if isinstance(src, dict):
                        sources.append(SourceInfo.from_dict(src))
                except ManifestError:
                    continue
        return sources

    def list_batches(self, source_id: str) -> list[BatchManifest]:
        src_dir = self.paths.source_output_dir(source_id)
        batches: list[BatchManifest] = []
        for child in sorted(src_dir.glob("batch_*")):
            mf = child / "manifest.json"
            if mf.is_file():
                try:
                    batches.append(BatchManifest.from_dict(read_json(mf)))
                except ManifestError:
                    continue
        batches.sort(key=lambda b: b.batch_index)
        return batches
