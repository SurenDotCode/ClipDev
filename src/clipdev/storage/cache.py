"""Dependency-aware stage checkpoint validation and cache invalidation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from clipdev.models import Stage
from clipdev.storage.manifest import BatchManifest

# Downstream invalidation graph: changing a stage invalidates itself and all listed descendants.
STAGE_DEPENDENCIES: dict[Stage, tuple[Stage, ...]] = {
    Stage.DOWNLOAD: (),
    Stage.CONTENT_DETECTION: (Stage.DOWNLOAD,),
    Stage.TRANSCRIPTION: (Stage.DOWNLOAD,),
    Stage.CANDIDATE_DISCOVERY: (Stage.TRANSCRIPTION,),
    Stage.LLM_EVALUATION: (Stage.CANDIDATE_DISCOVERY,),
    Stage.BOUNDARY_REFINEMENT: (Stage.TRANSCRIPTION, Stage.LLM_EVALUATION),
    Stage.LAYOUT: (Stage.DOWNLOAD, Stage.CONTENT_DETECTION, Stage.BOUNDARY_REFINEMENT),
    Stage.CAPTIONS: (Stage.TRANSCRIPTION, Stage.BOUNDARY_REFINEMENT),
    Stage.MUSIC: (Stage.LLM_EVALUATION, Stage.BOUNDARY_REFINEMENT),
    Stage.RENDERING: (Stage.LAYOUT, Stage.CAPTIONS, Stage.MUSIC, Stage.BOUNDARY_REFINEMENT),
    Stage.VERIFICATION: (Stage.RENDERING,),
    Stage.SAVING: (Stage.VERIFICATION,),
}


def compute_config_hash(data: dict[str, Any]) -> str:
    """Compute a deterministic short SHA-256 digest for a stage configuration dictionary."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def downstream_stages(stage: Stage) -> set[Stage]:
    """Return all stages that transitively depend on `stage`."""
    result: set[Stage] = set()
    queue: list[Stage] = [stage]
    while queue:
        current = queue.pop(0)
        for candidate, deps in STAGE_DEPENDENCIES.items():
            if current in deps and candidate not in result:
                result.add(candidate)
                queue.append(candidate)
    return result


def invalidate_stage(manifest: BatchManifest, stage: Stage, reason: str = "") -> list[str]:
    """Invalidate `stage` and every stage that depends on it."""
    targets = {stage, *downstream_stages(stage)}
    invalidated: list[str] = []
    for st in targets:
        cp = manifest.checkpoints.get(st.value)
        if cp and cp.completed:
            cp.completed = False
            cp.error = reason or f"Invalidated due to change in {stage.value}"
            invalidated.append(st.value)
    return invalidated


def is_checkpoint_valid(
    manifest: BatchManifest,
    stage: Stage,
    expected_config_hash: str,
    require_artifact: bool = True,
) -> bool:
    """Check whether a saved stage checkpoint is still valid and reusable."""
    cp = manifest.checkpoints.get(stage.value)
    if cp is None or not cp.completed:
        return False
    if expected_config_hash and cp.config_hash != expected_config_hash:
        return False
    if require_artifact and cp.artifact_path:
        artifact = Path(cp.artifact_path)
        if not artifact.exists() or artifact.stat().st_size == 0:
            return False
    return True


def reconcile_config_hashes(manifest: BatchManifest, stage_hashes: dict[Stage, str]) -> list[str]:
    """Invalidate stages whose config hash changed along with their dependents."""
    invalidated: list[str] = []
    for st, new_hash in stage_hashes.items():
        cp = manifest.checkpoints.get(st.value)
        if cp and cp.completed and cp.config_hash and cp.config_hash != new_hash:
            invalidated.extend(invalidate_stage(manifest, st, reason=f"Configuration changed for {st.value}"))
    return sorted(set(invalidated))
