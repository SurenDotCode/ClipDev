"""Binary Ollama KEEP/SKIP candidate evaluation with strict max-8 KEEP enforcement."""

from __future__ import annotations

import logging
from typing import Any, Callable

from clipdev.exceptions import CancelledError
from clipdev.integrations.ollama_client import OllamaClient
from clipdev.models import CandidateClip, ContentProfile, Decision, MAX_KEEP_PER_BATCH
from clipdev.storage.paths import sanitize_slug

logger = logging.getLogger(__name__)


def enforce_keep_limit(candidates: list[CandidateClip], max_keep: int = MAX_KEEP_PER_BATCH) -> list[CandidateClip]:
    """Ensure at most `max_keep` candidates remain KEEP; excess move to SKIPPED and are retained."""
    keep_count = 0
    for cand in candidates:
        if cand.decision == Decision.KEEP.value:
            keep_count += 1
            if keep_count > max_keep:
                cand.decision = Decision.SKIP.value
                cand.capped_from_keep = True
    return candidates


def assign_unique_filenames(candidates: list[CandidateClip]) -> None:
    """Assign deterministic, sanitized, collision-free MP4 filenames to all candidates."""
    used: set[str] = set()
    for cand in candidates:
        stem = sanitize_slug(cand.title or cand.id, max_len=48, fallback=cand.id)
        name = f"{stem}.mp4"
        counter = 2
        while name in used:
            name = f"{stem}_{counter}.mp4"
            counter += 1
        used.add(name)
        cand.filename = name


def evaluate_candidates(
    candidates: list[CandidateClip],
    client: OllamaClient,
    profile: ContentProfile,
    source_title: str = "",
    max_keep: int = MAX_KEEP_PER_BATCH,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: Any | None = None,
) -> list[CandidateClip]:
    """Evaluate every candidate through Ollama and enforce the binary KEEP/SKIP cap."""
    total = len(candidates)
    for idx, cand in enumerate(candidates):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("LLM evaluation cancelled by user.")
        if progress_cb:
            progress_cb(idx, total, f"Evaluating {cand.id}")

        result = client.evaluate_candidate(
            transcript_excerpt=cand.transcript_excerpt,
            context_before=cand.context_before,
            context_after=cand.context_after,
            duration_sec=cand.duration_sec,
            profile_label=profile.label,
            source_title=source_title,
        )
        cand.decision = result.decision
        cand.title = result.title
        cand.mood = result.mood

        if progress_cb:
            progress_cb(idx + 1, total, f"{cand.id}: {cand.decision.upper()} — {cand.title}")

    enforce_keep_limit(candidates, max_keep=max_keep)
    assign_unique_filenames(candidates)
    return candidates
