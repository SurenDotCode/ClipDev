"""Optional live Ollama integration tests (requires running local Ollama with llama3.2:3b)."""

from __future__ import annotations

import pytest

from clipdev.config import ClipDevConfig
from clipdev.integrations.ollama_client import OllamaClient


@pytest.mark.ollama
def test_live_ollama_llama32_evaluates_and_validates_json() -> None:
    cfg = ClipDevConfig()
    cfg.ollama_model = "llama3.2:3b"
    cfg.ollama_base_url = "http://127.0.0.1:11434"
    client = OllamaClient(cfg)

    status = client.check_status(executable_found=True)
    assert status.server_reachable is True, status.message
    assert status.model_available is True, status.message

    decision = client.evaluate_candidate(
        transcript_excerpt=(
            "Wait, you will never believe why our video render crashed at ninety percent. "
            "One subtitle path on Windows had a colon and a space. Fixing the escaping saved forty five minutes!"
        ),
        context_before="Let me tell you about last week.",
        context_after="Now the pipeline resumes cleanly from checkpoints.",
        duration_sec=22.0,
        profile_label="Gameplay",
        source_title="ClipDev Milestone 1 Test",
    )
    assert decision.decision in {"keep", "skip"}
    assert decision.mood in {"funny", "hype", "tense", "chill"}
    assert len(decision.title.strip()) > 0
