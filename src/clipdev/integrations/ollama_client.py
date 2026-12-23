"""Ollama local LLM client (plus explicit opt-in OpenAI-compatible provider) and strict JSON validation."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

from clipdev.config import ClipDevConfig
from clipdev.exceptions import LLMValidationError, OllamaError
from clipdev.models import Decision, Mood

logger = logging.getLogger(__name__)

_ALLOWED_DECISIONS = {d.value for d in Decision}
_ALLOWED_MOODS = {m.value for m in Mood}
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class LLMStatus:
    executable_found: bool
    server_reachable: bool
    model_available: bool
    available_models: list[str]
    message: str


@dataclass(frozen=True)
class EvaluationDecision:
    decision: str  # "keep" or "skip"
    title: str
    mood: str  # "funny" | "hype" | "tense" | "chill"


def parse_and_validate_decision(raw_text: str) -> EvaluationDecision:
    """Strictly parse and validate the LLM's KEEP/SKIP JSON response.

    Raises LLMValidationError on malformed JSON, missing fields, or invalid enum values.
    """
    text = raw_text.strip()
    if not text:
        raise LLMValidationError("LLM returned an empty response.")

    candidate_json = text
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        candidate_json = fence_match.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate_json = text[start : end + 1]

    try:
        data = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        raise LLMValidationError(f"Malformed LLM JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise LLMValidationError("LLM JSON response must be an object.")

    for key in ("decision", "title", "mood"):
        if key not in data:
            raise LLMValidationError(f"LLM JSON missing required field '{key}'.")

    decision = str(data["decision"]).strip().lower()
    if decision not in _ALLOWED_DECISIONS:
        raise LLMValidationError(
            f"Invalid decision value {decision!r}; expected one of {sorted(_ALLOWED_DECISIONS)}."
        )

    mood = str(data["mood"]).strip().lower()
    if mood not in _ALLOWED_MOODS:
        raise LLMValidationError(f"Invalid mood value {mood!r}; expected one of {sorted(_ALLOWED_MOODS)}.")

    title = re.sub(r"\s+", " ", str(data["title"])).strip()
    if not title:
        raise LLMValidationError("LLM JSON 'title' field must be non-empty.")
    # Keep titles concise (~3-6 words, max 60 chars)
    words = title.split()
    if len(words) > 10:
        title = " ".join(words[:6])
    title = title[:60].strip(" -_.,;:")

    return EvaluationDecision(decision=decision, title=title, mood=mood)


def build_evaluation_prompt(
    transcript_excerpt: str,
    context_before: str,
    context_after: str,
    duration_sec: float,
    profile_label: str,
    source_title: str = "",
) -> str:
    return (
        "You are a selective short-form video editor. Evaluate the following candidate clip.\n"
        "Respond ONLY with a single JSON object matching this exact schema:\n"
        '{"decision": "keep" | "skip", "title": "Concise 3-6 Word Title", "mood": "funny" | "hype" | "tense" | "chill"}\n\n'
        "Criteria to KEEP:\n"
        "1. Strong opening or hook.\n"
        "2. Understandable on its own without the full stream.\n"
        "3. Meaningful payoff, reaction, insight, punchline, surprise, or compelling point.\n"
        "4. Coherent beginning and ending.\n\n"
        "Criteria to SKIP:\n"
        "- Requires excessive prior context, repetitive, incomplete, mostly dead air, lacks payoff, or unclear transcript.\n"
        "- Do not KEEP solely because of loudness or laughter.\n\n"
        f"Source: {source_title or 'Unknown'}\n"
        f"Content profile: {profile_label}\n"
        f"Duration: {duration_sec:.1f} seconds\n"
        f"Context before (~10s): {context_before or '(none)'}\n"
        f"Candidate transcript:\n{transcript_excerpt or '(no speech detected)'}\n"
        f"Context after (~10s): {context_after or '(none)'}\n\n"
        "Return ONLY valid JSON."
    )


class OllamaClient:
    """HTTP client for local Ollama (default) with optional opt-in OpenAI-compatible mode."""

    def __init__(self, cfg: ClipDevConfig | None = None) -> None:
        self.cfg = cfg or ClipDevConfig()
        self.base_url = self.cfg.ollama_base_url.rstrip("/")
        self.model = self.cfg.ollama_model
        self.timeout = self.cfg.ollama_timeout_sec

    def check_status(self, executable_found: bool) -> LLMStatus:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            msg = (
                "Ollama server is not reachable at "
                f"{self.base_url}. Start Ollama (`ollama serve`) or install it from https://ollama.com."
            )
            logger.debug("Ollama status check failed: %s", exc)
            return LLMStatus(
                executable_found=executable_found,
                server_reachable=False,
                model_available=False,
                available_models=[],
                message=msg,
            )

        models = [str(m.get("name", "")) for m in payload.get("models", []) if m.get("name")]
        target_base = self.model.split(":")[0]
        available = any(m == self.model or m.split(":")[0] == target_base for m in models)
        if available:
            msg = f"Ollama ready with model '{self.model}'."
        else:
            msg = (
                f"Ollama is running, but model '{self.model}' is missing. "
                f"Run `ollama pull {self.model}` to download it."
            )
        return LLMStatus(
            executable_found=executable_found,
            server_reachable=True,
            model_available=available,
            available_models=models,
            message=msg,
        )

    def generate_json(self, prompt: str) -> str:
        if self.cfg.llm_provider == "openai_compat":
            return self._generate_openai_compat(prompt)
        return self._generate_ollama(prompt)

    def _generate_ollama(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama request timed out after {self.timeout:.0f}s.") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama HTTP error: {exc}") from exc
        except Exception as exc:
            raise OllamaError(f"Failed to communicate with Ollama: {exc}") from exc

        text = data.get("response", "")
        if not isinstance(text, str):
            raise OllamaError("Unexpected response format from Ollama.")
        return text

    def _generate_openai_compat(self, prompt: str) -> str:
        if not self.cfg.remote_privacy_accepted:
            raise OllamaError(
                "Remote OpenAI-compatible provider is disabled until you explicitly accept that candidate "
                "transcripts leave the local machine."
            )
        base = self.cfg.openai_compat_base_url.rstrip("/")
        model = self.cfg.openai_compat_model
        if not base or not model:
            raise OllamaError("Remote OpenAI-compatible base URL and model must be configured.")
        api_key = os.environ.get(self.cfg.openai_compat_api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{base}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise OllamaError(f"Remote LLM request failed: {exc}") from exc

    def evaluate_candidate(
        self,
        transcript_excerpt: str,
        context_before: str,
        context_after: str,
        duration_sec: float,
        profile_label: str,
        source_title: str = "",
        max_retries: int = 2,
    ) -> EvaluationDecision:
        prompt = build_evaluation_prompt(
            transcript_excerpt=transcript_excerpt,
            context_before=context_before,
            context_after=context_after,
            duration_sec=duration_sec,
            profile_label=profile_label,
            source_title=source_title,
        )
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            raw = self.generate_json(prompt)
            try:
                return parse_and_validate_decision(raw)
            except LLMValidationError as exc:
                last_error = exc
                logger.warning("LLM validation failed (attempt %d/%d): %s", attempt + 1, max_retries + 1, exc)
                prompt = (
                    prompt
                    + f"\n\nYour previous reply was invalid ({exc}). Reply ONLY with valid JSON containing decision, title, and mood."
                )
        raise LLMValidationError(f"LLM failed validation after {max_retries + 1} attempts: {last_error}")
