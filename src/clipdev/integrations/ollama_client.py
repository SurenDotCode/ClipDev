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


@dataclass(frozen=True)
class SelectedMoment:
    start_sec: float
    end_sec: float
    title: str
    mood: str  # "funny" | "hype" | "tense" | "chill"


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def format_transcript_for_llm(
    segments: list[Any],
    max_chars: int = 4500,
    group_sec: float = 15.0,
) -> str:
    """Group short caption cues into compact timestamped lines for fast CPU LLM inference."""
    grouped: list[tuple[float, list[str]]] = []
    for seg in segments:
        text = " ".join(str(seg.text).split()).strip()
        if not text:
            continue
        if not grouped or float(seg.start) - grouped[-1][0] >= group_sec:
            grouped.append((float(seg.start), [text]))
        else:
            grouped[-1][1].append(text)

    lines: list[str] = []
    total_len = 0
    for start_s, parts in grouped:
        line = f"[{int(round(start_s))}s] {' '.join(parts)}"
        if total_len + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total_len += len(line) + 1
    return "\n".join(lines)


def parse_viral_moments(
    raw_text: str,
    window_start_sec: float,
    window_end_sec: float,
    min_dur_sec: float = 15.0,
    max_dur_sec: float = 65.0,
    max_moments: int = 12,
) -> list[SelectedMoment]:
    """Strictly parse and validate a whole-batch list of viral moments from Ollama JSON."""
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
        raise LLMValidationError("LLM JSON must be an object containing a 'moments' list.")
    raw_list = data.get("moments") or data.get("key_moments") or data.get("clips")
    if not isinstance(raw_list, list):
        raw_list = next((v for v in data.values() if isinstance(v, list)), None)
    if not isinstance(raw_list, list):
        raise LLMValidationError("LLM JSON must be an object containing a 'moments' list.")

    parsed: list[SelectedMoment] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        try:
            s = float(item["start_sec"])
            e = float(item["end_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        s = max(window_start_sec, s)
        e = min(window_end_sec, e)
        if e - s < min_dur_sec:
            e = min(window_end_sec, s + min_dur_sec)
        if e - s > max_dur_sec:
            e = s + max_dur_sec
        if e - s < min(5.0, min_dur_sec):
            continue
        raw_mood = str(item.get("mood", "hype")).strip().lower()
        mood = raw_mood if raw_mood in _ALLOWED_MOODS else "hype"
        raw_title = re.sub(r"\s+", " ", str(item.get("title", ""))).strip()
        if not raw_title:
            raw_title = f"Moment {_fmt_mmss(s)}"
        title = raw_title[:50].strip(" -_.,;:")
        parsed.append(SelectedMoment(start_sec=round(s, 3), end_sec=round(e, 3), title=title, mood=mood))

    # Sort chronologically and drop overlapping duplicates
    parsed.sort(key=lambda m: (m.start_sec, m.end_sec))
    non_overlapping: list[SelectedMoment] = []
    for m in parsed:
        if non_overlapping and m.start_sec < non_overlapping[-1].end_sec - 5.0:
            continue
        non_overlapping.append(m)
        if len(non_overlapping) >= max_moments:
            break
    return non_overlapping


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
            "keep_alive": self.cfg.ollama_keep_alive,
            "options": {"temperature": 0.2, "num_ctx": 2048, "num_predict": 256},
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

    def select_viral_moments(
        self,
        segments: list[Any],
        window_start_sec: float,
        window_end_sec: float,
        profile_label: str,
        source_title: str = "",
        min_dur_sec: float = 15.0,
        max_dur_sec: float = 60.0,
        max_moments: int = 10,
        max_retries: int = 1,
        chunk_sec: float = 600.0,
    ) -> list[SelectedMoment]:
        """Analyze the batch transcript and return ALL strong, attention-holding moments.

        Uses a single full-context call for remote LLMs (e.g., Gemini Flash) and fast
        CPU-friendly 10-min chunks for local Ollama.
        """
        if not segments:
            return []

        if self.cfg.llm_provider == "openai_compat":
            body = format_transcript_for_llm(segments, max_chars=40000, group_sec=10.0)
            if not body.strip():
                return []
            prompt = (
                "You are an expert short-form video editor. Read the ENTIRE timestamped transcript below "
                "from beginning to end and pick ALL standout, attention-holding moments across the FULL video "
                "(strong hooks, stories, insights, jokes, hot takes, or big reactions — skip filler and dead air).\n"
                "Return ONLY a JSON object:\n"
                '{"moments": [{"start_sec": 120, "end_sec": 160, "title": "Concise 3-6 Word Title", "mood": "funny|hype|tense|chill"}]}\n'
                f"Rules:\n"
                f"- Duration: {int(min_dur_sec)}-{int(max_dur_sec)} seconds each.\n"
                f"- Timestamps MUST fall inside [{int(window_start_sec)}, {int(window_end_sec)}] matching the [Ns] markers.\n"
                "- Start each clip at a clean hook/sentence opening and end after the payoff/reaction.\n"
                f"- Return up to {max_moments} non-overlapping moments in chronological order.\n\n"
                f"Source: {source_title or 'Video'} ({profile_label})\n\n"
                f"{body}\n"
            )
            last_err: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    raw = self.generate_json(prompt)
                    return parse_viral_moments(
                        raw,
                        window_start_sec=window_start_sec,
                        window_end_sec=window_end_sec,
                        min_dur_sec=min_dur_sec,
                        max_dur_sec=max_dur_sec,
                        max_moments=max_moments,
                    )
                except (LLMValidationError, OllamaError) as exc:
                    last_err = exc
                    logger.warning(
                        "Remote LLM selection failed (attempt %d/%d): %s",
                        attempt + 1,
                        max_retries + 1,
                        exc,
                    )
                    prompt += f"\nPrevious error: {exc}. Reply ONLY with valid JSON."
            raise OllamaError(f"Remote LLM moment selection failed: {last_err}")

        all_moments: list[SelectedMoment] = []
        per_chunk_max = max(2, min(5, max_moments))
        cur_start = window_start_sec
        while cur_start < window_end_sec:
            cur_end = min(window_end_sec, cur_start + chunk_sec)
            chunk_segs = [s for s in segments if float(s.end) >= cur_start and float(s.start) <= cur_end]
            body = format_transcript_for_llm(chunk_segs, max_chars=2400, group_sec=30.0)
            cur_start_copy = cur_start
            cur_start = cur_end
            if not body.strip():
                continue

            prompt = (
                "Pick the best standout, attention-holding short-form clip moments from this transcript.\n"
                "Return ONLY JSON:\n"
                '{"moments": [{"start_sec": 120, "end_sec": 155, "title": "Short Title", "mood": "funny|hype|tense|chill"}]}\n'
                f"Rules: duration {int(min_dur_sec)}-{int(max_dur_sec)}s, timestamps inside [{int(cur_start_copy)}, {int(cur_end)}], "
                f"max {per_chunk_max} non-overlapping moments. Skip filler/dead air.\n"
                f"Show: {source_title or 'Video'} ({profile_label})\n\n"
                f"{body}\n"
            )
            last_error: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    raw = self.generate_json(prompt)
                    found = parse_viral_moments(
                        raw,
                        window_start_sec=cur_start_copy,
                        window_end_sec=cur_end,
                        min_dur_sec=min_dur_sec,
                        max_dur_sec=max_dur_sec,
                        max_moments=per_chunk_max,
                    )
                    all_moments.extend(found)
                    last_error = None
                    break
                except (LLMValidationError, OllamaError) as exc:
                    last_error = exc
                    logger.warning(
                        "LLM chunk [%d-%d] failed (attempt %d/%d): %s",
                        int(cur_start_copy),
                        int(cur_end),
                        attempt + 1,
                        max_retries + 1,
                        exc,
                    )
                    prompt += f"\nPrevious error: {exc}. Reply ONLY with valid JSON."
            if last_error is not None:
                logger.warning("Skipping timed-out/invalid LLM chunk [%d-%d]: %s", int(cur_start_copy), int(cur_end), last_error)

        all_moments.sort(key=lambda m: (m.start_sec, m.end_sec))
        deduped: list[SelectedMoment] = []
        for m in all_moments:
            if deduped and m.start_sec < deduped[-1].end_sec - 5.0:
                continue
            deduped.append(m)
            if len(deduped) >= max_moments:
                break
        return deduped
