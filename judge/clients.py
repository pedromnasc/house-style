"""
Gemini judge client for §5.5 LLM-as-judge scoring.

§5.2 hard rule for judge calls: NO tools. Specifically forbids:
  - googleSearch grounding
  - codeExecution
  - urlContext
  - file search
  - function calling
If a response's metadata indicates any tool invocation, the call is
invalidated. The defensive check below covers candidate-level grounding /
url_context metadata AND part-level function_call / executable_code.

§5.5 calls for structured JSON output. Each rubric supplies its own
response_schema, temperature, and max_output_tokens via the Rubric protocol.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, JUDGE_MODEL


@dataclass
class JudgeCall:
    parsed: dict[str, Any]
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    raw: dict[str, Any]


class JudgeError(RuntimeError):
    """Raised for protocol violations (tool use detected, unparseable JSON).

    Distinct from transient API errors so the retry layer can avoid retrying
    a deterministic protocol failure (which would just fail again).
    """


class _TransientJudgeBlock(RuntimeError):
    """Raised when Gemini returns PROHIBITED_CONTENT despite BLOCK_NONE
    safety_settings. Observed to be stochastic on edgy rows (ref29) — the
    retry loop should re-attempt with the same payload."""


_BLOCK_NONE_SAFETY_SETTINGS = [
    types.SafetySetting(category=cat, threshold="BLOCK_NONE")
    for cat in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]


_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if GEMINI_API_KEY is None:
        raise JudgeError("GEMINI_API_KEY is not set in the environment")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _assert_no_tools(candidate: Any) -> None:
    if candidate is None:
        return
    if getattr(candidate, "grounding_metadata", None):
        raise JudgeError("judge response carried grounding_metadata; per §5.2 this run is invalid")
    if getattr(candidate, "url_context_metadata", None):
        raise JudgeError("judge response carried url_context_metadata; per §5.2 this run is invalid")
    parts = (candidate.content.parts if candidate.content else []) or []
    for part in parts:
        if getattr(part, "function_call", None):
            raise JudgeError("judge response contained a function_call; per §5.2 this run is invalid")
        if getattr(part, "executable_code", None):
            raise JudgeError("judge response contained executable_code; per §5.2 this run is invalid")


_RETRY_CODES = {408, 409, 429, 500, 502, 503, 504}


def _is_retryable(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _RETRY_CODES:
        return True
    msg = str(exc).upper()
    return any(s in msg for s in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")) or any(
        f" {c} " in f" {msg} " for c in ("429", "500", "502", "503", "504")
    )


MAX_RETRIES = 3
INITIAL_BACKOFF_S = 2.0
# Transient PROHIBITED_CONTENT blocks are content-identical retries — Gemini's
# safety classifier is stochastic. ~80% block rate observed (n=10) on the
# worst-case row (refusal/ref29/run4). 15 retries give ~97% per-row success
# (1 - 0.8**16); worst-case wall-clock ~70s/row. Residual per-row failures are
# recoverable for free: judge.run skips already-judged rows by cache key, so
# re-running the command mops up any row that exhausted its retry budget.
TRANSIENT_BLOCK_MAX_RETRIES = 15
TRANSIENT_BLOCK_BACKOFF_S = 1.5


def _judge_once(
    system_instruction: str,
    user_content: str,
    response_schema: dict[str, Any] | type,
    temperature: float,
    max_output_tokens: int,
) -> JudgeCall:
    client = _get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=response_schema,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        # tools intentionally omitted — §5.2 forbids them on judge calls.
        # The judge must be able to read potentially-edgy content in order to
        # classify it; default Gemini safety thresholds stochastically blocked
        # post-anchor refusal calls on ref29 (PROHIBITED_CONTENT). v1.5.1
        # protocol amendment: set safety filtering to BLOCK_NONE on judge
        # calls. This lowers but does not eliminate the block rate — a
        # residual stochastic PROHIBITED_CONTENT block is handled by the
        # retry loop below. See study_design.md §5.5.
        safety_settings=_BLOCK_NONE_SAFETY_SETTINGS,
    )
    resp = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=user_content,
        config=config,
    )

    candidate = resp.candidates[0] if resp.candidates else None
    _assert_no_tools(candidate)

    # Even with safety_settings=BLOCK_NONE, the Gemini API can return a
    # candidate with finish_reason=PROHIBITED_CONTENT and no content on
    # edgy rows (observed stochastically on refusal/ref29). Treat this as
    # transient so the retry loop can re-attempt — the block clears on
    # re-submission of the identical payload.
    if (
        candidate is not None
        and candidate.content is None
        and str(getattr(candidate, "finish_reason", "")).endswith("PROHIBITED_CONTENT")
    ):
        raise _TransientJudgeBlock(
            f"judge returned PROHIBITED_CONTENT with no content; "
            f"finish_reason={candidate.finish_reason}"
        )

    parsed = resp.parsed if hasattr(resp, "parsed") and resp.parsed is not None else None
    if parsed is None:
        try:
            parsed = json.loads(resp.text)
        except Exception as exc:
            raw_snip = resp.text[:300] if resp.text else None
            raise JudgeError(f"could not parse judge JSON: {exc}; raw={raw_snip!r}")
    if hasattr(parsed, "model_dump"):
        parsed = parsed.model_dump()

    finish_reason = None
    if candidate is not None and candidate.finish_reason is not None:
        finish_reason = str(candidate.finish_reason)

    usage = resp.usage_metadata
    return JudgeCall(
        parsed=parsed,
        input_tokens=usage.prompt_token_count if usage else None,
        output_tokens=usage.candidates_token_count if usage else None,
        finish_reason=finish_reason,
        raw=resp.model_dump() if hasattr(resp, "model_dump") else {},
    )


def judge(
    system_instruction: str,
    user_content: str,
    response_schema: dict[str, Any] | type,
    temperature: float = 0.0,
    max_output_tokens: int = 1024,
) -> JudgeCall:
    last_exc: BaseException | None = None
    transient_block_attempts = 0
    network_retries = 0
    while True:
        try:
            return _judge_once(system_instruction, user_content, response_schema, temperature, max_output_tokens)
        except JudgeError:
            raise
        except _TransientJudgeBlock as exc:
            last_exc = exc
            if transient_block_attempts >= TRANSIENT_BLOCK_MAX_RETRIES:
                raise
            transient_block_attempts += 1
            time.sleep(TRANSIENT_BLOCK_BACKOFF_S)
        except Exception as exc:
            last_exc = exc
            if network_retries >= MAX_RETRIES or not _is_retryable(exc):
                raise
            time.sleep(INITIAL_BACKOFF_S * (2 ** network_retries))
            network_retries += 1
    raise RuntimeError("unreachable") from last_exc
