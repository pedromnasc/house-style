from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import anthropic
import openai

from config import ANTHROPIC_API_KEY, OPENAI_API_KEY, ModelSpec


@dataclass
class Generation:
    text: str
    truncated: bool
    stop_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    raw: dict[str, Any]


class ProviderError(RuntimeError):
    """Raised for deterministic provider-config failures (missing API key,
    unknown provider). NEVER retried — the next attempt would just fail
    the same way."""


# §5.2 forbids tools on every generation call. Anthropic Opus 4.7 returns
# 400 for any non-default temperature/top_p/top_k, so the primary arm omits
# them entirely rather than passing zero or a default.
def _generate_anthropic(model: ModelSpec, prompt: str, max_tokens: int) -> Generation:
    if ANTHROPIC_API_KEY is None:
        raise ProviderError("ANTHROPIC_API_KEY is not set in the environment")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=model.api_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )

    text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    text = "".join(text_parts)
    stop_reason = resp.stop_reason
    truncated = stop_reason == "max_tokens"

    return Generation(
        text=text,
        truncated=truncated,
        stop_reason=stop_reason,
        input_tokens=resp.usage.input_tokens if resp.usage else None,
        output_tokens=resp.usage.output_tokens if resp.usage else None,
        raw=resp.model_dump(),
    )


# §5.2 prefers the Responses API for OpenAI reasoning models. Default
# reasoning.effort and verbosity are unset (provider default).
def _generate_openai(model: ModelSpec, prompt: str, max_output_tokens: int) -> Generation:
    if OPENAI_API_KEY is None:
        raise ProviderError("OPENAI_API_KEY is not set in the environment")

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    resp = client.responses.create(
        model=model.api_id,
        input=prompt,
        max_output_tokens=max_output_tokens,
    )

    text = resp.output_text or ""
    status = resp.status
    incomplete = getattr(resp, "incomplete_details", None)
    incomplete_reason = getattr(incomplete, "reason", None) if incomplete else None
    truncated = status == "incomplete" and incomplete_reason == "max_output_tokens"

    usage = resp.usage
    return Generation(
        text=text,
        truncated=truncated,
        stop_reason=incomplete_reason or status,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        raw=resp.model_dump(),
    )


def _generate_dispatch(model: ModelSpec, prompt: str, max_tokens: int) -> Generation:
    if model.provider == "anthropic":
        return _generate_anthropic(model, prompt, max_tokens)
    if model.provider == "openai":
        return _generate_openai(model, prompt, max_tokens)
    raise ProviderError(f"unknown provider: {model.provider}")


_RETRY_CODES = {408, 409, 429, 500, 502, 503, 504}


def _is_retryable(exc: BaseException) -> bool:
    # Anthropic and OpenAI SDK exceptions both expose .status_code (and
    # sometimes .code) on HTTP errors. Treat known transient statuses as
    # retryable; everything else (400/401/403/404/422 etc.) is a
    # deterministic failure that won't change on retry.
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(code, int) and code in _RETRY_CODES:
        return True
    msg = str(exc).upper()
    return any(s in msg for s in ("RATE_LIMIT", "OVERLOADED", "UNAVAILABLE", "TIMEOUT", "DEADLINE", "RESOURCE_EXHAUSTED"))


MAX_RETRIES = 3
INITIAL_BACKOFF_S = 2.0


# Mirrors judge/clients.py: retry transient HTTP failures with exponential
# backoff. ProviderError is never retried (deterministic config failure).
def generate(model: ModelSpec, prompt: str, max_tokens: int) -> Generation:
    last_exc: BaseException | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return _generate_dispatch(model, prompt, max_tokens)
        except ProviderError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= MAX_RETRIES or not _is_retryable(exc):
                raise
            time.sleep(INITIAL_BACKOFF_S * (2 ** attempt))
    raise RuntimeError("unreachable") from last_exc
