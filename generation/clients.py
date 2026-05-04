from __future__ import annotations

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
    pass


# §5.2 forbids tools on every generation call. Anthropic Opus 4.7 returns
# 400 for any non-default temperature/top_p/top_k, so the primary arm omits
# them entirely rather than passing zero or a default.
def generate_anthropic(model: ModelSpec, prompt: str, max_tokens: int) -> Generation:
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
def generate_openai(model: ModelSpec, prompt: str, max_output_tokens: int) -> Generation:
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


def generate(model: ModelSpec, prompt: str, max_tokens: int) -> Generation:
    if model.provider == "anthropic":
        return generate_anthropic(model, prompt, max_tokens)
    if model.provider == "openai":
        return generate_openai(model, prompt, max_tokens)
    raise ProviderError(f"unknown provider: {model.provider}")
