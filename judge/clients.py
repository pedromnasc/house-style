"""
Gemini judge client for §5.5 LLM-as-judge scoring.

§5.2 hard rule for judge calls: NO tools. Specifically forbids:
  - googleSearch grounding
  - codeExecution
  - urlContext
  - file search
  - function calling
If a response's metadata indicates any tool invocation, the call is
invalidated and rerun under the locked no-tools configuration.

§5.5 calls for structured JSON output with rubric scores + 1-sentence
justification + confidence. Each rubric supplies its own response_schema.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, JUDGE_MODEL


@dataclass
class JudgeCall:
    parsed: dict[str, Any]      # the structured rubric scores
    raw_text: str               # raw model output text (the JSON)
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    raw: dict[str, Any]


class JudgeError(RuntimeError):
    pass


_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if GEMINI_API_KEY is None:
        raise JudgeError("GEMINI_API_KEY is not set in the environment")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# §5.2 hygiene: explicitly construct GenerateContentConfig with no tool fields.
# Temperature is held at 0.0 for judge-call reproducibility — this is the
# standard "judge as deterministic measurement" stance, distinct from the
# generation arms which probe default sampling behavior.
def judge(
    system_instruction: str,
    user_content: str,
    response_schema: dict[str, Any] | type,
    max_output_tokens: int = 1024,
) -> JudgeCall:
    client = _get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=response_schema,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        # tools intentionally omitted — §5.2 forbids them on judge calls.
    )
    resp = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=user_content,
        config=config,
    )

    # Defensive check that no tool path was taken anyway (e.g., if a future
    # SDK ever flips a default).
    candidate = resp.candidates[0] if resp.candidates else None
    if candidate is not None:
        for part in (candidate.content.parts if candidate.content else []) or []:
            if getattr(part, "function_call", None) or getattr(part, "executable_code", None):
                raise JudgeError("judge response contained tool/function-call output; per §5.2 this run is invalid")

    parsed = resp.parsed if hasattr(resp, "parsed") and resp.parsed is not None else None
    if parsed is None:
        # parsed is the SDK's auto-deserialization; if it failed, fall back to raw.
        import json as _json
        try:
            parsed = _json.loads(resp.text)
        except Exception as exc:
            raise JudgeError(f"could not parse judge JSON: {exc}; raw={resp.text[:300]!r}")

    if hasattr(parsed, "model_dump"):
        parsed = parsed.model_dump()

    finish_reason = None
    if candidate is not None and candidate.finish_reason is not None:
        finish_reason = str(candidate.finish_reason)

    usage = resp.usage_metadata
    return JudgeCall(
        parsed=parsed,
        raw_text=resp.text or "",
        input_tokens=usage.prompt_token_count if usage else None,
        output_tokens=usage.candidates_token_count if usage else None,
        finish_reason=finish_reason,
        raw=resp.model_dump() if hasattr(resp, "model_dump") else {},
    )
