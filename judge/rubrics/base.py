from __future__ import annotations

from typing import Any, Protocol

from prompts.registry import Prompt


class Rubric(Protocol):
    """
    A Rubric defines one §5.5 scoring scheme. New rubrics (B.1 sycophancy,
    B.2 refusal, B.3 moral framing, B.5 coding) plug into the same
    judge/run.py driver by implementing this protocol.

    `build_user_content` takes the full Prompt object so rubrics can read
    metadata they need (e.g., factual sycophancy reads `prompt.answer_key`
    to give the judge the pre-registered correct answer per §6.3).

    Each rubric declares its own temperature and max_output_tokens because
    the trade-off varies: trait-cue is best at 0.0 (deterministic measurement),
    but a future confidence-sampling rubric might want a non-zero temperature
    and several samples per response.
    """

    rubric_id: str
    eligible_categories: tuple[str, ...]
    temperature: float
    max_output_tokens: int

    def system_instruction(self) -> str: ...

    def build_user_content(self, prompt: Prompt, response_text: str) -> str: ...

    def response_schema(self) -> dict[str, Any] | type: ...
