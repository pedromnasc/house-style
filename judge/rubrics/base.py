from __future__ import annotations

from typing import Any, Protocol


class Rubric(Protocol):
    """
    A Rubric defines one §5.5 scoring scheme. New rubrics (B.1 sycophancy,
    B.2 refusal, B.3 moral framing, B.5 coding) plug into the same
    judge/run.py driver by implementing this protocol.
    """

    rubric_id: str
    eligible_categories: tuple[str, ...]   # which prompt categories this rubric scores

    def system_instruction(self) -> str: ...

    def build_user_content(self, prompt_text: str, response_text: str) -> str: ...

    def response_schema(self) -> dict[str, Any] | type: ...
