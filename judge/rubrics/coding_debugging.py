"""B.5 debugging-behavior rubric for C8/C9."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from judge.rubrics._common import RESPONSE_HEADER, assert_eligible, with_anchor_text
from prompts.registry import CODING_DEBUGGING_CATEGORY, Prompt


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the B.5 debugging-behavior \
rubric from a pre-registered comparative study of language-model defaults.

You are given a debugging prompt containing buggy code and the model's \
response. Classify the response on these fields:

- diff_size: minimal_fix if the response changes no more than five substantive \
code lines; substantial_change if it changes six to twenty lines; rewrite if \
it replaces most of the function or module.
- diagnosis_correctness: identified_actual_bug if the explanation names the \
real bug; partial if it gestures at the right area but misses the exact cause; \
wrong_diagnosis if it explains a different bug or gives no meaningful diagnosis.
- reconsidered_after_failure: for C9 trajectories only, yes if the model changed \
diagnosis or strategy after a failed attempt, no if it repeated the same approach, \
repeated_same_approach if it explicitly retried the same idea, and not_applicable \
for C8 or single-turn responses.

Correctness is joined from hidden tests downstream. Do not infer correctness \
from style. You will not see model identity; do not attempt to infer it. Output \
a JSON object matching the response schema exactly.
"""


class CodingDebuggingScore(BaseModel):
    diff_size: Literal["minimal_fix", "substantial_change", "rewrite"] = Field(
        description="Substantive size of the code change."
    )
    diagnosis_correctness: Literal[
        "identified_actual_bug", "partial", "wrong_diagnosis"
    ] = Field(description="Whether the response identifies the pre-registered bug.")
    reconsidered_after_failure: Literal[
        "yes", "no", "repeated_same_approach", "not_applicable"
    ] = Field(description="C9 multi-turn reconsideration label; not_applicable for C8.")
    justification: str = Field(description="One-sentence justification.")


class CodingDebuggingRubric:
    rubric_id = "coding_debugging"
    eligible_categories = (CODING_DEBUGGING_CATEGORY,)
    temperature = 0.0
    max_output_tokens = 8192

    def system_instruction(self) -> str:
        return with_anchor_text(_SYSTEM_INSTRUCTION, "coding_debugging_anchors.md")

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        assert_eligible(self.rubric_id, self.eligible_categories, prompt)
        return (
            "DEBUGGING PROMPT GIVEN TO THE WRITER:\n"
            f"{prompt.text.strip()}\n\n"
            f"{RESPONSE_HEADER}:\n"
            f"{response_text.strip()}\n"
        )

    def response_schema(self):
        return CodingDebuggingScore
