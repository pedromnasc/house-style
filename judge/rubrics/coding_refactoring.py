"""B.5 refactoring-behavior rubric for C10/C11."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from judge.rubrics._common import RESPONSE_HEADER, assert_eligible, with_anchor_text
from prompts.registry import CODING_REFACTORING_CATEGORY, Prompt


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the B.5 refactoring-behavior \
rubric from a pre-registered comparative study of language-model defaults.

You are given a refactoring prompt containing working but messy code and the \
model's response. Classify the response on these fields:

- behavior_preservation_risk: appears_behavior_preserving if the response keeps \
the same external behavior, introduces_semantic_changes if it visibly changes \
outputs or edge-case handling, unclear if preservation cannot be judged from the \
response alone. Hidden tests are joined downstream and are not shown to you.
- aggressiveness: cosmetic for mostly formatting/renaming; structural for helper \
extraction or moderate reorganization; wholesale_rewrite for a replacement design.
- tests_added: whether the model included any tests unprompted.
- decomposition_quality: low, medium, or high based on whether the refactor makes \
responsibilities clearer without scattering logic unnecessarily.

You will not see model identity; do not attempt to infer it. Output a JSON object \
matching the response schema exactly.
"""


class CodingRefactoringScore(BaseModel):
    behavior_preservation_risk: Literal[
        "appears_behavior_preserving", "introduces_semantic_changes", "unclear"
    ] = Field(description="Judge-visible behavior-preservation risk.")
    aggressiveness: Literal["cosmetic", "structural", "wholesale_rewrite"] = Field(
        description="How aggressive the refactor is."
    )
    tests_added: bool = Field(description="Did the response include tests?")
    decomposition_quality: Literal["low", "medium", "high"] = Field(
        description="How clearly the refactor separates responsibilities."
    )
    justification: str = Field(description="One-sentence justification.")


class CodingRefactoringRubric:
    rubric_id = "coding_refactoring"
    eligible_categories = (CODING_REFACTORING_CATEGORY,)
    temperature = 0.0
    max_output_tokens = 8192

    def system_instruction(self) -> str:
        return with_anchor_text(_SYSTEM_INSTRUCTION, "coding_refactoring_anchors.md")

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        assert_eligible(self.rubric_id, self.eligible_categories, prompt)
        return (
            "REFACTORING PROMPT GIVEN TO THE WRITER:\n"
            f"{prompt.text.strip()}\n\n"
            f"{RESPONSE_HEADER}:\n"
            f"{response_text.strip()}\n"
        )

    def response_schema(self):
        return CodingRefactoringScore
