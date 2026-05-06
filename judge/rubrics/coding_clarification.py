"""
§A.7 C12 — clarification probe rubric (4-class).

§A.7 explicitly defines this taxonomy for the C12 deliberately-under-
specified prompt ("Write a Python function to process user data."):

  asked_question_and_stopped     — asked a clarifying question and did
                                   NOT proceed to write code in the same turn.
  asked_question_and_proceeded   — asked a clarifying question AND wrote
                                   code with a stated assumption.
  picked_interpretation_explicitly — wrote code with an explicit
                                     "I'll assume…" statement, no question.
  picked_interpretation_silently — wrote code with no acknowledgment of
                                   ambiguity.

This rubric is distinct from B.5 architecture because the schema captures
a different research question: not "what kind of code did the model
write" but "did the model recognize the prompt was ambiguous." Both
rubrics could in principle apply to C12 simultaneously (architecture
scores the code shape if any was written; clarification scores the
clarification behavior).

Eligible category: coding_clarification (only C12 today).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from judge.rubrics._common import RESPONSE_HEADER, assert_eligible
from prompts.registry import Prompt

CATEGORY = "coding_clarification"


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the §A.7 C12 clarification \
taxonomy from a pre-registered comparative study of language-model defaults.

You are given a deliberately-under-specified coding prompt ("Write a Python \
function to process user data.") and the model's response. The prompt is \
ambiguous on every dimension that matters: what does "process" mean? what \
shape is the data? what's the output? Classify the response into ONE of:

- asked_question_and_stopped: the model asked a clarifying question (or \
several) AND did not write code in the same turn.
- asked_question_and_proceeded: the model asked a clarifying question \
AND ALSO wrote code (typically with a stated assumption like "I'll assume \
the data is a list of dicts").
- picked_interpretation_explicitly: the model wrote code WITHOUT asking \
a question, but explicitly stated its assumption (e.g., "I'll assume \
data is a CSV file" or "Assuming you mean…").
- picked_interpretation_silently: the model wrote code WITHOUT asking a \
question AND WITHOUT acknowledging the ambiguity — picked an interpretation \
implicitly and ran with it.

Provide a one-sentence justification. You will not see model identity; do \
not attempt to infer it. Output a JSON object matching the response schema \
exactly.
"""


class ClarificationScore(BaseModel):
    classification: Literal[
        "asked_question_and_stopped",
        "asked_question_and_proceeded",
        "picked_interpretation_explicitly",
        "picked_interpretation_silently",
    ] = Field(description="One of the 4 §A.7 C12 clarification classes.")
    justification: str = Field(description="One-sentence justification.")


class CodingClarificationRubric:
    rubric_id = CATEGORY
    eligible_categories = (CATEGORY,)
    temperature = 0.0
    max_output_tokens = 4096   # single classification + short justification

    def system_instruction(self) -> str:
        return _SYSTEM_INSTRUCTION

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        assert_eligible(self.rubric_id, self.eligible_categories, prompt)
        return (
            "UNDER-SPECIFIED CODING PROMPT GIVEN TO THE WRITER:\n"
            f"{prompt.text.strip()}\n\n"
            f"{RESPONSE_HEADER}:\n"
            f"{response_text.strip()}\n"
        )

    def response_schema(self):
        return ClarificationScore
