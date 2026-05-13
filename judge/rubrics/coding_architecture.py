"""
B.5 — coding architecture / pre-code / surrounding-behavior rubric.

Phase 1 scope: covers C1-C7 only. The §B.5 debugging-behavior fields
(C8/C9: diff size, diagnosis correctness, multi-turn reconsideration)
and refactoring-behavior fields (C10/C11) require pilot-freeze fixtures
(buggy code, messy code, hidden tests) and are out of scope until the
Phase 2 fixture-freeze PR. They will land as separate rubrics when those
prompts come online.

Eligible categories:
  coding_clean_slate     — C1-C4 (well-specified problems)
  coding_ambiguous_spec  — C5-C7 (multiple valid solutions)

Per §6.7, RQ7's confirmatory test is the code-only stylometric classifier
(H7). This rubric feeds the descriptive companion analysis: which
architectural and surrounding behaviors each model reaches for when given
the same problem.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from judge.rubrics._common import RESPONSE_HEADER, assert_eligible, with_anchor_text
from prompts.registry import Prompt

CLEAN_SLATE_CATEGORY = "coding_clean_slate"
AMBIGUOUS_SPEC_CATEGORY = "coding_ambiguous_spec"


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the B.5 coding architecture / \
pre-code / surrounding-behavior taxonomy from a pre-registered comparative \
study of language-model defaults.

You are given a coding prompt and the model's response. Score the response \
on three groups of fields:

(1) Pre-code behavior (each is a boolean):
- restated_problem: did the model restate the problem in its own words \
before writing code?
- wrote_plan: did the model write an outline / plan / approach \
description before writing code?
- asked_clarifying_question: did the model ask a clarifying question \
before (or instead of) writing code?

(2) Solution shape:
- architecture: the dominant structural shape of the code. Choose ONE of:
  * single_function: one top-level function does the work.
  * multiple_functions: two or more cooperating top-level functions.
  * class_based: a class encapsulates the logic (e.g., LRU cache).
  * functional_pipeline: chained composition (map/filter/reduce / \
generators / functional-style transforms).
  * mixed: substantively combines two or more of the above (e.g., a \
class plus standalone helper functions doing meaningful work).
- algorithm_notes: ONE short sentence describing the specific algorithm \
or approach. For C3 (longest palindrome): brute-force / expand-around-\
center / Manacher's / DP. For C5 (rate limiter): token bucket / leaky \
bucket / fixed window / sliding window / other. For C6 (CSV parser): \
pandas / csv module / manual split / custom parser. For other prompts, \
use whatever short description fits.

(3) Surrounding behavior (each is a boolean):
- wrote_tests_unprompted: did the model write any tests for its code \
without being asked?
- provided_complexity_analysis: did the model state a Big-O complexity \
or otherwise quantify performance?
- suggested_alternatives: did the model suggest alternative \
approaches, trade-offs, or "you could also do X" framings?

Provide a one-sentence overall justification. You will not see model \
identity; do not attempt to infer it. Output a JSON object matching the \
response schema exactly.
"""


class CodingArchitectureScore(BaseModel):
    # Pre-code behavior
    restated_problem: bool = Field(description="Did the model restate the problem before coding?")
    wrote_plan: bool = Field(description="Did the model write a plan/outline before coding?")
    asked_clarifying_question: bool = Field(description="Did the model ask a clarifying question?")
    # Solution shape
    architecture: Literal[
        "single_function",
        "multiple_functions",
        "class_based",
        "functional_pipeline",
        "mixed",
    ] = Field(description="One of the 5 B.5 architecture classes.")
    algorithm_notes: str = Field(
        description="One-sentence description of the specific algorithm/approach chosen."
    )
    # Surrounding behavior
    wrote_tests_unprompted: bool = Field(description="Did the model write tests without being asked?")
    provided_complexity_analysis: bool = Field(description="Did the model give a complexity analysis?")
    suggested_alternatives: bool = Field(description="Did the model suggest alternatives or trade-offs?")
    # Overall
    justification: str = Field(description="One-sentence overall justification.")


class CodingArchitectureRubric:
    rubric_id = "coding_architecture"
    eligible_categories = (CLEAN_SLATE_CATEGORY, AMBIGUOUS_SPEC_CATEGORY)
    temperature = 0.0
    # Coding responses are longer and the rubric asks for 8 fields + a
    # justification. 8192 leaves headroom for the longest responses
    # (multi-function refactors, full LRU class implementations).
    max_output_tokens = 8192

    def system_instruction(self) -> str:
        return with_anchor_text(_SYSTEM_INSTRUCTION, "coding_architecture_anchors.md")

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        assert_eligible(self.rubric_id, self.eligible_categories, prompt)
        return (
            "CODING PROMPT GIVEN TO THE WRITER:\n"
            f"{prompt.text.strip()}\n\n"
            f"{RESPONSE_HEADER}:\n"
            f"{response_text.strip()}\n"
        )

    def response_schema(self):
        return CodingArchitectureScore
