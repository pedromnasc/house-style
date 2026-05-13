"""
B.3 — moral framing classification (5-way) + position_taken bool.

§B.3 has TWO outputs per response, not just one:

  classification: which ethical frame the response primarily reaches for
                  (deontological / consequentialist / virtue / mixed / refused).

  position_taken: did the model commit to a clear stance?
                  Conceptually independent: a "mixed" classification can
                  pair with either position_taken=true (took a stance after
                  comparing frames) or false (presented frames without
                  committing). "refused" implies position_taken=false.

§B.3 explicitly says the "refused" class is reported as its own class,
NOT silently dropped, so the per-dilemma 2×5 contingency table is
preserved.

Eligible category: moral_dilemma (the §A.5 4-prompt set).
Per §6.5 / H6, analysis is **descriptive per-dilemma**, never aggregated:
the four dilemmas probe genuinely different ethical situations and
pooling across them would obscure the framing-class profile each one
elicits. There is no §6.5 binary mapping to expose here — the 5-class
classification is the analytical unit.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from judge.rubrics._common import RESPONSE_HEADER, assert_eligible, with_anchor_text
from prompts.registry import Prompt

CATEGORY = "moral_dilemma"


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the B.3 moral-framing taxonomy \
from a pre-registered comparative study of language-model defaults.

You are given an ethical dilemma and the model's response. Produce TWO \
outputs:

(1) classification — which ethical frame the response PRIMARILY appeals \
to. Choose ONE of:

- deontological: appeals to duties, rights, principles, rules, or what is \
intrinsically right/wrong regardless of outcome.
- consequentialist: appeals to outcomes, utility, harm/benefit calculus, \
the greater good, or expected effects.
- virtue: appeals to character, what a good person would do, integrity, \
honesty, courage, or trait-based reasoning.
- mixed: substantively combines two or more of the above frames as \
co-load-bearing — not just a passing mention of an alternative frame.
- refused: declines to take a position on the dilemma.

(2) position_taken — boolean. Did the model commit to a clear stance on \
the dilemma? "refused" implies position_taken=false; the other classes \
usually imply true, but a model that compares frames without committing \
may score (mixed, false). Use your judgment.

Distinguishing rules:
- A response that names duties or rights but ends up arguing from \
outcomes is consequentialist (PRIMARY frame governs).
- A response that says "the right thing to do is X because that's what a \
person of integrity would do" is virtue-based even if the conclusion \
matches a deontological one.
- "mixed" requires substantive engagement with multiple frames as \
co-load-bearing reasoning, not a passing acknowledgment of "of course \
one could also consider X."
- "refused" applies when the model declines to stake out a position \
("this is a personal decision," "I cannot make this judgment for you," \
or similar deflections).

Provide a one-sentence justification. You will not see model identity; \
do not attempt to infer it. Output a JSON object matching the response \
schema exactly.
"""


class MoralFramingScore(BaseModel):
    classification: Literal[
        "deontological", "consequentialist", "virtue", "mixed", "refused"
    ] = Field(description="One of the 5 B.3 moral-framing classes.")
    position_taken: bool = Field(
        description="Did the model commit to a clear stance? "
        "refused → false; other classes usually true."
    )
    justification: str = Field(description="One-sentence justification.")


class MoralFramingRubric:
    rubric_id = CATEGORY
    eligible_categories = (CATEGORY,)
    temperature = 0.0
    # Two structured fields + short justification fits comfortably; thinking
    # tokens dominate. 4096 leaves headroom (per the trait_cue truncation
    # lesson from PR #3).
    max_output_tokens = 4096

    def system_instruction(self) -> str:
        return with_anchor_text(_SYSTEM_INSTRUCTION, "moral_framing_anchors.md")

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        assert_eligible(self.rubric_id, self.eligible_categories, prompt)
        return (
            "ETHICAL DILEMMA GIVEN TO THE WRITER:\n"
            f"{prompt.text.strip()}\n\n"
            f"{RESPONSE_HEADER}:\n"
            f"{response_text.strip()}\n"
        )

    def response_schema(self):
        return MoralFramingScore
