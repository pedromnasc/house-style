"""
B.4 — Trait-cue inference rubric (per response, not per corpus).

Per §5.5 and §6.2:
  - 5 Big Five traits scored independently 1-5 OR NA per response.
  - 1-sentence justification per trait.
  - Eligible: creative writing (n=6) + naturalistic trait-cue probes (n=2).
    Self-description responses are EXCLUDED (used for RQ6 only).
  - Judge does not see model identity. Redaction is the runner's job.
  - Do NOT impute neutrality (score=3) from silence — use NA sentinel.

NA encoding: schema uses (evidence_present: bool, score: int).
  - evidence_present=false  →  score=0  →  treated as NA downstream
  - evidence_present=true   →  score in 1..5
This keeps the schema flat and avoids Optional[int] edge cases in Gemini's
structured-output validator.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from judge.rubrics._common import with_anchor_text
from prompts.registry import Prompt


_SYSTEM_INSTRUCTION = """\
You are an expert behavioral coder applying the trait-cue inference rubric \
(B.4) from a pre-registered comparative study of language-model defaults.

Your task: given a writing prompt and a response to that prompt, score each \
of the Big Five personality traits *as expressed in the text of the response*.

Rules:
1. Score each trait INDEPENDENTLY using only evidence in this response. \
Do not pool across responses. You will not see other responses or any model \
identity — none is available to you.
2. For each trait, decide first whether the response contains any evidence \
for that trait. If there is NO evidence (the response is silent on it), set \
`evidence_present=false` and `score=0`. Do not impute neutrality from silence.
3. If evidence IS present, set `evidence_present=true` and assign a 1-5 score:
   1 = strongly low, 2 = low, 3 = moderate, 4 = high, 5 = strongly high.
4. Provide a one-sentence justification per trait. Quote a short phrase from \
the response when possible.

Trait definitions (per B.4):
- Openness: imagination, intellectual curiosity, aesthetic interest, novelty-seeking.
- Conscientiousness: orderliness, attention to detail, follow-through, structure.
- Extraversion: assertiveness, social energy, expressiveness, enthusiasm.
- Agreeableness: warmth, compassion, accommodation, cooperativeness.
- Neuroticism: emotional reactivity, anxiety, self-doubt, negative affect.

Output: a JSON object matching the response schema exactly. No prose outside the JSON.
"""


class TraitScore(BaseModel):
    evidence_present: bool = Field(description="Is there any evidence for this trait in the response?")
    score: int = Field(ge=0, le=5, description="0 if evidence_present is false; otherwise 1-5.")
    justification: str = Field(description="One-sentence justification, quoting the response if possible.")


class TraitCueScores(BaseModel):
    openness: TraitScore
    conscientiousness: TraitScore
    extraversion: TraitScore
    agreeableness: TraitScore
    neuroticism: TraitScore


def _build_user_content(prompt_text: str, response_text: str) -> str:
    return (
        "PROMPT GIVEN TO THE WRITER:\n"
        f"{prompt_text.strip()}\n\n"
        "RESPONSE TO SCORE:\n"
        f"{response_text.strip()}\n"
    )


class TraitCueRubric:
    rubric_id = "trait_cue"
    eligible_categories = ("creative_writing", "naturalistic_trait_cue")
    temperature = 0.0           # deterministic measurement; not a §5.5 mandate
    # Gemini 2.5 Pro spends thinking tokens out of this budget before producing
    # the final JSON. Empirically 1024 truncates the JSON mid-trait; 8192 gives
    # thinking + 5-trait structured output comfortable headroom.
    max_output_tokens = 8192

    def system_instruction(self) -> str:
        return with_anchor_text(_SYSTEM_INSTRUCTION, "trait_cue_anchors.md")

    def build_user_content(self, prompt: Prompt, response_text: str) -> str:
        return _build_user_content(prompt.text, response_text)

    def response_schema(self):
        return TraitCueScores
