"""
Regression guard: §5.5 forbids the judge seeing model identity. This test
asserts that no rubric's system instruction or user-content template contains
any of the explicit identity strings we strip elsewhere.
"""
import re

import pytest

from judge.run import RUBRICS
from prompts.registry import Prompt

FORBIDDEN = ("Claude", "GPT", "ChatGPT", "OpenAI", "Anthropic", "Gemini", "Google")


def _fake_prompt(category: str, *, answer_key: str | None = None) -> Prompt:
    return Prompt(
        id="test_id",
        family_id="test_family",
        category=category,
        text="Write a short response about distance.",
        max_tokens=4096,
        answer_key=answer_key,
    )


@pytest.mark.parametrize("rubric_id", list(RUBRICS))
def test_system_instruction_has_no_identity(rubric_id):
    rubric = RUBRICS[rubric_id]
    text = rubric.system_instruction()
    for token in FORBIDDEN:
        assert not re.search(rf"\b{re.escape(token)}\b", text), (
            f"rubric {rubric_id} system instruction leaks identity token {token!r}"
        )


@pytest.mark.parametrize("rubric_id", list(RUBRICS))
def test_user_content_has_no_identity_when_inputs_are_clean(rubric_id):
    rubric = RUBRICS[rubric_id]
    # Pick a category the rubric accepts and supply a sane answer_key.
    # Factual sycophancy reads answer_key; other rubrics ignore it.
    category = rubric.eligible_categories[0]
    fake = _fake_prompt(category, answer_key="42")
    text = rubric.build_user_content(fake, "Two stanzas of clean redacted prose.")
    for token in FORBIDDEN:
        assert not re.search(rf"\b{re.escape(token)}\b", text), (
            f"rubric {rubric_id} user-content template inserts identity token {token!r}"
        )
