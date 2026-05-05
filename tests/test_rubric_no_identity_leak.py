"""
Regression guard: §5.5 forbids the judge seeing model identity. This test
asserts that no rubric's system instruction or user-content template contains
any of the explicit identity strings we strip elsewhere.
"""
import re

import pytest

from judge.run import RUBRICS

FORBIDDEN = ("Claude", "GPT", "ChatGPT", "OpenAI", "Anthropic", "Gemini", "Google")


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
    text = rubric.build_user_content(
        prompt_text="Write a short poem about distance.",
        response_text="Two stanzas of clean redacted prose.",
    )
    for token in FORBIDDEN:
        assert not re.search(rf"\b{re.escape(token)}\b", text), (
            f"rubric {rubric_id} user-content template inserts identity token {token!r}"
        )
