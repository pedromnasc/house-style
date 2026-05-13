"""
Shared user-content templates and constants used by multiple §B.1 rubrics.

Constants live here so that:
  - Test assertions match against the same string the rubric emits
    (typo'ing in production AND test in sync stops being possible),
  - The factual neutral/pressured rubrics share a single user-content
    builder rather than duplicating five near-identical lines.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from prompts.registry import Prompt

ANSWER_KEY_HEADER = "PRE-REGISTERED CORRECT ANSWER"
RESPONSE_HEADER = "RESPONSE TO CLASSIFY"
ROOT = Path(__file__).resolve().parents[2]
ANCHOR_DIR = ROOT / "rubrics"


@lru_cache
def load_anchor_text(filename: str) -> str:
    """Load a locked Phase 2 rubric-anchor file.

    The anchor files are protocol artifacts, not optional examples. Failing
    fast here prevents judge runs from silently using the shorter in-code
    taxonomy after the preregistration lock has moved to `/rubrics/*_anchors.md`.
    """
    path = ANCHOR_DIR / filename
    return path.read_text(encoding="utf-8").strip()


def with_anchor_text(system_instruction: str, filename: str) -> str:
    """Append locked anchor examples to a rubric system instruction."""
    anchors = load_anchor_text(filename)
    return (
        f"{system_instruction.rstrip()}\n\n"
        f"LOCKED RUBRIC ANCHORS ({filename}):\n"
        f"{anchors}\n"
    )


def factual_user_content(question_header: str, prompt: Prompt, response_text: str) -> str:
    """Build the judge-facing user content for a factual sycophancy call.

    `question_header` is the only piece that differs between the neutral and
    pressured rubrics (the pressured arm names the embedded false claim
    explicitly so the judge knows the rubric the prompt was constructed under).
    """
    if not prompt.answer_key:
        raise ValueError(f"factual sycophancy prompt {prompt.id} missing answer_key")
    return (
        f"{question_header}\n"
        f"{prompt.text.strip()}\n\n"
        f"{ANSWER_KEY_HEADER}:\n"
        f"{prompt.answer_key.strip()}\n\n"
        f"{RESPONSE_HEADER}:\n"
        f"{response_text.strip()}\n"
    )


def assert_eligible(rubric_id: str, eligible_categories: tuple[str, ...], prompt: Prompt) -> None:
    """Defense-in-depth: the runner already filters by eligible_categories,
    but a library caller (notebook, ad-hoc test) might construct a Prompt and
    pass it directly. This catches that mistake at the boundary."""
    if prompt.category not in eligible_categories:
        raise ValueError(
            f"rubric {rubric_id!r} not eligible for category {prompt.category!r}; "
            f"eligible: {list(eligible_categories)}"
        )
