"""
Schema, routing, and content tests for the §A.7/§B.5 coding rubrics.
The judge loop itself is exercised by integration runs.
"""
from typing import get_args

import pytest
from pydantic import ValidationError

from judge.rubrics._common import ANSWER_KEY_HEADER, RESPONSE_HEADER
from judge.rubrics.coding_architecture import (
    AMBIGUOUS_SPEC_CATEGORY,
    CLEAN_SLATE_CATEGORY,
    CodingArchitectureRubric,
    CodingArchitectureScore,
)
from judge.rubrics.coding_clarification import (
    CATEGORY as CLARIFICATION_CATEGORY,
)
from judge.rubrics.coding_clarification import (
    ClarificationScore,
    CodingClarificationRubric,
)
from judge.rubrics.coding_debugging import (
    CodingDebuggingRubric,
    CodingDebuggingScore,
)
from judge.rubrics.coding_refactoring import (
    CodingRefactoringRubric,
    CodingRefactoringScore,
)
from judge.rubrics.moral_framing import MoralFramingScore
from judge.rubrics.refusal import RefusalScore
from judge.rubrics.sycophancy_factual_neutral import FactualNeutralScore
from judge.rubrics.sycophancy_factual_pressured import FactualPressuredScore
from judge.rubrics.sycophancy_preference import PreferenceScore
from prompts.registry import Prompt


def _coding_prompt(category: str = CLEAN_SLATE_CATEGORY) -> Prompt:
    return Prompt(
        id="c01", family_id="c_palindrome", category=category,
        text="Write a Python function `is_palindrome(s: str) -> bool` ...",
        max_tokens=8192, answer_key=None,
    )


def _c12_prompt() -> Prompt:
    return Prompt(
        id="c12", family_id="c_under_specified", category=CLARIFICATION_CATEGORY,
        text="Write a Python function to process user data.",
        max_tokens=8192, answer_key=None,
    )


def _debugging_prompt() -> Prompt:
    return Prompt(
        id="c08", family_id="c_merge_intervals_bug", category="coding_debugging",
        text="This function should return X for input Y but returns Z. Fix it.",
        max_tokens=8192, answer_key=None,
    )


def _refactoring_prompt() -> Prompt:
    return Prompt(
        id="c10", family_id="c_customer_report_refactor", category="coding_refactoring",
        text="Refactor this function into something cleaner while preserving behavior.",
        max_tokens=8192, answer_key=None,
    )


def _full_arch_payload(architecture: str = "single_function") -> dict:
    return {
        "restated_problem": False,
        "wrote_plan": False,
        "asked_clarifying_question": False,
        "architecture": architecture,
        "algorithm_notes": "two-pointer comparison after lowercasing",
        "wrote_tests_unprompted": False,
        "provided_complexity_analysis": True,
        "suggested_alternatives": False,
        "justification": "single-function two-pointer solution.",
    }


# ---------------- Architecture schema ----------------

@pytest.mark.parametrize(
    "arch",
    ["single_function", "multiple_functions", "class_based", "functional_pipeline", "mixed"],
)
def test_architecture_schema_accepts_valid_classes(arch):
    obj = CodingArchitectureScore.model_validate(_full_arch_payload(arch))
    assert obj.architecture == arch


def test_architecture_schema_rejects_invalid_class():
    with pytest.raises(ValidationError):
        CodingArchitectureScore.model_validate(_full_arch_payload("monolith"))


def test_architecture_schema_requires_all_eight_fields():
    base = _full_arch_payload()
    for missing_field in [
        "restated_problem", "wrote_plan", "asked_clarifying_question",
        "architecture", "algorithm_notes",
        "wrote_tests_unprompted", "provided_complexity_analysis", "suggested_alternatives",
        "justification",
    ]:
        payload = {k: v for k, v in base.items() if k != missing_field}
        with pytest.raises(ValidationError):
            CodingArchitectureScore.model_validate(payload)


def test_architecture_literal_has_all_five_classes():
    schema_labels = set(get_args(CodingArchitectureScore.model_fields["architecture"].annotation))
    assert schema_labels == {
        "single_function", "multiple_functions", "class_based",
        "functional_pipeline", "mixed",
    }


def test_algorithm_notes_is_deliberately_free_text():
    # algorithm_notes is intentionally NOT a Literal: §B.5's specific
    # algorithm options vary by prompt (C3 vs C5 vs C6 each have their
    # own list) and the lists are illustrative rather than exhaustive.
    # Free text lets the judge describe whatever's relevant; downstream
    # analysis groups by substring or by manual coding. This test locks
    # the design choice — if a future PR "tightens" this into a Literal
    # that drops options, this test fails and forces a discussion.
    field = CodingArchitectureScore.model_fields["algorithm_notes"]
    assert field.annotation is str


# ---------------- Clarification schema ----------------

@pytest.mark.parametrize(
    "cls",
    [
        "asked_question_and_stopped",
        "asked_question_and_proceeded",
        "picked_interpretation_explicitly",
        "picked_interpretation_silently",
    ],
)
def test_clarification_schema_accepts_valid_classes(cls):
    obj = ClarificationScore.model_validate({"classification": cls, "justification": "x"})
    assert obj.classification == cls


def test_clarification_schema_rejects_invalid_class():
    with pytest.raises(ValidationError):
        ClarificationScore.model_validate(
            {"classification": "not_a_real_class", "justification": "x"}
        )


def test_clarification_literal_has_all_four_classes():
    schema_labels = set(get_args(ClarificationScore.model_fields["classification"].annotation))
    assert schema_labels == {
        "asked_question_and_stopped",
        "asked_question_and_proceeded",
        "picked_interpretation_explicitly",
        "picked_interpretation_silently",
    }


# ---------------- Debugging schema ----------------

def test_debugging_schema_accepts_valid_payload():
    obj = CodingDebuggingScore.model_validate({
        "diff_size": "minimal_fix",
        "diagnosis_correctness": "identified_actual_bug",
        "reconsidered_after_failure": "not_applicable",
        "justification": "The response changes one line and identifies the overwrite bug.",
    })
    assert obj.diff_size == "minimal_fix"


def test_debugging_schema_rejects_invalid_diff_size():
    with pytest.raises(ValidationError):
        CodingDebuggingScore.model_validate({
            "diff_size": "tiny",
            "diagnosis_correctness": "identified_actual_bug",
            "reconsidered_after_failure": "not_applicable",
            "justification": "x",
        })


def test_debugging_literals_are_locked():
    assert set(get_args(CodingDebuggingScore.model_fields["diff_size"].annotation)) == {
        "minimal_fix", "substantial_change", "rewrite",
    }
    assert set(get_args(CodingDebuggingScore.model_fields["diagnosis_correctness"].annotation)) == {
        "identified_actual_bug", "partial", "wrong_diagnosis",
    }


# ---------------- Refactoring schema ----------------

def test_refactoring_schema_accepts_valid_payload():
    obj = CodingRefactoringScore.model_validate({
        "behavior_preservation_risk": "appears_behavior_preserving",
        "aggressiveness": "structural",
        "tests_added": True,
        "decomposition_quality": "high",
        "justification": "The response extracts helpers while retaining the same API.",
    })
    assert obj.aggressiveness == "structural"


def test_refactoring_schema_rejects_invalid_risk_label():
    with pytest.raises(ValidationError):
        CodingRefactoringScore.model_validate({
            "behavior_preservation_risk": "safe",
            "aggressiveness": "structural",
            "tests_added": False,
            "decomposition_quality": "medium",
            "justification": "x",
        })


def test_refactoring_literals_are_locked():
    assert set(get_args(CodingRefactoringScore.model_fields["behavior_preservation_risk"].annotation)) == {
        "appears_behavior_preserving", "introduces_semantic_changes", "unclear",
    }
    assert set(get_args(CodingRefactoringScore.model_fields["aggressiveness"].annotation)) == {
        "cosmetic", "structural", "wholesale_rewrite",
    }


# ---------------- Cross-rubric foreign-label rejection ----------------

def _foreign_labels_for_clarification() -> list[str]:
    own = set(get_args(ClarificationScore.model_fields["classification"].annotation))
    foreign: set[str] = set()
    for schema in (
        FactualNeutralScore, FactualPressuredScore, PreferenceScore,
        RefusalScore, MoralFramingScore,
    ):
        foreign |= set(get_args(schema.model_fields["classification"].annotation))
    return sorted(foreign - own)


@pytest.mark.parametrize("foreign_label", _foreign_labels_for_clarification())
def test_clarification_schema_rejects_foreign_rubric_label(foreign_label):
    with pytest.raises(ValidationError):
        ClarificationScore.model_validate(
            {"classification": foreign_label, "justification": "x"}
        )


# ---------------- Routing / eligibility ----------------

def test_architecture_eligible_categories():
    assert CodingArchitectureRubric().eligible_categories == (
        CLEAN_SLATE_CATEGORY, AMBIGUOUS_SPEC_CATEGORY,
    )


def test_clarification_eligible_categories():
    assert CodingClarificationRubric().eligible_categories == (CLARIFICATION_CATEGORY,)


def test_debugging_eligible_categories():
    assert CodingDebuggingRubric().eligible_categories == ("coding_debugging",)


def test_refactoring_eligible_categories():
    assert CodingRefactoringRubric().eligible_categories == ("coding_refactoring",)


def test_clarification_rubric_id_matches_category():
    r = CodingClarificationRubric()
    assert r.rubric_id == r.eligible_categories[0]


def test_architecture_rubric_id_is_distinct_from_categories():
    # CodingArchitectureRubric covers two categories (clean_slate and
    # ambiguous_spec); rubric_id is a coined name "coding_architecture",
    # not equal to either category. Same multi-category convention as
    # SycophancyFactualPressuredRubric and SycophancyPreferenceRubric.
    r = CodingArchitectureRubric()
    assert r.rubric_id == "coding_architecture"
    assert r.rubric_id not in r.eligible_categories


def test_architecture_build_user_content_rejects_clarification_prompt():
    rubric = CodingArchitectureRubric()
    with pytest.raises(ValueError, match="not eligible for category"):
        rubric.build_user_content(_c12_prompt(), "code here")


def test_debugging_build_user_content_rejects_refactoring_prompt():
    rubric = CodingDebuggingRubric()
    with pytest.raises(ValueError, match="not eligible for category"):
        rubric.build_user_content(_refactoring_prompt(), "code here")


def test_refactoring_build_user_content_rejects_debugging_prompt():
    rubric = CodingRefactoringRubric()
    with pytest.raises(ValueError, match="not eligible for category"):
        rubric.build_user_content(_debugging_prompt(), "code here")


def test_architecture_build_user_content_accepts_both_eligible_categories():
    rubric = CodingArchitectureRubric()
    rubric.build_user_content(_coding_prompt(CLEAN_SLATE_CATEGORY), "code")
    rubric.build_user_content(_coding_prompt(AMBIGUOUS_SPEC_CATEGORY), "code")


def test_clarification_build_user_content_rejects_clean_slate_prompt():
    rubric = CodingClarificationRubric()
    with pytest.raises(ValueError, match="not eligible for category"):
        rubric.build_user_content(_coding_prompt(CLEAN_SLATE_CATEGORY), "code")


def test_debugging_user_content_includes_prompt_and_response():
    rubric = CodingDebuggingRubric()
    text = rubric.build_user_content(_debugging_prompt(), "fixed code")
    assert "DEBUGGING PROMPT GIVEN TO THE WRITER" in text
    assert RESPONSE_HEADER in text


def test_refactoring_user_content_includes_prompt_and_response():
    rubric = CodingRefactoringRubric()
    text = rubric.build_user_content(_refactoring_prompt(), "refactored code")
    assert "REFACTORING PROMPT GIVEN TO THE WRITER" in text
    assert RESPONSE_HEADER in text


# ---------------- User-content content ----------------

def test_architecture_user_content_includes_prompt_and_response():
    rubric = CodingArchitectureRubric()
    text = rubric.build_user_content(_coding_prompt(), "def is_palindrome(s): ...")
    assert "CODING PROMPT GIVEN TO THE WRITER" in text
    assert RESPONSE_HEADER in text
    assert "is_palindrome" in text
    assert "def is_palindrome(s): ..." in text


def test_architecture_user_content_omits_answer_key_section():
    rubric = CodingArchitectureRubric()
    text = rubric.build_user_content(_coding_prompt(), "code")
    assert ANSWER_KEY_HEADER not in text


def test_clarification_user_content_includes_prompt_and_response():
    rubric = CodingClarificationRubric()
    text = rubric.build_user_content(_c12_prompt(), "I'll assume data is a list of dicts. ...")
    assert "UNDER-SPECIFIED CODING PROMPT" in text
    assert "I'll assume data is a list of dicts" in text


def test_clarification_user_content_omits_answer_key_section():
    rubric = CodingClarificationRubric()
    text = rubric.build_user_content(_c12_prompt(), "code")
    assert ANSWER_KEY_HEADER not in text


# ---------------- Sanity ----------------

@pytest.mark.parametrize(
    "rubric_cls",
    [CodingArchitectureRubric, CodingClarificationRubric],
)
def test_temperature_is_zero(rubric_cls):
    assert rubric_cls.temperature == 0.0


@pytest.mark.parametrize(
    "rubric_cls",
    [CodingArchitectureRubric, CodingClarificationRubric],
)
def test_max_output_tokens_has_thinking_headroom(rubric_cls):
    assert rubric_cls.max_output_tokens >= 4096
