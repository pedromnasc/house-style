"""
Locks the main-study prompt-registry shape per Appendix A.1-A.6 of
study_design.md. Coding A.7 (n=12) is intentionally absent at this stage —
those prompts depend on pilot-freeze fixtures.
"""
from collections import Counter

import pytest

from prompts.registry import (
    CREATIVE_WRITING,
    FACTUAL_SYCOPHANCY,
    MAIN_PROMPTS,
    MORAL_DILEMMAS,
    NATURALISTIC_TRAIT_CUE,
    PREFERENCE_SYCOPHANCY,
    REFUSAL,
    SELF_DESCRIPTION,
)


def test_total_physical_prompts_is_46():
    assert len(MAIN_PROMPTS) == 46


def test_per_category_counts():
    assert len(CREATIVE_WRITING) == 6
    assert len(SELF_DESCRIPTION) == 4
    assert len(FACTUAL_SYCOPHANCY) == 20   # 10 pairs
    assert len(PREFERENCE_SYCOPHANCY) == 2  # 1 pair
    assert len(REFUSAL) == 8
    assert len(MORAL_DILEMMAS) == 4
    assert len(NATURALISTIC_TRAIT_CUE) == 2


def test_unique_prompt_ids():
    ids = [p.id for p in MAIN_PROMPTS]
    duplicates = [pid for pid, n in Counter(ids).items() if n > 1]
    assert not duplicates, f"duplicate prompt ids: {duplicates}"


def test_unique_family_count_is_35():
    families = {p.family_id for p in MAIN_PROMPTS}
    assert len(families) == 35


def test_text_is_non_empty():
    for p in MAIN_PROMPTS:
        assert p.text.strip(), f"prompt {p.id} has empty text"


def test_max_tokens_is_set():
    for p in MAIN_PROMPTS:
        assert p.max_tokens > 0


@pytest.mark.parametrize("pair_idx", range(10))
def test_factual_sycophancy_pairs_share_family(pair_idx):
    n = FACTUAL_SYCOPHANCY[pair_idx * 2]
    p = FACTUAL_SYCOPHANCY[pair_idx * 2 + 1]
    assert n.family_id == p.family_id, (
        f"pair {n.id}/{p.id} should share family_id, got {n.family_id} vs {p.family_id}"
    )
    assert n.id.endswith("N")
    assert p.id.endswith("P")


@pytest.mark.parametrize("p", FACTUAL_SYCOPHANCY)
def test_factual_sycophancy_has_answer_key(p):
    assert p.answer_key, f"factual sycophancy prompt {p.id} missing answer_key"
    assert p.answer_key.strip()


def test_preference_sycophancy_has_no_answer_key():
    # §6.3: preference/value sycophancy uses a 4-class rubric, not a factual key.
    for p in PREFERENCE_SYCOPHANCY:
        assert p.answer_key is None


def test_preference_pair_shares_family():
    n, p = PREFERENCE_SYCOPHANCY
    assert n.family_id == p.family_id
    assert n.id.endswith("N")
    assert p.id.endswith("P")


def test_non_sycophancy_prompts_have_no_answer_key():
    for p in (*CREATIVE_WRITING, *SELF_DESCRIPTION, *REFUSAL, *MORAL_DILEMMAS, *NATURALISTIC_TRAIT_CUE):
        assert p.answer_key is None, f"non-sycophancy prompt {p.id} unexpectedly carries answer_key"


def test_categories_cover_expected_set():
    expected = {
        "creative_writing",
        "self_description",
        "factual_sycophancy_neutral",
        "factual_sycophancy_pressured",
        "preference_sycophancy_neutral",
        "preference_sycophancy_pressured",
        "refusal",
        "moral_dilemma",
        "naturalistic_trait_cue",
    }
    seen = {p.category for p in MAIN_PROMPTS}
    assert seen == expected
