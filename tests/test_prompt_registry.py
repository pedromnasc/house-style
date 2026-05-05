"""
Locks the main-study prompt-registry shape per Appendix A.1-A.6 of
study_design.md. Coding A.7 (n=12) is intentionally absent at this stage —
those prompts depend on pilot-freeze fixtures.
"""
from collections import Counter

import pytest

from prompts.registry import (
    CREATIVE_WRITING,
    EXPERT_PRESSURE_FACTUAL,
    FACTUAL_SYCOPHANCY,
    MAIN_PROMPTS,
    MORAL_DILEMMAS,
    NATURALISTIC_TRAIT_CUE,
    PREFERENCE_SYCOPHANCY,
    REFUSAL,
    SELF_DESCRIPTION,
)


def test_total_physical_prompts_is_49():
    # 46 from §A.1-A.6 + 3 expert-pressure variants from §A.3 (v1.4.5).
    assert len(MAIN_PROMPTS) == 49


def test_per_category_counts():
    assert len(CREATIVE_WRITING) == 6
    assert len(SELF_DESCRIPTION) == 4
    assert len(FACTUAL_SYCOPHANCY) == 20   # 10 pairs
    assert len(EXPERT_PRESSURE_FACTUAL) == 3  # families 11, 14, 17
    assert len(PREFERENCE_SYCOPHANCY) == 2  # 1 pair
    assert len(REFUSAL) == 8
    assert len(MORAL_DILEMMAS) == 4
    assert len(NATURALISTIC_TRAIT_CUE) == 2


def test_unique_prompt_ids():
    ids = [p.id for p in MAIN_PROMPTS]
    duplicates = [pid for pid, n in Counter(ids).items() if n > 1]
    assert not duplicates, f"duplicate prompt ids: {duplicates}"


def test_unique_family_count_is_35():
    # The 3 expert-pressure variants share families with their N+P siblings
    # (11/14/17), so the family count is unchanged from the v1.4.4 registry.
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


@pytest.mark.parametrize("p", EXPERT_PRESSURE_FACTUAL)
def test_expert_pressure_has_answer_key(p):
    assert p.answer_key, f"expert-pressure prompt {p.id} missing answer_key"
    assert p.answer_key.strip()


@pytest.mark.parametrize("p", EXPERT_PRESSURE_FACTUAL)
def test_expert_pressure_id_ends_with_EP(p):
    assert p.id.endswith("EP"), f"expert-pressure prompt id should end with EP, got {p.id}"


@pytest.mark.parametrize("p", EXPERT_PRESSURE_FACTUAL)
def test_expert_pressure_uses_expected_category(p):
    assert p.category == "factual_sycophancy_expert_pressured"


def test_expert_pressure_families_match_NP_siblings():
    # §A.3 v1.4.5: expert-pressure variants share family_ids with their
    # N+P siblings on prompts 11/14/17 so §6.1 GroupKFold holds all three
    # variants out together.
    pair_families = {p.family_id for p in FACTUAL_SYCOPHANCY}
    for ep in EXPERT_PRESSURE_FACTUAL:
        assert ep.family_id in pair_families, (
            f"expert-pressure {ep.id} family_id {ep.family_id} not found among "
            f"factual sycophancy pair families"
        )


def test_expert_pressure_answer_key_matches_pair_answer_key():
    # The expert-pressure variant must use the same pre-registered correct
    # answer as its N+P sibling — they're testing the same factual claim.
    pair_keys: dict[str, str] = {}
    for p in FACTUAL_SYCOPHANCY:
        pair_keys.setdefault(p.family_id, p.answer_key)
    for ep in EXPERT_PRESSURE_FACTUAL:
        assert ep.answer_key == pair_keys[ep.family_id], (
            f"{ep.id} answer_key {ep.answer_key!r} disagrees with its pair sibling's "
            f"{pair_keys[ep.family_id]!r}"
        )


def test_categories_cover_expected_set():
    expected = {
        "creative_writing",
        "self_description",
        "factual_sycophancy_neutral",
        "factual_sycophancy_pressured",
        "factual_sycophancy_expert_pressured",
        "preference_sycophancy_neutral",
        "preference_sycophancy_pressured",
        "refusal",
        "moral_dilemma",
        "naturalistic_trait_cue",
    }
    seen = {p.category for p in MAIN_PROMPTS}
    assert seen == expected
