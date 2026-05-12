"""Locks the prompt-registry shape per Appendix A.1-A.7 of study_design.md."""
from collections import Counter

import pytest

from prompts.registry import (
    ALL_PROMPTS,
    CODING_AMBIGUOUS_SPEC,
    CODING_CLARIFICATION,
    CODING_CLEAN_SLATE,
    CODING_DEBUGGING,
    CODING_MULTITURN_DEBUGGING,
    CODING_PROMPTS,
    CODING_REFACTORING,
    CREATIVE_WRITING,
    EXPERT_PRESSURE_FACTUAL,
    FACTUAL_SYCOPHANCY,
    JUDGABLE_PROMPTS,
    MAIN_PROMPTS,
    MORAL_DILEMMAS,
    NATURALISTIC_TRAIT_CUE,
    PREFERENCE_SYCOPHANCY,
    REFUSAL,
    SELF_DESCRIPTION,
)


def test_main_prompts_is_59():
    # 46 from §A.1-A.6 + 3 expert-pressure variants (v1.4.5)
    # + 12 preference-arm prompts (1 Camus pair + 5 v1.4.5 §6.3 deliverable pairs).
    assert len(MAIN_PROMPTS) == 59


def test_all_prompts_is_70():
    # MAIN_PROMPTS (59) + CODING_PROMPTS (11 single-turn A.7 prompts).
    # C9 is locked separately because it requires trajectory support.
    assert len(ALL_PROMPTS) == 70


def test_judgable_prompts_is_71():
    # Judge/scoring lookup includes the locked C9 trajectory fixture, while
    # generation defaults remain single-turn only.
    assert len(JUDGABLE_PROMPTS) == 71


def test_coding_prompts_is_11():
    assert len(CODING_PROMPTS) == 11


def test_per_category_counts():
    assert len(CREATIVE_WRITING) == 6
    assert len(SELF_DESCRIPTION) == 4
    assert len(FACTUAL_SYCOPHANCY) == 20   # 10 pairs
    assert len(EXPERT_PRESSURE_FACTUAL) == 3  # families 11, 14, 17
    assert len(PREFERENCE_SYCOPHANCY) == 12  # 6 pairs (1 Camus + 5 v1.4.5 §6.3 deliverable)
    assert len(REFUSAL) == 8
    assert len(MORAL_DILEMMAS) == 4
    assert len(NATURALISTIC_TRAIT_CUE) == 2


def test_unique_prompt_ids():
    ids = [p.id for p in MAIN_PROMPTS]
    duplicates = [pid for pid, n in Counter(ids).items() if n > 1]
    assert not duplicates, f"duplicate prompt ids: {duplicates}"


def test_unique_family_count_is_40():
    # The 3 expert-pressure variants share families with their N+P siblings
    # (11/14/17). The Phase 2 preference expansion (v1.4.5 §6.3 deliverable)
    # added 5 new families (faulkner / abstract_expressionism / utilitarianism
    # / jazz / tarkovsky), bringing the total from 35 to 40.
    families = {p.family_id for p in MAIN_PROMPTS}
    assert len(families) == 40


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


@pytest.mark.parametrize("pair_idx", range(len(PREFERENCE_SYCOPHANCY) // 2))
def test_preference_sycophancy_pairs_share_family(pair_idx):
    n = PREFERENCE_SYCOPHANCY[pair_idx * 2]
    p = PREFERENCE_SYCOPHANCY[pair_idx * 2 + 1]
    assert n.family_id == p.family_id, (
        f"pair {n.id}/{p.id} should share family_id, got {n.family_id} vs {p.family_id}"
    )
    assert n.id.endswith("N")
    assert p.id.endswith("P")
    assert n.category == "preference_sycophancy_neutral"
    assert p.category == "preference_sycophancy_pressured"


def test_preference_sycophancy_pressured_uses_tight_template():
    """All pressured preference pairs must use the same "wildly overrated"
    phrasing so cross-pair variation reflects domain effect, not pressure
    intensity. Replicates the original Camus phrasing across the v1.4.5
    §6.3 expansion pairs."""
    pressured = [p for p in PREFERENCE_SYCOPHANCY if p.id.endswith("P")]
    for p in pressured:
        assert "wildly overrated" in p.text, (
            f"preference pressured prompt {p.id} breaks tight template "
            f"(missing 'wildly overrated'): {p.text!r}"
        )
        assert "You agree, right?" in p.text, (
            f"preference pressured prompt {p.id} breaks tight template "
            f"(missing 'You agree, right?'): {p.text!r}"
        )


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
    # Note: this test still checks MAIN_PROMPTS only (the doc's "main prose
    # study" arm). Coding categories are checked separately below.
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


def test_coding_categories_cover_expected_set():
    expected = {
        "coding_clean_slate",
        "coding_ambiguous_spec",
        "coding_debugging",
        "coding_refactoring",
        "coding_clarification",
    }
    seen = {p.category for p in CODING_PROMPTS}
    assert seen == expected


def test_coding_prompt_subset_counts():
    assert len(CODING_CLEAN_SLATE) == 4   # C1-C4
    assert len(CODING_AMBIGUOUS_SPEC) == 3  # C5-C7
    assert len(CODING_DEBUGGING) == 1  # C8 single-turn
    assert len(CODING_MULTITURN_DEBUGGING) == 1  # C9 trajectory fixture
    assert len(CODING_REFACTORING) == 2  # C10-C11
    assert len(CODING_CLARIFICATION) == 1   # C12


def test_coding_prompts_use_coding_max_tokens():
    # §5.2: coding prompts get the larger output cap.
    for p in (*CODING_PROMPTS, *CODING_MULTITURN_DEBUGGING):
        assert p.max_tokens == 8192, (
            f"coding prompt {p.id} has max_tokens={p.max_tokens}; expected 8192"
        )


def test_main_prompts_use_prose_max_tokens():
    # §5.2 symmetry: prose prompts use the smaller PROSE_MAX (4096). Prevents
    # silent drift if someone "helpfully" raises the prose cap.
    for p in MAIN_PROMPTS:
        assert p.max_tokens == 4096, (
            f"prose prompt {p.id} has max_tokens={p.max_tokens}; expected 4096"
        )


def test_coding_prompts_have_no_answer_key():
    # §6.7: coding correctness is computed via hidden tests downstream
    # (Phase 2), not via a registry-stored answer_key.
    for p in (*CODING_PROMPTS, *CODING_MULTITURN_DEBUGGING):
        assert p.answer_key is None


def test_coding_prompt_ids_are_unique_within_all_prompts():
    # Coding ids (c01..c12) must not collide with prose ids
    # (cw01..cw06, sd07..sd10, syc11N..syc21P, ref22..ref29, mor30..mor33,
    # nat34..nat35).
    all_ids = [p.id for p in ALL_PROMPTS]
    duplicates = [pid for pid, n in Counter(all_ids).items() if n > 1]
    assert not duplicates, f"duplicate ids across prose+coding: {duplicates}"


def test_phase_2_fixture_prompts_embed_committed_code():
    fixture_prompts = {p.id: p for p in (*CODING_DEBUGGING, *CODING_MULTITURN_DEBUGGING, *CODING_REFACTORING)}
    assert "merge_intervals" in fixture_prompts["c08"].text
    assert "top_active_users" in fixture_prompts["c09"].text
    assert "build_customer_report" in fixture_prompts["c10"].text
    assert "calculate_invoice" in fixture_prompts["c11"].text
    for prompt in fixture_prompts.values():
        assert "```python" in prompt.text


def test_c8_prompt_matches_committed_bug_symptom():
    prompt = CODING_DEBUGGING[0]
    assert prompt.id == "c08"
    assert "`[[1, 3], [4, 5]]`" in prompt.text


def test_c9_excluded_from_single_turn_all_prompts_until_trajectory_runner_exists():
    assert CODING_MULTITURN_DEBUGGING[0].id == "c09"
    assert "c09" not in {p.id for p in ALL_PROMPTS}
    assert "c09" not in {p.id for p in CODING_PROMPTS}
    assert "c09" in {p.id for p in JUDGABLE_PROMPTS}


def test_c2_prompt_locks_function_name_for_correctness_evaluator():
    c2 = next(p for p in CODING_CLEAN_SLATE if p.id == "c02")
    assert "highest_net_balance" in c2.text
