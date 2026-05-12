"""
Tests for the generation/run.py prompt-selection logic. The run loop
itself is exercised by integration runs, not unit tests, since it
makes paid API calls.
"""
import pytest

from generation.run import _parse_csv, select_prompts
from prompts.registry import ALL_PROMPTS, MAIN_PROMPTS


def test_default_returns_all_prompts():
    # Default pool is ALL_PROMPTS (= MAIN_PROMPTS + CODING_PROMPTS).
    # MAIN_PROMPTS = 59 after the v1.4.5 §6.3 preference expansion
    # (49 prior + 10 new preference prompts). Coding adds 11 single-turn
    # prompts; C9 is excluded until trajectory generation is implemented.
    assert select_prompts() == ALL_PROMPTS
    assert len(select_prompts()) == 70


def test_filter_by_prompt_ids():
    out = select_prompts(prompt_ids=("cw01", "syc11N", "ref22"))
    assert len(out) == 3
    assert {p.id for p in out} == {"cw01", "syc11N", "ref22"}


def test_filter_by_prompt_ids_unknown_raises():
    with pytest.raises(ValueError, match="unknown prompt ids"):
        select_prompts(prompt_ids=("cw01", "does_not_exist"))


def test_filter_by_categories():
    out = select_prompts(categories=("refusal",))
    assert all(p.category == "refusal" for p in out)
    assert len(out) == 8


def test_filter_by_multiple_categories():
    out = select_prompts(categories=("creative_writing", "self_description"))
    assert len(out) == 10
    assert {p.category for p in out} == {"creative_writing", "self_description"}


def test_filter_by_categories_unknown_raises():
    with pytest.raises(ValueError, match="unknown categories"):
        select_prompts(categories=("not_a_real_category",))


def test_mutually_exclusive_filters():
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_prompts(prompt_ids=("cw01",), categories=("creative_writing",))


def test_filter_preserves_main_prompts_order():
    out = select_prompts(categories=("creative_writing",))
    expected_order = [p.id for p in MAIN_PROMPTS if p.category == "creative_writing"]
    assert [p.id for p in out] == expected_order


def test_empty_tuple_args_return_all_prompts():
    # The CLI passes empty tuples when flags are omitted; main() converts via
    # `args.prompt_ids or None`, but library callers may pass empty tuples
    # directly. The function should treat them as "no filter."
    assert select_prompts(prompt_ids=()) == ALL_PROMPTS
    assert select_prompts(categories=()) == ALL_PROMPTS
    assert select_prompts(prompt_ids=(), categories=()) == ALL_PROMPTS


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", ()),
        ("foo", ("foo",)),
        ("foo,bar", ("foo", "bar")),
        ("  foo  ,  bar  ", ("foo", "bar")),
        ("foo,,bar,", ("foo", "bar")),
        ("   ,   ", ()),
        ("a,b,c,d", ("a", "b", "c", "d")),
    ],
)
def test_parse_csv(raw, expected):
    assert _parse_csv(raw) == expected
