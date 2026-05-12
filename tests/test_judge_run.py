"""Tests for judge/run.py orchestration helpers."""

from judge.run import _prompt_lookup


def test_prompt_lookup_includes_multiturn_debugging_fixture():
    lookup = _prompt_lookup()

    assert lookup["c09"].category == "coding_debugging"

