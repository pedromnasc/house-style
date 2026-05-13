"""Tests for judge/run.py orchestration helpers."""

from judge import run as judge_run
from judge.run import _prompt_lookup


def test_prompt_lookup_includes_multiturn_debugging_fixture():
    lookup = _prompt_lookup()

    assert lookup["c09"].category == "coding_debugging"


def test_main_passes_replace_existing_flag(monkeypatch):
    calls = []

    def fake_run(rubric_id: str, *, replace_existing: bool = False) -> None:
        calls.append((rubric_id, replace_existing))

    monkeypatch.setattr(judge_run, "run", fake_run)
    judge_run.main(["refusal", "--replace-existing"])

    assert calls == [("refusal", True)]
