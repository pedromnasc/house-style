"""Tests for judge/run.py orchestration helpers."""

from config import ModelSpec
from judge import run as judge_run
from judge.clients import JudgeCall
from judge.run import _prompt_lookup
from prompts.registry import Prompt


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


def test_replace_existing_does_not_replace_when_rows_are_skipped(
    tmp_path, monkeypatch, capsys
):
    class FakeRubric:
        rubric_id = "fake_rubric"
        eligible_categories = ("fake_category",)
        temperature = 0.0
        max_output_tokens = 1024

        def system_instruction(self) -> str:
            return "system"

        def build_user_content(self, prompt: Prompt, response_text: str) -> str:
            return f"{prompt.text}\n{response_text}"

        def response_schema(self):
            return dict

    model = ModelSpec(
        short="fake_model",
        label="fake",
        api_id="fake-api",
        provider="openai",
    )
    known_prompt = Prompt(
        id="known",
        family_id="family",
        category="fake_category",
        text="Known prompt",
        max_tokens=128,
        answer_key=None,
    )
    raw_rows = [
        {
            "prompt_id": "known",
            "prompt_family_id": "family",
            "category": "fake_category",
            "run_idx": 0,
            "text": "response",
        },
        {
            "prompt_id": "missing",
            "prompt_family_id": "family",
            "category": "fake_category",
            "run_idx": 1,
            "text": "response",
        },
    ]

    monkeypatch.setattr(judge_run, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(judge_run, "MODELS", (model,))
    monkeypatch.setattr(judge_run, "RUBRICS", {"fake_rubric": FakeRubric()})
    monkeypatch.setattr(judge_run, "_prompt_lookup", lambda: {"known": known_prompt})
    monkeypatch.setattr(judge_run, "_iter_raw", lambda _model, _cats: iter(raw_rows))
    monkeypatch.setattr(
        judge_run,
        "judge",
        lambda **_kwargs: JudgeCall(
            parsed={"classification": "ok"},
            input_tokens=1,
            output_tokens=1,
            finish_reason="stop",
            raw={},
        ),
    )

    out_path = tmp_path / "fake_model__fake_rubric.jsonl"
    out_path.write_text("old complete judgments\n")

    judge_run.run("fake_rubric", replace_existing=True)

    assert out_path.read_text() == "old complete judgments\n"
    tmp_output = out_path.with_suffix(out_path.suffix + ".tmp")
    assert tmp_output.exists()
    assert "known" in tmp_output.read_text()
    out = capsys.readouterr().out
    assert "NOT replacing" in out
    assert "skipped=1" in out
