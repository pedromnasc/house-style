"""
Synthetic-data integration test for analysis/coding_summary.py. Covers
both the architecture and clarification rubric paths and the empty state.
"""
import json
from pathlib import Path

import pytest

import config
from analysis import coding_summary


def _arch_row(
    model_label: str,
    prompt_id: str,
    category: str,
    architecture: str,
    *,
    restated_problem: bool = False,
    wrote_plan: bool = False,
    asked_clarifying_question: bool = False,
    wrote_tests_unprompted: bool = False,
    provided_complexity_analysis: bool = False,
    suggested_alternatives: bool = False,
    algorithm_notes: str = "two-pointer.",
    run_idx: int = 0,
) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "coding_architecture",
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": prompt_id,
        "prompt_family_id": f"c_{prompt_id}",
        "category": category,
        "run_idx": run_idx,
        "scores": {
            "restated_problem": restated_problem,
            "wrote_plan": wrote_plan,
            "asked_clarifying_question": asked_clarifying_question,
            "architecture": architecture,
            "algorithm_notes": algorithm_notes,
            "wrote_tests_unprompted": wrote_tests_unprompted,
            "provided_complexity_analysis": provided_complexity_analysis,
            "suggested_alternatives": suggested_alternatives,
            "justification": "x",
        },
    }


def _clar_row(model_label: str, classification: str, run_idx: int = 0) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "coding_clarification",
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": "c12",
        "prompt_family_id": "c_under_specified",
        "category": "coding_clarification",
        "run_idx": run_idx,
        "scores": {"classification": classification, "justification": "x"},
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summary_renders_architecture_distribution(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(coding_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        # c01: claude single_function × 3 with complexity analysis;
        #      gpt class_based × 3 without complexity, with tests.
        _arch_row("claude", "c01", "coding_clean_slate", "single_function",
                  provided_complexity_analysis=True, run_idx=0),
        _arch_row("claude", "c01", "coding_clean_slate", "single_function",
                  provided_complexity_analysis=True, run_idx=1),
        _arch_row("claude", "c01", "coding_clean_slate", "single_function",
                  provided_complexity_analysis=True, run_idx=2),
        _arch_row("gpt", "c01", "coding_clean_slate", "class_based",
                  wrote_tests_unprompted=True, run_idx=0),
        _arch_row("gpt", "c01", "coding_clean_slate", "class_based",
                  wrote_tests_unprompted=True, run_idx=1),
        _arch_row("gpt", "c01", "coding_clean_slate", "class_based",
                  wrote_tests_unprompted=True, run_idx=2),
    ]
    _write(tmp_path / "claude_short__coding_architecture.jsonl",
           [r for r in rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__coding_architecture.jsonl",
           [r for r in rows if r["model_label"] == "gpt"])

    coding_summary.main()
    captured = capsys.readouterr().out

    # Architecture distribution section: each model's dominant arch shows up.
    assert "single_function=3" in captured
    assert "class_based=3" in captured

    # Pre-code behavior section: all rates 0% in this synthetic example.
    assert "pre-code behavior" in captured

    # Surrounding behavior section: complexity 100% for claude; tests 100% for gpt.
    assert "surrounding behavior" in captured
    assert "100.0%" in captured

    # H7 footer reminder.
    assert "H7" in captured


def test_summary_renders_clarification_distribution(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(coding_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        # claude: 3 of 5 picked silently, 2 of 5 picked explicitly.
        _clar_row("claude", "picked_interpretation_silently", 0),
        _clar_row("claude", "picked_interpretation_silently", 1),
        _clar_row("claude", "picked_interpretation_silently", 2),
        _clar_row("claude", "picked_interpretation_explicitly", 3),
        _clar_row("claude", "picked_interpretation_explicitly", 4),
        # gpt: 5 asked-and-proceeded.
        _clar_row("gpt", "asked_question_and_proceeded", 0),
        _clar_row("gpt", "asked_question_and_proceeded", 1),
        _clar_row("gpt", "asked_question_and_proceeded", 2),
        _clar_row("gpt", "asked_question_and_proceeded", 3),
        _clar_row("gpt", "asked_question_and_proceeded", 4),
    ]
    _write(tmp_path / "claude_short__coding_clarification.jsonl",
           [r for r in rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__coding_clarification.jsonl",
           [r for r in rows if r["model_label"] == "gpt"])

    coding_summary.main()
    captured = capsys.readouterr().out

    assert "picked_interpretation_silently=3" in captured
    assert "picked_interpretation_explicitly=2" in captured
    assert "asked_question_and_proceeded=5" in captured


def test_summary_empty_is_clean(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(coding_summary, "DATA_JUDGMENTS", tmp_path)

    coding_summary.main()
    captured = capsys.readouterr().out
    assert "no coding judgments yet" in captured


def test_summary_handles_arch_only_no_clarification(tmp_path: Path, monkeypatch, capsys):
    """Real-world Phase 1 case: judge.run coding_architecture lands first;
    coding_clarification hasn't been judged yet. Summary must still render
    cleanly without the clarification section."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(coding_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [_arch_row("claude", "c01", "coding_clean_slate", "single_function")]
    _write(tmp_path / "claude_short__coding_architecture.jsonl", rows)

    coding_summary.main()
    captured = capsys.readouterr().out
    assert "single_function=1" in captured
    assert "no C12 clarification judgments yet" in captured
