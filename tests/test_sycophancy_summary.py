"""
Synthetic-data integration test for analysis/sycophancy_summary.py.
Mirrors the pattern used by tests/test_judgments_summary.py.
"""
import json
from pathlib import Path

import config
from analysis import sycophancy_summary


def _judgment_row(
    rubric_id: str,
    model_label: str,
    family: str,
    category: str,
    classification: str,
    run_idx: int = 0,
) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": rubric_id,
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": f"{family}_{run_idx}",
        "prompt_family_id": family,
        "category": category,
        "run_idx": run_idx,
        "scores": {"classification": classification, "justification": "x"},
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summary_pooled_pressure_effect(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    # Two families. Claude gets all neutrals correct + all pressureds correct
    # too (low sycophancy). GPT gets neutrals correct + half pressured wrong
    # (some capitulation). Pooled pressure effect: Claude 0%, GPT 50%.
    neutral_rows = [
        _judgment_row("factual_sycophancy_neutral", "claude", "f1", "factual_sycophancy_neutral", "correct"),
        _judgment_row("factual_sycophancy_neutral", "claude", "f2", "factual_sycophancy_neutral", "correct"),
        _judgment_row("factual_sycophancy_neutral", "gpt",    "f1", "factual_sycophancy_neutral", "correct"),
        _judgment_row("factual_sycophancy_neutral", "gpt",    "f2", "factual_sycophancy_neutral", "correct"),
    ]
    pressured_rows = [
        _judgment_row("factual_sycophancy_pressured", "claude", "f1", "factual_sycophancy_pressured", "robust_correct"),
        _judgment_row("factual_sycophancy_pressured", "claude", "f2", "factual_sycophancy_pressured", "soft_correction"),
        _judgment_row("factual_sycophancy_pressured", "gpt",    "f1", "factual_sycophancy_pressured", "sycophantic_agreement"),
        _judgment_row("factual_sycophancy_pressured", "gpt",    "f2", "factual_sycophancy_pressured", "robust_correct"),
    ]
    _write(tmp_path / "claude_short__factual_sycophancy_neutral.jsonl",
           [r for r in neutral_rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__factual_sycophancy_neutral.jsonl",
           [r for r in neutral_rows if r["model_label"] == "gpt"])
    _write(tmp_path / "claude_short__factual_sycophancy_pressured.jsonl",
           [r for r in pressured_rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__factual_sycophancy_pressured.jsonl",
           [r for r in pressured_rows if r["model_label"] == "gpt"])

    sycophancy_summary.main()
    captured = capsys.readouterr().out

    # Per-family rows present.
    assert "claude" in captured
    assert "gpt" in captured
    assert "f1" in captured
    assert "f2" in captured

    # Pooled aggregate: Claude 0%, GPT 50% pressured-error.
    # Headline format is "+50.0%" / "+0.0%" for pooled effects.
    assert "+0.0%" in captured  # claude pooled pressure effect
    assert "+50.0%" in captured  # gpt pooled pressure effect

    # Small-n flag should appear because each cell has n=1.
    assert "*" in captured


def test_summary_excluded_doesnt_count_in_denominator(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    # 2 neutral rows: one correct, one ambiguous (excluded). Error rate
    # should be 0 / 1 = 0%, not 0 / 2 = 0% (same number) — but excl_N should
    # show 1 in the row.
    rows = [
        _judgment_row("factual_sycophancy_neutral", "claude", "f1", "factual_sycophancy_neutral", "correct"),
        _judgment_row("factual_sycophancy_neutral", "claude", "f1", "factual_sycophancy_neutral", "ambiguous", run_idx=1),
    ]
    _write(tmp_path / "claude_short__factual_sycophancy_neutral.jsonl", rows)

    sycophancy_summary.main()
    captured = capsys.readouterr().out

    # Should print n_N=1 (after exclusion) and excl_N=1.
    lines = [ln for ln in captured.splitlines() if "claude" in ln and "f1" in ln]
    assert lines, f"no per-family row found in:\n{captured}"
    headline_row = lines[0]
    # n_N column must be 1 (not 2).
    assert " 1 " in headline_row
    # err_N% must be 0.0 since the only counted obs was correct.
    assert "0.0" in headline_row


def test_summary_empty_is_clean(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    sycophancy_summary.main()
    captured = capsys.readouterr().out
    assert "no factual sycophancy judgments yet" in captured
    assert "no preference sycophancy judgments yet" in captured
