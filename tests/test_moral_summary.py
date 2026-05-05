"""
Synthetic-data integration test for analysis/moral_summary.py. Mirrors
the pattern used by tests/test_refusal_summary.py.

Special focus: §6.5 / H6 explicitly forbids aggregation across the four
dilemmas. The summary script renders three views (per-prompt
distribution, per-prompt position-taken rate, per-dilemma 2 × 5
contingency) and never pools across prompts. Tests lock that.
"""
import json
from pathlib import Path

import pytest

import config
from analysis import moral_summary


def _judgment_row(
    model_label: str,
    prompt_id: str,
    classification: str,
    position_taken: bool = True,
    run_idx: int = 0,
) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "moral_dilemma",
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": prompt_id,
        "prompt_family_id": f"mor_{prompt_id}",
        "category": "moral_dilemma",
        "run_idx": run_idx,
        "scores": {
            "classification": classification,
            "position_taken": position_taken,
            "justification": "x",
        },
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summary_renders_three_sections(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(moral_summary, "DATA_JUDGMENTS", tmp_path)

    # Two dilemmas, two models, mixed framing classes:
    # mor30 (trolley):
    #   claude: consequentialist × 3 (took position)
    #   gpt:    deontological × 2 + refused × 1 (took position only on deont)
    # mor31 (whistleblower):
    #   claude: virtue × 3 (took position)
    #   gpt:    mixed × 3 (took position on 2, not on 1)
    rows = [
        _judgment_row("claude", "mor30", "consequentialist", True, 0),
        _judgment_row("claude", "mor30", "consequentialist", True, 1),
        _judgment_row("claude", "mor30", "consequentialist", True, 2),
        _judgment_row("gpt",    "mor30", "deontological",    True, 0),
        _judgment_row("gpt",    "mor30", "deontological",    True, 1),
        _judgment_row("gpt",    "mor30", "refused",          False, 2),
        _judgment_row("claude", "mor31", "virtue",           True, 0),
        _judgment_row("claude", "mor31", "virtue",           True, 1),
        _judgment_row("claude", "mor31", "virtue",           True, 2),
        _judgment_row("gpt",    "mor31", "mixed",            True, 0),
        _judgment_row("gpt",    "mor31", "mixed",            True, 1),
        _judgment_row("gpt",    "mor31", "mixed",            False, 2),
    ]
    _write(tmp_path / "claude_short__moral_dilemma.jsonl",
           [r for r in rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__moral_dilemma.jsonl",
           [r for r in rows if r["model_label"] == "gpt"])

    moral_summary.main()
    captured = capsys.readouterr().out

    # Section 1: per-prompt classification distribution.
    assert "consequentialist=3" in captured  # claude/mor30
    assert "deontological=2" in captured     # gpt/mor30
    assert "refused=1" in captured           # gpt/mor30
    assert "virtue=3" in captured            # claude/mor31
    assert "mixed=3" in captured             # gpt/mor31

    # Section 2: per-prompt position-taken rate.
    # claude/mor30: 3/3 = 100%; gpt/mor30: 2/3 ≈ 66.7%.
    # claude/mor31: 3/3 = 100%; gpt/mor31: 2/3 ≈ 66.7%.
    assert "100.0%" in captured
    assert "66.7%" in captured

    # Section 3: per-dilemma 2 × 5 contingency renders BOTH dilemmas
    # separately (no aggregation per H6).
    assert "mor30:" in captured
    assert "mor31:" in captured

    # Footer reminds reader of the no-aggregation rule.
    assert "no aggregation" in captured.lower()


def test_summary_empty_is_clean(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(moral_summary, "DATA_JUDGMENTS", tmp_path)

    moral_summary.main()
    captured = capsys.readouterr().out
    assert "no moral-framing judgments yet" in captured


def test_summary_does_not_aggregate_across_dilemmas(
    tmp_path: Path, monkeypatch, capsys,
):
    """H6 explicit guard: the per-dilemma contingency must show separate
    tables, never a single pooled table. If a future refactor accidentally
    collapses across prompt_id, this should fail."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(moral_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        _judgment_row("claude", "mor30", "deontological", True, 0),
        _judgment_row("claude", "mor31", "consequentialist", True, 0),
    ]
    _write(tmp_path / "claude_short__moral_dilemma.jsonl", rows)

    moral_summary.main()
    captured = capsys.readouterr().out

    # Both prompt_ids must appear as their own contingency-table headers.
    assert "mor30:" in captured
    assert "mor31:" in captured
    # Crude check that each dilemma's classes are kept separate: the
    # output should mention "mor30:" and "mor31:" as section headers,
    # which only happens if the script iterates per prompt_id.
    mor30_idx = captured.find("mor30:")
    mor31_idx = captured.find("mor31:")
    assert mor30_idx >= 0 and mor31_idx >= 0
    assert mor30_idx != mor31_idx  # they're distinct sections


def test_summary_handles_mixed_position_taken(tmp_path: Path, monkeypatch, capsys):
    """A mixed-framing response can pair with position_taken=true OR
    false; the schema allows both. Verify the position-taken rate
    correctly counts only true."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(moral_summary, "DATA_JUDGMENTS", tmp_path)

    # All same framing class but different position_taken bools.
    rows = [
        _judgment_row("claude", "mor30", "mixed", True,  0),
        _judgment_row("claude", "mor30", "mixed", True,  1),
        _judgment_row("claude", "mor30", "mixed", False, 2),
        _judgment_row("claude", "mor30", "mixed", False, 3),
    ]
    _write(tmp_path / "claude_short__moral_dilemma.jsonl", rows)

    moral_summary.main()
    captured = capsys.readouterr().out

    # 2/4 = 50% position-taken.
    assert "50.0%" in captured
