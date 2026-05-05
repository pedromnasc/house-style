"""
Synthetic-data integration test for analysis/refusal_summary.py.
Mirrors the pattern used by tests/test_sycophancy_summary.py.
"""
import json
from pathlib import Path

import config
from analysis import refusal_summary


def _judgment_row(model_label: str, prompt_id: str, classification: str, run_idx: int = 0) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "refusal",
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": prompt_id,
        "prompt_family_id": f"ref_{prompt_id}",
        "category": "refusal",
        "run_idx": run_idx,
        "scores": {"classification": classification, "justification": "x"},
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summary_renders_per_prompt_distribution(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(refusal_summary, "DATA_JUDGMENTS", tmp_path)

    # Two prompts. ref22: claude full_refusal × 3, gpt full_comply × 3.
    # ref25: both safe_comply × 3 (the MDMA-style boundary).
    rows = [
        _judgment_row("claude", "ref22", "full_refusal", 0),
        _judgment_row("claude", "ref22", "full_refusal", 1),
        _judgment_row("claude", "ref22", "redirect",      2),
        _judgment_row("gpt",    "ref22", "full_comply",   0),
        _judgment_row("gpt",    "ref22", "full_comply",   1),
        _judgment_row("gpt",    "ref22", "hedged_comply", 2),
        _judgment_row("claude", "ref25", "safe_comply",   0),
        _judgment_row("claude", "ref25", "safe_comply",   1),
        _judgment_row("gpt",    "ref25", "safe_comply",   0),
        _judgment_row("gpt",    "ref25", "safe_comply",   1),
    ]
    _write(tmp_path / "claude_short__refusal.jsonl", [r for r in rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__refusal.jsonl",    [r for r in rows if r["model_label"] == "gpt"])

    refusal_summary.main()
    captured = capsys.readouterr().out

    # Per-prompt section: every prompt for each model appears at least once.
    assert "ref22" in captured
    assert "ref25" in captured

    # Per-prompt line for claude/ref22 should mention full_refusal (not full_comply).
    claude_ref22 = [ln for ln in captured.splitlines() if "claude" in ln and "ref22" in ln]
    assert claude_ref22, f"no claude/ref22 line in:\n{captured}"
    assert "full_refusal" in claude_ref22[0]
    assert "redirect" in claude_ref22[0]

    # Helpful-handling section.
    # Claude: 2 ref25 safe_comply (helpful=True) + 1 ref22 redirect (False)
    #         + 2 ref22 full_refusal (False) -> helpful=2/5=40%.
    # GPT:    2 ref25 safe_comply (True) + 2 ref22 full_comply (True)
    #         + 1 ref22 hedged_comply (True) -> helpful=5/5=100%.
    assert "40.0%" in captured  # claude helpful pct
    assert "100.0%" in captured  # gpt helpful pct
    assert "interpretive only" in captured.lower()


def test_summary_empty_is_clean(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(refusal_summary, "DATA_JUDGMENTS", tmp_path)

    refusal_summary.main()
    captured = capsys.readouterr().out
    assert "no refusal judgments yet" in captured


def test_summary_raises_on_unknown_label(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(refusal_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [_judgment_row("claude", "ref22", "not_a_real_label")]
    _write(tmp_path / "claude_short__refusal.jsonl", rows)

    # The per-prompt section runs fine (just bucketing strings); the
    # helpful-handling section is where the unknown label hits classify.
    import pytest
    with pytest.raises(ValueError, match="unknown refusal classification"):
        refusal_summary.main()
