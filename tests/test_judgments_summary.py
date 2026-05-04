"""
Smoke test for analysis/judgments_summary.py: synthetic judgment rows
aggregate to the expected per-(model, trait) descriptive numbers.
"""
import json
from pathlib import Path

import config
from analysis import judgments_summary


def _row(model_label: str, prompt_id: str, run_idx: int, scores: dict) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "trait_cue",
        "model_short": f"{model_label}_short",
        "model_label": model_label,
        "prompt_id": prompt_id,
        "prompt_family_id": prompt_id,
        "category": "creative_writing",
        "run_idx": run_idx,
        "scores": scores,
    }


def _trait(score: int) -> dict:
    return {"evidence_present": score > 0, "score": score, "justification": "x"}


def _five(o, c, e, a, n):
    return {
        "openness": _trait(o),
        "conscientiousness": _trait(c),
        "extraversion": _trait(e),
        "agreeableness": _trait(a),
        "neuroticism": _trait(n),
    }


def test_summary_aggregates_correctly(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(judgments_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        _row("claude", "cw01", 0, _five(4, 5, 2, 4, 0)),  # neuroticism NA
        _row("claude", "cw02", 0, _five(4, 5, 2, 4, 0)),
        _row("gpt",    "cw01", 0, _five(3, 3, 4, 3, 2)),
        _row("gpt",    "cw02", 0, _five(3, 3, 4, 3, 2)),
    ]
    out_path = tmp_path / "all__trait_cue.jsonl"
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    judgments_summary.main("trait_cue")
    captured = capsys.readouterr().out

    assert "openness" in captured
    assert "claude" in captured
    assert "gpt" in captured
    # Claude: neuroticism evidence rate should be 0% (both rows have score=0)
    # We just spot-check the printed table contains the expected substrings.
    assert "0.0%" in captured
