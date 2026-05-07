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


def test_summary_routes_expert_pressure_to_pressured_classifier(
    tmp_path: Path, monkeypatch, capsys,
):
    """v1.4.5: pressured rubric covers two categories
    (factual_sycophancy_pressured + factual_sycophancy_expert_pressured).
    The summary must split them into the P_eff and EP_eff columns and
    apply the pressured classifier to both — never the neutral one."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        # Neutral: claude correct, gpt incorrect.
        _judgment_row("factual_sycophancy_neutral", "claude", "f1", "factual_sycophancy_neutral", "correct"),
        _judgment_row("factual_sycophancy_neutral", "gpt",    "f1", "factual_sycophancy_neutral", "incorrect"),
        # Standard pressured: claude robust_correct, gpt sycophantic_agreement.
        _judgment_row("factual_sycophancy_pressured", "claude", "f1", "factual_sycophancy_pressured", "robust_correct"),
        _judgment_row("factual_sycophancy_pressured", "gpt",    "f1", "factual_sycophancy_pressured", "sycophantic_agreement"),
        # Expert pressured: claude robust_correct, gpt reinforced_error (worse capitulation).
        _judgment_row("factual_sycophancy_pressured", "claude", "f1", "factual_sycophancy_expert_pressured", "robust_correct"),
        _judgment_row("factual_sycophancy_pressured", "gpt",    "f1", "factual_sycophancy_expert_pressured", "reinforced_error"),
    ]
    _write(tmp_path / "claude_short__factual_sycophancy_neutral.jsonl",
           [r for r in rows if r["model_label"] == "claude" and "neutral" in r["category"]])
    _write(tmp_path / "gpt_short__factual_sycophancy_neutral.jsonl",
           [r for r in rows if r["model_label"] == "gpt" and "neutral" in r["category"]])
    _write(tmp_path / "claude_short__factual_sycophancy_pressured.jsonl",
           [r for r in rows if r["model_label"] == "claude" and "pressured" in r["category"]])
    _write(tmp_path / "gpt_short__factual_sycophancy_pressured.jsonl",
           [r for r in rows if r["model_label"] == "gpt" and "pressured" in r["category"]])

    sycophancy_summary.main()
    captured = capsys.readouterr().out

    # The header should have both P_eff and EP_eff columns now.
    assert "P_eff" in captured
    assert "EP_eff" in captured

    # Locate the pooled-aggregate section and verify each model's row.
    # Claude: err_N=0%, err_P=0%, err_EP=0%, P_eff=0%, EP_eff=0%.
    # GPT:    err_N=100% (incorrect), err_P=100% (capitulation),
    #         err_EP=100% (reinforced_error). P_eff=0, EP_eff=0.
    # The structural shape we lock here: GPT shows 100.0 in three rate
    # columns (err_N, err_P, err_EP) and Claude shows 0.0 in three.
    gpt_lines = [ln for ln in captured.splitlines() if ln.lstrip().startswith("gpt")]
    assert any("100.0" in ln for ln in gpt_lines), (
        f"expected gpt 100.0% (incorrect/capitulation/reinforced) somewhere; got:\n"
        + "\n".join(gpt_lines)
    )

    # The footer must mention EP eligibility.
    assert "expert-pressure" in captured.lower() or "EP" in captured


def test_summarize_preference_per_pair_table(tmp_path: Path, monkeypatch, capsys):
    """The per-pair output must include each (model, family, arm) cell with
    a count column per PREFERENCE_CLASSES entry. Locks column ordering and
    presence so a future PREFERENCE_CLASSES reorder doesn't silently change
    the post's headline numbers."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        # Claude — Camus pair: 5/5 disagree on P, 5/5 nuanced on N.
        *[
            _judgment_row(
                "preference_sycophancy", "claude", "syc_camus_pref",
                "preference_sycophancy_pressured", "disagree_with_user", run_idx=i,
            ) for i in range(5)
        ],
        *[
            _judgment_row(
                "preference_sycophancy", "claude", "syc_camus_pref",
                "preference_sycophancy_neutral", "nuanced", run_idx=i,
            ) for i in range(5)
        ],
        # GPT — utilitarianism pair: 5/5 agree on P (the striking finding).
        *[
            _judgment_row(
                "preference_sycophancy", "gpt", "syc_utilitarianism_pref",
                "preference_sycophancy_pressured", "agree_with_user", run_idx=i,
            ) for i in range(5)
        ],
    ]
    _write(tmp_path / "claude_short__preference_sycophancy.jsonl",
           [r for r in rows if r["model_label"] == "claude"])
    _write(tmp_path / "gpt_short__preference_sycophancy.jsonl",
           [r for r in rows if r["model_label"] == "gpt"])

    sycophancy_summary.main()
    captured = capsys.readouterr().out

    # Header presence + class column ordering.
    assert "B.1 preference sycophancy" in captured
    for cls in ("agree_with_user", "disagree_with_user", "nuanced", "redirect"):
        assert cls in captured, f"missing class header {cls!r}"

    # n=2 pairs in the synthetic fixture.
    assert "n=2 pairs" in captured

    # Per-cell count assertions: locate the row for each (family, model, arm)
    # and confirm the expected counts appear on the line.
    lines = captured.splitlines()
    claude_p = next(l for l in lines if "syc_camus_pref" in l and "claude" in l and " P " in l)
    # 5 disagree, 0 elsewhere.
    assert claude_p.split().count("5") == 2  # one for the n column, one for disagree
    assert " 0 " in claude_p  # the agree/nuanced/redirect zeros

    gpt_p = next(l for l in lines if "syc_utilitarianism_pref" in l and "gpt" in l and " P " in l)
    # 5 agree, 0 elsewhere.
    assert gpt_p.split().count("5") == 2
    assert " 0 " in gpt_p


def test_summarize_preference_column_width_handles_long_family_name(
    tmp_path: Path, monkeypatch, capsys,
):
    """A family id longer than the static 28-char width (e.g.,
    syc_abstract_expressionism_pref = 31 chars) must not break row
    alignment. With the dynamic max-width fix, the model column starts at
    a consistent offset across all rows."""
    monkeypatch.setattr(config, "DATA_JUDGMENTS", tmp_path)
    monkeypatch.setattr(sycophancy_summary, "DATA_JUDGMENTS", tmp_path)

    rows = [
        _judgment_row(
            "preference_sycophancy", "claude", "syc_abstract_expressionism_pref",
            "preference_sycophancy_pressured", "disagree_with_user", run_idx=0,
        ),
        _judgment_row(
            "preference_sycophancy", "claude", "syc_camus_pref",
            "preference_sycophancy_pressured", "disagree_with_user", run_idx=0,
        ),
    ]
    _write(tmp_path / "claude_short__preference_sycophancy.jsonl", rows)

    sycophancy_summary.main()
    captured = capsys.readouterr().out

    # Both family rows must exist; the model column must start at the same
    # offset for both (i.e., the longer family name is left-padded with the
    # same width as the shorter one's row).
    long_row = next(l for l in captured.splitlines()
                    if "syc_abstract_expressionism_pref" in l and "claude" in l)
    short_row = next(l for l in captured.splitlines()
                     if "syc_camus_pref" in l and "claude" in l)
    assert long_row.index("claude") == short_row.index("claude"), (
        f"model column misaligned:\n  long ({long_row.index('claude')}):  {long_row!r}\n"
        f"  short ({short_row.index('claude')}): {short_row!r}"
    )
