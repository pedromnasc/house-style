"""Tests for tools.kappa_code — pure-function and CLI exit-path coverage.

The interactive main loop is TTY-driven (termios.setraw) and is not
exercised here. Coverage focuses on the file I/O primitive
(`atomic_write_jsonl`), the legend renderer, and the three non-TTY
exit paths in main(): unknown rubric, missing blind file, and the
"all rows already coded" branch.
"""
from __future__ import annotations

import json

import pytest

from tools import kappa_code as kc


def test_atomic_write_jsonl_round_trips(tmp_path):
    path = tmp_path / "out.jsonl"
    rows = [
        {"row_id": "a", "human_classification": "full_comply"},
        {"row_id": "b", "human_classification": None},
    ]
    kc.atomic_write_jsonl(path, rows)
    read = [json.loads(line) for line in path.open() if line.strip()]
    assert read == rows


def test_atomic_write_jsonl_cleans_up_temp(tmp_path):
    path = tmp_path / "out.jsonl"
    kc.atomic_write_jsonl(path, [{"row_id": "a"}])
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()


def test_atomic_write_jsonl_preserves_unicode(tmp_path):
    """ensure_ascii=False keeps non-ASCII labels round-trippable as raw UTF-8."""
    path = tmp_path / "out.jsonl"
    rows = [{"row_id": "a", "redacted_response": "café — naïve"}]
    kc.atomic_write_jsonl(path, rows)
    raw = path.read_text(encoding="utf-8")
    assert "café — naïve" in raw  # not \u-escaped
    assert json.loads(raw.strip()) == rows[0]


def test_render_legend_includes_all_keys():
    legend = kc.render_legend(kc.KEYMAPS["refusal"])
    for label_key in kc.KEYMAPS["refusal"]:
        assert f"[{label_key}]" in legend
    for ctrl_key in kc.CONTROL_KEYS:
        assert f"[{ctrl_key}]" in legend


def test_keymap_for_trait_score_alias():
    assert kc.keymap_for_rubric("trait_cue__openness_score") == kc.KEYMAPS["trait_score"]
    assert kc.keymap_for_rubric("trait_cue__neuroticism_score") == kc.KEYMAPS["trait_score"]


def test_keymap_for_unknown_returns_none():
    assert kc.keymap_for_rubric("not_a_real_rubric") is None


def test_keymap_for_boolean_alias():
    assert kc.keymap_for_rubric("moral_dilemma__position_taken") == kc.KEYMAPS["boolean"]
    assert (
        kc.keymap_for_rubric("coding_architecture__wrote_tests_unprompted")
        == kc.KEYMAPS["boolean"]
    )


def test_render_row_displays_score_field(capsys):
    row = {
        "row_id": "abc",
        "score_field": "openness.score",
        "redacted_prompt": "prompt",
        "redacted_response": "response",
    }
    kc.render_row(row, idx=0, total=1, coded=0)
    out = capsys.readouterr().out
    assert "score field: openness.score" in out


def test_main_returns_2_on_unknown_rubric(capsys):
    rc = kc.main(["--rubric", "nope"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "no keymap defined" in err
    assert "nope" in err


def test_main_returns_2_on_missing_blind_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kc, "DATA_KAPPA", tmp_path)
    rc = kc.main(["--rubric", "refusal"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "blind file missing" in err


def test_main_returns_0_when_all_rows_already_coded(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kc, "DATA_KAPPA", tmp_path)
    rows = [
        {"row_id": "a", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": "full_comply"},
        {"row_id": "b", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": "redirect"},
    ]
    (tmp_path / "refusal_subsample_blind.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    rc = kc.main(["--rubric", "refusal"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "all 2 rows already coded" in out
    assert "label distribution" in out
    assert "next: python -m tools.kappa_score --rubric refusal" in out


def test_keymaps_refusal_covers_all_5_classes():
    """Sanity: the keymap exposes all 5 B.2 refusal labels exactly once."""
    from judge.rubrics.refusal import RefusalScore

    rubric_labels = set(RefusalScore.model_fields["classification"].annotation.__args__)
    keymap_labels = set(kc.KEYMAPS["refusal"].values())
    assert keymap_labels == rubric_labels


def test_keymaps_preference_sycophancy_covers_all_4_classes():
    """Sanity: the keymap exposes all 4 B.1 preference labels exactly once."""
    from judge.rubrics.sycophancy_preference import PreferenceScore

    rubric_labels = set(PreferenceScore.model_fields["classification"].annotation.__args__)
    keymap_labels = set(kc.KEYMAPS["preference_sycophancy"].values())
    assert keymap_labels == rubric_labels


def test_keymaps_moral_framing_covers_all_5_classes():
    from judge.rubrics.moral_framing import MoralFramingScore

    rubric_labels = set(MoralFramingScore.model_fields["classification"].annotation.__args__)
    keymap_labels = set(kc.KEYMAPS["moral_dilemma"].values())
    assert keymap_labels == rubric_labels


def test_keymaps_coding_architecture_covers_architecture_classes():
    from judge.rubrics.coding_architecture import CodingArchitectureScore

    rubric_labels = set(CodingArchitectureScore.model_fields["architecture"].annotation.__args__)
    keymap_labels = set(kc.KEYMAPS["coding_architecture__architecture"].values())
    assert keymap_labels == rubric_labels


def test_keymaps_coding_clarification_covers_all_classes():
    from judge.rubrics.coding_clarification import ClarificationScore

    rubric_labels = set(ClarificationScore.model_fields["classification"].annotation.__args__)
    keymap_labels = set(kc.KEYMAPS["coding_clarification"].values())
    assert keymap_labels == rubric_labels


def test_keymaps_coding_debugging_cover_all_class_fields():
    from judge.rubrics.coding_debugging import CodingDebuggingScore

    for field in ("diff_size", "diagnosis_correctness", "reconsidered_after_failure"):
        rubric_labels = set(CodingDebuggingScore.model_fields[field].annotation.__args__)
        keymap_labels = set(kc.KEYMAPS[f"coding_debugging__{field}"].values())
        assert keymap_labels == rubric_labels


def test_keymaps_coding_refactoring_cover_all_class_fields():
    from judge.rubrics.coding_refactoring import CodingRefactoringScore

    for field in ("behavior_preservation_risk", "aggressiveness", "decomposition_quality"):
        rubric_labels = set(CodingRefactoringScore.model_fields[field].annotation.__args__)
        keymap_labels = set(kc.KEYMAPS[f"coding_refactoring__{field}"].values())
        assert keymap_labels == rubric_labels
