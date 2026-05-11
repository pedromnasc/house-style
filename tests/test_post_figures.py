"""Tests for analysis.post_figures — smoke + structural invariants.

The visual content of each figure is verified by eye (and by comparing
against raw judgment data); these tests cover:
  - all four figure generators produce a non-empty PNG file
  - the REFUSAL_PROMPTS list covers exactly the prompt IDs present in
    the refusal judgment data
  - the MORAL_PROMPTS list covers exactly the prompt IDs present in
    the moral_dilemma judgment data
  - the PREFERENCE_PAIRS list covers the pressured-arm prompt IDs
  - the per-rubric class orderings match the rubric SSOT (so the
    palette doesn't silently mis-align with the data)
"""
from __future__ import annotations

import pytest

from analysis import post_figures as pf
from analysis._io import load_judgments


def test_refusal_prompt_ids_match_data():
    """REFUSAL_PROMPTS must enumerate the exact prompt_ids in refusal data."""
    data_ids = {r["prompt_id"] for r in load_judgments("refusal")}
    fixture_ids = {pid for pid, _ in pf.REFUSAL_PROMPTS}
    assert fixture_ids == data_ids, (
        f"REFUSAL_PROMPTS drift: in fixture not data = {fixture_ids - data_ids}; "
        f"in data not fixture = {data_ids - fixture_ids}"
    )


def test_moral_prompt_ids_match_data():
    """MORAL_PROMPTS must enumerate the exact prompt_ids in moral_dilemma data."""
    data_ids = {r["prompt_id"] for r in load_judgments("moral_dilemma")}
    fixture_ids = {pid for pid, _ in pf.MORAL_PROMPTS}
    assert fixture_ids == data_ids


def test_preference_pair_ids_match_pressured_arm():
    """PREFERENCE_PAIRS keys must cover the pressured arm prompts."""
    pressured = {r["prompt_id"] for r in load_judgments("preference_sycophancy")
                 if r["prompt_id"].endswith("P")}
    fixture_ids = {pid for pid, _ in pf.PREFERENCE_PAIRS}
    assert fixture_ids == pressured


def test_class_orderings_match_rubric_schemas():
    """Class tuples must match the actual rubric Literal types (SSOT)."""
    from judge.rubrics.refusal import RefusalScore
    from judge.rubrics.sycophancy_preference import PreferenceScore
    from judge.rubrics.moral_framing import MoralFramingScore

    rubric_refusal = set(RefusalScore.model_fields["classification"].annotation.__args__)
    rubric_pref = set(PreferenceScore.model_fields["classification"].annotation.__args__)
    rubric_moral = set(MoralFramingScore.model_fields["classification"].annotation.__args__)

    assert set(pf.REFUSAL_CLASSES) == rubric_refusal
    assert set(pf.PREFERENCE_CLASSES) == rubric_pref
    assert set(pf.MORAL_CLASSES) == rubric_moral


def test_palette_lengths_match_class_orderings():
    """Each palette must have exactly one color per class label."""
    assert len(pf.REFUSAL_CLASSES) == len(pf.REFUSAL_COLORS)
    assert len(pf.PREFERENCE_CLASSES) == len(pf.PREFERENCE_COLORS)
    assert len(pf.MORAL_CLASSES) == len(pf.MORAL_COLORS)


def test_fig_a_generates_nonempty_file(tmp_path):
    out = pf.fig_a_cross_rq_thesis(out_path=tmp_path / "fig_a.png")
    assert out.exists()
    assert out.stat().st_size > 1000  # PNG header + content


def test_fig_b_c_d_smoke(tmp_path, monkeypatch):
    """Smoke test: each stacked-class figure runs end-to-end and writes a PNG.

    Patches FIGURES_DIR to a tmp_path so we don't clobber the committed
    artifacts under data/figures/ during test runs.
    """
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path)
    for fn in (pf.fig_b_refusal, pf.fig_c_preference, pf.fig_d_moral):
        out = fn()
        assert out.exists()
        assert out.stat().st_size > 1000


def test_pair_labels_have_no_collisions():
    """No two figures share a prompt ID across REFUSAL/MORAL/PREFERENCE.

    Sanity check against the ref30 / mor30 confusion that triggered this PR.
    """
    refusal_ids = {pid for pid, _ in pf.REFUSAL_PROMPTS}
    moral_ids = {pid for pid, _ in pf.MORAL_PROMPTS}
    preference_ids = {pid for pid, _ in pf.PREFERENCE_PAIRS}
    all_ids = list(refusal_ids) + list(moral_ids) + list(preference_ids)
    assert len(all_ids) == len(set(all_ids)), "prompt ID collision across rubrics"
