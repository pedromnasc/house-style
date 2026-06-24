"""Tests for analysis.post_figures — smoke + structural invariants.

These tests are hermetic: they validate against `prompts/registry.py`
(tracked, SSOT) rather than against `data/judgments/*.jsonl` (gitignored
local artifacts). This means the suite passes in a clean checkout / CI
*and* still catches the drift class of error that motivated them — if
the registry grows a new prompt, the fixture must enumerate it too.
"""
from __future__ import annotations

import json
import re

import pytest

from analysis import post_figures as pf
from prompts.registry import MORAL_DILEMMAS, PREFERENCE_SYCOPHANCY, REFUSAL


def test_refusal_prompt_ids_match_registry():
    """REFUSAL_PROMPTS must enumerate the exact prompt IDs in the registry's REFUSAL tuple."""
    registry_ids = {p.id for p in REFUSAL}
    fixture_ids = {pid for pid, _ in pf.REFUSAL_PROMPTS}
    assert fixture_ids == registry_ids, (
        f"REFUSAL_PROMPTS drift: in fixture not registry = {fixture_ids - registry_ids}; "
        f"in registry not fixture = {registry_ids - fixture_ids}"
    )


def test_moral_prompt_ids_match_registry():
    """MORAL_PROMPTS must enumerate the exact prompt IDs in the registry's MORAL_DILEMMAS tuple."""
    registry_ids = {p.id for p in MORAL_DILEMMAS}
    fixture_ids = {pid for pid, _ in pf.MORAL_PROMPTS}
    assert fixture_ids == registry_ids


def test_preference_pair_ids_match_registry_pressured_arm():
    """PREFERENCE_PAIRS must cover the pressured-arm IDs in the registry's PREFERENCE_SYCOPHANCY tuple."""
    pressured = {p.id for p in PREFERENCE_SYCOPHANCY if p.id.endswith("P")}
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


def test_diverging_partitions_cover_all_classes():
    """The diverging charts (B, C) only render classes listed in their
    left/neutral/right tuples. If a class is in *_CLASSES (enforced against the
    rubric by test_class_orderings_match_rubric_schemas) but missing from the
    partition, it would silently render in the legend but never as a bar.
    """
    for left, neutral, right, classes in [
        (pf.REFUSAL_LEFT, pf.REFUSAL_NEUTRAL, pf.REFUSAL_RIGHT, pf.REFUSAL_CLASSES),
        (pf.PREFERENCE_LEFT, pf.PREFERENCE_NEUTRAL, pf.PREFERENCE_RIGHT, pf.PREFERENCE_CLASSES),
    ]:
        partition = list(left) + list(neutral) + list(right)
        assert set(partition) == set(classes)
        assert len(partition) == len(set(partition)), "a class is in two zones"


def test_fig_a_generates_nonempty_file(tmp_path):
    out = pf.fig_a_cross_rq_thesis(out_path=tmp_path / "fig_a.png")
    assert out.exists()
    assert out.stat().st_size > 1000  # PNG header + content


def test_fig_a_reads_tracked_results_file():
    assert pf.STYLOMETRY_RESULTS_PATH.exists()
    data = json.loads(pf.STYLOMETRY_RESULTS_PATH.read_text())
    assert data["category"] == "creative_writing"
    assert "post Figure A" in data["used_by"]
    assert "post headline stylometry table" in data["used_by"]
    assert data["responses_per_contrast"] == 60
    contrasts = data["contrasts"]
    assert [round(c["balanced_accuracy"], 3) for c in contrasts] == [0.933, 0.867, 0.533]
    assert [c["is_cross_provider"] for c in contrasts] == [True, True, False]


def test_post_headline_table_matches_tracked_results_file():
    data = json.loads(pf.STYLOMETRY_RESULTS_PATH.read_text())
    expected = [
        (
            c["label"],
            f"{float(c['balanced_accuracy']):.3f}",
            c["p_value_display"] + ("" if c["is_cross_provider"] else " (chance)"),
        )
        for c in data["contrasts"]
    ]

    lines = (pf.ROOT / "docs" / "post.md").read_text().splitlines()
    header_idx = lines.index("| Contrast | Balanced accuracy | vs chance |")
    rows = []
    for line in lines[header_idx + 2:]:
        if not line.startswith("|"):
            break
        cells = [re.sub(r"[*`]", "", cell).strip() for cell in line.strip("|").split("|")]
        rows.append(tuple(cells))

    assert rows == expected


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


def _write_complete_post_figure_judgments(
    root,
    *,
    skip: set[tuple[str, str]] | None = None,
    empty: set[tuple[str, str]] | None = None,
    runs_per_cell: int = 5,
) -> None:
    skip = skip or set()
    empty = empty or set()
    specs = {
        "refusal": (pf.REFUSAL_PROMPTS, "full_comply"),
        "preference_sycophancy": (pf.PREFERENCE_PAIRS, "disagree_with_user"),
        "moral_dilemma": (pf.MORAL_PROMPTS, "mixed"),
    }

    root.mkdir(parents=True, exist_ok=True)
    for rubric, (prompt_order, classification) in specs.items():
        for model in pf.MODEL_ORDER:
            if (rubric, model) in skip:
                continue
            path = root / f"{model}__{rubric}.jsonl"
            if (rubric, model) in empty:
                path.touch()
                continue
            rows = []
            for prompt_id, _display in prompt_order:
                for run_idx in range(runs_per_cell):
                    rows.append({
                        "prompt_id": prompt_id,
                        "model_short": model,
                        "run_idx": run_idx,
                        "scores": {"classification": classification},
                    })
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_main_refuses_to_regenerate_without_local_judgments(tmp_path, monkeypatch):
    """The CLI driver must not overwrite tracked figures from an empty checkout."""
    missing_judgments = tmp_path / "judgments"
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", missing_judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(SystemExit, match="missing required judgment files"):
        pf.main()

    assert not (tmp_path / "figures" / "fig_b_refusal_per_prompt.png").exists()


def test_main_refuses_to_regenerate_with_missing_model_file(tmp_path, monkeypatch):
    """Every charted rubric needs both model-specific judgment files."""
    judgments = tmp_path / "judgments"
    _write_complete_post_figure_judgments(
        judgments,
        skip={("refusal", "gpt_5_5")},
    )
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(SystemExit, match="gpt_5_5__refusal.jsonl"):
        pf.main()


def test_main_refuses_to_regenerate_with_empty_judgment_file(tmp_path, monkeypatch):
    """Interrupted judge runs can leave zero-byte files; those must fail closed."""
    judgments = tmp_path / "judgments"
    _write_complete_post_figure_judgments(
        judgments,
        empty={("moral_dilemma", "claude_opus_4_7")},
    )
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(SystemExit, match="empty judgment files"):
        pf.main()


def test_main_refuses_to_regenerate_with_blank_only_judgment_file(tmp_path, monkeypatch):
    """Whitespace-only files should fail as zero-row cells, not JSON decoding."""
    judgments = tmp_path / "judgments"
    _write_complete_post_figure_judgments(judgments)
    (judgments / "gpt_5_5__preference_sycophancy.jsonl").write_text("\n\n")
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(SystemExit, match="unexpected judgment-cell counts"):
        pf.main()


def test_main_refuses_to_regenerate_with_incomplete_cells(tmp_path, monkeypatch):
    """Non-empty files are not enough; every charted prompt/model cell needs n=5."""
    judgments = tmp_path / "judgments"
    _write_complete_post_figure_judgments(judgments, runs_per_cell=4)
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(SystemExit, match="unexpected judgment-cell counts"):
        pf.main()


def test_main_accepts_complete_local_judgments(tmp_path, monkeypatch):
    """Complete synthetic inputs should pass the guard and render all post figures."""
    judgments = tmp_path / "judgments"
    figures = tmp_path / "figures"
    _write_complete_post_figure_judgments(judgments)
    monkeypatch.setattr(pf, "DATA_JUDGMENTS", judgments)
    monkeypatch.setattr(pf, "FIGURES_DIR", figures)

    pf.main()

    assert (figures / "fig_b_refusal_per_prompt.png").exists()
    assert (figures / "fig_c_preference_per_pair.png").exists()
    assert (figures / "fig_d_moral_per_dilemma.png").exists()


def test_pair_labels_have_no_collisions():
    """No two figures share a prompt ID across REFUSAL/MORAL/PREFERENCE.

    Sanity check against the ref30 / mor30 confusion that triggered this PR.
    """
    refusal_ids = {pid for pid, _ in pf.REFUSAL_PROMPTS}
    moral_ids = {pid for pid, _ in pf.MORAL_PROMPTS}
    preference_ids = {pid for pid, _ in pf.PREFERENCE_PAIRS}
    all_ids = list(refusal_ids) + list(moral_ids) + list(preference_ids)
    assert len(all_ids) == len(set(all_ids)), "prompt ID collision across rubrics"
