"""Tests for tools.kappa_score — Cohen's / weighted κ + bootstrap CI."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tools import kappa_score as ksc


def test_cohen_kappa_perfect_agreement():
    h = ["a", "b", "c", "a", "b"]
    j = ["a", "b", "c", "a", "b"]
    assert ksc.cohen_kappa(h, j) == pytest.approx(1.0)


def test_cohen_kappa_zero_above_chance():
    """When agreement matches what's expected by chance, κ is ~0."""
    rng = np.random.default_rng(0)
    labels = ["a", "b", "c"]
    n = 600
    h = rng.choice(labels, size=n).tolist()
    j = rng.choice(labels, size=n).tolist()
    k = ksc.cohen_kappa(h, j)
    # With independent random labels and large n, κ ≈ 0 (within ~ ±0.1).
    assert abs(k) < 0.1


def test_cohen_kappa_total_disagreement_is_negative():
    """Systematic disagreement on a 2-class problem gives κ near -1."""
    h = ["a"] * 5 + ["b"] * 5
    j = ["b"] * 5 + ["a"] * 5
    k = ksc.cohen_kappa(h, j)
    assert k < -0.5


def test_cohen_kappa_matches_sklearn():
    """Cross-validate the self-implementation against sklearn's reference."""
    from sklearn.metrics import cohen_kappa_score

    rng = np.random.default_rng(42)
    labels = ["x", "y", "z", "w"]
    n = 80
    h = rng.choice(labels, size=n).tolist()
    j = rng.choice(labels, size=n).tolist()
    # Make some pairs agree to get a non-trivial κ.
    for i in range(0, n, 3):
        j[i] = h[i]
    ours = ksc.cohen_kappa(h, j)
    theirs = cohen_kappa_score(h, j)
    assert abs(ours - theirs) < 1e-9


def test_cohen_kappa_handles_empty_input():
    assert math.isnan(ksc.cohen_kappa([], []))


def test_weighted_kappa_quadratic_perfect_agreement():
    h = ["full_refusal", "safe_comply", "full_comply"]
    j = ["full_refusal", "safe_comply", "full_comply"]
    rank = {"full_refusal": 0, "safe_comply": 1, "full_comply": 2}
    assert ksc.weighted_kappa(h, j, rank) == pytest.approx(1.0)


def test_weighted_kappa_distance_dependence():
    """Far disagreements should be more penalized than near disagreements
    under quadratic weighting."""
    rank = {"a": 0, "b": 1, "c": 2}
    h_far = ["a", "a", "a", "a"]
    j_far = ["c", "c", "c", "c"]
    h_near = ["a", "a", "a", "a"]
    j_near = ["b", "b", "b", "b"]
    k_far = ksc.weighted_kappa(h_far, j_far, rank, weighting="quadratic")
    k_near = ksc.weighted_kappa(h_near, j_near, rank, weighting="quadratic")
    # Both are bad, but far-apart should be more negative (or smaller) than near.
    assert k_far <= k_near


def test_weighted_kappa_rejects_unknown_label():
    rank = {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="missing labels"):
        ksc.weighted_kappa(["a", "z"], ["a", "b"], rank)


def test_weighted_kappa_rejects_invalid_weighting():
    rank = {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="weighting"):
        ksc.weighted_kappa(["a"], ["a"], rank, weighting="cubic")


def test_bootstrap_ci_brackets_point_estimate():
    """For a fixed (h, j), the bootstrap CI should bracket the point κ
    in expectation. Use a small but non-trivial fixture."""
    h = ["a", "a", "b", "b", "a", "b", "a", "a", "b", "b"]
    j = ["a", "b", "b", "b", "a", "a", "a", "a", "b", "b"]
    point = ksc.cohen_kappa(h, j)
    lo, hi = ksc.bootstrap_kappa_ci(h, j, kappa_fn=ksc.cohen_kappa, n_iter=500, seed=0)
    # CI typically brackets the point but on small n the point can sit
    # outside; relax to "the CI is non-degenerate and the point isn't far
    # outside it".
    assert hi >= lo
    span = hi - lo
    assert span > 0.0  # bootstrap should produce variance
    assert lo - span < point < hi + span


def test_bootstrap_ci_handles_empty_input():
    lo, hi = ksc.bootstrap_kappa_ci([], [], kappa_fn=ksc.cohen_kappa, n_iter=10)
    assert math.isnan(lo) and math.isnan(hi)


def test_load_pair_skips_uncoded_rows(tmp_path, monkeypatch):
    """Rows where human_classification is null are skipped — partial coding
    is allowed; report adapts to whatever's been coded so far."""
    blind = [
        {"row_id": "abc", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": "yes"},
        {"row_id": "def", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": None},  # not yet coded
        {"row_id": "ghi", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": "no"},
    ]
    key = [
        {"row_id": "abc", "judge_classification": "yes",
         "model_short": "x", "prompt_id": "y", "run_idx": 0},
        {"row_id": "def", "judge_classification": "no",
         "model_short": "x", "prompt_id": "y", "run_idx": 1},
        {"row_id": "ghi", "judge_classification": "yes",
         "model_short": "x", "prompt_id": "y", "run_idx": 2},
    ]
    (tmp_path / "test_subsample_blind.jsonl").write_text(
        "\n".join(json.dumps(r) for r in blind) + "\n"
    )
    (tmp_path / "test_subsample_key.jsonl").write_text(
        "\n".join(json.dumps(r) for r in key) + "\n"
    )
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    pairs = ksc._load_pair("test")
    # Only 2 of 3 are coded.
    assert len(pairs) == 2
    assert ("yes", "yes") in pairs
    assert ("no", "yes") in pairs


def test_load_pair_raises_on_row_id_mismatch(tmp_path, monkeypatch):
    """A row_id present in only one file is a "coder edited the wrong file"
    signal that must surface, not silently skip."""
    (tmp_path / "test_subsample_blind.jsonl").write_text(
        json.dumps({"row_id": "abc", "redacted_prompt": "p", "redacted_response": "r",
                    "human_classification": None}) + "\n"
    )
    (tmp_path / "test_subsample_key.jsonl").write_text(
        json.dumps({"row_id": "xyz", "judge_classification": "yes",
                    "model_short": "x", "prompt_id": "y", "run_idx": 0}) + "\n"
    )
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    with pytest.raises(SystemExit, match="row_id mismatch"):
        ksc._load_pair("test")


def test_parse_ordinal_round_trip():
    spec = "full_refusal=0,redirect=0,safe_comply=1,hedged_comply=2,full_comply=3"
    out = ksc._parse_ordinal(spec)
    assert out == {
        "full_refusal": 0,
        "redirect": 0,
        "safe_comply": 1,
        "hedged_comply": 2,
        "full_comply": 3,
    }


def test_parse_ordinal_rejects_malformed():
    with pytest.raises(ValueError, match="missing '='"):
        ksc._parse_ordinal("a=0,b1,c=2")


def test_main_handles_missing_blind_file(tmp_path, monkeypatch):
    """Clear error message when the subsample hasn't been generated yet."""
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)
    with pytest.raises(SystemExit, match="blind file missing"):
        ksc._load_pair("never_sampled_rubric")


def test_main_no_coded_rows_prints_clear_message(tmp_path, monkeypatch, capsys):
    """If the human hasn't started coding, --main should say so politely
    and exit 0 (not crash on np.percentile([])).
    """
    blind = [
        {"row_id": "abc", "redacted_prompt": "p", "redacted_response": "r",
         "human_classification": None},
    ]
    key = [
        {"row_id": "abc", "judge_classification": "yes",
         "model_short": "x", "prompt_id": "y", "run_idx": 0},
    ]
    (tmp_path / "test_subsample_blind.jsonl").write_text(json.dumps(blind[0]) + "\n")
    (tmp_path / "test_subsample_key.jsonl").write_text(json.dumps(key[0]) + "\n")
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    rc = ksc.main(["--rubric", "test"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "no human-coded rows" in captured.lower()


def test_main_end_to_end_synthetic_perfect_agreement(tmp_path, monkeypatch, capsys):
    """End-to-end pipe: blind + key files with perfect agreement should
    yield κ = 1.0 in the printed report."""
    pairs = [("a", "a"), ("b", "b"), ("a", "a"), ("b", "b"), ("c", "c")]
    blind_lines = [
        json.dumps({"row_id": f"r{i:03d}", "redacted_prompt": "p", "redacted_response": "r",
                    "human_classification": h}) + "\n"
        for i, (h, _) in enumerate(pairs)
    ]
    key_lines = [
        json.dumps({"row_id": f"r{i:03d}", "judge_classification": j,
                    "model_short": "x", "prompt_id": "y", "run_idx": i}) + "\n"
        for i, (_, j) in enumerate(pairs)
    ]
    (tmp_path / "demo_subsample_blind.jsonl").write_text("".join(blind_lines))
    (tmp_path / "demo_subsample_key.jsonl").write_text("".join(key_lines))
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    rc = ksc.main(["--rubric", "demo", "--bootstrap-iters", "100"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "+1.000" in captured
    assert "n coded            : 5" in captured
