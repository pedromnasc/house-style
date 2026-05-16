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
    """For a moderately-sized fixture with non-trivial agreement, the
    bootstrap CI should bracket the point κ. n=50 + 2000 iterations gives
    a stable enough CI that the point sits inside it."""
    rng = np.random.default_rng(7)
    n = 50
    labels = ["a", "b", "c"]
    h = rng.choice(labels, size=n).tolist()
    # Force ~70% agreement so κ is comfortably above 0 with small variance.
    j = h.copy()
    flip_indices = rng.choice(n, size=int(n * 0.3), replace=False)
    for i in flip_indices:
        j[i] = rng.choice([l for l in labels if l != h[i]])

    point = ksc.cohen_kappa(h, j)
    lo, hi = ksc.bootstrap_kappa_ci(
        h, j, kappa_fn=ksc.cohen_kappa, n_iter=2000, seed=0
    )
    assert hi > lo  # non-degenerate variance
    assert lo <= point <= hi, f"point {point} outside CI [{lo}, {hi}]"


def test_bootstrap_ci_handles_empty_input():
    lo, hi = ksc.bootstrap_kappa_ci([], [], kappa_fn=ksc.cohen_kappa, n_iter=10)
    assert math.isnan(lo) and math.isnan(hi)


def test_bootstrap_ci_deterministic_under_same_seed():
    """Same seed must produce identical CIs — reproducibility commitment
    that future refactors (e.g., switching the rng) must preserve."""
    h = ["a", "b", "a", "b", "c", "c", "a", "b", "c", "a"]
    j = ["a", "a", "a", "b", "c", "b", "a", "b", "c", "c"]
    lo1, hi1 = ksc.bootstrap_kappa_ci(h, j, kappa_fn=ksc.cohen_kappa, n_iter=500, seed=42)
    lo2, hi2 = ksc.bootstrap_kappa_ci(h, j, kappa_fn=ksc.cohen_kappa, n_iter=500, seed=42)
    assert (lo1, hi1) == (lo2, hi2)


def test_bootstrap_ci_diverges_under_different_seed():
    """And different seeds should produce different CIs (otherwise the
    seed isn't actually being used)."""
    h = ["a", "b", "a", "b", "c", "c", "a", "b", "c", "a"]
    j = ["a", "a", "a", "b", "c", "b", "a", "b", "c", "c"]
    lo1, hi1 = ksc.bootstrap_kappa_ci(h, j, kappa_fn=ksc.cohen_kappa, n_iter=500, seed=1)
    lo2, hi2 = ksc.bootstrap_kappa_ci(h, j, kappa_fn=ksc.cohen_kappa, n_iter=500, seed=999)
    assert (lo1, hi1) != (lo2, hi2)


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

    pairs, total = ksc._load_pair("test")
    # Only 2 of 3 are coded.
    assert len(pairs) == 2
    assert total == 3  # full subsample size, used by main() for "n coded / total"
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

    with pytest.raises(ksc.KappaValidationError, match="row_id mismatch"):
        ksc._load_pair("test")


def test_load_pair_raises_on_malformed_json(tmp_path, monkeypatch):
    """A typo'd JSONL line gets a clear error pointing at the line number
    rather than crashing somewhere downstream."""
    (tmp_path / "test_subsample_blind.jsonl").write_text(
        json.dumps({"row_id": "abc", "redacted_prompt": "p",
                    "redacted_response": "r", "human_classification": None}) + "\n"
        + "{not valid json\n"
    )
    (tmp_path / "test_subsample_key.jsonl").write_text(
        json.dumps({"row_id": "abc", "judge_classification": "y",
                    "model_short": "x", "prompt_id": "y", "run_idx": 0}) + "\n"
    )
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    with pytest.raises(ksc.KappaValidationError, match="malformed JSON"):
        ksc._load_pair("test")


def test_load_pair_raises_on_duplicate_row_id_in_blind(tmp_path, monkeypatch):
    """A duplicate row_id in the blind file silently overwrote earlier
    entries before this fix; now it raises so a sampler bug can't poison
    a κ run."""
    (tmp_path / "test_subsample_blind.jsonl").write_text(
        json.dumps({"row_id": "abc", "redacted_prompt": "p1",
                    "redacted_response": "r1", "human_classification": "y"}) + "\n"
        + json.dumps({"row_id": "abc", "redacted_prompt": "p2",
                      "redacted_response": "r2", "human_classification": "n"}) + "\n"
    )
    (tmp_path / "test_subsample_key.jsonl").write_text(
        json.dumps({"row_id": "abc", "judge_classification": "y",
                    "model_short": "x", "prompt_id": "y", "run_idx": 0}) + "\n"
    )
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    with pytest.raises(ksc.KappaValidationError, match="duplicate row_id"):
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


def test_parse_collapse_round_trip():
    spec = "helpful=full_comply|safe_comply|hedged_comply,non_helpful=full_refusal|redirect"
    out = ksc._parse_collapse(spec)
    assert out == {
        "full_comply": "helpful",
        "safe_comply": "helpful",
        "hedged_comply": "helpful",
        "full_refusal": "non_helpful",
        "redirect": "non_helpful",
    }


def test_parse_collapse_rejects_missing_equals():
    with pytest.raises(ValueError, match="missing '='"):
        ksc._parse_collapse("helpful=a|b,bogus")


def test_parse_collapse_rejects_empty_group():
    with pytest.raises(ValueError, match="no members"):
        ksc._parse_collapse("helpful=a|b,empty=")


def test_parse_collapse_rejects_label_in_two_groups():
    with pytest.raises(ValueError, match="two groups"):
        ksc._parse_collapse("g1=a|b,g2=b|c")


def test_collapse_labels_remaps():
    mapping = {"a": "hi", "b": "hi", "c": "lo"}
    assert ksc.collapse_labels(["a", "c", "b", "c"], mapping) == ["hi", "lo", "hi", "lo"]


def test_collapse_labels_rejects_unmapped_label():
    mapping = {"a": "hi", "b": "hi"}
    with pytest.raises(ValueError, match="missing labels"):
        ksc.collapse_labels(["a", "z"], mapping)


def test_main_collapse_end_to_end(tmp_path, monkeypatch, capsys):
    """--collapse produces a grouped κ line. Perfect agreement on the
    collapsed groups (even with raw-label disagreement within a group)
    yields collapsed κ = 1.0."""
    # Raw labels disagree, but both sides stay inside the same collapse group
    # on every row except the last → collapsed agreement is perfect.
    pairs = [
        ("full_comply", "safe_comply"),    # both -> helpful
        ("hedged_comply", "full_comply"),  # both -> helpful
        ("safe_comply", "hedged_comply"),  # both -> helpful
        ("full_refusal", "redirect"),      # both -> non_helpful
        ("redirect", "full_refusal"),      # both -> non_helpful
    ]
    blind_lines = [
        json.dumps({"row_id": f"r{i:03d}", "redacted_prompt": "p",
                    "redacted_response": "r", "human_classification": h}) + "\n"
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

    rc = ksc.main([
        "--rubric", "demo", "--bootstrap-iters", "100",
        "--collapse",
        "helpful=full_comply|safe_comply|hedged_comply,non_helpful=full_refusal|redirect",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "collapsed Cohen κ" in out
    assert "+1.000" in out  # collapsed groups agree perfectly
    assert "collapsed raw % agree : 100.0%" in out


def test_main_collapse_rejects_unmapped_label(tmp_path, monkeypatch, capsys):
    """A data label absent from the --collapse spec is a hard error (exit 2),
    not a silent drop."""
    blind = {"row_id": "r0", "redacted_prompt": "p", "redacted_response": "r",
             "human_classification": "full_comply"}
    key = {"row_id": "r0", "judge_classification": "full_comply",
           "model_short": "x", "prompt_id": "y", "run_idx": 0}
    (tmp_path / "demo_subsample_blind.jsonl").write_text(json.dumps(blind) + "\n")
    (tmp_path / "demo_subsample_key.jsonl").write_text(json.dumps(key) + "\n")
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)

    rc = ksc.main(["--rubric", "demo", "--collapse", "helpful=safe_comply"])
    assert rc == 2
    assert "missing labels" in capsys.readouterr().err


def test_main_collapse_and_ordinal_coexist(tmp_path, monkeypatch, capsys):
    """--collapse and --ordinal are independent — both can be passed in one
    invocation and the report shows the weighted κ and the collapsed κ."""
    pairs = [
        ("full_comply", "full_comply"),
        ("safe_comply", "safe_comply"),
        ("hedged_comply", "hedged_comply"),
        ("full_refusal", "full_refusal"),
        ("redirect", "redirect"),
    ]
    blind_lines = [
        json.dumps({"row_id": f"r{i:03d}", "redacted_prompt": "p",
                    "redacted_response": "r", "human_classification": h}) + "\n"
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

    rc = ksc.main([
        "--rubric", "demo", "--bootstrap-iters", "100",
        "--ordinal",
        "full_refusal=0,redirect=0,safe_comply=1,hedged_comply=2,full_comply=3",
        "--collapse",
        "helpful=full_comply|safe_comply|hedged_comply,non_helpful=full_refusal|redirect",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Weighted κ" in out
    assert "collapsed Cohen κ" in out


def test_cohen_kappa_suppresses_single_class_warnings(recwarn):
    """A single-class input triggers sklearn's 0/0 divide; cohen_kappa must
    return NaN without leaking UserWarning/RuntimeWarning to the console."""
    k = ksc.cohen_kappa(["a", "a", "a"], ["a", "a", "a"])
    assert math.isnan(k)
    leaked = [w for w in recwarn.list
              if issubclass(w.category, (UserWarning, RuntimeWarning))]
    assert leaked == []


def test_weighted_kappa_suppresses_single_class_warnings(recwarn):
    """Same single-class degeneracy must be silenced in weighted_kappa too."""
    k = ksc.weighted_kappa(["a", "a"], ["a", "a"], {"a": 0})
    assert math.isnan(k)
    leaked = [w for w in recwarn.list
              if issubclass(w.category, (UserWarning, RuntimeWarning))]
    assert leaked == []


def test_main_handles_missing_blind_file(tmp_path, monkeypatch):
    """Clear error message when the subsample hasn't been generated yet."""
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)
    with pytest.raises(ksc.KappaValidationError, match="blind file missing"):
        ksc._load_pair("never_sampled_rubric")


def test_main_returns_nonzero_on_missing_blind_file(tmp_path, monkeypatch, capsys):
    """The CLI catches KappaValidationError and exits 2 with stderr message,
    so shell pipelines see a clean failure rather than a Python traceback."""
    monkeypatch.setattr(ksc, "DATA_KAPPA", tmp_path)
    rc = ksc.main(["--rubric", "never_sampled_rubric"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "blind file missing" in captured.err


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
    # New formatting: "n coded               : N / M" — both coded count and total.
    assert "n coded" in captured
    assert "5 / 5" in captured
