"""Tests for analysis.code_classify — H7 classifier wiring."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Synthetic test fixtures intentionally stress small-fold edge cases.
# Quiet sklearn's predict-set diagnostics so the suite output stays readable.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

from analysis import code_classify as cc
from scoring.code_features import FEATURE_NAMES


def _synthetic_features_df(seed: int = 0, n_per_model: int = 14) -> pd.DataFrame:
    """Build a parquet-shaped DataFrame where the label is recoverable
    from one feature dimension. n_per_model=14 → 28 rows total, with 7
    prompt families (matches C1-C7 scope)."""
    rng = np.random.default_rng(seed)
    feature_cols = sorted(FEATURE_NAMES)
    families = ["c_palindrome", "c_top_balance", "c_longest_palindrome",
                "c_lru_cache", "c_rate_limiter", "c_csv_parser", "c_log_analyzer"]
    rows: list[dict] = []
    for model_label, sign in (("claude", +1.0), ("gpt", -1.0)):
        for i in range(n_per_model):
            # Low-noise distractor features so the multi-feature discriminator dominates.
            row = {col: float(rng.normal(scale=0.1)) for col in feature_cols}
            # Three correlated discriminators rather than one — after
            # StandardScaler equalizes feature magnitudes, a single signal
            # dim drowns in 28 noise dims; multiple correlated dims survive.
            row["code_arg_annotation_rate"] = sign * 5.0 + rng.normal(scale=0.1)
            row["code_function_docstring_rate"] = sign * 5.0 + rng.normal(scale=0.1)
            row["code_return_annotation_rate"] = sign * 5.0 + rng.normal(scale=0.1)
            # Ensure the discriminator family is balanced across the renamed
            # density features too, so the test is robust to feature-name
            # renames in scoring.code_features.
            row["code_function_per_loc"] = sign * 5.0 + rng.normal(scale=0.1)
            row.update({
                "model_label": model_label,
                "model_short": f"{model_label}_test",
                "prompt_id": f"c0{(i % 7) + 1}",
                "prompt_family_id": families[i % 7],
                "category": "coding_clean_slate",
                "run_idx": i,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def test_xy_groups_only_uses_FEATURE_NAMES_columns():
    df = _synthetic_features_df()
    X, y, groups = cc._xy_groups(df)
    # Width matches FEATURE_NAMES, not all columns (which include metadata).
    assert X.shape[1] == len(FEATURE_NAMES)
    assert X.shape[0] == len(df)
    assert set(y) == {"claude", "gpt"}
    assert len(np.unique(groups)) == 7


def test_xy_groups_raises_on_missing_features():
    df = pd.DataFrame({
        "model_label": ["claude", "gpt"],
        "prompt_family_id": ["c_palindrome", "c_palindrome"],
        # No code_* columns.
    })
    try:
        cc._xy_groups(df)
    except ValueError as exc:
        assert "feature columns" in str(exc)
    else:
        raise AssertionError("expected ValueError on missing feature columns")


def test_cv_score_recovers_label_on_separable_data():
    """Sanity: with one near-perfect discriminator dimension, BA should be high."""
    df = _synthetic_features_df()
    X, y, groups = cc._xy_groups(df)
    fold_scores = cc._cv_score(X, y, groups)
    assert len(fold_scores) == 6  # min(7 families, 6)
    assert float(np.mean(fold_scores)) > 0.9


def test_label_permutation_null_centered_below_observed():
    """Permutation null on shuffled labels stays well below the genuine BA."""
    df = _synthetic_features_df()
    X, y, groups = cc._xy_groups(df)
    observed = float(np.mean(cc._cv_score(X, y, groups)))
    null = cc._label_permutation_null(X, y, groups, n_perm=20)
    assert null.shape == (20,)
    assert float(np.mean(null)) < observed
    # Shuffled-label BA centers near 0.5 (chance) on balanced binary data;
    # tightened bound guards against a permutation routine that accidentally
    # leaks the real labels through.
    assert float(np.mean(null)) < 0.7


def test_evaluate_variant_smoke(capsys):
    """End-to-end evaluate_variant() runs without error and prints the
    expected report sections (catches drift between _cv_score's outputs
    and the print template)."""
    df = _synthetic_features_df()
    cc.evaluate_variant("synthetic-test", df)
    captured = capsys.readouterr().out
    assert "H7 code-only classifier" in captured
    assert "synthetic-test" in captured
    assert "mean balanced acc" in captured
    assert "null p-value" in captured


def test_main_handles_missing_parquets(monkeypatch, tmp_path, capsys):
    """When neither parquet exists yet, main() prints a clear message
    pointing at the build script — must not crash."""
    monkeypatch.setattr(cc, "CODE_FEATURES_RAW_PATH", tmp_path / "missing_raw.parquet")
    monkeypatch.setattr(cc, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "missing_stripped.parquet")
    cc.main([])  # must not raise
    captured = capsys.readouterr().out
    assert "missing" in captured.lower()
    assert "build_code_features" in captured


def test_main_requires_pair_when_more_than_two_models(monkeypatch, tmp_path):
    """With 3 models in the parquet and no --pair, the binary H7 run must
    refuse (SystemExit from parser.error) rather than report a 3-class score."""
    df = pd.DataFrame([
        {"model_short": m, "prompt_family_id": "c_palindrome", "model_label": m}
        for m in ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5")
    ])
    raw, stripped = tmp_path / "raw.parquet", tmp_path / "stripped.parquet"
    df.to_parquet(raw); df.to_parquet(stripped)
    monkeypatch.setattr(cc, "CODE_FEATURES_RAW_PATH", raw)
    monkeypatch.setattr(cc, "CODE_FEATURES_STRIPPED_PATH", stripped)
    try:
        cc.main([])
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit when >2 models present without --pair")


def test_select_pair_filters_models_and_keeps_only_shared_families():
    """--pair restricts to the two requested models and drops any family one
    of them lacks, so a 4.8-only fixture (e.g. a refactoring family the old
    arms never generated) can't leak a single-class fold into GroupKFold."""
    rows = []
    # Three models; family c_refactor exists ONLY for claude_opus_4_8.
    for model in ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5"):
        for fam in ("c_palindrome", "c_lru_cache"):
            rows.append({"model_short": model, "prompt_family_id": fam, "run_idx": 0})
    rows.append({"model_short": "claude_opus_4_8", "prompt_family_id": "c_refactor", "run_idx": 0})
    df = pd.DataFrame(rows)

    out = cc._select_pair(df, ("gpt_5_5", "claude_opus_4_8"))

    # Only the two requested models survive...
    assert set(out["model_short"]) == {"gpt_5_5", "claude_opus_4_8"}
    # ...and only families present for BOTH (c_refactor is 4.8-only -> dropped).
    assert set(out["prompt_family_id"]) == {"c_palindrome", "c_lru_cache"}
    assert "c_refactor" not in set(out["prompt_family_id"])
