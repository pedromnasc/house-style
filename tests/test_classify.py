"""Tests for analysis.classify — RQ1 stylometric classifier wiring."""
from __future__ import annotations

import pandas as pd

from analysis import classify


def test_select_pair_filters_models_and_keeps_only_shared_families():
    """--pair restricts to the two requested models and drops any prompt
    family one of them lacks, so an arm-specific family in an all-category
    parquet can't leak prompt coverage into the model-identity classifier."""
    rows = []
    # Three models; family cw_distance exists ONLY for claude_opus_4_8.
    for model in ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5"):
        for fam in ("cw_lighthouse", "cw_regret"):
            rows.append({"model_short": model, "prompt_family_id": fam, "model_label": "x"})
    rows.append({"model_short": "claude_opus_4_8", "prompt_family_id": "cw_distance", "model_label": "x"})
    df = pd.DataFrame(rows)

    out = classify._select_pair(df, ("gpt_5_5", "claude_opus_4_8"))

    assert set(out["model_short"]) == {"gpt_5_5", "claude_opus_4_8"}
    assert set(out["prompt_family_id"]) == {"cw_lighthouse", "cw_regret"}
    assert "cw_distance" not in set(out["prompt_family_id"])


def test_main_requires_pair_when_more_than_two_models(monkeypatch, tmp_path):
    """With 3 models in features.parquet and no --pair, the binary classifier
    must refuse (SystemExit) rather than run a 3-class CV."""
    df = pd.DataFrame([
        {"model_short": m, "prompt_family_id": "cw_regret", "model_label": m}
        for m in ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5")
    ])
    parquet = tmp_path / "features.parquet"
    df.to_parquet(parquet)
    monkeypatch.setattr(classify, "FEATURES_PATH", parquet)
    try:
        classify.main([])
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit when >2 models present without --pair")


def test_select_pair_rejects_unknown_model_short():
    df = pd.DataFrame([{"model_short": "gpt_5_5", "prompt_family_id": "cw_regret", "model_label": "x"}])
    try:
        classify._select_pair(df, ("gpt_5_5", "nope_model"))
    except ValueError as exc:
        assert "nope_model" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown model_short")
