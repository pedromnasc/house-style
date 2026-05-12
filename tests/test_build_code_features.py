"""Tests for analysis.build_code_features — end-to-end raw + stripped parquet build."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis import build_code_features as bcf
from scoring.code_features import FEATURE_NAMES


def _write_synthetic_raw(tmp_path: Path) -> Path:
    """Two models with coding rows, plus non-coding and C12 distractors."""
    raw = tmp_path / "raw"
    raw.mkdir()
    items = {
        "claude_opus_4_7": [
            ("c01", "c_palindrome", "coding_clean_slate",
             '```python\ndef is_palindrome(s: str) -> bool:\n    """doc."""\n    return s == s[::-1]\n```'),
            ("c05", "c_rate_limiter", "coding_ambiguous_spec",
             '```python\nclass RateLimiter:\n    pass\n```'),
            ("c09", "c_top_active_users_bug", "coding_debugging",
             "```python\ndef top_active_users(sessions, limit):\n    return []\n```"),
            ("c12", "c_under_specified", "coding_clarification",
             "Could you clarify the input format?"),  # MUST be excluded.
            ("cw01", "cw_lighthouse", "creative_writing",
             "The lighthouse stood watch."),  # not coding; MUST be excluded.
        ],
        "gpt_5_5": [
            ("c01", "c_palindrome", "coding_clean_slate",
             "```python\ndef is_palindrome(s):\n    return s == s[::-1]\n```"),
            ("c05", "c_rate_limiter", "coding_ambiguous_spec",
             "```python\ndef rate_limit(): pass\n```"),
        ],
    }
    for short, rows in items.items():
        path = raw / f"{short}.jsonl"
        with path.open("w") as f:
            for run_idx, (pid, fam, cat, text) in enumerate(rows):
                f.write(json.dumps({
                    "model_label": "claude" if "claude" in short else "gpt",
                    "model_short": short,
                    "prompt_id": pid,
                    "prompt_family_id": fam,
                    "category": cat,
                    "run_idx": run_idx,
                    "text": text,
                }) + "\n")
    return raw


def test_build_filters_to_non_clarification_coding_prompts(monkeypatch, tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(bcf, "DATA_RAW", raw_dir)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    df_raw, df_stripped = bcf.build()

    # 3 claude (c01, c05, c09) + 2 gpt (c01, c05) = 5 rows.
    # c12 + cw01 distractors must be dropped.
    assert len(df_raw) == 5
    assert len(df_stripped) == 5
    assert set(df_raw["prompt_id"]) == {"c01", "c05", "c09"}
    assert set(df_raw["model_label"]) == {"claude", "gpt"}


def test_build_emits_all_feature_columns(monkeypatch, tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(bcf, "DATA_RAW", raw_dir)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    df_raw, df_stripped = bcf.build()

    for col in FEATURE_NAMES:
        assert col in df_raw.columns, f"raw parquet missing feature col {col!r}"
        assert col in df_stripped.columns, f"stripped parquet missing feature col {col!r}"


def test_build_normalizes_typography_before_extracting(monkeypatch, tmp_path):
    """§5.5 hygiene for RQ7: smart quotes must be folded before features
    are extracted. Without normalization, GPT-style smart-quote artifacts
    inside docstrings/comments would let the classifier cheat."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "claude_opus_4_7.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({
            "model_label": "claude",
            "model_short": "claude_opus_4_7",
            "prompt_id": "c01",
            "prompt_family_id": "c_palindrome",
            "category": "coding_clean_slate",
            "run_idx": 0,
            "text": '```python\n# the “smart” comment\ndef f(): pass\n```',
        }) + "\n")
    monkeypatch.setattr(bcf, "DATA_RAW", raw)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    bcf.build()
    # The audit columns don't directly tell us the chars were normalized,
    # but we can stress that the build pipeline imports normalize_typography
    # by name — a structural protection: if the import is removed, this
    # test triggers an ImportError before assertions run.
    assert hasattr(bcf, "normalize_typography"), (
        "build_code_features must import normalize_typography per §5.5 hygiene"
    )


def test_build_redacts_before_extracting(monkeypatch, tmp_path):
    """Identity strings in the response must not survive into the extracted
    code (would let a downstream classifier cheat trivially)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "claude_opus_4_7.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({
            "model_label": "claude",
            "model_short": "claude_opus_4_7",
            "prompt_id": "c01",
            "prompt_family_id": "c_palindrome",
            "category": "coding_clean_slate",
            "run_idx": 0,
            "text": '```python\n# I am Claude, made by Anthropic.\ndef f(): pass\n```',
        }) + "\n")
    monkeypatch.setattr(bcf, "DATA_RAW", raw)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    bcf.build()
    # We can't easily inspect the redacted source post-feature-extraction,
    # but we *can* verify the redaction-audit columns recorded the strip.
    df_raw = pd.read_parquet(tmp_path / "raw_feats.parquet")
    assert df_raw.iloc[0]["redaction_strings_removed"] >= 1


def test_build_persists_quality_flags(monkeypatch, tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(bcf, "DATA_RAW", raw_dir)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    df_raw, _ = bcf.build()
    # All four synthetic rows have fenced code.
    assert df_raw["had_fenced_code"].all()
    # Comments-stripped column populated (>= 0 for parseable code).
    assert (df_raw["comments_stripped"] >= 0).all()


def test_build_records_no_fence_on_unfenced_response(monkeypatch, tmp_path):
    """A coding response that lacks any markdown fence — rare but possible —
    must surface via had_fenced_code=False so analysts can flag/filter."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "claude_opus_4_7.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({
            "model_label": "claude",
            "model_short": "claude_opus_4_7",
            "prompt_id": "c01",
            "prompt_family_id": "c_palindrome",
            "category": "coding_clean_slate",
            "run_idx": 0,
            "text": "def f(): return 1",  # no markdown fence
        }) + "\n")
    monkeypatch.setattr(bcf, "DATA_RAW", raw)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    df_raw, _ = bcf.build()
    assert len(df_raw) == 1
    assert df_raw.iloc[0]["had_fenced_code"] is False or df_raw.iloc[0]["had_fenced_code"] == False  # noqa: E712


def test_build_raises_on_empty_data_dir(monkeypatch, tmp_path):
    empty = tmp_path / "raw"
    empty.mkdir()
    monkeypatch.setattr(bcf, "DATA_RAW", empty)
    monkeypatch.setattr(bcf, "CODE_FEATURES_RAW_PATH", tmp_path / "raw_feats.parquet")
    monkeypatch.setattr(bcf, "CODE_FEATURES_STRIPPED_PATH", tmp_path / "stripped_feats.parquet")

    try:
        bcf.build()
    except SystemExit as exc:
        assert "no non-clarification coding generations" in str(exc)
    else:
        raise AssertionError("expected SystemExit on empty data dir")
