"""Tests for scoring.code_features — H7 numeric feature extraction."""
from __future__ import annotations

from scoring.code_features import FEATURE_NAMES, extract


CLAUDE_SAMPLE = '''\
def is_palindrome(s: str) -> bool:
    """Check if a string is a palindrome, ignoring case."""
    filtered = [c.lower() for c in s if c.isalnum()]
    return filtered == filtered[::-1]
'''

GPT_SAMPLE = '''\
def is_palindrome(s):
    cleaned = [ch.lower() for ch in s if ch.isalnum()]
    return cleaned == cleaned[::-1]
'''

MALFORMED = "def broken(:\n    x = 1\n"


def test_extract_returns_all_declared_feature_names():
    """FEATURE_NAMES is the SSOT contract for parquet column names; any keys
    `extract()` returns must be a subset of it (and it must be a subset of
    extract's keys), so build_code_features and code_classify can rely on
    column presence."""
    feats = extract(CLAUDE_SAMPLE)
    assert set(feats.keys()) == set(FEATURE_NAMES), (
        f"extract() keys differ from FEATURE_NAMES: "
        f"missing={set(FEATURE_NAMES) - set(feats.keys())}, "
        f"extra={set(feats.keys()) - set(FEATURE_NAMES)}"
    )


def test_extract_picks_up_type_annotations():
    """Claude sample is fully annotated; GPT sample is unannotated."""
    claude = extract(CLAUDE_SAMPLE)
    gpt = extract(GPT_SAMPLE)
    assert claude["code_arg_annotation_rate"] > 0.0
    assert gpt["code_arg_annotation_rate"] == 0.0
    assert claude["code_return_annotation_rate"] == 1.0
    assert gpt["code_return_annotation_rate"] == 0.0


def test_extract_picks_up_docstrings():
    claude = extract(CLAUDE_SAMPLE)
    gpt = extract(GPT_SAMPLE)
    assert claude["code_function_docstring_rate"] == 1.0
    assert gpt["code_function_docstring_rate"] == 0.0


def test_extract_counts_listcomps():
    """Both samples use exactly one list comprehension."""
    assert extract(CLAUDE_SAMPLE)["code_listcomp_count"] == 1.0
    assert extract(GPT_SAMPLE)["code_listcomp_count"] == 1.0


def test_extract_parse_ok_flag_on_malformed_code():
    out = extract(MALFORMED)
    assert out["code_parse_ok"] == 0.0
    # AST-dependent features default to 0 rather than raising.
    assert out["code_function_count"] == 0.0


def test_extract_parse_ok_flag_on_well_formed_code():
    out = extract(CLAUDE_SAMPLE)
    assert out["code_parse_ok"] == 1.0
    assert out["code_function_count"] == 1.0


def test_double_quote_rate_on_explicit_mix():
    src = 'a = "double"\nb = \'single\'\nc = "double2"\n'
    feats = extract(src)
    # 2 double, 1 single -> 2/3
    assert feats["code_double_quote_rate"] == 2.0 / 3.0


def test_fstring_count():
    src = 'x = f"{1+1}"\ny = "no"\nz = f"{x}"\n'
    assert extract(src)["code_fstring_count"] == 2.0


def test_semicolon_count_typically_zero_in_idiomatic_python():
    """Tracks rare-in-Python punctuation so the classifier can spot
    accidental shell-style line termination."""
    assert extract(CLAUDE_SAMPLE)["code_semicolon_count"] == 0.0
    assert extract("a = 1; b = 2;\n")["code_semicolon_count"] == 2.0


def test_blank_line_rate():
    src = "x = 1\n\ny = 2\n\n\nz = 3\n"
    feats = extract(src)
    # 6 lines total, 3 blank.
    assert feats["code_total_lines"] == 6.0
    assert abs(feats["code_blank_line_rate"] - 0.5) < 1e-9


def test_per_loc_normalization_uses_loc_not_total_lines():
    """if/for/while/try counts are normalized by `code_loc` so adding
    blank lines doesn't dilute control-flow density."""
    base = "if True:\n    pass\nfor i in range(2):\n    pass\n"
    padded = base + "\n\n\n"  # blank padding
    feats_base = extract(base)
    feats_padded = extract(padded)
    assert feats_base["code_if_per_loc"] == feats_padded["code_if_per_loc"]
    assert feats_base["code_for_per_loc"] == feats_padded["code_for_per_loc"]
