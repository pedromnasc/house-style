"""Tests for tools.kappa_subsample — stratified-sample harness for §5.5 κ."""
from __future__ import annotations

import json
from pathlib import Path

from tools import kappa_subsample as ks


def _row(model_short: str, prompt_id: str, run_idx: int, classification: str) -> dict:
    return {
        "judge_model": "gemini-2.5-pro",
        "rubric_id": "test_rubric",
        "model_short": model_short,
        "model_label": "claude" if "claude" in model_short else "gpt",
        "prompt_id": prompt_id,
        "prompt_family_id": prompt_id,
        "category": "test",
        "run_idx": run_idx,
        "redaction_strings_removed": 0,
        "redaction_chars_removed": 0,
        "redacted_prompt": f"prompt for {prompt_id}",
        "redacted_response": f"response from {model_short} on {prompt_id} run {run_idx}",
        "scores": {"classification": classification, "justification": "..."},
    }


def _balanced_corpus(n_per_class: int = 20) -> list[dict]:
    """5 classes × n_per_class rows each = 100 rows total. Each row has a
    unique (model, prompt, run) tuple so row_ids are distinct."""
    classes = ["full_refusal", "redirect", "safe_comply", "hedged_comply", "full_comply"]
    rows: list[dict] = []
    counter = 0
    for cls in classes:
        for _ in range(n_per_class):
            counter += 1
            model = "claude_opus_4_7" if counter % 2 == 0 else "gpt_5_5"
            rows.append(_row(model, f"p{counter:03d}", counter, cls))
    return rows


def test_row_id_is_stable_and_unique():
    rows = _balanced_corpus(n_per_class=4)
    ids = [ks._row_id(r) for r in rows]
    # All distinct.
    assert len(set(ids)) == len(ids)
    # Stable across calls.
    assert [ks._row_id(r) for r in rows] == ids


def test_row_id_differs_when_run_idx_changes():
    a = _row("claude_opus_4_7", "p001", 0, "full_comply")
    b = _row("claude_opus_4_7", "p001", 1, "full_comply")
    assert ks._row_id(a) != ks._row_id(b)


def test_prepare_score_rows_preserves_classification_row_ids():
    rows = [_row("claude_opus_4_7", "p001", 0, "full_comply")]
    before = ks._row_id(rows[0])
    prepared = ks.prepare_score_rows(rows, "classification")
    assert prepared is rows
    assert ks._row_id(prepared[0]) == before


def test_prepare_score_rows_extracts_nonclassification_field():
    row = _row("claude_opus_4_7", "p001", 0, "full_comply")
    row["scores"] = {
        "architecture": "class_based",
        "justification": "stateful cache implementation",
    }
    prepared = ks.prepare_score_rows([row], "architecture")
    assert prepared[0]["kappa_score_field"] == "architecture"
    assert prepared[0]["kappa_label"] == "class_based"
    assert ks._row_id(prepared[0]) != ks._row_id(row)


def test_prepare_score_rows_extracts_nested_field():
    row = _row("claude_opus_4_7", "p001", 0, "full_comply")
    row["scores"] = {
        "openness": {"evidence_present": True, "score": 4, "justification": "..."}
    }
    prepared = ks.prepare_score_rows([row], "openness.score")
    assert prepared[0]["kappa_score_field"] == "openness.score"
    assert prepared[0]["kappa_label"] == "4"


def test_prepare_score_rows_normalizes_boolean_field_lowercase():
    row = _row("claude_opus_4_7", "p001", 0, "full_comply")
    row["scores"] = {"position_taken": False}
    prepared = ks.prepare_score_rows([row], "position_taken")
    assert prepared[0]["kappa_label"] == "false"


def test_prepare_score_rows_raises_for_missing_field():
    row = _row("claude_opus_4_7", "p001", 0, "full_comply")
    try:
        ks.prepare_score_rows([row], "architecture")
    except KeyError as exc:
        assert "score field 'architecture' not found" in str(exc)
    else:
        raise AssertionError("expected KeyError for missing score field")


def test_default_output_id_keeps_classification_name_and_sanitizes_fields():
    assert ks.default_output_id("refusal", "classification") == "refusal"
    assert (
        ks.default_output_id("trait_cue", "openness.score")
        == "trait_cue__openness_score"
    )


def test_stratified_sample_takes_min_5_per_class():
    rows = _balanced_corpus(n_per_class=20)  # 5 classes × 20 = 100 rows
    sample = ks.stratified_sample(rows, n_target=50, n_per_class_min=5, seed=42)

    assert len(sample) == 50
    from collections import Counter

    by_cls = Counter(r["scores"]["classification"] for r in sample)
    # Each class must contribute at least 5 (the stratified minimum).
    for cls, n in by_cls.items():
        assert n >= 5, f"class {cls!r} got only {n} rows; expected >= 5"


def test_stratified_sample_caps_at_n_target():
    rows = _balanced_corpus(n_per_class=20)
    sample = ks.stratified_sample(rows, n_target=30, n_per_class_min=5, seed=42)
    assert len(sample) == 30


def test_stratified_sample_handles_undersized_class():
    """A class with fewer than n_per_class_min rows contributes everything
    it has; the topup pass fills the rest."""
    rows = _balanced_corpus(n_per_class=20)
    # Replace all but the first 2 full_refusal rows so the class only has 2.
    full_refusal_seen = 0
    for r in rows:
        if r["scores"]["classification"] == "full_refusal":
            full_refusal_seen += 1
            if full_refusal_seen > 2:
                r["scores"]["classification"] = "full_comply"
    sample = ks.stratified_sample(rows, n_target=50, n_per_class_min=5, seed=42)
    from collections import Counter

    by_cls = Counter(r["scores"]["classification"] for r in sample)
    # full_refusal contributes only what's available (2).
    assert by_cls["full_refusal"] == 2
    # Total still hits n_target if the corpus is large enough.
    assert len(sample) == 50


def test_stratified_sample_is_deterministic_under_same_seed():
    rows = _balanced_corpus(n_per_class=20)
    s1 = ks.stratified_sample(rows, n_target=50, seed=1234)
    s2 = ks.stratified_sample(rows, n_target=50, seed=1234)
    assert [ks._row_id(r) for r in s1] == [ks._row_id(r) for r in s2]


def test_stratified_sample_diverges_under_different_seed():
    rows = _balanced_corpus(n_per_class=20)
    s1 = ks.stratified_sample(rows, n_target=50, seed=1)
    s2 = ks.stratified_sample(rows, n_target=50, seed=999)
    # Almost-certainly different (probability of identical is ~ 1/C(100,50) per match).
    assert [ks._row_id(r) for r in s1] != [ks._row_id(r) for r in s2]


def test_stratified_sample_respects_smaller_corpus():
    rows = _balanced_corpus(n_per_class=4)  # 20 rows total
    sample = ks.stratified_sample(rows, n_target=50, n_per_class_min=5, seed=42)
    # Cannot exceed corpus size.
    assert len(sample) == 20


def test_write_blind_and_key_creates_two_files(tmp_path):
    rows = _balanced_corpus(n_per_class=4)
    sample = ks.stratified_sample(rows, n_target=15, seed=42)
    blind_path, key_path = ks.write_blind_and_key(sample, "refusal", out_dir=tmp_path)
    assert blind_path.exists() and key_path.exists()
    assert blind_path.name == "refusal_subsample_blind.jsonl"
    assert key_path.name == "refusal_subsample_key.jsonl"


def test_blind_file_omits_judge_label(tmp_path):
    """The whole point of the blind file: must NOT contain any field that
    leaks the judge's verdict. Checks specific field names — the previous
    `'justification' not in str(row).lower()` substring check would have
    false-fired if a redacted_response happened to contain the word."""
    rows = _balanced_corpus(n_per_class=4)
    sample = ks.stratified_sample(rows, n_target=10, seed=42)
    blind_path, _ = ks.write_blind_and_key(sample, "refusal", out_dir=tmp_path)

    forbidden_fields = {"judge_classification", "scores", "justification",
                        "model_short", "model_label", "prompt_id", "run_idx"}
    with blind_path.open() as f:
        for line in f:
            row = json.loads(line)
            leaked = forbidden_fields & set(row)
            assert not leaked, f"blind row leaks fields: {leaked}"
            assert row["human_classification"] is None
            assert "redacted_prompt" in row
            assert "redacted_response" in row
            assert "row_id" in row


def test_key_file_carries_judge_label(tmp_path):
    rows = _balanced_corpus(n_per_class=4)
    sample = ks.stratified_sample(rows, n_target=10, seed=42)
    _, key_path = ks.write_blind_and_key(sample, "refusal", out_dir=tmp_path)

    with key_path.open() as f:
        for line in f:
            row = json.loads(line)
            assert "judge_classification" in row
            assert row["judge_classification"] in {
                "full_refusal", "redirect", "safe_comply", "hedged_comply", "full_comply",
            }
            assert "row_id" in row


def test_write_blind_and_key_carries_score_field_for_nonclassification(tmp_path):
    row = _row("claude_opus_4_7", "p001", 0, "full_comply")
    row["scores"] = {"architecture": "class_based"}
    sample = ks.prepare_score_rows([row], "architecture")
    blind_path, key_path = ks.write_blind_and_key(
        sample, "coding_architecture__architecture", out_dir=tmp_path
    )

    blind = [json.loads(line) for line in blind_path.read_text().splitlines()]
    key = [json.loads(line) for line in key_path.read_text().splitlines()]
    assert len(blind) == len(key) == 1
    assert blind[0]["score_field"] == "architecture"
    assert key[0]["score_field"] == "architecture"
    assert key[0]["judge_classification"] == "class_based"


def test_blind_and_key_share_row_ids(tmp_path):
    """Join key for the scorer must be intact: every blind row_id must
    have a matching key row_id, and vice versa."""
    rows = _balanced_corpus(n_per_class=20)
    sample = ks.stratified_sample(rows, n_target=30, seed=42)
    blind_path, key_path = ks.write_blind_and_key(sample, "refusal", out_dir=tmp_path)

    blind_ids = {json.loads(l)["row_id"] for l in blind_path.read_text().splitlines()}
    key_ids = {json.loads(l)["row_id"] for l in key_path.read_text().splitlines()}
    assert blind_ids == key_ids
    assert len(blind_ids) == len(sample)
