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


# --- shared_field_sample (§6.2 trait_cue: one response set, all five traits) ---

TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def _trait_corpus(n_responses: int = 80) -> list[dict]:
    """n_responses rows, each a distinct (model, prompt, run) with all 5 traits
    scored 0-5 (varied per response so per-field distributions differ)."""
    rows: list[dict] = []
    for i in range(n_responses):
        model = (
            "claude_opus_4_8" if i % 3 == 0
            else "gpt_5_5" if i % 3 == 1
            else "claude_opus_4_7"
        )
        r = _row(model, f"p{i:03d}", i, "unused")
        r["scores"] = {
            t: {"evidence_present": True, "score": (i + j) % 6, "justification": "..."}
            for j, t in enumerate(TRAITS)
        }
        rows.append(r)
    return rows


def _resp_keys(prepared: list[dict]) -> set[tuple]:
    return {(r["model_short"], r["prompt_id"], r["run_idx"]) for r in prepared}


def test_shared_field_sample_uses_identical_responses_across_fields():
    rows = _trait_corpus(80)
    fields = [f"{t}.score" for t in TRAITS]
    per_field = ks.shared_field_sample(rows, fields, n_target=50, seed=42)
    # Every field is sampled on exactly the same 50 underlying responses.
    base = _resp_keys(per_field[fields[0]])
    assert len(base) == 50
    for f in fields[1:]:
        assert _resp_keys(per_field[f]) == base


def test_shared_field_sample_row_ids_distinct_across_fields():
    """Same response, different field → different row_id, so each trait's
    blind/key pair joins independently."""
    rows = _trait_corpus(80)
    per_field = ks.shared_field_sample(
        rows, ["openness.score", "neuroticism.score"], n_target=50, seed=42
    )
    open_ids = {ks._row_id(r) for r in per_field["openness.score"]}
    neuro_ids = {ks._row_id(r) for r in per_field["neuroticism.score"]}
    assert open_ids.isdisjoint(neuro_ids)
    assert len(open_ids) == len(neuro_ids) == 50


def test_shared_field_sample_is_deterministic_under_seed():
    rows = _trait_corpus(80)
    fields = [f"{t}.score" for t in TRAITS]
    a = ks.shared_field_sample(rows, fields, n_target=50, seed=7)
    b = ks.shared_field_sample(rows, fields, n_target=50, seed=7)
    assert _resp_keys(a["openness.score"]) == _resp_keys(b["openness.score"])


def test_shared_field_sample_caps_at_available_responses():
    rows = _trait_corpus(30)  # fewer responses than n_target
    per_field = ks.shared_field_sample(rows, ["openness.score"], n_target=50, seed=42)
    assert len(_resp_keys(per_field["openness.score"])) == 30


def test_shared_field_sample_carries_score_labels():
    rows = _trait_corpus(80)
    per_field = ks.shared_field_sample(rows, ["openness.score"], n_target=10, seed=42)
    for r in per_field["openness.score"]:
        assert r["kappa_score_field"] == "openness.score"
        assert r["kappa_label"] in {"0", "1", "2", "3", "4", "5"}


# --- augment_additions / write_augmented (extend a subsample with a late arm) ---

def test_augment_additions_pulls_missing_arm_and_rare_class():
    # Existing subsample: only the GPT arm, all full_comply.
    existing_rows = [_row("gpt_5_5", f"p{i:03d}", i, "full_comply") for i in range(10)]
    existing_key = [ks._blind_key_rows(r)[1] for r in existing_rows]
    # Full set adds a late arm (4.8) with a common and a rare class.
    full = (
        existing_rows
        + [_row("claude_opus_4_8", f"q{i:03d}", i, "full_comply") for i in range(8)]
        + [_row("claude_opus_4_8", f"r{i:03d}", i, "redirect") for i in range(3)]
    )
    adds = ks.augment_additions(full, existing_key, n_per_class=5, n_target=50)
    from collections import Counter

    by_model = Counter(r["model_short"] for r in adds)
    by_label = Counter(r["scores"]["classification"] for r in adds)
    assert by_model["claude_opus_4_8"] >= 5  # the missing arm is pulled
    assert by_label["redirect"] == 3  # rare class: all 3 available taken (need 5)


def test_augment_additions_excludes_existing_rows():
    existing_rows = [_row("gpt_5_5", f"p{i:03d}", i, "full_comply") for i in range(10)]
    existing_key = [ks._blind_key_rows(r)[1] for r in existing_rows]
    full = existing_rows + [_row("claude_opus_4_8", f"q{i:03d}", i, "redirect") for i in range(6)]
    adds = ks.augment_additions(full, existing_key, n_per_class=5, n_target=50)
    existing_ids = {k["row_id"] for k in existing_key}
    assert adds and all(ks._row_id(r) not in existing_ids for r in adds)


def test_augment_additions_empty_when_cells_covered():
    rows = _balanced_corpus(n_per_class=20)
    existing_key = [ks._blind_key_rows(r)[1] for r in rows]
    # Full set == existing set → no new candidates → nothing to add.
    adds = ks.augment_additions(rows, existing_key, n_per_class=5, n_target=50)
    assert adds == []


def test_write_augmented_preserves_codes_and_appends(tmp_path):
    existing = [_row("gpt_5_5", f"p{i:03d}", i, "full_comply") for i in range(5)]
    ks.write_blind_and_key(existing, "refusal", out_dir=tmp_path)
    # Inject a human code into the first existing blind row.
    bp = tmp_path / "refusal_subsample_blind.jsonl"
    lines = bp.read_text().splitlines()
    first = json.loads(lines[0])
    first["human_classification"] = "full_comply"
    lines[0] = json.dumps(first)
    bp.write_text("\n".join(lines) + "\n")

    new = [_row("claude_opus_4_8", f"q{i:03d}", i, "redirect") for i in range(3)]
    ks.write_augmented("refusal", new, out_dir=tmp_path)

    blind = [json.loads(l) for l in bp.read_text().splitlines()]
    assert len(blind) == 8
    assert blind[0]["human_classification"] == "full_comply"  # existing code preserved
    assert all(b["human_classification"] is None for b in blind[5:])  # new rows uncoded
    key = [json.loads(l) for l in (tmp_path / "refusal_subsample_key.jsonl").read_text().splitlines()]
    blind_ids = [b["row_id"] for b in blind]
    assert len(blind_ids) == len(set(blind_ids)) == 8  # no duplicate row_ids
    assert {b["row_id"] for b in blind} == {k["row_id"] for k in key}


def test_write_augmented_raises_when_pair_missing(tmp_path):
    new = [_row("gpt_5_5", "p001", 0, "full_comply")]
    try:
        ks.write_augmented("does_not_exist", new, out_dir=tmp_path)
    except FileNotFoundError as exc:
        assert "nothing to augment" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError for missing pair")


def test_write_augmented_rejects_duplicate_in_batch(tmp_path):
    ks.write_blind_and_key(
        [_row("gpt_5_5", "p000", 0, "full_comply")], "refusal", out_dir=tmp_path
    )
    dup = _row("claude_opus_4_8", "q001", 1, "redirect")
    try:
        ks.write_augmented("refusal", [dup, dict(dup)], out_dir=tmp_path)
    except ValueError as exc:
        assert "duplicate row_id" in str(exc)
    else:
        raise AssertionError("expected ValueError for duplicate row_id within batch")


def test_write_augmented_leaves_no_tmp_files(tmp_path):
    ks.write_blind_and_key(
        [_row("gpt_5_5", f"p{i:03d}", i, "full_comply") for i in range(3)],
        "refusal", out_dir=tmp_path,
    )
    ks.write_augmented(
        "refusal", [_row("claude_opus_4_8", "q001", 1, "redirect")], out_dir=tmp_path
    )
    assert list(tmp_path.glob("*.tmp")) == []  # tmp renamed away, not left behind
