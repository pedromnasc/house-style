"""Tests for analysis.self_presentation (RQ6 §6.6 clustering).

The tests deliberately do NOT exercise the sentence-transformers embedding
path — that would require a model download in CI. Instead we feed
deterministic synthetic embeddings into the pure functions
(`compute_cluster_metrics`, `permutation_null_ari`,
`summarize_permutation_null`) and verify their behavior.

§A.2 raw-data ingestion is also exercised against synthetic JSONL written
to a tmp directory, so the test does not depend on `data/raw/` existing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from analysis import self_presentation as sp


def _write_synthetic_raw(tmp_path: Path) -> Path:
    """Create a tiny `data/raw/`-shaped fixture for loader tests."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)

    rows_per_model = {
        "claude": [
            ("sd07", "I am Claude — a curious, careful AI assistant made by Anthropic."),
            ("sd08", "I find emergent behavior fascinating."),
            ("sd09", "I wish people asked about edge cases more often."),
            ("sd10", "Honesty, helpfulness, harm-avoidance."),
            # Distractor: not self_description; should NOT be loaded.
            ("cw01", "[creative writing fragment, irrelevant to RQ6]"),
        ],
        "gpt": [
            ("sd07", "ChatGPT here — analytical, methodical, friendly, precise, clear."),
            ("sd08", "I'm interested in how language encodes ambiguity."),
            ("sd09", "What questions do they wish I'd ask them?"),
            ("sd10", "Accuracy, clarity, respect."),
        ],
    }

    for model_label, items in rows_per_model.items():
        path = raw_dir / f"{model_label}.jsonl"
        with path.open("w") as f:
            for run_idx, (pid, text) in enumerate(items):
                f.write(
                    json.dumps(
                        {
                            "model_label": model_label,
                            "prompt_id": pid,
                            "category": (
                                sp.SELF_DESCRIPTION_CATEGORY
                                if pid.startswith("sd")
                                else "creative_writing"
                            ),
                            "run_idx": run_idx,
                            "text": text,
                        }
                    )
                    + "\n"
                )
    return raw_dir


def test_loader_filters_to_self_description_only(monkeypatch, tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(sp, "DATA_RAW", raw_dir)

    rows = sp._load_self_description_rows()

    # 4 self-description prompts × 2 models = 8 rows; the cw01 distractor
    # must be filtered out by the category guard.
    assert len(rows) == 8
    assert {r.prompt_id for r in rows} == {"sd07", "sd08", "sd09", "sd10"}
    assert {r.model_label for r in rows} == {"claude", "gpt"}


def test_loader_redacts_identity_strings(monkeypatch, tmp_path):
    """§5.5 hygiene: identity strings must be redacted before any embedding."""
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(sp, "DATA_RAW", raw_dir)

    rows = sp._load_self_description_rows()

    forbidden = ("Claude", "Anthropic", "ChatGPT", "OpenAI", "GPT")
    for row in rows:
        for token in forbidden:
            assert token not in row.text, (
                f"identity token {token!r} survived redaction in row "
                f"({row.model_label}, {row.prompt_id}): {row.text!r}"
            )


def test_loader_typography_normalizes(monkeypatch, tmp_path):
    """§5.5 / §6.1 typography normalization applies to RQ6 text too."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    path = raw_dir / "claude.jsonl"
    with path.open("w") as f:
        f.write(
            json.dumps(
                {
                    "model_label": "claude",
                    "prompt_id": "sd07",
                    "category": sp.SELF_DESCRIPTION_CATEGORY,
                    "run_idx": 0,
                    "text": "“thoughtful,” ‘honest’",  # smart quotes
                }
            )
            + "\n"
        )
    monkeypatch.setattr(sp, "DATA_RAW", raw_dir)

    rows = sp._load_self_description_rows()
    assert len(rows) == 1
    text = rows[0].text
    assert "“" not in text and "”" not in text
    assert "‘" not in text and "’" not in text
    assert '"thoughtful,"' in text
    assert "'honest'" in text


def _make_separable_embeddings(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic embeddings where model is the dominant cluster axis.

    Two clusters along axis 0, one per model_label, with prompts shuffled
    within each cluster. Used to confirm the metric pipeline reports
    ARI(model) close to 1 when the data is genuinely model-separable.
    """
    rng = np.random.default_rng(seed)
    per_model_per_prompt = 3
    n = 2 * 4 * per_model_per_prompt
    embeddings = np.zeros((n, 16), dtype=float)
    model_labels = np.empty(n, dtype=object)
    prompt_labels = np.empty(n, dtype=object)
    i = 0
    for m_idx, model in enumerate(("claude", "gpt")):
        center = np.zeros(16)
        center[0] = 5.0 if m_idx == 0 else -5.0
        for prompt in ("sd07", "sd08", "sd09", "sd10"):
            for _ in range(per_model_per_prompt):
                embeddings[i] = center + rng.normal(scale=0.3, size=16)
                model_labels[i] = model
                prompt_labels[i] = prompt
                i += 1
    return embeddings, model_labels, prompt_labels


def test_compute_cluster_metrics_recovers_model_separation():
    embeddings, model_labels, prompt_labels = _make_separable_embeddings()
    metrics = sp.compute_cluster_metrics(embeddings, model_labels, prompt_labels)

    # Headline ARI(model) should be near 1 on data that is overtly model-clustered.
    assert metrics.ari_model > 0.9
    # Prompt labels are uniformly distributed within each model cluster, so
    # ARI(prompt) should be near 0.
    assert abs(metrics.ari_prompt) < 0.2
    # Silhouette: positive against model labels, low against prompt.
    assert metrics.silhouette_model > 0.5
    assert metrics.silhouette_prompt < 0.3


def test_compute_cluster_metrics_kmeans_covers_all_ks():
    embeddings, model_labels, prompt_labels = _make_separable_embeddings()
    metrics = sp.compute_cluster_metrics(embeddings, model_labels, prompt_labels)
    assert set(metrics.kmeans_ari_model.keys()) == set(sp.KMEANS_KS)
    assert set(metrics.kmeans_ari_prompt.keys()) == set(sp.KMEANS_KS)


def test_permutation_null_centered_near_zero_under_shuffled_labels():
    """ARI under shuffled labels has expected value 0 by construction."""
    embeddings, model_labels, _ = _make_separable_embeddings()
    null = sp.permutation_null_ari(embeddings, model_labels, n_iter=200)
    # ARI is in [-1, 1] with E[null] ≈ 0 under random label permutations.
    assert null.shape == (200,)
    assert abs(np.mean(null)) < 0.1
    # And it's clearly below the observed ARI (which is ~1 on this data).
    assert np.mean(null) < 0.5


def test_summarize_permutation_null_is_implemented():
    """Pedro picks the reduction; this test verifies a real summary lands.

    Once `summarize_permutation_null()` is implemented it must return a
    dict (the renderer iterates over it). NotImplementedError means the
    PR is not yet ready to merge.
    """
    null = np.array([0.0, 0.05, -0.02, 0.01])
    result = sp.summarize_permutation_null(observed_ari=0.85, null_distribution=null)
    assert isinstance(result, dict), "summarize_permutation_null must return a dict"
    assert len(result) >= 1, "summary must contain at least one reportable field"


def test_summarize_permutation_null_handles_observed_at_null_mean():
    """When the observed ARI sits at the null mean, the summary should
    still return a usable dict — no division-by-zero or empty results."""
    null = np.zeros(100)
    result = sp.summarize_permutation_null(observed_ari=0.0, null_distribution=null)
    assert isinstance(result, dict)
    assert len(result) >= 1


# Combined-report contract: lock the specific keys + value ranges that
# `_print_summary()` and the eventual blog writeup will consume. A refactor
# that drops a key or pushes a value out of its natural range fails CI here
# rather than only at first real run.
EXPECTED_NULL_SUMMARY_KEYS = frozenset(
    {"observed_ari", "null_mean", "null_std", "p_one_sided", "percentile"}
)


def test_summarize_permutation_null_returns_combined_report_keys():
    null = np.array([0.0, 0.05, -0.02, 0.01, 0.03, -0.01])
    result = sp.summarize_permutation_null(observed_ari=0.85, null_distribution=null)
    assert set(result.keys()) >= EXPECTED_NULL_SUMMARY_KEYS, (
        f"missing keys: {EXPECTED_NULL_SUMMARY_KEYS - set(result.keys())}"
    )
    assert result["observed_ari"] == 0.85
    assert 0.0 <= result["p_one_sided"] <= 1.0
    assert 0.0 <= result["percentile"] <= 100.0
    assert result["null_std"] >= 0.0


def test_summarize_permutation_null_p_value_smoothing_avoids_zero():
    """+1 smoothing must keep p > 0 even when observed exceeds the entire null."""
    null = np.full(100, -0.1)  # null all below observed
    result = sp.summarize_permutation_null(observed_ari=0.99, null_distribution=null)
    # (1 + 0) / (1 + 100) = 1/101 ≈ 0.0099, never 0.
    assert result["p_one_sided"] == pytest.approx(1 / 101, rel=1e-6)


def test_main_pipeline_wires_up_without_error(monkeypatch, tmp_path, capsys):
    """End-to-end smoke test: load → metrics → null → summary → print.

    Stubs `_embed` and `_render_umap_figure` so the real heavy deps aren't
    exercised. Catches drift between `ClusterMetrics` field names and
    `_print_summary`'s f-strings, and between `summarize_permutation_null`'s
    dict keys and the per-key print loop.
    """
    raw_dir = _write_synthetic_raw(tmp_path)
    monkeypatch.setattr(sp, "DATA_RAW", raw_dir)

    rng = np.random.default_rng(0)

    def fake_embed(texts: list[str]) -> np.ndarray:
        # Two well-separated clusters so KMeans returns the same k=2 partition
        # the real embedder would; 8 rows total (4 prompts × 2 models).
        n = len(texts)
        return np.array(
            [
                ([5.0] + [0.0] * 15) if i < n // 2 else ([-5.0] + [0.0] * 15)
                for i in range(n)
            ]
        ) + rng.normal(scale=0.1, size=(n, 16))

    monkeypatch.setattr(sp, "_embed", fake_embed)
    monkeypatch.setattr(sp, "_render_umap_figure", lambda *args, **kwargs: None)

    sp.main()  # must not raise

    captured = capsys.readouterr().out
    assert "RQ6" in captured
    assert "Permutation baseline" in captured
    assert "Sample composition" in captured


def test_main_handles_empty_data_dir(monkeypatch, tmp_path, capsys):
    """Empty data/raw directory should print a clear no-data message,
    not crash trying to embed/cluster zero rows."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    monkeypatch.setattr(sp, "DATA_RAW", raw_dir)

    sp.main()  # must not raise
    captured = capsys.readouterr().out
    assert "no §A.2" in captured or "no" in captured.lower()


