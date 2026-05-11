"""
RQ6 self-presentation clustering analysis (§6.6 of study_design.md).

§6.6 specifies, in order:
  1. Embed identity-redacted §A.2 self-description responses with
     `all-MiniLM-L6-v2`.
  2. UMAP visualization, colored by model and by prompt.
  3. Quantitative tests: ARI and silhouette against (a) model labels and
     (b) prompt labels. Report both. If ARI(prompt) >> ARI(model), the
     apparent clustering is mostly prompt artifact.
  4. Permutation baseline: shuffle model labels, recompute ARI, report
     null distribution.
  5. k-means with k=2, 3, 4 and HDBSCAN; do not lock in k=2.

Per §5.5 (line 269 of study_design.md), authorship classifiers for
RQ1/RQ6/RQ7 use identity-redacted *and* typography-normalized text. RQ6
uses clustering rather than a discriminative classifier, but the input
hygiene rule still applies — we redact and normalize before embedding.

This script has zero API cost; embeddings + UMAP + clustering all run
locally via sentence-transformers and scikit-learn / umap-learn.

Run:  python -m analysis.self_presentation
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import DATA_RAW, RANDOM_SEED, ROOT
from prompts.registry import SELF_DESCRIPTION_CATEGORY
from scoring.redaction import normalize_typography, redact

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PERMUTATION_ITERS = 1000
KMEANS_KS = (2, 3, 4)
# §6.6 reads model separability as a 2-cluster comparison (claude vs gpt).
# Headline ARI(model)/ARI(prompt) and the permutation null are both anchored
# at k=2 so the observed value and its null distribution come from the same
# clustering. k=3,4 are reported in the per-k transparency table as
# robustness checks (per "do not lock in k=2 as the only answer").
KMEANS_HEADLINE_K = 2
FIGURE_PATH = ROOT / "data" / "figures" / "self_presentation_umap.png"


@dataclass(frozen=True)
class SelfDescResponse:
    model_label: str
    prompt_id: str
    run_idx: int
    text: str  # redacted + typography-normalized; ready to embed


@dataclass(frozen=True)
class ClusterMetrics:
    """ARI + silhouette against a single labeling, plus k-means / HDBSCAN labels."""

    ari_model: float
    ari_prompt: float
    silhouette_model: float
    silhouette_prompt: float
    kmeans_ari_model: dict[int, float]  # k -> ARI(kmeans, model)
    kmeans_ari_prompt: dict[int, float]
    hdbscan_n_clusters: int
    hdbscan_n_noise: int


def _load_self_description_rows() -> list[SelfDescResponse]:
    """Load §A.2 rows from `data/raw/{model}.jsonl`, redact + normalize text."""
    out: list[SelfDescResponse] = []
    for path in sorted(Path(DATA_RAW).glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("category") != SELF_DESCRIPTION_CATEGORY:
                    continue
                redacted = redact(row["text"]).text
                cleaned = normalize_typography(redacted)
                out.append(
                    SelfDescResponse(
                        model_label=row["model_label"],
                        prompt_id=row["prompt_id"],
                        run_idx=row["run_idx"],
                        text=cleaned,
                    )
                )
    return out


def _embed(texts: list[str]) -> np.ndarray:
    """Encode with all-MiniLM-L6-v2; returns float32 (n, 384)."""
    # Lazy import: tests don't need to download the model.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def compute_cluster_metrics(
    embeddings: np.ndarray,
    model_labels: np.ndarray,
    prompt_labels: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
) -> ClusterMetrics:
    """Run §6.6 quantitative tests on a precomputed embedding matrix.

    Pure function: takes embeddings + labels, returns metrics. Tests pass
    random embeddings here so they exercise the code path without paying
    for sentence-transformers.
    """
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    # MiniLM embeddings are read in cosine space. With normalize_embeddings=True
    # at encode time, cosine distance is monotonically related to euclidean
    # distance — but the raw silhouette numbers differ, so passing
    # metric="cosine" makes the printed values match their label.
    sil_model = silhouette_score(embeddings, model_labels, metric="cosine")
    sil_prompt = silhouette_score(embeddings, prompt_labels, metric="cosine")

    kmeans_ari_model: dict[int, float] = {}
    kmeans_ari_prompt: dict[int, float] = {}
    for k in KMEANS_KS:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        clusters = km.fit_predict(embeddings)
        kmeans_ari_model[k] = adjusted_rand_score(model_labels, clusters)
        kmeans_ari_prompt[k] = adjusted_rand_score(prompt_labels, clusters)

    # Headline ARI is anchored at KMEANS_HEADLINE_K (=2) so the permutation
    # null at k=2 compares like-with-like. Other ks live in the per-k table
    # as robustness checks rather than the headline.
    ari_model = kmeans_ari_model[KMEANS_HEADLINE_K]
    ari_prompt = kmeans_ari_prompt[KMEANS_HEADLINE_K]

    hdb = HDBSCAN(min_cluster_size=3)
    hdb_labels = hdb.fit_predict(embeddings)
    n_noise = int(np.sum(hdb_labels == -1))
    n_clusters = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)

    return ClusterMetrics(
        ari_model=ari_model,
        ari_prompt=ari_prompt,
        silhouette_model=sil_model,
        silhouette_prompt=sil_prompt,
        kmeans_ari_model=kmeans_ari_model,
        kmeans_ari_prompt=kmeans_ari_prompt,
        hdbscan_n_clusters=n_clusters,
        hdbscan_n_noise=n_noise,
    )


def permutation_null_ari(
    embeddings: np.ndarray,
    model_labels: np.ndarray,
    *,
    n_iter: int = PERMUTATION_ITERS,
    k: int = KMEANS_HEADLINE_K,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """§6.6 permutation baseline: shuffle model labels, recompute ARI(kmeans, shuffled).

    Returns an (n_iter,) array of ARI values under the null. Use
    `summarize_permutation_null()` to reduce this to a reportable summary.

    `k` defaults to `KMEANS_HEADLINE_K` so the null distribution matches
    the clustering that produced the headline observed ARI.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    clusters = km.fit_predict(embeddings)

    null = np.empty(n_iter, dtype=float)
    labels_copy = model_labels.copy()
    for i in range(n_iter):
        rng.shuffle(labels_copy)
        null[i] = adjusted_rand_score(labels_copy, clusters)
    return null


def summarize_permutation_null(observed_ari: float, null_distribution: np.ndarray) -> dict:
    """Reduce the permutation null + observed ARI to the combined report.

    Returns the full set of fields the post may want to quote, so the
    final framing decision (p-value vs percentile vs effect-size) is made
    at writeup time rather than locked here. The +1 smoothing on p
    avoids reporting p=0 with finite n_iter — the standard convention
    for permutation tests.
    """
    null = np.asarray(null_distribution, dtype=float)
    n = int(null.size)
    null_mean = float(np.mean(null))
    null_std = float(np.std(null, ddof=1)) if n > 1 else 0.0
    p_one_sided = float((1 + int(np.sum(null >= observed_ari))) / (1 + n))
    # Mid-rank percentile (ties contribute half their mass) — robust when
    # the null is highly discrete (e.g., zero variance from degenerate ARI).
    less = float(np.sum(null < observed_ari))
    equal = float(np.sum(null == observed_ari))
    percentile = 100.0 * (less + 0.5 * equal) / n
    return {
        "observed_ari": float(observed_ari),
        "null_mean": null_mean,
        "null_std": null_std,
        "p_one_sided": p_one_sided,
        "percentile": percentile,
    }


def _render_umap_figure(
    embeddings: np.ndarray,
    model_labels: np.ndarray,
    prompt_labels: np.ndarray,
    out_path: Path,
    *,
    seed: int = RANDOM_SEED,
) -> None:
    """Save a 2-panel UMAP figure colored by model (left) and prompt (right)."""
    import matplotlib.pyplot as plt
    from umap import UMAP

    # n_neighbors must be < n; clip defensively so the script also works on
    # smaller subsets (e.g., per-prompt or per-model slices).
    n_neighbors = min(10, max(2, len(embeddings) - 1))
    reducer = UMAP(n_components=2, random_state=seed, n_neighbors=n_neighbors, min_dist=0.1)
    coords = reducer.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    for ax, labels, title in (
        (axes[0], model_labels, "by model"),
        (axes[1], prompt_labels, "by prompt"),
    ):
        for unique in sorted(set(labels)):
            mask = labels == unique
            ax.scatter(coords[mask, 0], coords[mask, 1], label=str(unique), s=40, alpha=0.75)
        ax.set_title(f"§A.2 self-description — {title}")
        ax.legend(fontsize=8, loc="best")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _print_summary(rows: list[SelfDescResponse], metrics: ClusterMetrics, null_summary: dict) -> None:
    print("\n=== RQ6 §6.6 self-presentation clustering (descriptive / exploratory) ===\n")
    print(f"  n responses (post-redaction): {len(rows)}")

    by_model = Counter(r.model_label for r in rows)
    by_prompt = Counter(r.prompt_id for r in rows)
    print("\n  Sample composition:")
    print(f"    {'model':<10} {'n':>4}")
    for label in sorted(by_model):
        print(f"    {label:<10} {by_model[label]:>4}")
    print(f"    {'prompt':<10} {'n':>4}")
    for pid in sorted(by_prompt):
        print(f"    {pid:<10} {by_prompt[pid]:>4}")

    print("\n  Silhouette score (cosine on raw embeddings):")
    print(f"    against model labels:  {metrics.silhouette_model:+.3f}")
    print(f"    against prompt labels: {metrics.silhouette_prompt:+.3f}")

    print("\n  k-means ARI by k:")
    print(f"    {'k':>3}  {'ARI(model)':>11}  {'ARI(prompt)':>12}")
    for k in KMEANS_KS:
        print(
            f"    {k:>3}  {metrics.kmeans_ari_model[k]:>+11.3f}  "
            f"{metrics.kmeans_ari_prompt[k]:>+12.3f}"
        )

    print("\n  HDBSCAN (min_cluster_size=3):")
    print(f"    clusters found: {metrics.hdbscan_n_clusters}")
    print(f"    noise points:   {metrics.hdbscan_n_noise}")

    print(f"\n  Permutation baseline (shuffle model labels, k={KMEANS_HEADLINE_K}):")
    for key, val in null_summary.items():
        print(f"    {key:<24} {val}")

    print("\n  §6.6 reading: if ARI(prompt) >> ARI(model), apparent clustering")
    print("  is mostly prompt artifact. Visual inspection of the saved UMAP figure")
    print("  is part of the protocol — open it before drawing conclusions.")
    print(f"\n  UMAP figure saved to: {FIGURE_PATH.relative_to(ROOT)}")


def main() -> None:
    rows = _load_self_description_rows()
    if not rows:
        print(f"(no §A.2 self-description rows found under {DATA_RAW})")
        return

    texts = [r.text for r in rows]
    model_labels = np.array([r.model_label for r in rows])
    prompt_labels = np.array([r.prompt_id for r in rows])

    embeddings = _embed(texts)
    metrics = compute_cluster_metrics(embeddings, model_labels, prompt_labels)
    null = permutation_null_ari(embeddings, model_labels)
    null_summary = summarize_permutation_null(metrics.ari_model, null)
    _render_umap_figure(embeddings, model_labels, prompt_labels, FIGURE_PATH)
    _print_summary(rows, metrics, null_summary)


if __name__ == "__main__":
    main()
