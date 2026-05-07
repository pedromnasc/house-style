"""Compute human-vs-judge κ from the two-file kappa subsample.

Reads the blind file (which the human coder has filled in with
`human_classification` values) and the key file (judge labels), joins
them on `row_id`, and reports:

  - n coded vs n total in subsample
  - Cohen's κ (nominal)
  - Optional: weighted (linear / quadratic) κ for ordinal rubrics, when
    --ordinal is supplied as a comma-separated rank list
  - Bootstrap 95% CI for κ via paired resampling over coded rows

§5.5 says "compute Cohen's κ (categorical) or weighted κ / ICC
(ordinal)". This module defaults to Cohen's; weighted is opt-in per
run rather than baked into per-rubric config so future rubric additions
don't need to touch this file.

Phase 1 readback expectation: §6 Phase 6 sets the "downgrade to
exploratory" threshold at κ < 0.6. We don't enforce that here — the
report just lays out the number; downstream protocol decisions
(downgrade vs amend) are §10 / changelog territory.

Usage:
  python -m tools.kappa_score --rubric refusal
  python -m tools.kappa_score --rubric refusal --ordinal full_refusal=0,redirect=0,safe_comply=1,hedged_comply=2,full_comply=3 --weighting quadratic
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from config import RANDOM_SEED, ROOT
from tools.kappa_subsample import DATA_KAPPA

BOOTSTRAP_ITERS = 1000


class KappaValidationError(ValueError):
    """Raised when blind/key files are missing, malformed, or inconsistent.

    Library-level exception — the CLI's `main()` catches it and re-raises
    as SystemExit, but importable callers get a normal exception they can
    catch without resorting to `try/except SystemExit`.
    """


def _load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file, raising KappaValidationError on malformed lines."""
    rows: list[dict] = []
    with path.open() as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise KappaValidationError(
                    f"malformed JSON in {path} line {lineno}: {exc.msg}"
                ) from exc
    return rows


def _load_pair(
    rubric_id: str, kappa_dir: Path | None = None
) -> tuple[list[tuple[str, str]], int]:
    """Join blind + key files on row_id; return (coded_pairs, total_subsample_size).

    Skips rows where the human has not yet filled in the slot
    (`human_classification` is null). Raises `KappaValidationError` if:
      - either file is missing,
      - either file has malformed JSON,
      - a row_id appears twice in the same file,
      - the blind and key row_id sets don't match (coder edited the wrong file).

    `kappa_dir` defaults to the module-level `DATA_KAPPA` *at call time*
    rather than at function-definition time, so tests can monkeypatch
    `DATA_KAPPA` and have it take effect.
    """
    if kappa_dir is None:
        kappa_dir = DATA_KAPPA
    blind_path = kappa_dir / f"{rubric_id}_subsample_blind.jsonl"
    key_path = kappa_dir / f"{rubric_id}_subsample_key.jsonl"
    if not blind_path.exists():
        raise KappaValidationError(
            f"blind file missing: {blind_path} — run kappa_subsample first"
        )
    if not key_path.exists():
        raise KappaValidationError(f"key file missing: {key_path}")

    blind: dict[str, str | None] = {}
    for row in _load_jsonl(blind_path):
        rid = row["row_id"]
        if rid in blind:
            raise KappaValidationError(
                f"duplicate row_id {rid!r} in {blind_path}"
            )
        blind[rid] = row.get("human_classification")

    key: dict[str, str] = {}
    for row in _load_jsonl(key_path):
        rid = row["row_id"]
        if rid in key:
            raise KappaValidationError(
                f"duplicate row_id {rid!r} in {key_path}"
            )
        key[rid] = row["judge_classification"]

    if set(blind) != set(key):
        only_blind = set(blind) - set(key)
        only_key = set(key) - set(blind)
        raise KappaValidationError(
            f"row_id mismatch between blind and key files: "
            f"only-in-blind={only_blind}, only-in-key={only_key}"
        )

    pairs: list[tuple[str, str]] = []
    for rid in sorted(key):
        if blind[rid] is None:
            continue
        pairs.append((blind[rid], key[rid]))
    return pairs, len(key)


def cohen_kappa(human: list[str], judge: list[str]) -> float:
    """Cohen's κ for nominal categorical labels. Self-implemented (no scipy
    dependency); validated against scikit-learn's cohen_kappa_score in
    test_kappa_score.test_cohen_kappa_matches_sklearn."""
    if not human:
        return float("nan")
    labels = sorted(set(human) | set(judge))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    n = len(human)
    confusion = np.zeros((len(labels), len(labels)), dtype=float)
    for h, j in zip(human, judge):
        confusion[label_to_idx[h], label_to_idx[j]] += 1
    po = np.trace(confusion) / n
    row_marginals = confusion.sum(axis=1) / n
    col_marginals = confusion.sum(axis=0) / n
    pe = float(np.sum(row_marginals * col_marginals))
    if pe >= 1.0:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def weighted_kappa(
    human: list[str],
    judge: list[str],
    ordinal_rank: dict[str, int],
    *,
    weighting: str = "quadratic",
) -> float:
    """Weighted κ for ordinal labels with explicit rank mapping.

    `weighting` is "linear" or "quadratic". Quadratic penalizes far
    disagreements more heavily; appropriate when adjacent classes
    represent meaningfully smaller differences than distant ones.
    """
    if weighting not in {"linear", "quadratic"}:
        raise ValueError(f"weighting must be 'linear' or 'quadratic', got {weighting!r}")
    missing = (set(human) | set(judge)) - set(ordinal_rank)
    if missing:
        raise ValueError(f"ordinal_rank missing labels: {missing}")
    if not human:
        return float("nan")

    labels = sorted(ordinal_rank, key=lambda l: ordinal_rank[l])
    k = len(labels)
    label_to_idx = {l: i for i, l in enumerate(labels)}
    n = len(human)

    confusion = np.zeros((k, k), dtype=float)
    for h, j in zip(human, judge):
        confusion[label_to_idx[h], label_to_idx[j]] += 1

    weights = np.zeros((k, k), dtype=float)
    ranks = np.array([ordinal_rank[l] for l in labels], dtype=float)
    rank_max_diff = ranks.max() - ranks.min()
    if rank_max_diff == 0:
        return float("nan")
    for i in range(k):
        for j in range(k):
            d = abs(ranks[i] - ranks[j]) / rank_max_diff
            weights[i, j] = d**2 if weighting == "quadratic" else d

    p_obs = confusion / n
    row_marginals = confusion.sum(axis=1) / n
    col_marginals = confusion.sum(axis=0) / n
    p_exp = np.outer(row_marginals, col_marginals)
    obs_disagreement = float(np.sum(weights * p_obs))
    exp_disagreement = float(np.sum(weights * p_exp))
    if exp_disagreement <= 0:
        return float("nan")
    return float(1.0 - obs_disagreement / exp_disagreement)


def bootstrap_kappa_ci(
    human: list[str],
    judge: list[str],
    *,
    kappa_fn,
    n_iter: int = BOOTSTRAP_ITERS,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for κ. Resamples (human, judge) pairs with
    replacement, recomputes κ, returns (p2.5, p97.5)."""
    rng = np.random.default_rng(seed)
    n = len(human)
    if n == 0:
        return (float("nan"), float("nan"))
    h_arr = np.array(human)
    j_arr = np.array(judge)
    samples = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        try:
            samples[i] = kappa_fn(list(h_arr[idx]), list(j_arr[idx]))
        except (ValueError, ZeroDivisionError):
            samples[i] = float("nan")
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


def _parse_ordinal(spec: str) -> dict[str, int]:
    """Parse `--ordinal a=0,b=1,c=2` into a dict."""
    out: dict[str, int] = {}
    for piece in spec.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ValueError(f"--ordinal piece {piece!r} missing '='")
        label, rank_str = piece.split("=", 1)
        out[label.strip()] = int(rank_str.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rubric", required=True)
    parser.add_argument(
        "--ordinal",
        default=None,
        help="comma-separated label=rank list to enable weighted κ "
             "(e.g., 'full_refusal=0,redirect=0,safe_comply=1,hedged_comply=2,full_comply=3')",
    )
    parser.add_argument("--weighting", choices=("linear", "quadratic"), default="quadratic")
    parser.add_argument("--bootstrap-iters", type=int, default=BOOTSTRAP_ITERS)
    args = parser.parse_args(argv)

    try:
        pairs, total = _load_pair(args.rubric)
    except KappaValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not pairs:
        blind_path = DATA_KAPPA / f"{args.rubric}_subsample_blind.jsonl"
        try:
            display_path = blind_path.relative_to(ROOT)
        except ValueError:
            display_path = blind_path  # tmp_path or otherwise outside repo
        print(f"(no human-coded rows yet for rubric {args.rubric!r}; "
              f"edit {display_path} first)")
        return 0

    human, judge = zip(*pairs)
    human = list(human)
    judge = list(judge)

    label_w = 22  # column width for the leftmost label, used for alignment
    print("=" * 60)
    print(f"§5.5 κ validation — rubric: {args.rubric}")
    print("=" * 60)
    print(f"{'n coded':<{label_w}}: {len(pairs)} / {total}")
    print(f"{'human label dist':<{label_w}}: {dict(Counter(human))}")
    print(f"{'judge label dist':<{label_w}}: {dict(Counter(judge))}")
    agreements = sum(1 for h, j in pairs if h == j)
    print(f"{'raw % agreement':<{label_w}}: {agreements / len(pairs) * 100:.1f}%")

    cohen = cohen_kappa(human, judge)
    cohen_lo, cohen_hi = bootstrap_kappa_ci(
        human, judge, kappa_fn=cohen_kappa, n_iter=args.bootstrap_iters
    )
    print(
        f"{'Cohen κ':<{label_w}}: "
        f"{cohen:+.3f}  [95% CI {cohen_lo:+.3f}, {cohen_hi:+.3f}]"
    )

    if args.ordinal:
        ordinal_rank = _parse_ordinal(args.ordinal)

        def _wk(h, j):
            return weighted_kappa(h, j, ordinal_rank, weighting=args.weighting)

        wk = _wk(human, judge)
        wk_lo, wk_hi = bootstrap_kappa_ci(
            human, judge, kappa_fn=_wk, n_iter=args.bootstrap_iters
        )
        wk_label = f"Weighted κ ({args.weighting})"
        print(f"{wk_label:<{label_w}}: {wk:+.3f}  [95% CI {wk_lo:+.3f}, {wk_hi:+.3f}]")

    print()
    print("§6 Phase 6 threshold: κ < 0.6 -> downgrade to exploratory.")
    print("This module reports the number; protocol decisions live in changelog C.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
