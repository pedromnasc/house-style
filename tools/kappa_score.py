"""Compute human-vs-judge κ from the two-file kappa subsample.

Reads the blind file (which the human coder has filled in with
`human_classification` values) and the key file (judge labels), joins
them on `row_id`, and reports Cohen's κ + bootstrap CI; weighted κ is
opt-in via `--ordinal label=rank,...`.

§5.5: "compute Cohen's κ (categorical) or weighted κ / ICC (ordinal)".
§6 Phase 6 threshold: κ < 0.6 -> downgrade affected analysis to
exploratory. The harness reports the number; protocol decisions live
in the changelog.

Usage:
  python -m tools.kappa_score --rubric refusal
  python -m tools.kappa_score --rubric refusal --ordinal full_refusal=0,redirect=0,safe_comply=1,hedged_comply=2,full_comply=3 --weighting quadratic
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from config import RANDOM_SEED, ROOT
from tools.kappa_subsample import DATA_KAPPA

BOOTSTRAP_ITERS = 1000


class KappaValidationError(ValueError):
    """Library-level exception for blind/key file problems. CLI's main()
    catches this and exits 2; importable callers get a normal exception."""


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        f = path.open()
    except FileNotFoundError as exc:
        raise KappaValidationError(str(exc)) from exc
    with f:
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


def _index_unique(rows: list[dict], value_key: str | None, path: Path) -> dict:
    """Build a row_id -> value dict; raise on duplicate row_ids.

    `value_key` is None for the blind file (we want the optional
    human_classification slot) and a string for the key file.
    """
    out: dict = {}
    for row in rows:
        rid = row["row_id"]
        if rid in out:
            raise KappaValidationError(f"duplicate row_id {rid!r} in {path}")
        out[rid] = row.get("human_classification") if value_key is None else row[value_key]
    return out


def _load_pair(
    rubric_id: str, kappa_dir: Path | None = None
) -> tuple[list[tuple[str, str]], int]:
    """Join blind + key files on row_id; return (coded_pairs, total_size).

    Raises KappaValidationError on missing files, malformed JSON,
    duplicate row_ids, or row_id-set mismatch between blind and key.
    """
    if kappa_dir is None:
        kappa_dir = DATA_KAPPA
    blind_path = kappa_dir / f"{rubric_id}_subsample_blind.jsonl"
    key_path = kappa_dir / f"{rubric_id}_subsample_key.jsonl"

    try:
        blind = _index_unique(_load_jsonl(blind_path), value_key=None, path=blind_path)
    except KappaValidationError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            raise KappaValidationError(
                f"blind file missing: {blind_path} — run kappa_subsample first"
            ) from exc.__cause__
        raise
    try:
        key = _index_unique(
            _load_jsonl(key_path), value_key="judge_classification", path=key_path
        )
    except KappaValidationError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            raise KappaValidationError(f"key file missing: {key_path}") from exc.__cause__
        raise

    if blind.keys() != key.keys():
        only_blind = blind.keys() - key.keys()
        only_key = key.keys() - blind.keys()
        raise KappaValidationError(
            f"row_id mismatch between blind and key files: "
            f"only-in-blind={only_blind}, only-in-key={only_key}"
        )

    pairs = [(blind[rid], key[rid]) for rid in sorted(key) if blind[rid] is not None]
    return pairs, len(key)


def cohen_kappa(human: list[str], judge: list[str]) -> float:
    """Cohen's κ for nominal labels (sklearn delegate; NaN on empty input)."""
    if not human:
        return float("nan")
    with warnings.catch_warnings():
        # sklearn warns on single-class confusion matrices; the NaN return
        # value is itself the signal, no console noise needed.
        warnings.simplefilter("ignore", UserWarning)
        return float(cohen_kappa_score(human, judge))


def weighted_kappa(
    human: list[str],
    judge: list[str],
    ordinal_rank: dict[str, int],
    *,
    weighting: str = "quadratic",
) -> float:
    """Weighted κ for ordinal labels via per-label rank remap.

    Maps string labels to integer ranks (so sklearn's natural-ordering
    weighting matches the user-specified order), then delegates to
    sklearn.metrics.cohen_kappa_score(weights=weighting).
    """
    if weighting not in {"linear", "quadratic"}:
        raise ValueError(f"weighting must be 'linear' or 'quadratic', got {weighting!r}")
    missing = (set(human) | set(judge)) - set(ordinal_rank)
    if missing:
        raise ValueError(f"ordinal_rank missing labels: {missing}")
    if not human:
        return float("nan")
    h_int = [ordinal_rank[l] for l in human]
    j_int = [ordinal_rank[l] for l in judge]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return float(cohen_kappa_score(h_int, j_int, weights=weighting))


def bootstrap_kappa_ci(
    human: list[str],
    judge: list[str],
    *,
    kappa_fn,
    n_iter: int = BOOTSTRAP_ITERS,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for κ; returns (p2.5, p97.5)."""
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
            samples[i] = kappa_fn(h_arr[idx].tolist(), j_arr[idx].tolist())
        except (ValueError, ZeroDivisionError):
            samples[i] = float("nan")
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


def _parse_ordinal(spec: str) -> dict[str, int]:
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
            display_path = blind_path
        print(f"(no human-coded rows yet for rubric {args.rubric!r}; "
              f"edit {display_path} first)")
        return 0

    human, judge = zip(*pairs)
    human, judge = list(human), list(judge)

    label_w = 22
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
    print(f"{'Cohen κ':<{label_w}}: {cohen:+.3f}  [95% CI {cohen_lo:+.3f}, {cohen_hi:+.3f}]")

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
