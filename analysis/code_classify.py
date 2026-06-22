"""§6.7 H7 code-only classifier — confirmatory companion to the §6.1 H1
stylometric classifier (analysis/classify.py).

Mirrors the H1 path: logistic regression with prompt-family-held-out
GroupKFold, label-permutation null at 200 iters, balanced accuracy.
Trains on two variants:

  1. Raw       — features extracted from the fenced code block as-is.
  2. Stripped  — features extracted after removing line comments and
                 module/function/class docstrings.

The third variant from §6.7 (correct-only) is a Phase 3 deliverable: the
spec restricts it to C1-C4 + C8/C9/C10/C11 with ≥10 correct generations
per (model, task). Phase 2 locks the fixtures and hidden-test cases;
Phase 1 sampled only C1-C7 at n=5 per (model, task), so no correct-only
parquet is reported yet.

Reads:
  data/code_features_raw.parquet
  data/code_features_stripped.parquet

Run: python -m analysis.code_classify --pair gpt_5_5,claude_opus_4_8
(--pair is required once the parquet holds more than two model arms; with
exactly two it can be omitted.)
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    CODE_FEATURES_RAW_PATH,
    CODE_FEATURES_STRIPPED_PATH,
    RANDOM_SEED,
)
from scoring.code_features import FEATURE_NAMES

# §6.7 success criterion is for the correct-only variant (>80% balanced
# accuracy). Raw and stripped have no pre-registered threshold; report
# alongside as descriptive/exploratory readings.
H7_SUCCESS_TARGET_CORRECT_ONLY = 0.80


def _xy_groups(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_cols = sorted(c for c in df.columns if c in FEATURE_NAMES)
    if not feature_cols:
        raise ValueError("no H7 feature columns present in dataframe")
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["model_label"].to_numpy()
    groups = df["prompt_family_id"].to_numpy()
    return X, y, groups


def _cv_score(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list[float]:
    n_families = len(np.unique(groups))
    n_splits = min(n_families, 6)
    gkf = GroupKFold(n_splits=n_splits)
    scores: list[float] = []
    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        # §6.1-style hygiene: scaler is fit on the train fold only so test-fold
        # leakage doesn't inflate the BA.
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=RANDOM_SEED)),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        pred = pipe.predict(X[test_idx])
        scores.append(balanced_accuracy_score(y[test_idx], pred))
    return scores


def _label_permutation_null(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_perm: int = 200
) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    null_means = np.empty(n_perm)
    for i in range(n_perm):
        y_shuf = rng.permutation(y)
        null_means[i] = float(np.mean(_cv_score(X, y_shuf, groups)))
    return null_means


def evaluate_variant(name: str, df: pd.DataFrame) -> None:
    X, y, groups = _xy_groups(df)
    fold_scores = _cv_score(X, y, groups)
    mean_acc = float(np.mean(fold_scores))
    null = _label_permutation_null(X, y, groups, n_perm=200)
    p_value = float(np.mean(null >= mean_acc))

    print("=" * 60)
    print(f"H7 code-only classifier — variant: {name}")
    print("=" * 60)
    print(f"n responses             : {len(df)}")
    print(f"n prompt families       : {len(np.unique(groups))}")
    print(f"n features              : {X.shape[1]}")
    print(f"GroupKFold splits       : {len(fold_scores)}")
    print(f"per-fold balanced acc   : {[round(s, 3) for s in fold_scores]}")
    print(f"mean balanced acc       : {mean_acc:.3f}")
    print(f"null mean (permutation) : {float(np.mean(null)):.3f}")
    print(f"null p-value (>= obs)   : {p_value:.3f}")
    print(
        "Sec 6.7 confirmatory target ({:.2f}) applies to the correct-only "
        "variant only;\nraw/stripped are reported descriptively.".format(
            H7_SUCCESS_TARGET_CORRECT_ONLY
        )
    )
    print()


def _select_pair(df: pd.DataFrame, pair: tuple[str, ...]) -> pd.DataFrame:
    """Restrict to two model_shorts and keep only prompt families present for
    BOTH — so a family one model lacks (e.g. 4.8-only debugging/refactoring
    fixtures the old arms never generated) can't leak a single-class fold."""
    df = df[df["model_short"].isin(pair)].copy()
    both = (
        df.groupby("prompt_family_id")["model_short"].nunique().eq(2)
    )
    keep = both[both].index
    return df[df["prompt_family_id"].isin(keep)].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="H7 code-only classifier (binary, prompt-family-held-out CV)."
    )
    parser.add_argument(
        "--pair",
        type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()),
        default=(),
        help="exactly two model_short names to compare (e.g. "
        "'gpt_5_5,claude_opus_4_8'); keeps only families present for both",
    )
    args = parser.parse_args(argv)
    if args.pair and len(args.pair) != 2:
        parser.error(f"--pair needs exactly two model_short names, got {args.pair}")

    for name, path in (("raw", CODE_FEATURES_RAW_PATH), ("stripped", CODE_FEATURES_STRIPPED_PATH)):
        if not path.exists():
            print(f"({path.name} missing — run `python -m analysis.build_code_features` first)")
            continue
        df = pd.read_parquet(path)
        if args.pair:
            present = set(df["model_short"].unique())
            unknown = set(args.pair) - present
            if unknown:
                parser.error(f"model_short not in parquet: {sorted(unknown)}; present: {sorted(present)}")
            df = _select_pair(df, args.pair)
            print(f"[pair {args.pair} | families both-present: "
                  f"{sorted(df['prompt_family_id'].unique())}]")
        else:
            # H7 is a binary comparison. With >2 models a no-pair run would be a
            # 3-class CV with single-model families in the folds — not the
            # intended test. Force an explicit pair instead of reporting a
            # misleading score.
            models = sorted(df["model_short"].unique())
            if len(models) > 2:
                parser.error(
                    f"{path.name} has {len(models)} models {models}; the H7 classifier is a "
                    f"binary comparison — pass --pair MODEL_A,MODEL_B "
                    f"(e.g. --pair gpt_5_5,claude_opus_4_8)"
                )
        evaluate_variant(name, df)


if __name__ == "__main__":
    main()
