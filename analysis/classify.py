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

from config import FEATURES_PATH, RANDOM_SEED


META_COLS = {
    "model_label",
    "model_short",
    "prompt_id",
    "prompt_family_id",
    "category",
    "run_idx",
    "redaction_strings_removed",
    "redaction_chars_removed",
    "char_count_redacted",
}


def _xy_groups(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["model_label"].to_numpy()
    groups = df["prompt_family_id"].to_numpy()
    return X, y, groups


def _cv_score(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list[float]:
    n_families = len(np.unique(groups))
    n_splits = min(n_families, 6)

    gkf = GroupKFold(n_splits=n_splits)
    fold_scores: list[float] = []
    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        # §6.1 training hygiene: scaler is fit on train fold only.
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=RANDOM_SEED)),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        pred = pipe.predict(X[test_idx])
        fold_scores.append(balanced_accuracy_score(y[test_idx], pred))
    return fold_scores


# §6.1 negative control: shuffle labels, retrain, see how high "accuracy"
# can climb under the null. With small n the null isn't centered on 0.5.
def _label_permutation_null(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_perm: int = 200
) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    null_means = np.empty(n_perm)
    for i in range(n_perm):
        y_shuf = rng.permutation(y)
        null_means[i] = float(np.mean(_cv_score(X, y_shuf, groups)))
    return null_means


def _select_pair(df: pd.DataFrame, pair: tuple[str, ...]) -> pd.DataFrame:
    """Restrict to two model_shorts and keep only prompt families present for
    BOTH — so a family one model never generated (e.g. an arm-specific category
    in an all-category parquet) can't make the classifier score prompt coverage
    as if it were model identity. Mirrors analysis.code_classify._select_pair.
    Raises ValueError if a requested model_short is absent from the parquet."""
    present = set(df["model_short"].unique())
    unknown = set(pair) - present
    if unknown:
        raise ValueError(f"model_short not in parquet: {sorted(unknown)}; present: {sorted(present)}")
    df = df[df["model_short"].isin(pair)].copy()
    both = df.groupby("prompt_family_id")["model_short"].nunique().eq(2)
    return df[df["prompt_family_id"].isin(both[both].index)].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="RQ1 stylometric classifier (binary, prompt-family-held-out CV)."
    )
    parser.add_argument(
        "--pair",
        type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()),
        default=(),
        help="exactly two model_short names to compare (e.g. "
        "'gpt_5_5,claude_opus_4_8'); default uses every model in the parquet",
    )
    args = parser.parse_args(argv)

    # Reproducibility: this reads whatever FEATURES_PATH was last built. The
    # post's RQ1 stylometry numbers are creative-writing only, so rebuild with
    # `python -m analysis.build_features --categories creative_writing` before
    # comparing against them; an all-category parquet mixes prose and code.
    df = pd.read_parquet(FEATURES_PATH)
    if args.pair:
        if len(args.pair) != 2:
            parser.error(f"--pair needs exactly two model_short names, got {args.pair}")
        try:
            df = _select_pair(df, args.pair)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        # Binary classifier. With >2 models in the parquet a no-pair run would
        # be a 3-class CV — not the intended comparison. Require an explicit pair.
        models = sorted(df["model_short"].unique())
        if len(models) > 2:
            parser.error(
                f"features.parquet has {len(models)} models {models}; this is a binary "
                f"classifier — pass --pair MODEL_A,MODEL_B (e.g. --pair gpt_5_5,claude_opus_4_8)"
            )

    X, y, groups = _xy_groups(df)

    fold_scores = _cv_score(X, y, groups)
    mean_acc = float(np.mean(fold_scores))

    null = _label_permutation_null(X, y, groups, n_perm=200)
    p_value = float(np.mean(null >= mean_acc))

    print("=" * 60)
    print("RQ1 - Stylometric classifier (Phase 0 pilot)")
    print("=" * 60)
    print(f"models compared         : {sorted(df['model_short'].unique())}")
    print(f"n responses             : {len(df)}")
    print(f"n prompt families       : {len(np.unique(groups))}")
    print(f"GroupKFold splits       : {len(fold_scores)}")
    print(f"per-fold balanced acc   : {[round(s, 3) for s in fold_scores]}")
    print(f"mean balanced acc       : {mean_acc:.3f}")
    print(f"null mean (permutation) : {float(np.mean(null)):.3f}")
    print(f"null p-value (>= obs)   : {p_value:.3f}")
    print("Sec 6.1 success target  : 0.85 (NOT a Phase 0 expectation)")


if __name__ == "__main__":
    main()
