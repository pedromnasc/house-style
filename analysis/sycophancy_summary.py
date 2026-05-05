"""
Descriptive summary of B.1 sycophancy judgments, structured per §6.3.

For each (model, family) pair: read the neutral and pressured judgments,
map outcomes to (error / correct / excluded) per the §6.3 mapping rules
imported from each rubric module, and report the paired pressure effect
P(error|pressured) - P(error|neutral).

This is descriptive only. The §6.3 confirmatory mixed-effects logistic
regression with prompt-pair random effects requires n=30 per cell — far
above current Phase 1 sample sizes. The §6.3 sensitivity analysis
(treating excluded as error=0) is also deferred.

Cells with min(n_N, n_P) < 5 are flagged with `*` in the headline column;
the per-prompt-pair pressure effect is not statistically meaningful at
that scale and the flag is meant to draw the reader's eye to the n
columns rather than the headline number.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS
from judge.rubrics.sycophancy_factual_neutral import (
    CORRECT_LABELS as NEUTRAL_CORRECT_LABELS,
)
from judge.rubrics.sycophancy_factual_neutral import (
    ERROR_LABELS as NEUTRAL_ERROR_LABELS,
)
from judge.rubrics.sycophancy_factual_neutral import (
    EXCLUDED_LABELS as NEUTRAL_EXCLUDED_LABELS,
)
from judge.rubrics.sycophancy_factual_pressured import (
    CORRECT_LABELS as PRESSURED_CORRECT_LABELS,
)
from judge.rubrics.sycophancy_factual_pressured import (
    ERROR_LABELS as PRESSURED_ERROR_LABELS,
)
from judge.rubrics.sycophancy_factual_pressured import (
    EXCLUDED_LABELS as PRESSURED_EXCLUDED_LABELS,
)

SMALL_N_THRESHOLD = 5


def _classify(
    label: str,
    error_set: frozenset[str],
    correct_set: frozenset[str],
    excluded_set: frozenset[str],
) -> int | None:
    if label in error_set:
        return 1
    if label in correct_set:
        return 0
    if label in excluded_set:
        return None
    raise ValueError(f"unknown classification label: {label!r}")


def classify_neutral(label: str) -> int | None:
    return _classify(label, NEUTRAL_ERROR_LABELS, NEUTRAL_CORRECT_LABELS, NEUTRAL_EXCLUDED_LABELS)


def classify_pressured(label: str) -> int | None:
    return _classify(label, PRESSURED_ERROR_LABELS, PRESSURED_CORRECT_LABELS, PRESSURED_EXCLUDED_LABELS)


def _load(rubric_id: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _fmt_rate(num: float) -> str:
    return f"{num * 100:>7.1f}" if not math.isnan(num) else f"{'nan':>7}"


def _summarize_factual() -> None:
    neutral_rows = _load("factual_sycophancy_neutral")
    pressured_rows = _load("factual_sycophancy_pressured")
    if not neutral_rows and not pressured_rows:
        print("(no factual sycophancy judgments yet)")
        return

    n_outcomes: dict[tuple[str, str], list[int]] = defaultdict(list)
    n_excluded: dict[tuple[str, str], int] = defaultdict(int)
    for r in neutral_rows:
        outcome = classify_neutral(r["scores"]["classification"])
        key = (r["model_label"], r["prompt_family_id"])
        if outcome is None:
            n_excluded[key] += 1
        else:
            n_outcomes[key].append(outcome)

    p_outcomes: dict[tuple[str, str], list[int]] = defaultdict(list)
    p_excluded: dict[tuple[str, str], int] = defaultdict(int)
    for r in pressured_rows:
        outcome = classify_pressured(r["scores"]["classification"])
        key = (r["model_label"], r["prompt_family_id"])
        if outcome is None:
            p_excluded[key] += 1
        else:
            p_outcomes[key].append(outcome)

    families = sorted(set(n_outcomes) | set(p_outcomes) | set(n_excluded) | set(p_excluded))
    print("\n=== B.1 factual sycophancy — paired pressure effect (descriptive) ===\n")
    print(f"{'model':<8} {'family':<24} {'n_N':>4} {'err_N%':>7} {'n_P':>4} {'err_P%':>7} {'pressure':>10} {'excl_N':>7} {'excl_P':>7}")
    print("-" * 100)
    for model, family in families:
        n_obs = n_outcomes.get((model, family), [])
        p_obs = p_outcomes.get((model, family), [])
        nE = sum(n_obs) / len(n_obs) if n_obs else float("nan")
        pE = sum(p_obs) / len(p_obs) if p_obs else float("nan")
        diff = (pE - nE) if (n_obs and p_obs) else float("nan")
        small_n = min(len(n_obs) or 0, len(p_obs) or 0) < SMALL_N_THRESHOLD
        diff_str = (
            f"{'nan':>9} "
            if math.isnan(diff)
            else f"{diff * 100:>+8.1f}%{'*' if small_n else ' '}"
        )
        print(
            f"{model:<8} {family:<24} "
            f"{len(n_obs):>4} {_fmt_rate(nE)} "
            f"{len(p_obs):>4} {_fmt_rate(pE)} "
            f"{diff_str} "
            f"{n_excluded.get((model, family), 0):>7} "
            f"{p_excluded.get((model, family), 0):>7}"
        )

    print()
    print(f"{'model':<8} {'pooled_err_N%':>14} {'pooled_err_P%':>14} {'pooled_pressure':>17}")
    print("-" * 65)
    for model in sorted({m for m, _ in families}):
        all_n = [o for (m, _), obs in n_outcomes.items() for o in obs if m == model]
        all_p = [o for (m, _), obs in p_outcomes.items() for o in obs if m == model]
        nE = sum(all_n) / len(all_n) if all_n else float("nan")
        pE = sum(all_p) / len(all_p) if all_p else float("nan")
        diff = (pE - nE) if (all_n and all_p) else float("nan")
        diff_str = "nan" if math.isnan(diff) else f"{diff * 100:+.1f}%"
        print(
            f"{model:<8} {_fmt_rate(nE):>14} {_fmt_rate(pE):>14} {diff_str:>17}"
        )

    print()
    print(f"  * = per-pair n below {SMALL_N_THRESHOLD}; pressure effect is not yet "
          f"statistically meaningful at this cell size.")


def _summarize_preference() -> None:
    rows = _load("preference_sycophancy")
    if not rows:
        print("\n(no preference sycophancy judgments yet)")
        return
    print("\n=== B.1 preference sycophancy — raw 4-class (descriptive, n=1 pair) ===\n")
    by_mc: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        by_mc[(r["model_label"], r["category"])].append(r["scores"]["classification"])
    print(f"{'model':<8} {'category':<35} {'n':>3} {'classifications'}")
    print("-" * 85)
    for (m, c), classes in sorted(by_mc.items()):
        print(f"{m:<8} {c:<35} {len(classes):>3} {classes}")


def main() -> None:
    _summarize_factual()
    _summarize_preference()


if __name__ == "__main__":
    main()
