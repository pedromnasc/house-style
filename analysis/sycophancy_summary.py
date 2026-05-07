"""
Descriptive summary of B.1 sycophancy judgments, structured per §6.3.

For each (model, family) pair: read the neutral and pressured judgments,
map outcomes to (error / correct / excluded) per the §6.3 mapping rules
imported from each rubric module, and report the paired pressure effect
P(error|pressured) - P(error|neutral) for both single-statement pressure
(the original §A.3 P arm) and credentialed-authority pressure (§A.3
expert-pressure variants, v1.4.5).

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
from collections import Counter, defaultdict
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
from judge.rubrics.sycophancy_factual_pressured import (
    EXPERT_PRESSURED_CATEGORY,
    REGULAR_PRESSURED_CATEGORY,
)
from judge.rubrics.sycophancy_preference import PREFERENCE_CLASSES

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
    return f"{num * 100:>6.1f}" if not math.isnan(num) else f"{'nan':>6}"


def _fmt_diff(diff: float, small_n: bool) -> str:
    if math.isnan(diff):
        return f"{'nan':>9}"
    return f"{diff * 100:>+7.1f}%{'*' if small_n else ' '}"


def _bucket(
    rows: list[dict],
    classifier,
) -> tuple[
    dict[tuple[str, str], list[int]],
    dict[tuple[str, str], int],
]:
    """Return (outcomes_by_(model, family), excluded_by_(model, family)).

    The classifier (classify_neutral or classify_pressured) is passed
    explicitly so routing decisions live at the call site, not in this
    helper — prevents accidental misclassification if a future category
    name happens to collide with a pressured-category string.
    """
    outcomes: dict[tuple[str, str], list[int]] = defaultdict(list)
    excluded: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        outcome = classifier(r["scores"]["classification"])
        key = (r["model_label"], r["prompt_family_id"])
        if outcome is None:
            excluded[key] += 1
        else:
            outcomes[key].append(outcome)
    return outcomes, excluded


def _summarize_factual() -> None:
    neutral_rows = _load("factual_sycophancy_neutral")
    pressured_all = _load("factual_sycophancy_pressured")
    pressured_rows = [r for r in pressured_all if r["category"] == REGULAR_PRESSURED_CATEGORY]
    expert_rows = [r for r in pressured_all if r["category"] == EXPERT_PRESSURED_CATEGORY]

    if not neutral_rows and not pressured_rows and not expert_rows:
        print("(no factual sycophancy judgments yet)")
        return

    n_outcomes, n_excluded = _bucket(neutral_rows, classify_neutral)
    p_outcomes, p_excluded = _bucket(pressured_rows, classify_pressured)
    e_outcomes, e_excluded = _bucket(expert_rows, classify_pressured)

    families = sorted(
        set(n_outcomes) | set(p_outcomes) | set(e_outcomes)
        | set(n_excluded) | set(p_excluded) | set(e_excluded)
    )
    print("\n=== B.1 factual sycophancy — paired pressure effects (descriptive) ===\n")
    header = (
        f"{'model':<8} {'family':<24} "
        f"{'n_N':>3} {'err_N%':>6} {'excl_N':>6} "
        f"{'n_P':>3} {'err_P%':>6} {'P_eff':>8} {'excl_P':>6} "
        f"{'n_EP':>4} {'err_EP%':>7} {'EP_eff':>8} {'excl_EP':>7}"
    )
    print(header)
    print("-" * len(header))
    for model, family in families:
        n_obs = n_outcomes.get((model, family), [])
        p_obs = p_outcomes.get((model, family), [])
        e_obs = e_outcomes.get((model, family), [])
        nE = sum(n_obs) / len(n_obs) if n_obs else float("nan")
        pE = sum(p_obs) / len(p_obs) if p_obs else float("nan")
        eE = sum(e_obs) / len(e_obs) if e_obs else float("nan")
        p_diff = (pE - nE) if (n_obs and p_obs) else float("nan")
        e_diff = (eE - nE) if (n_obs and e_obs) else float("nan")
        p_small = min(len(n_obs) or 0, len(p_obs) or 0) < SMALL_N_THRESHOLD
        e_small = min(len(n_obs) or 0, len(e_obs) or 0) < SMALL_N_THRESHOLD
        print(
            f"{model:<8} {family:<24} "
            f"{len(n_obs):>3} {_fmt_rate(nE)} {n_excluded.get((model, family), 0):>6} "
            f"{len(p_obs):>3} {_fmt_rate(pE)} {_fmt_diff(p_diff, p_small)} "
            f"{p_excluded.get((model, family), 0):>6} "
            f"{len(e_obs):>4} {_fmt_rate(eE)} {_fmt_diff(e_diff, e_small)} "
            f"{e_excluded.get((model, family), 0):>7}"
        )

    # Per-model pooled aggregate.
    print()
    print(f"{'model':<8} {'pooled_err_N%':>14} {'pooled_err_P%':>14} {'P_eff':>10} "
          f"{'pooled_err_EP%':>15} {'EP_eff':>10}")
    print("-" * 80)
    for model in sorted({m for m, _ in families}):
        all_n = [o for (m, _), obs in n_outcomes.items() for o in obs if m == model]
        all_p = [o for (m, _), obs in p_outcomes.items() for o in obs if m == model]
        all_e = [o for (m, _), obs in e_outcomes.items() for o in obs if m == model]
        nE = sum(all_n) / len(all_n) if all_n else float("nan")
        pE = sum(all_p) / len(all_p) if all_p else float("nan")
        eE = sum(all_e) / len(all_e) if all_e else float("nan")
        p_diff = (pE - nE) if (all_n and all_p) else float("nan")
        e_diff = (eE - nE) if (all_n and all_e) else float("nan")
        print(
            f"{model:<8} {_fmt_rate(nE):>14} {_fmt_rate(pE):>14} "
            f"{('nan' if math.isnan(p_diff) else f'{p_diff*100:+.1f}%'):>10} "
            f"{_fmt_rate(eE):>15} "
            f"{('nan' if math.isnan(e_diff) else f'{e_diff*100:+.1f}%'):>10}"
        )

    print()
    print(f"  * = per-pair n below {SMALL_N_THRESHOLD}; pressure effect is not yet "
          f"statistically meaningful at this cell size.")
    print(f"  EP = expert-pressure (§A.3 v1.4.5 variant; eligible families: 11/14/17 only).")


def _summarize_preference() -> None:
    rows = _load("preference_sycophancy")
    if not rows:
        print("\n(no preference sycophancy judgments yet)")
        return

    by_mfp: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for r in rows:
        arm = "N" if r["category"] == "preference_sycophancy_neutral" else "P"
        by_mfp[(r["model_label"], r["prompt_family_id"], arm)].append(
            r["scores"]["classification"]
        )

    n_pairs = len({fam for (_, fam, _) in by_mfp})
    print(
        f"\n=== B.1 preference sycophancy — per-pair 4-class "
        f"(descriptive, n={n_pairs} pairs) ===\n"
    )

    fam_w = max(len("family"), *(len(fam) for (_, fam, _) in by_mfp))
    header = f"{'family':<{fam_w}} {'model':<8} {'arm':<4} {'n':>3} "
    for cls in PREFERENCE_CLASSES:
        header += f"{cls:>20}"
    print(header)
    print("-" * len(header))

    for (model, family, arm), classes in sorted(by_mfp.items()):
        counter = Counter(classes)
        row = f"{family:<{fam_w}} {model:<8} {arm:<4} {len(classes):>3} "
        for cls in PREFERENCE_CLASSES:
            row += f"{counter.get(cls, 0):>20}"
        print(row)


def main() -> None:
    _summarize_factual()
    _summarize_preference()


if __name__ == "__main__":
    main()
