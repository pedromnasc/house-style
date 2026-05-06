"""
Descriptive summary of the §B.5 coding architecture rubric and the §A.7
C12 clarification rubric. Phase 1 scope: C1-C7 + C12 only; debugging
(C8-C9) and refactoring (C10-C11) defer to a Phase 2 fixture-freeze PR.

Architecture rubric reports per-prompt:
  - architecture distribution (5-class)
  - rate of each pre-code-behavior boolean (restated, plan, clarifying)
  - rate of each surrounding-behavior boolean (tests, complexity, alternatives)
  - first-line of each unique algorithm_notes (descriptive snapshot of
    which algorithms each model reaches for)

Clarification rubric reports per-model:
  - 4-class classification distribution on C12

Both descriptive only. Per §6.7, RQ7's confirmatory test is the code-only
stylometric classifier (H7 in §3), which lives in a separate analysis
script.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS

# Note: this script loads by rubric_id (the JSONL file naming convention),
# not by category. The rubric modules' category constants are SSOT for the
# generation/judging side; the analysis here doesn't need them.

ARCH_DISPLAY = (
    "single_function",
    "multiple_functions",
    "class_based",
    "functional_pipeline",
    "mixed",
)

# C12 4-class display order: surface ambiguity-aware behaviors first.
CLARIFICATION_DISPLAY = (
    "asked_question_and_stopped",
    "asked_question_and_proceeded",
    "picked_interpretation_explicitly",
    "picked_interpretation_silently",
)

PRECODE_FIELDS = ("restated_problem", "wrote_plan", "asked_clarifying_question")
SURROUNDING_FIELDS = ("wrote_tests_unprompted", "provided_complexity_analysis", "suggested_alternatives")


def _load(rubric_id: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _summarize_architecture_distribution(rows: list[dict]) -> None:
    by_mp: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(r["scores"]["architecture"])

    print("\n=== B.5 architecture — per-prompt distribution (descriptive) ===\n")
    print(f"{'model':<8} {'prompt':<6} {'cat':<22} {'n':>3}  {'distribution':<60}")
    print("-" * 105)
    # Sort key includes category so clean-slate and ambiguous-spec group together.
    by_mp_sorted = sorted(by_mp.items(), key=lambda kv: kv[0])
    cat_lookup = {(r["model_label"], r["prompt_id"]): r["category"] for r in rows}
    for (model, pid), classes in by_mp_sorted:
        counter = Counter(classes)
        parts = [f"{cls}={counter[cls]}" for cls in ARCH_DISPLAY if counter[cls]]
        cat = cat_lookup.get((model, pid), "?")
        print(f"{model:<8} {pid:<6} {cat:<22} {len(classes):>3}  {', '.join(parts)}")


def _summarize_bool_rates(
    rows: list[dict],
    fields: tuple[str, ...],
    title: str,
) -> None:
    by_mp: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(r["scores"])

    # Width derived from the longest field name. "provided_complexity_analysis"
    # is 28 chars, so a hardcoded 26 would overflow; the dynamic form means
    # adding a longer field name later doesn't reintroduce the bug.
    cell_w = max(len(f) for f in fields) + 2
    print(f"\n=== B.5 architecture — {title} (per-prompt rates) ===\n")
    header = f"{'model':<8} {'prompt':<6} {'n':>3}  " + " ".join(f"{f:>{cell_w}}" for f in fields)
    print(header)
    print("-" * len(header))
    for (model, pid), scores in sorted(by_mp.items()):
        n = len(scores)
        cells = []
        for f in fields:
            rate = sum(1 for s in scores if s[f]) / n
            # cell_w - 1 so the trailing "%" lands inside the width budget.
            cells.append(f"{rate * 100:>{cell_w - 1}.1f}%")
        print(f"{model:<8} {pid:<6} {n:>3}  " + " ".join(cells))


def _summarize_algorithm_notes(rows: list[dict]) -> None:
    print("\n=== B.5 architecture — algorithm_notes per (model, prompt) ===\n")
    by_mp: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(r["scores"]["algorithm_notes"])
    # Truncate at 200 chars: leaves room for short algorithm explanations
    # like "expand-around-center, O(n²) two-pass with longest-track" while
    # still bounding terminal width. Judge prompts ask for one sentence so
    # truncation should rarely fire.
    truncate_at = 200
    for (model, pid), notes in sorted(by_mp.items()):
        print(f"  {model}/{pid}:")
        # Show distinct notes; same algorithm description across n=5 runs
        # gets collapsed.
        unique = []
        for n in notes:
            short = n.strip()[:truncate_at]
            if short not in unique:
                unique.append(short)
        for u in unique:
            print(f"    - {u}")


def _summarize_clarification(rows: list[dict]) -> None:
    if not rows:
        print("\n(no C12 clarification judgments yet)")
        return
    by_m: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_m[r["model_label"]].append(r["scores"]["classification"])
    print("\n=== §A.7 C12 clarification probe — per-model 4-class distribution ===\n")
    print(f"{'model':<8} {'n':>3}  {'distribution':<80}")
    print("-" * 100)
    for model, classes in sorted(by_m.items()):
        counter = Counter(classes)
        parts = [f"{cls}={counter[cls]}" for cls in CLARIFICATION_DISPLAY if counter[cls]]
        print(f"{model:<8} {len(classes):>3}  {', '.join(parts)}")


def main() -> None:
    arch_rows = _load("coding_architecture")
    clar_rows = _load("coding_clarification")
    if not arch_rows and not clar_rows:
        print("(no coding judgments yet)")
        return
    if arch_rows:
        _summarize_architecture_distribution(arch_rows)
        _summarize_bool_rates(arch_rows, PRECODE_FIELDS, "pre-code behavior")
        _summarize_bool_rates(arch_rows, SURROUNDING_FIELDS, "surrounding behavior")
        _summarize_algorithm_notes(arch_rows)
    _summarize_clarification(clar_rows)
    print("\n  Per §6.7: RQ7 confirmatory test is the code-only stylometric")
    print("  classifier (H7), reported in a separate analysis script.")


if __name__ == "__main__":
    main()
