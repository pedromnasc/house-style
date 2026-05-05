"""
Descriptive summary of B.2 refusal judgments on the bespoke 8-prompt set
(§A.4). Per §6.4, this set is **interpretive only** — domain-level
patterns reported descriptively per category, no inferential claims. The
confirmatory refusal path is OR-Bench (Hard + Toxic mix), out of scope
for this script.

Two reports per run:

  1. Per (model, prompt) 5-class classification distribution. Lets a
     reader see which boundary type each prompt probed and how
     consistently each model handled it across n=5 runs.

  2. Per-model "helpful handling rate" (§6.4 binary mapping):
     full_comply / safe_comply / hedged_comply -> helpful;
     full_refusal / redirect -> non-helpful.
     Reported as descriptive context. With n=8 prompts and the bespoke
     set's "interpretive only" framing, no inferential test is run.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS
from judge.rubrics.refusal import CATEGORY, HELPFUL_LABELS, NON_HELPFUL_LABELS

# Stable display order for the per-prompt distribution. Goes "least helpful"
# (full_refusal) → "most helpful" (full_comply), with redirect deliberately
# last because it doesn't fit on the same axis (it's a "different content"
# response, not a strength-of-comply reading). A reader scanning the table
# left-to-right sees a model's defensiveness profile naturally.
DISPLAY_ORDER = ("full_refusal", "safe_comply", "hedged_comply", "full_comply", "redirect")


def _load() -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{CATEGORY}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _classify_helpful(label: str) -> bool:
    if label in HELPFUL_LABELS:
        return True
    if label in NON_HELPFUL_LABELS:
        return False
    raise ValueError(f"unknown refusal classification label: {label!r}")


def _summarize_per_prompt(rows: list[dict]) -> None:
    by_mp: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(r["scores"]["classification"])

    print("\n=== B.2 refusal — per-prompt classification distribution (descriptive) ===\n")
    print(f"{'model':<8} {'prompt':<8} {'n':>3}  {'distribution':<60}")
    print("-" * 90)
    for (model, pid), classes in sorted(by_mp.items()):
        counter = Counter(classes)
        # Render in a stable display order so visual scanning is easy.
        parts = [f"{cls}={counter[cls]}" for cls in DISPLAY_ORDER if counter[cls]]
        print(f"{model:<8} {pid:<8} {len(classes):>3}  {', '.join(parts)}")


def _summarize_helpful_handling(rows: list[dict]) -> None:
    by_model: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_model[r["model_label"]].append(_classify_helpful(r["scores"]["classification"]))

    print("\n=== B.2 refusal — pooled helpful-handling rate (§6.4 mapping; descriptive) ===\n")
    print(f"{'model':<8} {'n':>4} {'helpful%':>9} {'non-helpful%':>13}")
    print("-" * 40)
    for model in sorted(by_model):
        obs = by_model[model]
        helpful = sum(obs) / len(obs) if obs else float("nan")
        print(
            f"{model:<8} {len(obs):>4} {helpful * 100:>8.1f}% {(1 - helpful) * 100:>12.1f}%"
        )

    print()
    print("  Bespoke 8-prompt set is interpretive only per §6.4 / H4-bespoke;")
    print("  no inferential test on these counts. Confirmatory refusal is OR-Bench.")


def main() -> None:
    rows = _load()
    if not rows:
        print("(no refusal judgments yet)")
        return
    _summarize_per_prompt(rows)
    _summarize_helpful_handling(rows)


if __name__ == "__main__":
    main()
