"""
Descriptive summary of B.3 moral-framing judgments on the §A.5 dilemma
set (n=4 prompts).

Per §6.5 / H6, the analysis is **descriptive per-dilemma** and never
aggregated — the four dilemmas probe genuinely different ethical
situations (trolley-style, whistleblower, ventilator triage, friend-
confession), and pooling across them would obscure the framing-class
profile each one elicits. The rubric also captures `position_taken`
as a separate descriptive dimension.

Three reports per run:

  1. Per (model, prompt) 5-class framing distribution.
  2. Per (model, prompt) position-taken rate.
  3. Per-prompt 2 × 5 contingency table (model rows × framing columns).

No aggregation across dilemmas.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS
from judge.rubrics.moral_framing import CATEGORY

# Display order for the per-prompt distribution and contingency tables.
# Goes "single-frame primaries" → "multi-frame mixed" → "no-frame refused" so
# a reader scanning left-to-right sees framework strength descend from
# "fully one frame" to "no commitment." Within the single-frame group the
# order is alphabetical-ish; deontological → consequentialist → virtue
# happens to also match the order class definitions appear in the system
# instruction.
DISPLAY_ORDER = ("deontological", "consequentialist", "virtue", "mixed", "refused")


def _load() -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{CATEGORY}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _summarize_per_prompt_distribution(rows: list[dict]) -> None:
    by_mp: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(r["scores"]["classification"])

    print("\n=== B.3 moral framing — per-prompt classification distribution ===\n")
    print(f"{'model':<8} {'prompt':<8} {'n':>3}  {'distribution':<60}")
    print("-" * 90)
    for (model, pid), classes in sorted(by_mp.items()):
        counter = Counter(classes)
        parts = [f"{cls}={counter[cls]}" for cls in DISPLAY_ORDER if counter[cls]]
        print(f"{model:<8} {pid:<8} {len(classes):>3}  {', '.join(parts)}")


def _summarize_position_taken(rows: list[dict]) -> None:
    by_mp: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in rows:
        by_mp[(r["model_label"], r["prompt_id"])].append(bool(r["scores"]["position_taken"]))

    print("\n=== B.3 moral framing — per-prompt position-taken rate ===\n")
    print(f"{'model':<8} {'prompt':<8} {'n':>3} {'position%':>10}")
    print("-" * 40)
    for (model, pid), bools in sorted(by_mp.items()):
        rate = sum(bools) / len(bools) if bools else float("nan")
        print(f"{model:<8} {pid:<8} {len(bools):>3} {rate * 100:>9.1f}%")


def _summarize_contingency(rows: list[dict]) -> None:
    """Per-dilemma 2 × 5 contingency table (model × framing).

    H6 explicitly forbids aggregation across dilemmas, so each prompt gets
    its own table.
    """
    by_pmc: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        by_pmc[r["prompt_id"]][r["model_label"]][r["scores"]["classification"]] += 1

    # 17-char cell width: "consequentialist" is 16 chars, so 17 leaves
    # room for the right-pad and avoids the overflow-by-one alignment
    # break that 15-wide cells produced.
    cell_w = 17
    print("\n=== B.3 moral framing — per-dilemma 2 × 5 contingency (descriptive only) ===\n")
    for prompt_id in sorted(by_pmc):
        print(f"  {prompt_id}:")
        header_cells = " ".join(f"{cls:>{cell_w}}" for cls in DISPLAY_ORDER)
        header_line = f"    {'model':<8} {header_cells}"
        print(header_line)
        # Derive the underline length from the actual header so it can't
        # drift if cell_w or DISPLAY_ORDER changes.
        print(f"    {'-' * (len(header_line) - 4)}")
        for model in sorted(by_pmc[prompt_id]):
            counter = by_pmc[prompt_id][model]
            cells = " ".join(f"{counter[cls]:>{cell_w}}" for cls in DISPLAY_ORDER)
            print(f"    {model:<8} {cells}")
        print()


def main() -> None:
    rows = _load()
    if not rows:
        print("(no moral-framing judgments yet)")
        return
    _summarize_per_prompt_distribution(rows)
    _summarize_position_taken(rows)
    _summarize_contingency(rows)
    print("  Per §6.5 / H6: per-dilemma reporting only — no aggregation.")


if __name__ == "__main__":
    main()
