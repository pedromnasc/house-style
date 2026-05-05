"""
Descriptive summary of B.4 trait-cue judgments per §6.2's two-stage analysis.

Stage 1: evidence-present rate per (model, trait) — binary outcome (NA vs non-NA).
Stage 2: trait intensity conditional on evidence — mean score among non-NA.

This is descriptive only. The §6.2 confirmatory mixed-effects fit (with prompt
as random effect, Bonferroni across 5 traits × 2 stages at α=0.005) is not
attempted at Phase 0 sample sizes — n=30 per model on creative writing only.
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


def _load(rubric_id: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def main(rubric_id: str = "trait_cue") -> None:
    rows = _load(rubric_id)
    if not rows:
        raise SystemExit(f"no judgments for rubric {rubric_id} — run `python -m judge.run {rubric_id}` first")

    by_model_trait: dict[tuple[str, str], list[tuple[bool, int | None]]] = defaultdict(list)
    for r in rows:
        scores = r["scores"]
        for trait in TRAITS:
            t = scores.get(trait)
            if t is None:
                continue
            present = bool(t["evidence_present"])
            score = int(t["score"]) if present else None
            by_model_trait[(r["model_label"], trait)].append((present, score))

    print(f"=== Trait-cue judgments ({rubric_id}, n={len(rows)} responses) ===\n")
    print(f"{'trait':<18} {'model':<8} {'n':>4} {'evid%':>7} {'mean|evid':>10} {'sd|evid':>9}")
    print("-" * 60)
    for trait in TRAITS:
        for label in ("claude", "gpt"):
            obs = by_model_trait.get((label, trait), [])
            if not obs:
                continue
            n = len(obs)
            evid = [o for o in obs if o[0]]
            evid_rate = len(evid) / n if n else 0.0
            scores = [o[1] for o in evid if o[1] is not None]
            mean = st.mean(scores) if scores else float("nan")
            sd = st.stdev(scores) if len(scores) > 1 else 0.0
            print(f"{trait:<18} {label:<8} {n:>4} {evid_rate*100:>6.1f}% {mean:>10.2f} {sd:>9.2f}")
        print()


if __name__ == "__main__":
    import sys
    rubric_id = sys.argv[1] if len(sys.argv) > 1 else "trait_cue"
    main(rubric_id)
