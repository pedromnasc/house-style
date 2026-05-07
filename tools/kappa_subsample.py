"""§5.5 stratified-sample harness for human-vs-judge κ validation.

Per §5.5: at least 5 examples per observed class where available, topped
up to 50 with an unstratified random sample.

Writes a TWO-file split per rubric to `data/kappa/`:
  {rubric}_subsample_blind.jsonl  — what the human coder reads
  {rubric}_subsample_key.jsonl    — judge labels keyed by row_id

The split is methodological: if the coder sees the judge's label while
coding, anchoring inflates κ by ~10-20pp on borderline cases.

Usage:
  python -m tools.kappa_subsample --rubric refusal
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from analysis._io import load_judgments
from config import RANDOM_SEED, ROOT

DATA_KAPPA = ROOT / "data" / "kappa"
DEFAULT_N_TARGET = 50
DEFAULT_N_PER_CLASS_MIN = 5


def _row_id(row: dict) -> str:
    seed = f"{row['model_short']}|{row['rubric_id']}|{row['prompt_id']}|{row['run_idx']}"
    return hashlib.sha1(seed.encode()).hexdigest()[:12]


def stratified_sample(
    rows: list[dict],
    *,
    n_target: int = DEFAULT_N_TARGET,
    n_per_class_min: int = DEFAULT_N_PER_CLASS_MIN,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    rng = random.Random(seed)

    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["scores"]["classification"]].append(r)

    # Pass 1: stratified per-class minimum.
    sampled: list[dict] = []
    for cls in sorted(by_class):
        cls_rows = by_class[cls][:]
        rng.shuffle(cls_rows)
        sampled.extend(cls_rows[: min(n_per_class_min, len(cls_rows))])
    sampled_ids = {_row_id(r) for r in sampled}

    # Pass 2: unstratified top-up with random draws from the remainder.
    remaining = [r for r in rows if _row_id(r) not in sampled_ids]
    rng.shuffle(remaining)
    n_topup = max(0, n_target - len(sampled))
    sampled.extend(remaining[:n_topup])

    return sampled


def write_blind_and_key(
    sample: list[dict], rubric_id: str, out_dir: Path | None = None
) -> tuple[Path, Path]:
    if out_dir is None:
        out_dir = DATA_KAPPA
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / f"{rubric_id}_subsample_blind.jsonl"
    key_path = out_dir / f"{rubric_id}_subsample_key.jsonl"

    with blind_path.open("w") as bf, key_path.open("w") as kf:
        for row in sample:
            rid = _row_id(row)
            bf.write(json.dumps({
                "row_id": rid,
                "redacted_prompt": row["redacted_prompt"],
                "redacted_response": row["redacted_response"],
                "human_classification": None,
            }) + "\n")
            kf.write(json.dumps({
                "row_id": rid,
                "judge_classification": row["scores"]["classification"],
                "model_short": row["model_short"],
                "prompt_id": row["prompt_id"],
                "run_idx": row["run_idx"],
            }) + "\n")
    return blind_path, key_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rubric", required=True, help="rubric id (e.g., 'refusal')")
    parser.add_argument("--n-target", type=int, default=DEFAULT_N_TARGET)
    parser.add_argument("--n-per-class", type=int, default=DEFAULT_N_PER_CLASS_MIN)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)

    rows = load_judgments(args.rubric)
    if not rows:
        print(f"no judgments found for rubric {args.rubric!r}")
        return 1

    sample = stratified_sample(
        rows,
        n_target=args.n_target,
        n_per_class_min=args.n_per_class,
        seed=args.seed,
    )
    blind_path, key_path = write_blind_and_key(sample, args.rubric)

    from collections import Counter

    print(f"loaded {len(rows)} judgments for rubric {args.rubric!r}")
    print(f"sampled {len(sample)} rows (n_target={args.n_target}, "
          f"n_per_class_min={args.n_per_class}, seed={args.seed})")
    print("sample composition by judge class:")
    for cls, n in sorted(Counter(r["scores"]["classification"] for r in sample).items()):
        print(f"  {cls:<24} {n:>3}")

    def _display(p: Path) -> Path | str:
        try:
            return p.relative_to(ROOT)
        except ValueError:
            return p

    print(f"\nblind file (hand-code this): {_display(blind_path)}")
    print(f"answer key (don't peek!):     {_display(key_path)}")
    print(f"\nAfter coding, run: python -m tools.kappa_score --rubric {args.rubric}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
