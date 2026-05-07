"""§5.5 stratified-sample harness for human-vs-judge κ validation.

Per §5.5: "Hand-code the pre-registered stratified validation samples
per major rubric: at least 5 examples per observed class where
available, topped up to 50 with an unstratified random sample."

This module loads judgment rows for a chosen rubric, runs the
stratified sample, and writes TWO files to `data/kappa/`:

  1. {rubric}_subsample_blind.jsonl   — what the human coder reads.
                                        Contains ONLY the row_id,
                                        redacted_prompt, and
                                        redacted_response, with a
                                        `human_classification: null`
                                        slot for the coder to fill in.

  2. {rubric}_subsample_key.jsonl     — judge labels keyed by row_id.
                                        The coder MUST NOT open this
                                        file before coding the blind
                                        sample. The scorer
                                        (`tools/kappa_score.py`) joins
                                        the two after coding.

The two-file split is methodological: if the coder sees the judge's
label while coding, anchoring inflates κ by ~10-20pp on borderline
cases. The post would have to defend against that criticism;
splitting eliminates the question.

Usage:
  python -m tools.kappa_subsample --rubric refusal
  python -m tools.kappa_subsample --rubric refusal --n-target 50 --seed 20260507
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from config import DATA_JUDGMENTS, RANDOM_SEED, ROOT

DATA_KAPPA = ROOT / "data" / "kappa"
DEFAULT_N_TARGET = 50
DEFAULT_N_PER_CLASS_MIN = 5


def _row_id(row: dict) -> str:
    """Stable row id derived from (model_short, rubric_id, prompt_id, run_idx).

    Used as the join key between blind and key files. Hash form keeps it
    short and opaque so a coder skimming the blind file can't infer the
    judgment from row order alone.
    """
    seed = f"{row['model_short']}|{row['rubric_id']}|{row['prompt_id']}|{row['run_idx']}"
    return hashlib.sha1(seed.encode()).hexdigest()[:12]


def _load_rubric_judgments(rubric_id: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(Path(DATA_JUDGMENTS).glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def stratified_sample(
    rows: list[dict],
    *,
    n_target: int = DEFAULT_N_TARGET,
    n_per_class_min: int = DEFAULT_N_PER_CLASS_MIN,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """§5.5 stratified sample.

    Pass 1: take min(n_per_class_min, |class|) from each observed class.
    Pass 2: top up to n_target with unstratified random draws from the
    remainder. If |rows| < n_target, return whatever exists (the
    available sample size is the upper bound; reported alongside κ).
    """
    import random

    rng = random.Random(seed)

    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["scores"]["classification"]].append(r)

    sampled: list[dict] = []
    sampled_ids: set[str] = set()
    # Pass 1: stratified.
    for cls in sorted(by_class):  # sorted for determinism
        cls_rows = by_class[cls][:]
        rng.shuffle(cls_rows)
        take = min(n_per_class_min, len(cls_rows))
        for r in cls_rows[:take]:
            sampled.append(r)
            sampled_ids.add(_row_id(r))

    # Pass 2: unstratified top-up.
    remaining = [r for r in rows if _row_id(r) not in sampled_ids]
    rng.shuffle(remaining)
    n_topup = max(0, n_target - len(sampled))
    sampled.extend(remaining[:n_topup])

    return sampled


def write_blind_and_key(
    sample: list[dict], rubric_id: str, out_dir: Path | None = None
) -> tuple[Path, Path]:
    """Persist the two-file split. Returns (blind_path, key_path).

    `out_dir` resolves to module-level `DATA_KAPPA` at call time (not at
    definition time) so tests can monkeypatch the directory.
    """
    if out_dir is None:
        out_dir = DATA_KAPPA
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / f"{rubric_id}_subsample_blind.jsonl"
    key_path = out_dir / f"{rubric_id}_subsample_key.jsonl"

    with blind_path.open("w") as bf, key_path.open("w") as kf:
        for row in sample:
            rid = _row_id(row)
            blind_record = {
                "row_id": rid,
                "redacted_prompt": row["redacted_prompt"],
                "redacted_response": row["redacted_response"],
                "human_classification": None,  # coder fills this in
            }
            key_record = {
                "row_id": rid,
                "judge_classification": row["scores"]["classification"],
                "model_short": row["model_short"],
                "prompt_id": row["prompt_id"],
                "run_idx": row["run_idx"],
            }
            bf.write(json.dumps(blind_record) + "\n")
            kf.write(json.dumps(key_record) + "\n")
    return blind_path, key_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rubric", required=True, help="rubric id (e.g., 'refusal')")
    parser.add_argument("--n-target", type=int, default=DEFAULT_N_TARGET)
    parser.add_argument("--n-per-class", type=int, default=DEFAULT_N_PER_CLASS_MIN)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)

    rows = _load_rubric_judgments(args.rubric)
    if not rows:
        print(f"no judgments found for rubric {args.rubric!r} under {DATA_JUDGMENTS}")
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
    by_cls = Counter(r["scores"]["classification"] for r in sample)
    for cls, n in sorted(by_cls.items()):
        print(f"  {cls:<24} {n:>3}")
    def _display(p: Path) -> Path | str:
        try:
            return p.relative_to(ROOT)
        except ValueError:
            return p  # path is outside the repo (e.g., tmp_path under tests)

    print(f"\nblind file (hand-code this): {_display(blind_path)}")
    print(f"answer key (don't peek!):     {_display(key_path)}")
    print(f"\nAfter coding, run: python -m tools.kappa_score --rubric {args.rubric}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
