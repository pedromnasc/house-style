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
  python -m tools.kappa_subsample --rubric moral_dilemma
  python -m tools.kappa_subsample --rubric coding_architecture --field architecture
  python -m tools.kappa_subsample --rubric trait_cue --field openness.score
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
    score_field = row.get("kappa_score_field")
    field_part = f"|{score_field}" if score_field else ""
    seed = (
        f"{row['model_short']}|{row['rubric_id']}|"
        f"{row['prompt_id']}|{row['run_idx']}{field_part}"
    )
    return hashlib.sha1(seed.encode()).hexdigest()[:12]


def _score_value(row: dict, score_field: str) -> object:
    value: object = row["scores"]
    for part in score_field.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(
                f"score field {score_field!r} not found in row "
                f"{row['model_short']} {row['prompt_id']} run {row['run_idx']}"
            )
        value = value[part]
    return value


def _normalize_label(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _score_label(row: dict) -> str:
    if "kappa_label" in row:
        return row["kappa_label"]
    return _normalize_label(_score_value(row, "classification"))


def prepare_score_rows(rows: list[dict], score_field: str) -> list[dict]:
    """Attach kappa sampling labels for a specific `scores` field path.

    The historical/default path is `scores.classification`; for that case we
    preserve the old row_id seed so existing refusal/preference subsamples stay
    stable. Non-classification fields include the field path in the row_id so
    several κ files can be generated from the same judgment row.
    """
    if score_field == "classification":
        for row in rows:
            _score_value(row, score_field)
        return rows

    out: list[dict] = []
    for row in rows:
        copied = dict(row)
        value = _score_value(row, score_field)
        copied["kappa_score_field"] = score_field
        copied["kappa_label"] = _normalize_label(value)
        out.append(copied)
    return out


def default_output_id(rubric_id: str, score_field: str) -> str:
    if score_field == "classification":
        return rubric_id
    return f"{rubric_id}__{score_field.replace('.', '_')}"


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
        by_class[_score_label(r)].append(r)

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


def shared_field_sample(
    rows: list[dict],
    fields: list[str],
    *,
    n_target: int = DEFAULT_N_TARGET,
    seed: int = RANDOM_SEED,
) -> dict[str, list[dict]]:
    """Draw ONE set of <=n_target responses and project it onto every field.

    For multi-field rubrics where §6.2 wants the *same* responses scored on
    every field (trait_cue: 5 traits per response → "50 responses, each scored
    on all five traits, yielding 250 comparisons"), an independent per-field
    `stratified_sample` would force coders to read up to ``n_target × len(fields)``
    distinct responses. This picks responses once — deterministically, keyed by
    the unique ``(model_short, prompt_id, run_idx)`` tuple — and returns the
    per-field prepared rows for that single shared set, so every field's key
    file references identical responses.

    Per-field class stratification is deliberately *not* applied: it cannot hold
    simultaneously across fields on one shared sample (50 responses can't give
    ≥5 of every score on all five traits at once). The shared-response constraint
    of §6.2 is the binding one; sparse extreme cells are expected and tolerated by
    weighted κ / ICC.
    """
    rng = random.Random(seed)
    by_resp: dict[tuple, dict] = {}
    for r in rows:
        by_resp.setdefault((r["model_short"], r["prompt_id"], r["run_idx"]), r)
    keys = sorted(by_resp)  # sort before shuffle so the draw is seed-reproducible
    rng.shuffle(keys)
    chosen = keys[:n_target]
    return {
        field: prepare_score_rows([dict(by_resp[k]) for k in chosen], field)
        for field in fields
    }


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
            blind_row = {
                "row_id": rid,
                "redacted_prompt": row["redacted_prompt"],
                "redacted_response": row["redacted_response"],
                "human_classification": None,
            }
            key_row = {
                "row_id": rid,
                "judge_classification": _score_label(row),
                "model_short": row["model_short"],
                "prompt_id": row["prompt_id"],
                "run_idx": row["run_idx"],
            }
            if row.get("kappa_score_field"):
                blind_row["score_field"] = row["kappa_score_field"]
                key_row["score_field"] = row["kappa_score_field"]
            bf.write(json.dumps(blind_row) + "\n")
            kf.write(json.dumps(key_row) + "\n")
    return blind_path, key_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rubric", required=True, help="rubric id (e.g., 'refusal')")
    parser.add_argument(
        "--field",
        default="classification",
        help="dot path inside each judgment row's scores object "
             "(default: classification; examples: architecture, openness.score)",
    )
    parser.add_argument(
        "--output-id",
        default=None,
        help="basename for data/kappa files. Defaults to RUBRIC for "
             "classification, otherwise RUBRIC__FIELD_WITH_DOTS_AS_UNDERSCORES.",
    )
    parser.add_argument("--n-target", type=int, default=DEFAULT_N_TARGET)
    parser.add_argument("--n-per-class", type=int, default=DEFAULT_N_PER_CLASS_MIN)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--shared-fields",
        default=None,
        help="comma-separated score fields to sample on ONE shared set of "
             "responses (§6.2 trait_cue: same 50 responses scored on all five "
             "traits). Writes one blind/key pair per field; ignores --field and "
             "--n-per-class (per-field stratification can't hold across fields). "
             "Example: 'openness.score,conscientiousness.score,extraversion.score,"
             "agreeableness.score,neuroticism.score'.",
    )
    args = parser.parse_args(argv)

    rows = load_judgments(args.rubric)
    if not rows:
        print(f"no judgments found for rubric {args.rubric!r}")
        return 1

    from collections import Counter

    def _display(p: Path) -> Path | str:
        try:
            return p.relative_to(ROOT)
        except ValueError:
            return p

    if args.shared_fields:
        fields = [f.strip() for f in args.shared_fields.split(",") if f.strip()]
        try:
            per_field = shared_field_sample(
                rows, fields, n_target=args.n_target, seed=args.seed
            )
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        any_field = next(iter(per_field.values()))
        n_resp = len({(r["model_short"], r["prompt_id"], r["run_idx"]) for r in any_field})
        print(f"loaded {len(rows)} judgments for rubric {args.rubric!r}")
        print(f"shared-response sample: {n_resp} responses × {len(fields)} fields "
              f"(n_target={args.n_target}, seed={args.seed})")
        for field in fields:
            sample = per_field[field]
            output_id = default_output_id(args.rubric, field)
            blind_path, key_path = write_blind_and_key(sample, output_id)
            dist = dict(sorted(Counter(_score_label(r) for r in sample).items()))
            print(f"  {output_id}: {len(sample)} rows  {dist}")
        print(f"\nblind/key files written under {_display(DATA_KAPPA)} "
              f"(same {n_resp} responses across all {len(fields)} fields).")
        print("After coding each blind file, run tools.kappa_score per field.")
        return 0

    try:
        rows = prepare_score_rows(rows, args.field)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sample = stratified_sample(
        rows,
        n_target=args.n_target,
        n_per_class_min=args.n_per_class,
        seed=args.seed,
    )
    output_id = args.output_id or default_output_id(args.rubric, args.field)
    blind_path, key_path = write_blind_and_key(sample, output_id)

    print(f"loaded {len(rows)} judgments for rubric {args.rubric!r}")
    print(f"score field: {args.field}")
    print(f"output id: {output_id}")
    print(f"sampled {len(sample)} rows (n_target={args.n_target}, "
          f"n_per_class_min={args.n_per_class}, seed={args.seed})")
    print("sample composition by judge label:")
    for cls, n in sorted(Counter(_score_label(r) for r in sample).items()):
        print(f"  {cls:<24} {n:>3}")

    print(f"\nblind file (hand-code this): {_display(blind_path)}")
    print(f"answer key (don't peek!):     {_display(key_path)}")
    print(f"\nAfter coding, run: python -m tools.kappa_score --rubric {output_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
