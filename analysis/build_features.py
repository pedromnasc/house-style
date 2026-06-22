from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import DATA_RAW, FEATURES_PATH, MODELS
from scoring.redaction import normalize_typography, redact
from scoring.stylometry import extract


def _load_raw(categories: tuple[str, ...] | None = None) -> list[dict]:
    wanted = set(categories) if categories else None
    rows: list[dict] = []
    for model in MODELS:
        path: Path = DATA_RAW / f"{model.short}.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                if wanted is None or r["category"] in wanted:
                    rows.append(r)
    return rows


def build(categories: tuple[str, ...] | None = None) -> pd.DataFrame:
    rows = _load_raw(categories)
    if not rows:
        raise SystemExit("no raw generations found — run generation/run.py first")

    records: list[dict] = []
    for r in rows:
        red = redact(r["text"])
        normalized = normalize_typography(red.text)
        feats = extract(normalized).to_dict()
        records.append(
            {
                "model_label": r["model_label"],
                "model_short": r["model_short"],
                "prompt_id": r["prompt_id"],
                "prompt_family_id": r["prompt_family_id"],
                "category": r["category"],
                "run_idx": r["run_idx"],
                "redaction_strings_removed": red.strings_removed,
                "redaction_chars_removed": red.chars_removed,
                "char_count_redacted": len(red.text),
                **feats,
            }
        )
    df = pd.DataFrame(records)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_PATH, index=False)
    cats = sorted(df["category"].unique())
    print(f"wrote {len(df)} rows ({cats}) -> {FEATURES_PATH}")
    return df


def _parse_csv(s: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in s.split(",") if item.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract stylometric features from raw generations."
    )
    parser.add_argument(
        "--categories",
        type=_parse_csv,
        default=(),
        help="restrict to these prompt categories (e.g. 'creative_writing'); "
        "default uses every category present in data/raw",
    )
    args = parser.parse_args()
    build(categories=args.categories or None)
