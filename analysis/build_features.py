from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import DATA_RAW, FEATURES_PATH, MODELS
from scoring.redaction import normalize_typography, redact
from scoring.stylometry import extract


def _load_raw() -> list[dict]:
    rows: list[dict] = []
    for model in MODELS:
        path: Path = DATA_RAW / f"{model.short}.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def build() -> pd.DataFrame:
    rows = _load_raw()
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
    print(f"wrote {len(df)} rows -> {FEATURES_PATH}")
    return df


if __name__ == "__main__":
    build()
