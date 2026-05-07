"""Build the §6.7 H7 code-feature parquets (raw + comments-stripped).

Loads C1-C7 coding generations from `data/raw/`, redacts identity
strings (§5.5 hygiene), extracts the fenced code block, and computes the
H7 feature vector twice — once on the raw code and once on a copy with
comments + docstrings stripped.

C12 (clarification probe) is excluded: under-specified by design, and
the response often contains no code at all (model asks a clarifying
question instead). It's a behavioral probe, not a coding task in the H7
sense; coverage lives in the C12 clarification rubric.

Outputs:
  - data/code_features_raw.parquet
  - data/code_features_stripped.parquet
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import (
    CODE_FEATURES_RAW_PATH,
    CODE_FEATURES_STRIPPED_PATH,
    DATA_RAW,
    MODELS,
)
from prompts.registry import CODING_CLARIFICATION_CATEGORY, CODING_PROMPTS
from scoring.code_extract import extract_code, has_fenced_code
from scoring.code_features import extract as extract_features
from scoring.code_strip import strip_comments_and_docstrings
from scoring.redaction import normalize_typography, redact

# §6.7 train set: every coding prompt except clarification probes (C12 today;
# §6.7 mentions adding 3-5 more under-specified probes in a future iteration —
# they'd land in CODING_CLARIFICATION_CATEGORY and be auto-excluded here).
INCLUDED_PROMPT_IDS: frozenset[str] = frozenset(
    p.id for p in CODING_PROMPTS if p.category != CODING_CLARIFICATION_CATEGORY
)


def _load_coding_rows() -> list[dict]:
    rows: list[dict] = []
    for model in MODELS:
        path: Path = DATA_RAW / f"{model.short}.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("prompt_id") in INCLUDED_PROMPT_IDS:
                    rows.append(row)
    return rows


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = _load_coding_rows()
    if not rows:
        raise SystemExit(
            "no C1-C7 coding generations found — run generation/run.py first"
        )

    raw_records: list[dict] = []
    stripped_records: list[dict] = []
    for r in rows:
        red = redact(r["text"])
        # §5.5 (line 269 of study_design.md): RQ1/RQ6/RQ7 classifiers train on
        # identity-redacted *and* typography-normalized text. Apply normalization
        # before fence-extraction so any smart quotes inside comments/docstrings
        # are folded — keeps H7 input hygiene aligned with H1 (build_features.py).
        normalized = normalize_typography(red.text)
        had_fence = has_fenced_code(normalized)
        code_raw = extract_code(normalized)
        strip_result = strip_comments_and_docstrings(code_raw)

        meta = {
            "model_label": r["model_label"],
            "model_short": r["model_short"],
            "prompt_id": r["prompt_id"],
            "prompt_family_id": r["prompt_family_id"],
            "category": r["category"],
            "run_idx": r["run_idx"],
            "redaction_strings_removed": red.strings_removed,
            "redaction_chars_removed": red.chars_removed,
            "had_fenced_code": had_fence,
            "comments_stripped": strip_result.comments_stripped,
            "docstrings_stripped": strip_result.docstrings_stripped,
            "strip_parse_failed": strip_result.parse_failed,
        }

        raw_records.append({**meta, **extract_features(code_raw)})
        stripped_records.append({**meta, **extract_features(strip_result.text)})

    df_raw = pd.DataFrame(raw_records)
    df_stripped = pd.DataFrame(stripped_records)
    CODE_FEATURES_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_parquet(CODE_FEATURES_RAW_PATH, index=False)
    df_stripped.to_parquet(CODE_FEATURES_STRIPPED_PATH, index=False)
    print(f"wrote {len(df_raw)} rows -> {CODE_FEATURES_RAW_PATH.name}")
    print(f"wrote {len(df_stripped)} rows -> {CODE_FEATURES_STRIPPED_PATH.name}")
    return df_raw, df_stripped


if __name__ == "__main__":
    build()
