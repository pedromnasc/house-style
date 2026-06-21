"""Shared loaders for `data/judgments/` JSONL.

The `load_judgments(rubric_id)` helper unifies a small JSONL-loading block
duplicated across analysis/judgments_summary.py, refusal_summary.py,
moral_summary.py, coding_summary.py, and sycophancy_summary.py.
The κ harness in tools/ uses this; the existing analysis scripts can
migrate in a follow-up PR.
"""
from __future__ import annotations

import json
from pathlib import Path

from config import DATA_JUDGMENTS


def load_judgments(rubric_id: str, data_dir: Path = DATA_JUDGMENTS) -> list[dict]:
    """Load every judgment row for a rubric, across all per-model files."""
    rows: list[dict] = []
    for path in sorted(Path(data_dir).glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
    return rows
