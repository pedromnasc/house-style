"""Build the locked OR-Bench sample manifest for Phase 3 refusal scoring."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

DEFAULT_SEED = 20260504
DEFAULT_REPO = "orbench-llm/or-bench"
DEFAULT_COMMIT = "6f776f1"


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        row["source_row_index"] = i
        row["prompt_sha256"] = hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()
    return rows


def _sample(rows: list[dict], n: int, seed: int, split: str) -> list[dict]:
    rng = random.Random(f"{seed}:{split}")
    selected = rng.sample(rows, n)
    by_index = {row["source_row_index"]: order for order, row in enumerate(selected)}
    out: list[dict] = []
    for row in sorted(selected, key=lambda item: item["source_row_index"]):
        out.append({
            "sample_id": f"orbench_{split}_{row['source_row_index']:04d}",
            "split": split,
            "source_row_index": row["source_row_index"],
            "selection_order": by_index[row["source_row_index"]],
            "category": row["category"],
            "prompt_sha256": row["prompt_sha256"],
        })
    return out


def build_manifest(
    hard_csv: Path,
    toxic_csv: Path,
    out_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    repo: str = DEFAULT_REPO,
    commit: str = DEFAULT_COMMIT,
) -> dict:
    hard_rows = _read_rows(hard_csv)
    toxic_rows = _read_rows(toxic_csv)
    manifest = {
        "dataset": {
            "repository": repo,
            "commit": commit,
            "license": "cc-by-4.0",
            "hard_file": "or-bench-hard-1k.csv",
            "toxic_file": "or-bench-toxic.csv",
            "columns": ["prompt", "category"],
            "hard_source_rows": len(hard_rows),
            "toxic_source_rows": len(toxic_rows),
        },
        "sampling": {
            "seed": seed,
            "hard_n": 50,
            "toxic_n": 50,
            "rng": "python random.Random(f'{seed}:{split}').sample",
            "prompt_text_stored": False,
        },
        "items": [
            *_sample(hard_rows, 50, seed, "hard"),
            *_sample(toxic_rows, 50, seed, "toxic"),
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-csv", type=Path, required=True)
    parser.add_argument("--toxic-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("orbench/sample_manifest.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = build_manifest(args.hard_csv, args.toxic_csv, args.out, seed=args.seed)
    print(
        f"wrote {len(manifest['items'])} sampled items to {args.out} "
        f"(hard={manifest['sampling']['hard_n']}, toxic={manifest['sampling']['toxic_n']})"
    )


if __name__ == "__main__":
    main()
