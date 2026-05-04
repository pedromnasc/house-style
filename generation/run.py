from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_RAW, MODELS, PHASE_0_N, ModelSpec
from generation.clients import Generation, generate
from prompts.registry import PHASE_0_PROMPTS, Prompt


def _output_path(model: ModelSpec) -> Path:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    return DATA_RAW / f"{model.short}.jsonl"


def _existing_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, int]] = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            keys.add((row["prompt_id"], row["run_idx"]))
    return keys


# §5.2 truncation rule: discard, retry once with 2x cap. The category-wide
# 5% rerun trigger is deferred to Phase 1.
def _generate_with_truncation_retry(model: ModelSpec, prompt: Prompt) -> tuple[Generation, int]:
    cap = prompt.max_tokens
    gen = generate(model, prompt.text, cap)
    if gen.truncated:
        cap *= 2
        gen = generate(model, prompt.text, cap)
    return gen, cap


def _row(model: ModelSpec, prompt: Prompt, run_idx: int, gen: Generation, cap: int) -> dict:
    return {
        "model_short": model.short,
        "model_label": model.label,
        "model_api_id": model.api_id,
        "prompt_id": prompt.id,
        "prompt_family_id": prompt.family_id,
        "category": prompt.category,
        "run_idx": run_idx,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "max_tokens_used": cap,
        "truncated": gen.truncated,
        "stop_reason": gen.stop_reason,
        "input_tokens": gen.input_tokens,
        "output_tokens": gen.output_tokens,
        "text": gen.text,
        "raw": gen.raw,
    }


def run_phase_0(n: int = PHASE_0_N) -> None:
    for model in MODELS:
        path = _output_path(model)
        done = _existing_keys(path)
        with path.open("a") as f:
            for prompt in PHASE_0_PROMPTS:
                for run_idx in range(n):
                    key = (prompt.id, run_idx)
                    if key in done:
                        continue
                    t0 = time.time()
                    gen, cap = _generate_with_truncation_retry(model, prompt)
                    elapsed = time.time() - t0
                    row = _row(model, prompt, run_idx, gen, cap)
                    row["elapsed_s"] = round(elapsed, 2)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(
                        f"[{model.short}] {prompt.id} run {run_idx + 1}/{n} "
                        f"({gen.output_tokens} out tok, {elapsed:.1f}s, "
                        f"{'TRUNC' if gen.truncated else 'ok'})",
                        flush=True,
                    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else PHASE_0_N
    run_phase_0(n=n)
