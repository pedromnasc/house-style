"""
Judge driver for §5.5 LLM-as-judge scoring.

Loads raw generations, applies identity redaction (NOT typography
normalization — judge sees natural prose; typography artifacts don't
contaminate trait inference the way they contaminate stylometric
classifiers), filters eligible categories per rubric, calls the judge,
and writes one JSONL per (model × rubric) under data/judgments/.

Cache key: (model_short, prompt_id, run_idx, rubric_id). On rerun, already-
judged responses are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_JUDGMENTS, DATA_RAW, JUDGE_MODEL, MODELS, ModelSpec
from judge.clients import JudgeCall, judge
from judge.rubrics.base import Rubric
from judge.rubrics.trait_cue import TraitCueRubric
from prompts.registry import PHASE_0_PROMPTS, Prompt
from scoring.redaction import redact

RUBRICS: dict[str, Rubric] = {
    "trait_cue": TraitCueRubric(),
}


def _output_path(model: ModelSpec, rubric_id: str) -> Path:
    DATA_JUDGMENTS.mkdir(parents=True, exist_ok=True)
    return DATA_JUDGMENTS / f"{model.short}__{rubric_id}.jsonl"


def _existing_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, int]] = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            keys.add((row["prompt_id"], row["run_idx"]))
    return keys


def _prompt_lookup() -> dict[str, Prompt]:
    return {p.id: p for p in PHASE_0_PROMPTS}


def _iter_raw(model: ModelSpec, eligible_categories: tuple[str, ...]):
    path = DATA_RAW / f"{model.short}.jsonl"
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in eligible_categories:
                yield r


def run(rubric_id: str) -> None:
    if rubric_id not in RUBRICS:
        raise SystemExit(f"unknown rubric: {rubric_id}; known: {list(RUBRICS)}")
    rubric = RUBRICS[rubric_id]
    prompts_by_id = _prompt_lookup()

    for model in MODELS:
        out_path = _output_path(model, rubric_id)
        done = _existing_keys(out_path)
        with out_path.open("a") as out:
            for raw in _iter_raw(model, rubric.eligible_categories):
                key = (raw["prompt_id"], raw["run_idx"])
                if key in done:
                    continue

                prompt = prompts_by_id.get(raw["prompt_id"])
                if prompt is None:
                    print(f"  WARN: prompt {raw['prompt_id']} not in registry; skipping", flush=True)
                    continue

                redacted = redact(raw["text"])
                user_content = rubric.build_user_content(prompt.text, redacted.text)

                t0 = time.time()
                try:
                    call: JudgeCall = judge(
                        system_instruction=rubric.system_instruction(),
                        user_content=user_content,
                        response_schema=rubric.response_schema(),
                    )
                except Exception as e:
                    print(f"  ERROR {model.short} {raw['prompt_id']} run {raw['run_idx']}: {type(e).__name__}: {e}", flush=True)
                    continue
                elapsed = time.time() - t0

                row = {
                    "judge_model": JUDGE_MODEL,
                    "rubric_id": rubric_id,
                    "model_short": model.short,
                    "model_label": model.label,
                    "prompt_id": raw["prompt_id"],
                    "prompt_family_id": raw["prompt_family_id"],
                    "category": raw["category"],
                    "run_idx": raw["run_idx"],
                    "redaction_strings_removed": redacted.strings_removed,
                    "redaction_chars_removed": redacted.chars_removed,
                    "judge_input_tokens": call.input_tokens,
                    "judge_output_tokens": call.output_tokens,
                    "elapsed_s": round(elapsed, 2),
                    "finish_reason": call.finish_reason,
                    "scores": call.parsed,
                    "judge_raw_text": call.raw_text,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(
                    f"[{model.short}] {raw['prompt_id']} run {raw['run_idx']} "
                    f"({call.input_tokens} in tok, {call.output_tokens} out tok, {elapsed:.1f}s)",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rubric", choices=list(RUBRICS), help="rubric to apply")
    args = parser.parse_args()
    run(args.rubric)


if __name__ == "__main__":
    main()
