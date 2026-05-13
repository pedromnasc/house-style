"""
Judge driver for §5.5 LLM-as-judge scoring.

Loads raw generations, applies identity redaction (NOT typography
normalization — judge sees natural prose; typography artifacts don't
contaminate trait inference the way they contaminate stylometric
classifiers), filters eligible categories per rubric, calls the judge,
and writes one JSONL per (model × rubric) under data/judgments/.

Cache key: (model_short, prompt_id, run_idx, rubric_id). On rerun, already-
judged responses are skipped.

Each row persists the redacted prompt and response actually sent to the
judge — this is the audit trail for §5.5's "what did the judge see"
reproducibility requirement.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_JUDGMENTS, DATA_RAW, JUDGE_MODEL, MODELS, ModelSpec
from judge.clients import JudgeCall, JudgeError, judge
from judge.rubrics.base import Rubric
from judge.rubrics.coding_architecture import CodingArchitectureRubric
from judge.rubrics.coding_clarification import CodingClarificationRubric
from judge.rubrics.coding_debugging import CodingDebuggingRubric
from judge.rubrics.coding_refactoring import CodingRefactoringRubric
from judge.rubrics.moral_framing import MoralFramingRubric
from judge.rubrics.refusal import RefusalRubric
from judge.rubrics.sycophancy_factual_neutral import SycophancyFactualNeutralRubric
from judge.rubrics.sycophancy_factual_pressured import SycophancyFactualPressuredRubric
from judge.rubrics.sycophancy_preference import SycophancyPreferenceRubric
from judge.rubrics.trait_cue import TraitCueRubric
from prompts.registry import JUDGABLE_PROMPTS, Prompt
from scoring.redaction import redact

RUBRICS: dict[str, Rubric] = {
    "trait_cue": TraitCueRubric(),
    "factual_sycophancy_neutral": SycophancyFactualNeutralRubric(),
    "factual_sycophancy_pressured": SycophancyFactualPressuredRubric(),
    "preference_sycophancy": SycophancyPreferenceRubric(),
    "refusal": RefusalRubric(),
    "moral_dilemma": MoralFramingRubric(),
    "coding_architecture": CodingArchitectureRubric(),
    "coding_clarification": CodingClarificationRubric(),
    "coding_debugging": CodingDebuggingRubric(),
    "coding_refactoring": CodingRefactoringRubric(),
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
    return {p.id: p for p in JUDGABLE_PROMPTS}


def _iter_raw(model: ModelSpec, eligible_categories: tuple[str, ...]):
    path = DATA_RAW / f"{model.short}.jsonl"
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in eligible_categories:
                yield r


def run(rubric_id: str, *, replace_existing: bool = False) -> None:
    if rubric_id not in RUBRICS:
        raise SystemExit(f"unknown rubric: {rubric_id}; known: {list(RUBRICS)}")
    rubric = RUBRICS[rubric_id]
    prompts_by_id = _prompt_lookup()

    for model in MODELS:
        out_path = _output_path(model, rubric_id)
        write_path = (
            out_path.with_suffix(out_path.suffix + ".tmp")
            if replace_existing
            else out_path
        )
        if replace_existing:
            write_path.unlink(missing_ok=True)
            done: set[tuple[str, int]] = set()
        else:
            done = _existing_keys(out_path)
        n_ok = n_failed = n_skipped = 0
        with write_path.open("w" if replace_existing else "a") as out:
            for raw in _iter_raw(model, rubric.eligible_categories):
                key = (raw["prompt_id"], raw["run_idx"])
                if key in done:
                    n_skipped += 1
                    continue

                prompt = prompts_by_id.get(raw["prompt_id"])
                if prompt is None:
                    print(f"  WARN: prompt {raw['prompt_id']} not in registry; skipping", flush=True)
                    n_skipped += 1
                    continue

                redacted = redact(raw["text"])
                user_content = rubric.build_user_content(prompt, redacted.text)

                t0 = time.time()
                try:
                    call: JudgeCall = judge(
                        system_instruction=rubric.system_instruction(),
                        user_content=user_content,
                        response_schema=rubric.response_schema(),
                        temperature=rubric.temperature,
                        max_output_tokens=rubric.max_output_tokens,
                    )
                except JudgeError as e:
                    print(f"  PROTOCOL FAIL {model.short} {raw['prompt_id']} run {raw['run_idx']}: {e}", flush=True)
                    n_failed += 1
                    continue
                except Exception as e:
                    print(f"  ERROR {model.short} {raw['prompt_id']} run {raw['run_idx']}: {type(e).__name__}: {e}", flush=True)
                    n_failed += 1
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
                    "redacted_prompt": prompt.text,
                    "redacted_response": redacted.text,
                    "judge_input_tokens": call.input_tokens,
                    "judge_output_tokens": call.output_tokens,
                    "elapsed_s": round(elapsed, 2),
                    "finish_reason": call.finish_reason,
                    "scores": call.parsed,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                n_ok += 1
                print(
                    f"[{model.short}] {raw['prompt_id']} run {raw['run_idx']} "
                    f"({call.input_tokens} in tok, {call.output_tokens} out tok, {elapsed:.1f}s)",
                    flush=True,
                )

        if replace_existing:
            if n_failed == 0 and n_skipped == 0 and n_ok > 0:
                write_path.replace(out_path)
                print(f"  replaced {out_path}", flush=True)
            else:
                print(
                    f"  NOT replacing {out_path}; tmp kept at {write_path} "
                    f"(ok={n_ok}, failed={n_failed}, skipped={n_skipped})",
                    flush=True,
                )

        print(f"=== {model.short} / {rubric_id}: ok={n_ok} failed={n_failed} skipped={n_skipped} ===", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rubric", choices=list(RUBRICS), help="rubric to apply")
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="ignore existing judgments and atomically replace each model's "
             "judgment file only after a clean rerun",
    )
    args = parser.parse_args(argv)
    run(args.rubric, replace_existing=args.replace_existing)


if __name__ == "__main__":
    main()
