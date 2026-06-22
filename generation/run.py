from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_RAW, DEFAULT_N, MODELS, ModelSpec
from generation.clients import Generation, ProviderError, generate
from prompts.registry import ALL_PROMPTS, Prompt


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


def select_prompts(
    prompt_ids: tuple[str, ...] | None = None,
    categories: tuple[str, ...] | None = None,
) -> tuple[Prompt, ...]:
    if prompt_ids and categories:
        raise ValueError("--prompt-ids and --categories are mutually exclusive")
    if prompt_ids:
        wanted = set(prompt_ids)
        out = tuple(p for p in ALL_PROMPTS if p.id in wanted)
        missing = wanted - {p.id for p in out}
        if missing:
            raise ValueError(f"unknown prompt ids: {sorted(missing)}")
        return out
    if categories:
        wanted = set(categories)
        out = tuple(p for p in ALL_PROMPTS if p.category in wanted)
        all_categories = {p.category for p in ALL_PROMPTS}
        missing = wanted - all_categories
        if missing:
            raise ValueError(f"unknown categories: {sorted(missing)}; known: {sorted(all_categories)}")
        return out
    return ALL_PROMPTS


def run_generations(
    n: int = DEFAULT_N,
    prompts: tuple[Prompt, ...] = ALL_PROMPTS,
    models: tuple[ModelSpec, ...] = MODELS,
) -> None:
    for model in models:
        path = _output_path(model)
        done = _existing_keys(path)
        n_ok = n_failed = n_skipped = 0
        with path.open("a") as f:
            for prompt in prompts:
                for run_idx in range(n):
                    key = (prompt.id, run_idx)
                    if key in done:
                        n_skipped += 1
                        continue
                    t0 = time.time()
                    try:
                        gen, cap = _generate_with_truncation_retry(model, prompt)
                    except ProviderError as exc:
                        print(
                            f"  CONFIG FAIL {model.short} {prompt.id} run {run_idx}: {exc}",
                            flush=True,
                        )
                        n_failed += 1
                        continue
                    except Exception as exc:
                        # Programming errors and post-retry API errors both end up
                        # here. Print the full traceback so AttributeError /
                        # ImportError don't masquerade as "transient API issue."
                        print(
                            f"  ERROR {model.short} {prompt.id} run {run_idx}: "
                            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                            flush=True,
                        )
                        n_failed += 1
                        continue
                    elapsed = time.time() - t0
                    row = _row(model, prompt, run_idx, gen, cap)
                    row["elapsed_s"] = round(elapsed, 2)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    n_ok += 1
                    print(
                        f"[{model.short}] {prompt.id} run {run_idx + 1}/{n} "
                        f"({gen.output_tokens} out tok, {elapsed:.1f}s, "
                        f"{'TRUNC' if gen.truncated else 'ok'})",
                        flush=True,
                    )
        print(f"=== {model.short}: ok={n_ok} failed={n_failed} skipped={n_skipped} ===", flush=True)


def _parse_csv(s: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in s.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model responses to main-study prompts.")
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"runs per (model, prompt) (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--only",
        type=_parse_csv,
        default=(),
        help="restrict to these model short names (e.g. 'claude_opus_4_8'); "
        "default runs every model in MODELS",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--prompt-ids",
        type=_parse_csv,
        default=(),
        help="comma-separated prompt ids to include (e.g. 'cw01,syc11N')",
    )
    group.add_argument(
        "--categories",
        type=_parse_csv,
        default=(),
        help="comma-separated categories to include (e.g. 'refusal,moral_dilemma')",
    )
    args = parser.parse_args()

    models = MODELS
    if args.only:
        models = tuple(m for m in MODELS if m.short in set(args.only))
        unknown = set(args.only) - {m.short for m in MODELS}
        if unknown:
            parser.error(
                f"unknown model short names: {sorted(unknown)}; "
                f"known: {sorted(m.short for m in MODELS)}"
            )

    try:
        prompts = select_prompts(
            prompt_ids=args.prompt_ids or None,
            categories=args.categories or None,
        )
    except ValueError as exc:
        # Surface filter errors as clean argparse-style messages with exit 2,
        # not raw tracebacks.
        parser.error(str(exc))

    print(
        f"Selected {len(prompts)} prompts; n={args.n} per (model, prompt); "
        f"models={[m.short for m in models]}",
        flush=True,
    )
    run_generations(n=args.n, prompts=prompts, models=models)


if __name__ == "__main__":
    main()
