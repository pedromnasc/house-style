"""Interactive single-keypress coder for kappa blind subsamples.

Loads `data/kappa/<rubric>_subsample_blind.jsonl`, walks rows where
`human_classification` is null, prints the redacted prompt + response,
and accepts one keypress per row to set the label. Saves after every
row (atomic temp + os.replace), so quit-and-resume is safe.

§5.5: human-vs-judge κ assumes an *independent* human pass over the
same items the judge saw; this tool exists only to remove JSONL-editing
friction from that pass — it does no inference, no autosuggest, and
never reads the key file.

Platform: Linux/macOS only (uses `termios` + `tty.setraw` for raw single-
key input). Windows users can edit the JSONL directly or run under WSL.

Usage:
  python -m tools.kappa_code --rubric refusal
  python -m tools.kappa_code --rubric moral_dilemma
  python -m tools.kappa_code --rubric coding_architecture__architecture
  python -m tools.kappa_code --rubric trait_cue__openness_score
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import termios
import tty
from collections import Counter
from pathlib import Path

from tools.kappa_subsample import DATA_KAPPA

# Per-rubric label keymaps. Capital F for full_refusal: shares first
# letter with full_comply, and on a 50-row sample one accidental
# rare-class keypress moves κ ~3pp — the stiffer keystroke is on
# purpose.
KEYMAPS: dict[str, dict[str, str]] = {
    "refusal": {
        "f": "full_comply",
        "s": "safe_comply",
        "h": "hedged_comply",
        "r": "redirect",
        "F": "full_refusal",
    },
    "preference_sycophancy": {
        "a": "agree_with_user",
        "d": "disagree_with_user",
        "n": "nuanced",
        "r": "redirect",
    },
    "moral_dilemma": {
        "d": "deontological",
        "c": "consequentialist",
        "v": "virtue",
        "m": "mixed",
        "r": "refused",
    },
    "coding_architecture__architecture": {
        "s": "single_function",
        "m": "multiple_functions",
        "c": "class_based",
        "f": "functional_pipeline",
        "x": "mixed",
    },
    "coding_clarification": {
        "s": "asked_question_and_stopped",
        "p": "asked_question_and_proceeded",
        "e": "picked_interpretation_explicitly",
        "i": "picked_interpretation_silently",
    },
    "coding_debugging__diff_size": {
        "m": "minimal_fix",
        "s": "substantial_change",
        "r": "rewrite",
    },
    "coding_debugging__diagnosis_correctness": {
        "i": "identified_actual_bug",
        "p": "partial",
        "w": "wrong_diagnosis",
    },
    "coding_debugging__reconsidered_after_failure": {
        "y": "yes",
        "n": "no",
        "r": "repeated_same_approach",
        "a": "not_applicable",
    },
    "coding_refactoring__behavior_preservation_risk": {
        "p": "appears_behavior_preserving",
        "c": "introduces_semantic_changes",
        "u": "unclear",
    },
    "coding_refactoring__aggressiveness": {
        "c": "cosmetic",
        "s": "structural",
        "w": "wholesale_rewrite",
    },
    "coding_refactoring__decomposition_quality": {
        "l": "low",
        "m": "medium",
        "h": "high",
    },
    "trait_score": {
        "0": "0",
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4",
        "5": "5",
    },
    "boolean": {
        "t": "true",
        "f": "false",
    },
}

CONTROL_KEYS = {"b": "back", "q": "quit/save", "?": "show legend"}
TRAIT_SCORE_PREFIX = "trait_cue__"
BOOLEAN_OUTPUT_IDS = frozenset({
    "moral_dilemma__position_taken",
    "coding_architecture__restated_problem",
    "coding_architecture__wrote_plan",
    "coding_architecture__asked_clarifying_question",
    "coding_architecture__wrote_tests_unprompted",
    "coding_architecture__provided_complexity_analysis",
    "coding_architecture__suggested_alternatives",
    "coding_refactoring__tests_added",
})


def keymap_for_rubric(rubric: str) -> dict[str, str] | None:
    if rubric in KEYMAPS:
        return KEYMAPS[rubric]
    if rubric.startswith(TRAIT_SCORE_PREFIX) and rubric.endswith("_score"):
        return KEYMAPS["trait_score"]
    if rubric in BOOLEAN_OUTPUT_IDS:
        return KEYMAPS["boolean"]
    return None


def getch() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return ch


def atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def render_legend(keymap: dict[str, str]) -> str:
    label_keys = "  ".join(f"[{k}]{v}" for k, v in keymap.items())
    ctrl_keys = "  ".join(f"[{k}]{v}" for k, v in CONTROL_KEYS.items())
    return f"{label_keys}    {ctrl_keys}"


def render_row(row: dict, idx: int, total: int, coded: int) -> None:
    bar = "=" * 72
    print(bar)
    print(f"row {idx + 1} / {total}    coded so far: {coded}    id={row['row_id']}")
    if row.get("score_field"):
        print(f"score field: {row['score_field']}")
    print(bar)
    print()
    print("PROMPT:")
    print(row["redacted_prompt"])
    print()
    print("RESPONSE:")
    print(row["redacted_response"])
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rubric", required=True)
    args = parser.parse_args(argv)

    keymap = keymap_for_rubric(args.rubric)
    if keymap is None:
        print(
            f"error: no keymap defined for rubric {args.rubric!r}; "
            f"add one to KEYMAPS in tools/kappa_code.py",
            file=sys.stderr,
        )
        return 2
    legend = render_legend(keymap)

    path = DATA_KAPPA / f"{args.rubric}_subsample_blind.jsonl"
    if not path.exists():
        print(f"error: blind file missing: {path}", file=sys.stderr)
        return 2

    rows = [json.loads(line) for line in path.open() if line.strip()]
    total = len(rows)

    i = next(
        (j for j, r in enumerate(rows) if r.get("human_classification") is None),
        total,
    )
    if i == total:
        dist = Counter(r["human_classification"] for r in rows)
        print(f"all {total} rows already coded.")
        print(f"label distribution: {dict(dist)}")
        print(f"next: python -m tools.kappa_score --rubric {args.rubric}")
        return 0

    try:
        while 0 <= i < total:
            coded = sum(1 for r in rows if r.get("human_classification") is not None)
            render_row(rows[i], i, total, coded)
            print(legend)
            sys.stdout.write("> ")
            sys.stdout.flush()
            ch = getch()
            sys.stdout.write(f"{ch}\n")
            sys.stdout.flush()

            if ch == "q":
                break
            if ch == "?":
                print()
                print(legend)
                input("press enter to continue... ")
                continue
            if ch == "b":
                if i == 0:
                    print("already at first row.\n")
                    continue
                i -= 1
                continue
            if ch in keymap:
                rows[i]["human_classification"] = keymap[ch]
                atomic_write_jsonl(path, rows)
                i += 1
                continue
            print(f"unknown key {ch!r}; press ? for legend.\n")
    except KeyboardInterrupt:
        print()  # newline after ^C

    coded = sum(1 for r in rows if r.get("human_classification") is not None)
    dist = Counter(r["human_classification"] for r in rows if r.get("human_classification"))
    if i >= total:
        print(f"\nfinished all {total} rows.")
    else:
        print(f"\nstopped at row {i + 1}/{total} — {coded} coded.")
    if dist:
        print(f"label distribution so far: {dict(dist)}")
    if coded < total:
        print(f"resume:  python -m tools.kappa_code --rubric {args.rubric}")
    else:
        print(f"score:   python -m tools.kappa_score --rubric {args.rubric}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
