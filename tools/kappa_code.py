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
}

CONTROL_KEYS = {"b": "back", "q": "quit/save", "?": "show legend"}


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

    if args.rubric not in KEYMAPS:
        print(
            f"error: no keymap defined for rubric {args.rubric!r}; "
            f"add one to KEYMAPS in tools/kappa_code.py",
            file=sys.stderr,
        )
        return 2
    keymap = KEYMAPS[args.rubric]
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
