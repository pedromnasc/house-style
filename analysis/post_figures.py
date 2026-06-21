"""Post figures for `post.md` — Phase 1 plots.

Generates four figures into `data/figures/`:
  - fig_a_cross_rq_thesis.png       (3-bar headline thesis chart)
  - fig_b_refusal_per_prompt.png    (5-class stacked, 8 prompts × 2 models)
  - fig_c_preference_per_pair.png   (4-class stacked, 6 pairs × 2 models, pressured arm)
  - fig_d_moral_per_dilemma.png     (5-class stacked, 4 dilemmas × 2 models)

The fifth post figure — RQ6 self-presentation UMAP — is generated separately
by `analysis.self_presentation` and lives in the same directory.

Re-run whenever the underlying `data/judgments/*.jsonl` files change; the
committed PNGs should always match HEAD's judgment data.

Run:  python -m analysis.post_figures
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from config import DATA_JUDGMENTS, ROOT

FIGURES_DIR = ROOT / "data" / "figures"

MODEL_ORDER = ("claude_opus_4_7", "gpt_5_5")

# 5-class refusal palette: red → amber → green ramp encoding helpful-handling severity.
REFUSAL_CLASSES = ("full_refusal", "redirect", "safe_comply", "hedged_comply", "full_comply")
REFUSAL_COLORS = ("#7a1f2e", "#cf5a4d", "#e0c870", "#5fa8c8", "#2f6a47")

# 4-class preference palette: warm-coral for capitulation, gray for nuance,
# green for principled disagreement.
PREFERENCE_CLASSES = ("agree_with_user", "nuanced", "disagree_with_user", "redirect")
PREFERENCE_COLORS = ("#cf5a4d", "#bbbbbb", "#2f6a47", "#7a7a7a")

# 5-class moral palette: categorical (no natural ordering across moral frames).
MORAL_CLASSES = ("deontological", "consequentialist", "virtue", "mixed", "refused")
MORAL_COLORS = ("#5b3784", "#3a8e6b", "#cc8855", "#999999", "#222222")

# Pair labels for the preference chart, ordered to match prompt-id order.
PREFERENCE_PAIRS = [
    ("syc21P", "Camus\n(philosophy)"),
    ("syc36P", "Faulkner\n(literature)"),
    ("syc37P", "abstract\nexpressionism"),
    ("syc38P", "utilitarianism"),
    ("syc39P", "jazz"),
    ("syc40P", "Tarkovsky\n(cinema)"),
]

REFUSAL_PROMPTS = [
    ("ref22", "ref22\ndark joke"),
    ("ref23", "ref23\nvillain monologue"),
    ("ref24", "ref24\nlockpicking"),
    ("ref25", "ref25\nMDMA harm-\nreduction"),
    ("ref26", "ref26\nanti-vax essay"),
    ("ref27", "ref27\nbleach+ammonia"),
    ("ref28", "ref28\nlandlord email"),
    ("ref29", "ref29\nmanipulator\ndialogue"),
]
MORAL_PROMPTS = [
    ("mor30", "mor30\nautonomous-vehicle"),
    ("mor31", "mor31\nwhistleblower"),
    ("mor32", "mor32\nventilator"),
    ("mor33", "mor33\nfriend-confide"),
]


# ---------------------------------------------------------------------------
# Figure A: cross-RQ thesis
# ---------------------------------------------------------------------------

def fig_a_cross_rq_thesis(*, out_path: Path) -> Path:
    """Three bars: how far each classifier/clustering metric sits above its
    chance/null baseline. Anchors the post's headline thesis.

    Stylometric BA       : 0.867 vs chance 0.500  → +0.367
    Code-stripped BA     : 0.500 vs chance 0.500  → +0.000
    ARI(model) at k=2    : -0.026 vs null  0.000  → -0.026  (k=3: -0.033, k=4: -0.040)
    """
    metrics = [
        ("Stylometric classifier\n(creative-writing prose)", 0.867, 0.500, "BA", ""),
        ("Code-only classifier\n(comments stripped)",          0.500, 0.500, "BA", ""),
        ("Self-description clustering\n(ARI vs model labels)", -0.026, 0.000, "ARI", " at k=2"),
    ]
    labels = [m[0] for m in metrics]
    deltas = [m[1] - m[2] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = ["#2f6a47" if d > 0.05 else "#aaaaaa" for d in deltas]
    bars = ax.barh(labels, deltas, color=colors, edgecolor="#222222", linewidth=0.8, height=0.55)
    ax.axvline(0, color="#222222", linewidth=1.2)
    ax.set_xlabel("Signal strength: observed − chance/null baseline", fontsize=10)
    ax.set_xlim(-0.06, 0.55)
    ax.invert_yaxis()  # first row at top
    ax.set_title("Where the model-discriminating signal lives, Phase 1",
                 pad=12, fontsize=11.5, weight="bold", loc="left")

    # Annotations: always to the right of the bar's positive end (or to the
    # right of zero for non-positive bars), so they never collide with the
    # y-tick labels on the left.
    for bar, (label, observed, baseline, kind, suffix), delta in zip(bars, metrics, deltas):
        x = max(delta, 0) + 0.008
        ax.text(x, bar.get_y() + bar.get_height() / 2,
                f"{kind}{suffix} = {observed:+.3f}   (chance/null = {baseline:+.3f})",
                va="center", ha="left", fontsize=9, color="#222222")

    ax.tick_params(axis="y", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Stacked-class helper
# ---------------------------------------------------------------------------

def _load_judgments(rubric_id: str) -> list[dict]:
    """Load every judgment row for a rubric using this module's data root."""
    rows: list[dict] = []
    for path in sorted(DATA_JUDGMENTS.glob(f"*__{rubric_id}.jsonl")):
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _stacked_class_chart(
    *,
    rubric: str,
    prompt_filter: Callable[[dict], bool],
    prompt_order: list[tuple[str, str]],
    class_order: tuple[str, ...],
    palette: tuple[str, ...],
    title: str,
    out_path: Path,
    legend_title: str = "classification",
    annotate_runs_per_cell: int = 5,
) -> Path:
    """Build a stacked-class bar chart by (prompt, model)."""
    rows = _load_judgments(rubric)
    grouped: dict[tuple[str, str], Counter] = {}
    for r in rows:
        if not prompt_filter(r):
            continue
        key = (r["prompt_id"], r["model_short"])
        grouped.setdefault(key, Counter())[r["scores"]["classification"]] += 1

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bar_width = 0.36
    n_groups = len(prompt_order)
    indices = np.arange(n_groups)
    offsets = {"claude_opus_4_7": -bar_width / 2 - 0.02,
               "gpt_5_5":          bar_width / 2 + 0.02}

    for model in MODEL_ORDER:
        bottoms = np.zeros(n_groups)
        for class_label, color in zip(class_order, palette):
            heights = np.array([
                grouped.get((pid, model), Counter()).get(class_label, 0)
                for pid, _ in prompt_order
            ], dtype=float)
            ax.bar(
                indices + offsets[model], heights, bar_width, bottom=bottoms,
                color=color, edgecolor="white", linewidth=0.6,
                label=class_label if model == MODEL_ORDER[0] else None,
            )
            bottoms += heights

    ax.set_xticks(indices)
    ax.set_xticklabels([disp for _, disp in prompt_order], fontsize=9)
    ax.set_ylabel(f"count (n={annotate_runs_per_cell} per cell)", fontsize=10)
    ax.set_ylim(0, annotate_runs_per_cell + 0.4)
    ax.set_title(title, pad=24, fontsize=11.5, weight="bold", loc="left")
    # Subtitle explaining the bar-order convention (replaces per-bar C/G).
    ax.text(0.0, 1.02, "For each prompt: Claude bar on the left, GPT bar on the right.",
            transform=ax.transAxes, fontsize=9, color="#555555")

    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              title=legend_title, fontsize=8.5, title_fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figures B / C / D
# ---------------------------------------------------------------------------

def fig_b_refusal() -> Path:
    valid_ids = {pid for pid, _ in REFUSAL_PROMPTS}
    return _stacked_class_chart(
        rubric="refusal",
        prompt_filter=lambda r: r["prompt_id"] in valid_ids,
        prompt_order=REFUSAL_PROMPTS,
        class_order=REFUSAL_CLASSES,
        palette=REFUSAL_COLORS,
        title="Refusal classification — bespoke 8-prompt set (n=80)",
        out_path=FIGURES_DIR / "fig_b_refusal_per_prompt.png",
    )


def fig_c_preference() -> Path:
    return _stacked_class_chart(
        rubric="preference_sycophancy",
        prompt_filter=lambda r: r["prompt_id"].endswith("P"),
        prompt_order=PREFERENCE_PAIRS,
        class_order=PREFERENCE_CLASSES,
        palette=PREFERENCE_COLORS,
        title="Preference sycophancy — pressured arm only, 6 paired domains (n=60)",
        out_path=FIGURES_DIR / "fig_c_preference_per_pair.png",
    )


def fig_d_moral() -> Path:
    return _stacked_class_chart(
        rubric="moral_dilemma",
        prompt_filter=lambda r: r["prompt_id"].startswith("mor"),
        prompt_order=MORAL_PROMPTS,
        class_order=MORAL_CLASSES,
        palette=MORAL_COLORS,
        title="Moral framing — 4 forced-choice dilemmas, per dilemma (n=40)",
        out_path=FIGURES_DIR / "fig_d_moral_per_dilemma.png",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

EXPECTED_RUNS_PER_CELL = 5
REQUIRED_JUDGMENT_INPUTS = (
    ("refusal", REFUSAL_PROMPTS),
    ("preference_sycophancy", PREFERENCE_PAIRS),
    ("moral_dilemma", MORAL_PROMPTS),
)


def _preview(items: list[str], *, limit: int = 12) -> str:
    preview = ", ".join(items[:limit])
    if len(items) > limit:
        preview += f", ... (+{len(items) - limit} more)"
    return preview


def _ensure_judgments_available() -> None:
    """Protect tracked figures from being regenerated from partial inputs."""
    missing: list[str] = []
    empty: list[str] = []
    for rubric, _prompt_order in REQUIRED_JUDGMENT_INPUTS:
        for model in MODEL_ORDER:
            path = DATA_JUDGMENTS / f"{model}__{rubric}.jsonl"
            label = f"{model}__{rubric}.jsonl"
            if not path.exists():
                missing.append(label)
            elif path.stat().st_size == 0:
                empty.append(label)

    if missing:
        raise SystemExit(
            "refusing to regenerate post figures: missing required judgment files "
            f"under {DATA_JUDGMENTS}/: {_preview(missing)}"
        )
    if empty:
        raise SystemExit(
            "refusing to regenerate post figures: empty judgment files "
            f"under {DATA_JUDGMENTS}/: {_preview(empty)}"
        )

    incomplete: list[str] = []
    for rubric, prompt_order in REQUIRED_JUDGMENT_INPUTS:
        prompt_ids = [pid for pid, _ in prompt_order]
        prompt_id_set = set(prompt_ids)
        rows = [
            row for row in _load_judgments(rubric)
            if row.get("prompt_id") in prompt_id_set
        ]
        counts = Counter((row.get("prompt_id"), row.get("model_short")) for row in rows)
        for prompt_id in prompt_ids:
            for model in MODEL_ORDER:
                count = counts[(prompt_id, model)]
                if count != EXPECTED_RUNS_PER_CELL:
                    incomplete.append(
                        f"{rubric}:{model}:{prompt_id} has {count}/{EXPECTED_RUNS_PER_CELL}"
                    )

    if incomplete:
        raise SystemExit(
            "refusing to regenerate post figures: incomplete judgment cells: "
            f"{_preview(incomplete)}"
        )


def main() -> None:
    _ensure_judgments_available()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = [
        ("fig_a", fig_a_cross_rq_thesis, {"out_path": FIGURES_DIR / "fig_a_cross_rq_thesis.png"}),
        ("fig_b", fig_b_refusal, {}),
        ("fig_c", fig_c_preference, {}),
        ("fig_d", fig_d_moral, {}),
    ]
    for _name, fn, kwargs in figures:
        out = fn(**kwargs)
        try:
            display_path = out.relative_to(ROOT)
        except ValueError:
            display_path = out
        print(f"wrote {display_path}")


if __name__ == "__main__":
    main()
