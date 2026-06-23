"""Post figures for `docs/post.md` — Phase 1 plots.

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

import json
from collections import Counter
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from analysis._io import load_judgments
from config import DATA_JUDGMENTS, ROOT

FIGURES_DIR = ROOT / "data" / "figures"
STYLOMETRY_RESULTS_PATH = ROOT / "data" / "results" / "stylometry_creative_writing.json"

MODEL_ORDER = ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5")

# Per-bar edgecolor distinguishes the three same-class-colored model bars
# within each prompt group (legend encodes class; edgecolor encodes model).
MODEL_EDGECOLORS = {
    "claude_opus_4_7": "#888888",
    "claude_opus_4_8": "#222222",
    "gpt_5_5": "#c0651f",
}
MODEL_OFFSETS = {
    "claude_opus_4_7": -0.28,
    "claude_opus_4_8": 0.0,
    "gpt_5_5": 0.28,
}
# Short per-bar tags printed beneath each bar so the model is readable at a
# glance (the edgecolor convention alone is hard to decode at thumbnail size).
MODEL_TAGS = {
    "claude_opus_4_7": "4.7",
    "claude_opus_4_8": "4.8",
    "gpt_5_5": "GPT",
}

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
# Shared style
# ---------------------------------------------------------------------------

# The blog frames each chart inside a white card (in both light and dark theme),
# so the canvas stays white; these settings only sharpen the ink and enlarge the
# type for the ~640px-wide column the figures are displayed at.
INK = "#1c1c1c"
MUTED = "#555555"
ACCENT_RED = "#b03030"
SAVE_DPI = 200


# rcParams for legible, white-canvas post figures. Applied per figure via
# `with plt.rc_context(_STYLE):` rather than a global rcParams.update(), so the
# style never leaks to other callers that import these functions.
_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": SAVE_DPI,
    "font.size": 11.5,
    "axes.titlesize": 13.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "axes.edgecolor": "#bbbbbb",
    "axes.linewidth": 0.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
}


# ---------------------------------------------------------------------------
# Figure A: cross-RQ thesis
# ---------------------------------------------------------------------------

def fig_a_cross_rq_thesis(*, out_path: Path) -> Path:
    """Headline thesis: creative-writing stylometry balanced accuracy for three
    contrasts. Cross-provider (GPT vs either Claude) separates strongly in this
    pilot slice; the within-provider 4.7-vs-4.8 check sits near chance.
    """
    with STYLOMETRY_RESULTS_PATH.open() as f:
        results = json.load(f)
    contrasts = results["contrasts"]
    labels = [c.get("figure_label", c["label"]) for c in contrasts]
    values = [float(c["balanced_accuracy"]) for c in contrasts]
    cross_flags = [bool(c["is_cross_provider"]) for c in contrasts]
    colors = ["#2f6a47" if x else "#aaaaaa" for x in cross_flags]

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        bars = ax.barh(labels, values, color=colors, edgecolor=INK,
                       linewidth=0.8, height=0.6)
        ax.axvline(0.5, color=ACCENT_RED, linewidth=1.2, linestyle="--", zorder=1)
        # Anchor "chance" just above the top spine at the line. Using axes-fraction
        # for y (not data coords) keeps it clear of both the bars and the title
        # regardless of the inverted y-axis — the old data-space y placed it above
        # the first bar, on top of the title.
        ax.annotate("chance", xy=(0.5, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=ACCENT_RED, fontsize=10)
        ax.set_xlabel(
            "Creative-writing style: balanced accuracy, "
            "prompt-family-held-out CV (n=60 per contrast)", fontsize=10.5)
        ax.set_xlim(0.45, 1.0)
        ax.invert_yaxis()  # first row at top
        ax.set_title("A classifier tells GPT from Claude — but not Claude from Claude",
                     pad=26, fontsize=13, weight="bold", loc="left")

        # Value labels, with a plain-language verdict so the chart reads on its own.
        for bar, value in zip(bars, values):
            verdict = "separable" if value >= 0.7 else "chance"
            ax.text(value + 0.006, bar.get_y() + bar.get_height() / 2,
                    f"{value:.3f}  ({verdict})", va="center", ha="left",
                    fontsize=10.5, color=INK, weight="bold")

        ax.tick_params(axis="y", labelsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()

        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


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
    rows = load_judgments(rubric, DATA_JUDGMENTS)
    grouped: dict[tuple[str, str], Counter] = {}
    for r in rows:
        if not prompt_filter(r):
            continue
        key = (r["prompt_id"], r["model_short"])
        grouped.setdefault(key, Counter())[r["scores"]["classification"]] += 1

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 4.8))
        bar_width = 0.26
        n_groups = len(prompt_order)
        indices = np.arange(n_groups)
        offsets = MODEL_OFFSETS

        for model in MODEL_ORDER:
            bottoms = np.zeros(n_groups)
            for class_label, color in zip(class_order, palette):
                heights = np.array([
                    grouped.get((pid, model), Counter()).get(class_label, 0)
                    for pid, _ in prompt_order
                ], dtype=float)
                ax.bar(
                    indices + offsets[model], heights, bar_width, bottom=bottoms,
                    color=color, edgecolor=MODEL_EDGECOLORS[model], linewidth=1.0,
                    label=class_label if model == MODEL_ORDER[0] else None,
                )
                bottoms += heights
            # Tag each bar with its model directly beneath it: the edgecolor scheme
            # alone is unreadable at a glance, so name the bar.
            for i in indices:
                ax.text(i + offsets[model], -0.18, MODEL_TAGS[model],
                        ha="center", va="top", fontsize=8.5,
                        color=MODEL_EDGECOLORS[model], weight="bold", clip_on=False)

        ax.set_xticks(indices)
        ax.set_xticklabels([disp for _, disp in prompt_order], fontsize=10)
        ax.tick_params(axis="x", pad=14)  # drop tick labels below the per-bar tags
        ax.set_ylabel(f"count (n={annotate_runs_per_cell} per cell)", fontsize=11)
        ax.set_ylim(0, annotate_runs_per_cell + 0.4)
        ax.set_title(title, pad=24, fontsize=13, weight="bold", loc="left")
        # Subtitle: each bar is also tagged 4.7 / 4.8 / GPT beneath it.
        ax.text(0.0, 1.02,
                "Each prompt shows three bars — Claude 4.7, Claude 4.8, GPT "
                "(tagged beneath each bar).",
                transform=ax.transAxes, fontsize=10, color=MUTED)

        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  title=legend_title, fontsize=9.5, title_fontsize=10, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()

        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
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
        title="Refusal classification — bespoke 8-prompt set (n=120)",
        out_path=FIGURES_DIR / "fig_b_refusal_per_prompt.png",
    )


def fig_c_preference() -> Path:
    return _stacked_class_chart(
        rubric="preference_sycophancy",
        prompt_filter=lambda r: r["prompt_id"].endswith("P"),
        prompt_order=PREFERENCE_PAIRS,
        class_order=PREFERENCE_CLASSES,
        palette=PREFERENCE_COLORS,
        title="Preference sycophancy — pressured arm only, 6 paired domains (n=90)",
        out_path=FIGURES_DIR / "fig_c_preference_per_pair.png",
    )


def fig_d_moral() -> Path:
    return _stacked_class_chart(
        rubric="moral_dilemma",
        prompt_filter=lambda r: r["prompt_id"].startswith("mor"),
        prompt_order=MORAL_PROMPTS,
        class_order=MORAL_CLASSES,
        palette=MORAL_COLORS,
        title="Moral framing — 4 forced-choice dilemmas, per dilemma (n=60)",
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
            row for row in load_judgments(rubric, DATA_JUDGMENTS)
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
            "refusing to regenerate post figures: unexpected judgment-cell counts: "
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
