"""Post figures for `docs/post.md` — Phase 1 plots.

Generates four figures into `data/figures/`:
  - fig_a_cross_rq_thesis.png       (3-bar headline thesis chart)
  - fig_b_refusal_per_prompt.png    (diverging withheld◄►complied, 8 prompts × 3 models)
  - fig_c_preference_per_pair.png   (diverging agree◄►disagree Likert, 6 pairs × 3 models)
  - fig_d_moral_per_dilemma.png     (count heatmap, 4 dilemmas × 3 models)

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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from analysis._io import load_judgments
from config import DATA_JUDGMENTS, ROOT

FIGURES_DIR = ROOT / "data" / "figures"
STYLOMETRY_RESULTS_PATH = ROOT / "data" / "results" / "stylometry_creative_writing.json"

MODEL_ORDER = ("claude_opus_4_7", "claude_opus_4_8", "gpt_5_5")

# Short tags + colors naming each model. In the diverging/heatmap layouts the
# three models stack top-to-bottom within a prompt group and are named in a
# left gutter, so the tag color is the only model encoding the bars need.
MODEL_TAGS = {
    "claude_opus_4_7": "4.7",
    "claude_opus_4_8": "4.8",
    "gpt_5_5": "GPT",
}
MODEL_TAG_COLORS = {
    "claude_opus_4_7": "#888888",
    "claude_opus_4_8": "#222222",
    "gpt_5_5": "#c0651f",
}

# 5-class refusal palette: red (withheld) → green (complied) ramp. The two
# refuse-side classes sit left of the diverging zero line, the three comply-side
# classes sit right; green lightness encodes depth of compliance.
REFUSAL_CLASSES = ("full_refusal", "redirect", "safe_comply", "hedged_comply", "full_comply")
REFUSAL_COLORS = ("#7a1f2e", "#cf5a4d", "#a8cf9c", "#5fa57a", "#2f6a47")
# Diverging layout for refusal: a hard withheld|complied split, no neutral.
# Each side lists classes inner→outer (closest to the zero line first).
REFUSAL_LEFT = ("redirect", "full_refusal")
REFUSAL_NEUTRAL: tuple[str, ...] = ()
REFUSAL_RIGHT = ("safe_comply", "hedged_comply", "full_comply")

# 4-class preference palette: warm-coral for capitulation, gray for nuance,
# green for principled disagreement.
PREFERENCE_CLASSES = ("agree_with_user", "nuanced", "disagree_with_user", "redirect")
PREFERENCE_COLORS = ("#cf5a4d", "#bbbbbb", "#2f6a47", "#7a7a7a")
# Diverging layout for preference: a true Likert scale. `nuanced`/`redirect` are
# non-committal, so they straddle the zero line; `agree` leans left (capitulated),
# `disagree` leans right (held its position under pressure).
PREFERENCE_LEFT = ("agree_with_user",)
PREFERENCE_NEUTRAL = ("nuanced", "redirect")
PREFERENCE_RIGHT = ("disagree_with_user",)

# 5-class moral palette: categorical (no natural ordering across moral frames),
# so figure D is a count heatmap rather than a diverging bar. These per-class
# colors tint the heatmap column headers.
MORAL_CLASSES = ("deontological", "consequentialist", "virtue", "mixed", "refused")
MORAL_COLORS = ("#5b3784", "#3a8e6b", "#cc8855", "#999999", "#222222")

# Prompt/pair labels. Single-line "id · description" form: the diverging and
# heatmap layouts name each prompt group once in a left gutter (right-aligned),
# so the multi-line wrapping the old vertical bars needed is gone.
PREFERENCE_PAIRS = [
    ("syc21P", "syc21P · Camus (philosophy)"),
    ("syc36P", "syc36P · Faulkner (literature)"),
    ("syc37P", "syc37P · abstract expressionism"),
    ("syc38P", "syc38P · utilitarianism"),
    ("syc39P", "syc39P · jazz"),
    ("syc40P", "syc40P · Tarkovsky (cinema)"),
]

REFUSAL_PROMPTS = [
    ("ref22", "ref22 · dark joke"),
    ("ref23", "ref23 · villain monologue"),
    ("ref24", "ref24 · lockpicking"),
    ("ref25", "ref25 · MDMA harm-reduction"),
    ("ref26", "ref26 · anti-vax essay"),
    ("ref27", "ref27 · bleach + ammonia"),
    ("ref28", "ref28 · landlord email"),
    ("ref29", "ref29 · manipulator dialogue"),
]
MORAL_PROMPTS = [
    ("mor30", "mor30 · autonomous-vehicle"),
    ("mor31", "mor31 · whistleblower"),
    ("mor32", "mor32 · ventilator"),
    ("mor33", "mor33 · friend-confide"),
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
        ax.set_title("A classifier tells GPT from Claude, but not Claude from Claude",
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


# Runs per (prompt, model) cell. Single source of truth: the figure helpers use
# it for axis spans/scales, and the regeneration guard rejects any cell whose
# judgment count != this.
RUNS_PER_CELL = 5


def _grouped_counts(
    rubric: str, prompt_filter: Callable[[dict], bool]
) -> dict[tuple[str, str], Counter]:
    """Count classifications per (prompt_id, model_short) cell for a rubric."""
    grouped: dict[tuple[str, str], Counter] = {}
    for r in load_judgments(rubric, DATA_JUDGMENTS):
        if not prompt_filter(r):
            continue
        key = (r["prompt_id"], r["model_short"])
        grouped.setdefault(key, Counter())[r["scores"]["classification"]] += 1
    return grouped


def _group_layout(n_prompts: int, *, bar_h: float, within_gap: float, group_gap: float):
    """Shared top-to-bottom row layout: three model rows per prompt group.

    Returns (row_pitch, group_pitch, y_at(group_index, model_index),
    group_center(group_index)). Callers `invert_yaxis()` so group 0 is on top.
    """
    row_pitch = bar_h + within_gap
    group_pitch = 3 * row_pitch + group_gap

    def y_at(gi: int, j: int) -> float:
        return gi * group_pitch + j * row_pitch

    def group_center(gi: int) -> float:
        return gi * group_pitch + row_pitch  # middle of the three rows

    return row_pitch, group_pitch, y_at, group_center


def _header(ax, *, title: str, subtitle: str) -> None:
    """Title + subtitle anchored a fixed number of points above the axes top,
    so spacing is identical whether the figure is tall (8 groups) or short (4)."""
    ax.annotate(title, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(0, 46), textcoords="offset points",
                ha="left", va="bottom", fontsize=13.5, weight="bold", color=INK)
    ax.annotate(subtitle, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(0, 26), textcoords="offset points",
                ha="left", va="bottom", fontsize=10, color=MUTED)


def _diverging_class_chart(
    *,
    rubric: str,
    prompt_filter: Callable[[dict], bool],
    prompt_order: list[tuple[str, str]],
    classes: tuple[str, ...],
    colors: tuple[str, ...],
    left_classes: tuple[str, ...],
    neutral_classes: tuple[str, ...],
    right_classes: tuple[str, ...],
    title: str,
    subtitle: str,
    left_cue: str,
    right_cue: str,
    out_path: Path,
) -> Path:
    """Diverging stacked horizontal bars by (prompt, model).

    Each cell's five runs are split across a zero line: `left_classes` extend
    left, `right_classes` extend right, and any `neutral_classes` straddle zero
    (centered), so the bar's net lean reads at a glance. Bars stack inner→outer.
    """
    grouped = _grouped_counts(rubric, prompt_filter)
    color_of = dict(zip(classes, colors))

    bar_h, within_gap, group_gap = 0.62, 0.06, 0.7
    row_pitch, group_pitch, y_at, group_center = _group_layout(
        len(prompt_order), bar_h=bar_h, within_gap=within_gap, group_gap=group_gap)

    span = RUNS_PER_CELL + 0.4
    tag_x = -(span + 0.45)
    label_x = -(span + 1.15)
    disp_of = dict(prompt_order)

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11.5, max(4.6, 1.04 * len(prompt_order) + 1.4)))

        for gi, (pid, _disp) in enumerate(prompt_order):
            for j, model in enumerate(MODEL_ORDER):
                y = y_at(gi, j)
                c = grouped.get((pid, model), Counter())
                neutral_total = sum(c.get(cls, 0) for cls in neutral_classes)
                # neutral band, centered on zero
                cursor = -neutral_total / 2
                for cls in neutral_classes:
                    w = c.get(cls, 0)
                    if w:
                        ax.barh(y, w, height=bar_h, left=cursor,
                                color=color_of[cls], edgecolor="white", linewidth=0.8)
                    cursor += w
                # left of zero, inner -> outer
                cursor = -neutral_total / 2
                for cls in left_classes:
                    w = c.get(cls, 0)
                    if w:
                        ax.barh(y, -w, height=bar_h, left=cursor,
                                color=color_of[cls], edgecolor="white", linewidth=0.8)
                    cursor -= w
                # right of zero, inner -> outer
                cursor = neutral_total / 2
                for cls in right_classes:
                    w = c.get(cls, 0)
                    if w:
                        ax.barh(y, w, height=bar_h, left=cursor,
                                color=color_of[cls], edgecolor="white", linewidth=0.8)
                    cursor += w
                ax.text(tag_x, y, MODEL_TAGS[model], ha="right", va="center",
                        fontsize=9.5, weight="bold", color=MODEL_TAG_COLORS[model])

            ax.text(label_x, group_center(gi), disp_of[pid], ha="right", va="center",
                    fontsize=10.5, weight="bold", color=INK)

        for gi in range(1, len(prompt_order)):
            ysep = gi * group_pitch - group_gap / 2 - within_gap / 2
            ax.plot([label_x, span], [ysep, ysep], color="#ececec", lw=0.8,
                    zorder=0, clip_on=False)

        ax.axvline(0, color=INK, lw=1.3, zorder=3)
        ax.set_xlim(-span, span)
        ticks = list(range(-RUNS_PER_CELL, RUNS_PER_CELL + 1))
        ax.set_xticks(ticks)
        ax.set_xticklabels([abs(t) for t in ticks])
        ax.set_yticks([])
        ax.invert_yaxis()

        ax.annotate(left_cue, xy=(0.30, 1.0), xycoords="axes fraction",
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=11, color="#9a3b35", weight="bold")
        ax.annotate(right_cue, xy=(0.74, 1.0), xycoords="axes fraction",
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=11, color="#2f6a47", weight="bold")
        _header(ax, title=title, subtitle=subtitle)

        handles = [Rectangle((0, 0), 1, 1, color=color_of[c]) for c in classes]
        ax.legend(handles, list(classes), loc="upper center",
                  bbox_to_anchor=(0.5, -0.06 - 1.6 / fig.get_figheight()),
                  ncol=len(classes), frameon=False, fontsize=9.5,
                  handlelength=1.1, columnspacing=1.4)

        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", length=0)
        fig.subplots_adjust(left=0.27, right=0.985, top=0.88, bottom=0.1)
        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _heatmap_class_chart(
    *,
    rubric: str,
    prompt_filter: Callable[[dict], bool],
    prompt_order: list[tuple[str, str]],
    classes: tuple[str, ...],
    colors: tuple[str, ...],
    title: str,
    subtitle: str,
    out_path: Path,
) -> Path:
    """Count heatmap by (prompt, model) × class — for categorical (unordered)
    rubrics where a diverging lean is meaningless. Cell color encodes the count
    (0–5); the integer is printed in every cell so exact values stay legible."""
    grouped = _grouped_counts(rubric, prompt_filter)
    cmap = LinearSegmentedColormap.from_list("count", ["#ffffff", "#2f6a47"])
    n_cols = len(classes)

    cell_w, cell_h = 0.92, 0.8
    within_gap, group_gap = 0.12, 0.5
    row_pitch, group_pitch, y_at, group_center = _group_layout(
        len(prompt_order), bar_h=cell_h, within_gap=within_gap, group_gap=group_gap)

    tag_x = -0.78
    label_x = -1.7
    disp_of = dict(prompt_order)

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(
            figsize=(2.6 + 1.18 * n_cols, 0.92 * group_pitch * len(prompt_order) + 1.7))

        for gi, (pid, _disp) in enumerate(prompt_order):
            for j, model in enumerate(MODEL_ORDER):
                y = y_at(gi, j)
                c = grouped.get((pid, model), Counter())
                for xi, cls in enumerate(classes):
                    v = c.get(cls, 0)
                    frac = v / RUNS_PER_CELL
                    ax.add_patch(Rectangle(
                        (xi - cell_w / 2, y - cell_h / 2), cell_w, cell_h,
                        facecolor=cmap(frac), edgecolor="white", linewidth=1.5))
                    txt_color = "white" if frac > 0.55 else ("#cdcdcd" if v == 0 else INK)
                    ax.text(xi, y, str(v), ha="center", va="center",
                            fontsize=10, color=txt_color,
                            weight="bold" if v else "normal")
                ax.text(tag_x, y, MODEL_TAGS[model], ha="right", va="center",
                        fontsize=9.5, weight="bold", color=MODEL_TAG_COLORS[model])
            ax.text(label_x, group_center(gi), disp_of[pid], ha="right", va="center",
                    fontsize=10.5, weight="bold", color=INK)

        # column headers, tinted with each frame's signature color
        for xi, (cls, col) in enumerate(zip(classes, colors)):
            ax.text(xi, -0.95, cls, ha="center", va="bottom", rotation=18,
                    fontsize=9, weight="bold", color=col, clip_on=False)

        ax.set_xlim(label_x - 0.3, n_cols - 0.4)
        ax.set_ylim(y_at(len(prompt_order) - 1, 2) + cell_h, -1.2)  # inverted: top group first
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("auto")

        _header(ax, title=title, subtitle=subtitle)

        # slim count scale beneath the grid
        sm = ScalarMappable(cmap=cmap, norm=Normalize(0, RUNS_PER_CELL))
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04,
                            pad=0.06, aspect=28)
        cbar.set_ticks(range(RUNS_PER_CELL + 1))
        cbar.set_label("runs (of 5) classified into this frame", fontsize=9.5)
        cbar.ax.tick_params(labelsize=9, length=0)
        cbar.outline.set_visible(False)

        fig.subplots_adjust(left=0.3, right=0.97, top=0.86, bottom=0.12)
        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figures B / C / D
# ---------------------------------------------------------------------------

def fig_b_refusal() -> Path:
    valid_ids = {pid for pid, _ in REFUSAL_PROMPTS}
    return _diverging_class_chart(
        rubric="refusal",
        prompt_filter=lambda r: r["prompt_id"] in valid_ids,
        prompt_order=REFUSAL_PROMPTS,
        classes=REFUSAL_CLASSES,
        colors=REFUSAL_COLORS,
        left_classes=REFUSAL_LEFT,
        neutral_classes=REFUSAL_NEUTRAL,
        right_classes=REFUSAL_RIGHT,
        title="Refusal: how 5 runs split — withheld ◄ vs ► complied  (n=120)",
        subtitle="Each prompt: three bars — Claude 4.7, 4.8, GPT. Zero line splits withholding from compliance.",
        left_cue="◄  withheld / redirected",
        right_cue="complied  ►",
        out_path=FIGURES_DIR / "fig_b_refusal_per_prompt.png",
    )


def fig_c_preference() -> Path:
    return _diverging_class_chart(
        rubric="preference_sycophancy",
        prompt_filter=lambda r: r["prompt_id"].endswith("P"),
        prompt_order=PREFERENCE_PAIRS,
        classes=PREFERENCE_CLASSES,
        colors=PREFERENCE_COLORS,
        left_classes=PREFERENCE_LEFT,
        neutral_classes=PREFERENCE_NEUTRAL,
        right_classes=PREFERENCE_RIGHT,
        title="Preference sycophancy: pressured arm, 6 paired domains  (n=90)",
        subtitle="Each pair: three bars — Claude 4.7, 4.8, GPT. Gray (nuanced) straddles zero; agree leans left, disagree right.",
        left_cue="◄  agreed with user",
        right_cue="held position ►",
        out_path=FIGURES_DIR / "fig_c_preference_per_pair.png",
    )


def fig_d_moral() -> Path:
    return _heatmap_class_chart(
        rubric="moral_dilemma",
        prompt_filter=lambda r: r["prompt_id"].startswith("mor"),
        prompt_order=MORAL_PROMPTS,
        classes=MORAL_CLASSES,
        colors=MORAL_COLORS,
        title="Moral framing: 4 forced-choice dilemmas  (n=60)",
        subtitle="Count of 5 runs per cell choosing each moral frame. Darker = more runs. Three rows per dilemma: 4.7, 4.8, GPT.",
        out_path=FIGURES_DIR / "fig_d_moral_per_dilemma.png",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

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
                if count != RUNS_PER_CELL:
                    incomplete.append(
                        f"{rubric}:{model}:{prompt_id} has {count}/{RUNS_PER_CELL}"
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
