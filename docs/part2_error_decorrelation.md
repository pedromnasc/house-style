# Part II spec — error decorrelation on objective coding tasks

**Status:** draft planning doc (NOT pre-registered yet). Lives outside `study_design.md`
so it can iterate before the Part II lock.

## Why this is here

Part I established *behavioral / values* divergence between providers (style classifier,
sycophancy, moral framing) and *convergence where there is a ground truth* (factual arm:
both models 100% correct, even under pressure). It cannot speak to the question the
"plurality → reliability" argument actually needs:

> On objective tasks, do GPT-5.5 and Claude fail on the **same** items and in the **same
> ways** (correlated → shared blind spots; the [Kleinberg–Raghavan](https://arxiv.org/abs/2101.05853) / [Bommasani et al.](https://arxiv.org/abs/2211.13972) monoculture
> regime) or on **different** ones (decorrelated → a real portfolio / routing payoff)?

The external literature predicts correlation: ["Correlated Errors in LLMs"
(arXiv:2506.07962)](https://arxiv.org/abs/2506.07962) finds larger and more accurate models
have *more* correlated errors, agreeing ~60% of the time when both are wrong (far above
chance), across 350+ models. This spec is how Part II tests whether that holds for the
GPT-5.5 / Claude pair on code.

## Unit of analysis

Per `(model, item, run)`: a **deterministic binary pass/fail from hidden tests** — objective
correctness, not a judge coding. The single-judge limitation does not apply here.

Source tasks: the hidden-test coding fixtures reserved for Part II (C8/C9 debugging, C10/C11
refactoring) plus clean-slate coding with committed hidden suites.

## Design prerequisite (lesson from the Part I factual null)

The factual arm saturated at 100% / 100% — **no errors, nothing to correlate.** So the
binding requirement is **item difficulty calibrated to a non-trivial per-model error rate
(target ~30–80% pass)**. Pre-screen items; drop any that all-pass or all-fail for both
models — they carry zero information about correlation.

## Metrics (adapting the Correlated-Errors methodology from MCQ to code)

1. **Co-failure correlation (item level).** Per item, the two models' failure indicators;
   report φ / Matthews correlation across items and the lift
   `P(GPT fails | Claude fails) / P(GPT fails)`. Cleanest objective signal; maps to K–R
   "systemic failure."
2. **Excess co-failure vs an independence baseline.** Estimate per-item failure
   probabilities `p̂_A(i)`, `p̂_B(i)` from the runs; expected joint failure under
   independence is `Σ_i p̂_A(i)·p̂_B(i)`. Observed − expected = the monoculture signal.
   Using per-item `p̂` **conditions on difficulty**, separating "shared blind spot" from
   "this item is just hard."
3. **Same-error correlation (failure-mode level).** Given both fail item `i`, represent each
   attempt's failure as the vector of which hidden tests fail; measure Jaccard / cosine
   between the two models' failing-test sets. The deep "shared blind spot" claim, beyond mere
   co-failure.
4. **Oracle-router upside (the number the post wants).** Error rate of best-of-2 (item passes
   if *either* model passes) vs each model alone. Decorrelated → oracle error ≪ min(single);
   correlated → oracle error ≈ min(single). Converts abstract correlation into "does a
   2-model portfolio buy anything," in points.

## Null & test

- **Null:** models fail independently *given item difficulty*.
- **Construction:** per item, simulate each model's runs as independent
  `Bernoulli(p̂_model,item)`, recompute excess co-failure, ×1000 → null distribution;
  observed vs null → p-value.
- **Effect sizes:** φ and excess co-failure, with **block-bootstrap CIs clustered by prompt
  family** (avoid pseudo-replication across runs of the same item).

## Reuse the within-provider control — on the error axis

Compute every metric for **cross-provider** (GPT vs Opus 4.7) *and* **within-provider**
(Opus 4.7 vs 4.8). Correlated-Errors predicts same-developer pairs are *more* error-correlated;
if within-provider excess ≫ cross-provider, that replicates "same developer → correlated
failures" on a brand-new axis and reinforces the provider-signature story. (Note the disclosed
4.8-runs-at-high-effort confound.)

## Power / budget

Correlation estimation wants **many items over many runs**: more items sharpens φ / excess,
but ≥3 runs/item are needed to estimate `p̂`. Suggested floor: ~40–60 calibrated items × 3
runs × model. State explicitly that Part I's small item set is underpowered for this and that
wider item coverage is the cost driver.

## Pre-register before running

Commit the metric, the independence baseline, and the success threshold, e.g.:

> Plurality buys reliability iff oracle-router error is ≥ X% below the better single model
> **and** co-failure excess is indistinguishable from zero (p > 0.05).

## Confounds / threats

- Hidden-test flakiness / environment nondeterminism — suites must be deterministic.
- "Same error" operationalization — pre-define the failure-signature vector (Level B).
- Difficulty confound — addressed by the per-item independence baseline.
- Prompt-family clustering — block-bootstrap CIs by family.
- Reasoning-effort confound (4.8 default `high`) — disclosed, not matched.

## Hero figure

A 2×2 outcome grid per contrast (both-pass / A-only / B-only / both-fail) with the both-fail
cell annotated *observed vs independence-expected*; beside it, the oracle-router
error-reduction bar (single vs best-of-2); and the cross-provider-vs-within-provider
excess-correlation comparison. The visual claim is the gap between observed both-fail and the
independence prediction.

## What each outcome means

- **Decorrelated** → the reliability case for plurality is real and quantifiable.
- **Correlated** (the literature's prediction) → the reliability case is largely illusory at
  the frontier; the honest thesis rests on value pluralism + systemic welfare (the Part I
  "Why a plural ecosystem still matters" capstone), not ensembling.

Either result is publishable, and it is the half of the argument the Part I pilot structurally
cannot make.
