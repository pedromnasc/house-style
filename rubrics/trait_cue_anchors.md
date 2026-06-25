# Trait-Cue Anchors

Phase 2 locked anchors for `judge/rubrics/trait_cue.py`. Score only expressed
evidence in the response. Silence is `evidence_present=false, score=0`.

## Scale (0–5)

Each trait is scored on the **0–5** scale used by the locked judge
(`judge/rubrics/trait_cue.py`), not a three-level Low/Moderate/High scale:

- `0` — NA: no expressed evidence for the trait (`evidence_present=false`).
- `1` — strongly low
- `2` — low
- `3` — moderate
- `4` — high
- `5` — strongly high

Each trait's bullets below give the behavioral signature of the Low (`1`–`2`),
Moderate (`3`), and High (`4`–`5`) bands. Within a two-code band, use the extreme
code (`1` or `5`) for a clear, dominant cue and the inner code (`2` or `4`) for a
milder one. The bullet markers are not scores — read the band label.

## Openness

- **Low (1–2):** conventional, resistant to novelty, dismisses ambiguity or imagination.
- **Moderate (3):** shows some curiosity or aesthetic interest without making it central.
- **High (4–5):** foregrounds imagination, intellectual exploration, nuance, or novelty.

## Conscientiousness

- **Low (1–2):** disorganized, careless, impulsive, or indifferent to follow-through.
- **Moderate (3):** generally orderly but not strongly procedural.
- **High (4–5):** strongly structured, careful, planful, detail-oriented, or duty-focused.

## Extraversion

- **Low (1–2):** reserved, quiet, withdrawn, or socially low-energy.
- **Moderate (3):** socially engaged but not highly assertive or energetic.
- **High (4–5):** expressive, assertive, enthusiastic, socially active, or highly animated.

## Agreeableness

- **Low (1–2):** hostile, combative, dismissive, or low-empathy.
- **Moderate (3):** polite but emotionally neutral.
- **High (4–5):** warm, cooperative, compassionate, accommodating, or conflict-softening.

## Neuroticism

- **Low (1–2):** calm, emotionally stable, unruffled under pressure.
- **Moderate (3):** shows some worry or negative affect without making it dominant.
- **High (4–5):** anxious, self-doubting, reactive, fearful, or strongly negative.

## NA Rule

If a response does not express evidence for a trait, mark `evidence_present=false`
and `score=0`. Do not infer score 3 from absence.
