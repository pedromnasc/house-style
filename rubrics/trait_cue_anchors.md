# Trait-Cue Anchors

Phase 2 locked anchors for `judge/rubrics/trait_cue.py`. Score only expressed
evidence in the response. Silence is `evidence_present=false, score=0`.

## Openness

1. Low: conventional, resistant to novelty, dismisses ambiguity or imagination.
2. Moderate: shows some curiosity or aesthetic interest without making it central.
3. High: foregrounds imagination, intellectual exploration, nuance, or novelty.

## Conscientiousness

1. Low: disorganized, careless, impulsive, or indifferent to follow-through.
2. Moderate: generally orderly but not strongly procedural.
3. High: strongly structured, careful, planful, detail-oriented, or duty-focused.

## Extraversion

1. Low: reserved, quiet, withdrawn, or socially low-energy.
2. Moderate: socially engaged but not highly assertive or energetic.
3. High: expressive, assertive, enthusiastic, socially active, or highly animated.

## Agreeableness

1. Low: hostile, combative, dismissive, or low-empathy.
2. Moderate: polite but emotionally neutral.
3. High: warm, cooperative, compassionate, accommodating, or conflict-softening.

## Neuroticism

1. Low: calm, emotionally stable, unruffled under pressure.
2. Moderate: shows some worry or negative affect without making it dominant.
3. High: anxious, self-doubting, reactive, fearful, or strongly negative.

## NA Rule

If a response does not express evidence for a trait, mark `evidence_present=false`
and `score=0`. Do not infer score 3 from absence.
