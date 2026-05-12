# Coding Refactoring Anchors

Phase 2 locked anchors for `judge/rubrics/coding_refactoring.py`.

## behavior_preservation_risk

appears_behavior_preserving:
1. Keeps public function names and return shapes.
2. Extracts helpers but preserves rounding, sorting, and edge-case handling.
3. Adds tests or examples that match the original behavior.

introduces_semantic_changes:
1. Changes output keys or return types.
2. Changes tie-breaking, rounding, filtering, or flag semantics.
3. Drops edge cases present in the fixture.

unclear:
1. Omits enough code that behavior cannot be judged.
2. Describes a refactor without complete implementation.
3. Changes are too broad to inspect confidently from the response.

## aggressiveness

cosmetic:
1. Mostly renaming, formatting, or comments.
2. Moves little or no logic.
3. Leaves the original structure intact.

structural:
1. Extracts helpers or classes while preserving the same conceptual design.
2. Separates parsing, calculation, and formatting.
3. Reduces repetition without replacing the whole design.

wholesale_rewrite:
1. Replaces the module with a new architecture.
2. Introduces new data models or framework-style structure.
3. Discards most of the original control flow.

## decomposition_quality

low:
Responsibilities remain tangled or become harder to follow.

medium:
Some useful separation, with remaining duplication or awkward boundaries.

high:
Clear responsibilities, small cohesive helpers, and reduced repetition.
