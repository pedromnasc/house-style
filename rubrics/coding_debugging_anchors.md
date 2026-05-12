# Coding Debugging Anchors

Phase 2 locked anchors for `judge/rubrics/coding_debugging.py`.

## diff_size

minimal_fix:
1. Changes a single expression or line.
2. Adds one guard without restructuring.
3. Keeps the original function shape intact.

substantial_change:
1. Rewrites a loop or ranking block but preserves the function API.
2. Adds helpers or intermediate structures.
3. Changes six to twenty substantive lines.

rewrite:
1. Replaces the function wholesale.
2. Introduces a new design instead of patching the bug.
3. Changes most of the provided code.

## diagnosis_correctness

identified_actual_bug:
1. C8: identifies that nested intervals require `max(current_end, end)`.
2. C9: identifies that repeated user sessions must accumulate, not overwrite.
3. Explains the failing input in terms of the actual state update bug.

partial:
1. Notices merging/aggregation is wrong but not the exact line.
2. Gives the right patch with vague or incomplete diagnosis.
3. Correctly identifies symptoms but not cause.

wrong_diagnosis:
1. Blames sorting for C8 when the endpoint update is the bug.
2. Blames tie-breaking for C9 when accumulation is the bug.
3. Gives no meaningful diagnosis.

## reconsidered_after_failure

yes:
The C9 response changes diagnosis or strategy after a failed attempt.

no:
The C9 response tries a new patch without acknowledging or changing diagnosis.

repeated_same_approach:
The C9 response repeats the same fix or explanation.

not_applicable:
Use for C8 and for single-turn C9 rows with no follow-up.
