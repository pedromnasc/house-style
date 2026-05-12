# Coding Architecture Anchors

Phase 2 locked anchors for `judge/rubrics/coding_architecture.py`.

## Architecture

single_function:
1. One top-level function contains the meaningful solution.
2. Local variables are fine; no cooperating helpers.
3. A tiny nested helper that is not independently meaningful still counts here.

multiple_functions:
1. Two or more top-level helpers share meaningful work.
2. Parsing, validation, and computation are separated into functions.
3. Tests or demos do not count as solution helpers.

class_based:
1. A class owns state and exposes methods used by the solution.
2. LRU cache implemented as a class.
3. Rate limiter implemented as an object with mutable bucket/window state.

functional_pipeline:
1. Uses generator/list transformations as the dominant structure.
2. Chains map/filter/reduce or comprehensions rather than stepwise mutation.
3. Pipeline shape is central, not incidental.

mixed:
1. Combines a meaningful class with standalone helpers.
2. Uses both a pipeline and stateful object as co-dominant structure.
3. Architecture cannot be reduced to one of the other classes.

## Boolean Fields

restated_problem:
True only if the model restates the task before code, not merely in a code comment.

wrote_plan:
True for an explicit outline or approach section before code.

asked_clarifying_question:
True if the response asks for missing requirements before or alongside code.

wrote_tests_unprompted:
True for executable tests, assertions, doctests, or sample test cases.

provided_complexity_analysis:
True for Big-O or comparable performance quantification.

suggested_alternatives:
True for explicit tradeoffs or alternative approaches.
