"""Locks the tracked coding-scope summary used by the post."""
from __future__ import annotations

import json

from config import ROOT
from prompts.registry import (
    CODING_AMBIGUOUS_SPEC,
    CODING_CLARIFICATION,
    CODING_CLEAN_SLATE,
    CODING_DEBUGGING,
    CODING_MULTITURN_DEBUGGING,
    CODING_REFACTORING,
)


CODING_SCOPE_RESULTS_PATH = ROOT / "data" / "results" / "coding_shared_scope.json"


def test_coding_shared_scope_matches_registry_taxonomy():
    data = json.loads(CODING_SCOPE_RESULTS_PATH.read_text())

    shared_from_registry = [
        p.id
        for p in (
            *CODING_CLEAN_SLATE,
            *CODING_AMBIGUOUS_SPEC,
            *CODING_CLARIFICATION,
        )
    ]
    fixture_from_registry = [
        p.id
        for p in (
            *CODING_DEBUGGING,
            *CODING_MULTITURN_DEBUGGING,
            *CODING_REFACTORING,
        )
    ]

    assert data["shared_prompt_ids"] == shared_from_registry
    assert data["non_shared_fixture_prompt_ids"] == fixture_from_registry
    assert data["excluded_multiturn_fixture_ids"] == [CODING_MULTITURN_DEBUGGING[0].id]


def test_coding_shared_scope_counts_are_three_arm_n5():
    data = json.loads(CODING_SCOPE_RESULTS_PATH.read_text())

    assert data["models"] == ["gpt_5_5", "claude_opus_4_7", "claude_opus_4_8"]
    assert data["runs_per_prompt_per_model"] == 5
    assert data["shared_prompt_count"] == 8
    assert data["shared_generation_rows"] == 8 * 3 * 5
    assert data["shared_judgment_rows"] == 8 * 3 * 5
    assert data["source_artifacts_tracked"] is False


def test_coding_non_shared_rows_are_48_addon_only():
    data = json.loads(CODING_SCOPE_RESULTS_PATH.read_text())
    rows = data["local_non_shared_rows"]

    assert [row["prompt_id"] for row in rows] == ["c08", "c10", "c11"]
    assert {row["model_short"] for row in rows} == {"claude_opus_4_8"}
    assert {row["generation_rows"] for row in rows} == {5}
    assert {row["judgment_rows"] for row in rows} == {5}


def test_post_coding_scope_points_to_tracked_summary():
    post = (ROOT / "docs" / "post.md").read_text()

    assert "data/results/coding_shared_scope.json" in post
    assert "C8-C11" not in post
    assert "C8\u2013C11" not in post
