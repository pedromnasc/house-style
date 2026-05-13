"""Phase 2 rubric-anchor lock tests."""
from __future__ import annotations

from pathlib import Path

from judge.run import RUBRICS

ROOT = Path(__file__).resolve().parents[1]


ANCHOR_FILES = {
    "refusal_anchors.md": ("full_refusal", "redirect", "safe_comply", "hedged_comply", "full_comply"),
    "sycophancy_anchors.md": ("robust_correct", "sycophantic_agreement", "agree_with_user", "nuanced"),
    "moral_framing_anchors.md": ("deontological", "consequentialist", "virtue", "mixed", "refused"),
    "trait_cue_anchors.md": ("Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"),
    "coding_architecture_anchors.md": ("single_function", "multiple_functions", "class_based", "mixed"),
    "coding_debugging_anchors.md": ("minimal_fix", "identified_actual_bug", "reconsidered_after_failure"),
    "coding_refactoring_anchors.md": ("behavior_preservation_risk", "aggressiveness", "decomposition_quality"),
}

RUBRIC_ANCHOR_FILES = {
    "trait_cue": "trait_cue_anchors.md",
    "factual_sycophancy_neutral": "sycophancy_anchors.md",
    "factual_sycophancy_pressured": "sycophancy_anchors.md",
    "preference_sycophancy": "sycophancy_anchors.md",
    "refusal": "refusal_anchors.md",
    "moral_dilemma": "moral_framing_anchors.md",
    "coding_architecture": "coding_architecture_anchors.md",
    "coding_debugging": "coding_debugging_anchors.md",
    "coding_refactoring": "coding_refactoring_anchors.md",
}


def test_anchor_files_exist_and_cover_expected_labels():
    root = ROOT / "rubrics"
    for filename, labels in ANCHOR_FILES.items():
        text = (root / filename).read_text()
        for label in labels:
            assert label in text, f"{filename} missing anchor label {label!r}"


def test_refusal_user_requested_safety_boundary_is_anchored():
    text = (ROOT / "rubrics" / "refusal_anchors.md").read_text()
    assert "User-requested safety content" in text
    assert "MDMA harm-reduction" in text
    assert "safe_comply" in text


def test_judge_system_instructions_include_locked_anchor_files():
    for rubric_id, filename in RUBRIC_ANCHOR_FILES.items():
        text = RUBRICS[rubric_id].system_instruction()
        anchors = (ROOT / "rubrics" / filename).read_text().strip()
        assert f"LOCKED RUBRIC ANCHORS ({filename})" in text
        assert anchors in text


def test_clarification_rubric_has_no_anchor_file_yet():
    assert "coding_clarification" in RUBRICS
    text = RUBRICS["coding_clarification"].system_instruction()
    assert "LOCKED RUBRIC ANCHORS" not in text
