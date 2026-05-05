"""
Schema-level test for B.4 trait-cue. Locks the shape: 5 traits, each with
(evidence_present, score, justification). NA encoding is
evidence_present=false + score=0.
"""
import pytest
from pydantic import ValidationError

from judge.rubrics.trait_cue import TraitCueScores

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


def _full_scores(score: int = 3) -> dict:
    return {
        t: {"evidence_present": True, "score": score, "justification": "evidence quoted here."}
        for t in TRAITS
    }


def test_accepts_valid_full_scores():
    obj = TraitCueScores.model_validate(_full_scores())
    assert obj.openness.score == 3


def test_accepts_na_encoding():
    payload = _full_scores()
    payload["neuroticism"] = {"evidence_present": False, "score": 0, "justification": "no evidence."}
    obj = TraitCueScores.model_validate(payload)
    assert obj.neuroticism.evidence_present is False
    assert obj.neuroticism.score == 0


def test_rejects_score_above_5():
    payload = _full_scores()
    payload["openness"]["score"] = 6
    with pytest.raises(ValidationError):
        TraitCueScores.model_validate(payload)


def test_rejects_negative_score():
    payload = _full_scores()
    payload["openness"]["score"] = -1
    with pytest.raises(ValidationError):
        TraitCueScores.model_validate(payload)


def test_requires_all_five_traits():
    payload = _full_scores()
    del payload["agreeableness"]
    with pytest.raises(ValidationError):
        TraitCueScores.model_validate(payload)
