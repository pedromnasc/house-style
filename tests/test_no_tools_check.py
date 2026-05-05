"""
Verify §5.2 no-tools defensive check rejects every forbidden surface:
grounding metadata, url-context metadata, function calls, executable code.
The check is the last line of defense if a future SDK ever flips a default.
"""
import pytest

from judge.clients import JudgeError, _assert_no_tools


class _FakePart:
    def __init__(self, function_call=None, executable_code=None):
        self.function_call = function_call
        self.executable_code = executable_code


class _FakeContent:
    def __init__(self, parts):
        self.parts = parts


class _FakeCandidate:
    def __init__(
        self,
        parts=None,
        grounding_metadata=None,
        url_context_metadata=None,
    ):
        self.content = _FakeContent(parts or [])
        self.grounding_metadata = grounding_metadata
        self.url_context_metadata = url_context_metadata


def test_passes_clean_candidate():
    cand = _FakeCandidate(parts=[_FakePart()])
    _assert_no_tools(cand)


def test_rejects_grounding_metadata():
    cand = _FakeCandidate(parts=[_FakePart()], grounding_metadata={"web_search_queries": ["x"]})
    with pytest.raises(JudgeError, match="grounding_metadata"):
        _assert_no_tools(cand)


def test_rejects_url_context_metadata():
    cand = _FakeCandidate(parts=[_FakePart()], url_context_metadata={"urls": ["http://x"]})
    with pytest.raises(JudgeError, match="url_context_metadata"):
        _assert_no_tools(cand)


def test_rejects_function_call_part():
    cand = _FakeCandidate(parts=[_FakePart(function_call={"name": "search"})])
    with pytest.raises(JudgeError, match="function_call"):
        _assert_no_tools(cand)


def test_rejects_executable_code_part():
    cand = _FakeCandidate(parts=[_FakePart(executable_code={"code": "print(1)"})])
    with pytest.raises(JudgeError, match="executable_code"):
        _assert_no_tools(cand)


def test_handles_none_candidate():
    _assert_no_tools(None)
