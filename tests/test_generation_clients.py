"""
Unit tests for generation/clients.py — specifically _is_retryable's decision
logic on synthetic exceptions. The retry loop itself is exercised by live
runs against the providers; the cost of stubbing the SDK is higher than the
value at this scale.
"""
import pytest

from generation.clients import _is_retryable


class _SDKErr(Exception):
    """Stand-in for anthropic.APIStatusError / openai.APIStatusError, which
    both expose .status_code on HTTP failures."""

    def __init__(self, msg: str, status_code: int | None = None):
        super().__init__(msg)
        self.status_code = status_code


@pytest.mark.parametrize("code", [408, 409, 429, 500, 502, 503, 504])
def test_retryable_status_codes(code):
    assert _is_retryable(_SDKErr("transient", status_code=code))


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_non_retryable_status_codes(code):
    assert not _is_retryable(_SDKErr("client error", status_code=code))


@pytest.mark.parametrize(
    "msg",
    ["rate_limit exceeded", "service overloaded", "service unavailable",
     "request timeout", "deadline exceeded", "RESOURCE_EXHAUSTED"],
)
def test_retryable_string_signatures(msg):
    assert _is_retryable(_SDKErr(msg))


def test_non_retryable_default():
    assert not _is_retryable(_SDKErr("invalid api key"))
    assert not _is_retryable(ValueError("bad input"))
    assert not _is_retryable(KeyError("missing"))


def test_retryable_string_check_is_case_insensitive():
    assert _is_retryable(_SDKErr("Rate_Limit reached"))
    assert _is_retryable(_SDKErr("OVERLOADED"))
