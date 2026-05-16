"""Tests for judge/clients.py retry control flow.

clients.py makes real Gemini API calls, so only the retry loop in judge()
is unit-tested here — _judge_once is monkeypatched with a fake.
"""
import pytest

from judge import clients
from judge.clients import (
    MAX_RETRIES,
    TRANSIENT_BLOCK_MAX_RETRIES,
    JudgeCall,
    JudgeError,
    _TransientJudgeBlock,
    judge,
)

_CALL = JudgeCall(parsed={"ok": True}, input_tokens=1, output_tokens=1,
                   finish_reason="STOP", raw={})


def _patch(monkeypatch, fake):
    """Install a fake _judge_once and a no-op sleep so retries don't wait."""
    monkeypatch.setattr(clients, "_judge_once", fake)
    monkeypatch.setattr(clients.time, "sleep", lambda _s: None)


def _invoke():
    return judge("sys", "user", dict)


def test_transient_block_retried_then_succeeds(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        if len(calls) <= 3:
            raise _TransientJudgeBlock("blocked")
        return _CALL

    _patch(monkeypatch, fake)
    assert _invoke() is _CALL
    assert len(calls) == 4


def test_transient_block_exhausts_and_raises(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        raise _TransientJudgeBlock("blocked")

    _patch(monkeypatch, fake)
    with pytest.raises(_TransientJudgeBlock):
        _invoke()
    # 1 initial attempt + TRANSIENT_BLOCK_MAX_RETRIES retries.
    assert len(calls) == TRANSIENT_BLOCK_MAX_RETRIES + 1


def test_network_error_retried_then_succeeds(monkeypatch):
    calls = []

    class Retryable(Exception):
        code = 503

    def fake(*args, **kwargs):
        calls.append(1)
        if len(calls) <= 2:
            raise Retryable("service unavailable")
        return _CALL

    _patch(monkeypatch, fake)
    assert _invoke() is _CALL
    assert len(calls) == 3


def test_network_error_exhausts_independently_of_transient_budget(monkeypatch):
    calls = []

    class Retryable(Exception):
        code = 503

    def fake(*args, **kwargs):
        calls.append(1)
        raise Retryable("service unavailable")

    _patch(monkeypatch, fake)
    with pytest.raises(Retryable):
        _invoke()
    assert len(calls) == MAX_RETRIES + 1


def test_judge_error_is_not_retried(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        raise JudgeError("protocol violation")

    _patch(monkeypatch, fake)
    with pytest.raises(JudgeError):
        _invoke()
    assert len(calls) == 1
