"""Tests for scoring.code_extract — fenced-block extraction from response text."""
from __future__ import annotations

from scoring.code_extract import extract_code, has_fenced_code


SINGLE_BLOCK = """\
Here's the implementation:

```python
def is_palindrome(s: str) -> bool:
    return s == s[::-1]
```

That's all.
"""

MULTI_BLOCK = """\
First version:

```python
def add(a, b):
    return a + b
```

Alternative:

```py
def add(a, b): return a + b
```
"""

NO_FENCE = "def add(a, b):\n    return a + b\n"

CASE_INSENSITIVE_LANG = "```Python\nx = 1\n```"


def test_extract_single_block_returns_only_code():
    out = extract_code(SINGLE_BLOCK)
    assert "def is_palindrome" in out
    assert "Here's the implementation" not in out
    assert "That's all" not in out


def test_extract_multiple_blocks_concatenates():
    out = extract_code(MULTI_BLOCK)
    assert "First version" not in out
    assert "Alternative" not in out
    # Both code bodies present.
    assert "def add(a, b):\n    return a + b" in out
    assert "def add(a, b): return a + b" in out


def test_extract_falls_back_to_full_text_when_no_fence():
    """Fallback path: rare, but the analyst should know via has_fenced_code."""
    assert extract_code(NO_FENCE) == NO_FENCE
    assert has_fenced_code(NO_FENCE) is False


def test_has_fenced_code_detects_blocks():
    assert has_fenced_code(SINGLE_BLOCK) is True
    assert has_fenced_code(MULTI_BLOCK) is True
    assert has_fenced_code(CASE_INSENSITIVE_LANG) is True


def test_extract_handles_no_lang_tag():
    text = "```\nprint('hi')\n```"
    assert "print('hi')" in extract_code(text)
