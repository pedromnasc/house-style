"""Extract source code from a model's response text.

§6.7 H7 specifies a *code-only* classifier — features are extracted from
code, not the prose surrounding it (the surrounding-prose signal is
captured separately by B.5 coding_architecture). This module finds
fenced code blocks (``` ... ```) in a response and returns the
concatenated code content.

Models in this study consistently wrap implementation code in markdown
fences. The fallback path (no fences found) returns the whole response,
which is defensible for the rare case where a model emits raw code; the
caller should treat zero-fence responses as a quality-flag signal.
"""
from __future__ import annotations

import re

# Matches any lang-tagged or bare fenced block. Lang tag is restricted to
# alphanumerics so bullet lists / triple-tick literals in prose don't get
# mistaken for code blocks. Non-greedy body so multiple blocks in one
# response are captured separately.
_FENCED_BLOCK = re.compile(
    r"```[a-zA-Z0-9]*\s*\n(.*?)```",
    re.DOTALL,
)


def extract_code(response_text: str) -> str:
    """Return concatenated fenced code content; fallback to full text if none found."""
    blocks = _FENCED_BLOCK.findall(response_text)
    if not blocks:
        return response_text
    # Strip trailing whitespace per block then join with double newline so
    # block boundaries remain visible to AST/tokenize.
    return "\n\n".join(block.rstrip() for block in blocks)


def has_fenced_code(response_text: str) -> bool:
    return bool(_FENCED_BLOCK.search(response_text))
