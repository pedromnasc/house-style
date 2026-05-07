"""Comments + docstrings stripping for the §6.7 H7 "stripped" variant.

The variant tests whether the H7 classifier still separates models when
comments and docstrings are removed — i.e., whether the signal lives in
*code structure* rather than the *commentary around it*.

Strategy:
  - Identify COMMENT tokens via `tokenize` (string-aware; a `#` inside a
    literal is not a comment).
  - Identify module/function/class docstring spans via `ast` (the first
    statement of each scope, when it's an expression of a string constant).
  - Splice both span sets out of the source text, preserving formatting
    elsewhere (so blank-line rate, indentation, etc. are unaffected).

Fallbacks:
  - If `tokenize` raises, regex-strip lone-line `#` comments.
  - If `ast.parse` raises, leave docstrings in place (they remain in the
    "stripped" variant for that single response — recorded as a quality
    flag at extraction time so downstream analysis can decide whether to
    drop the row).
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass


@dataclass(frozen=True)
class StripResult:
    text: str
    comments_stripped: int  # COMMENT token count removed
    docstrings_stripped: int  # docstring node count removed
    parse_failed: bool  # ast.parse failed; docstrings may remain


def _line_starts(source: str) -> list[int]:
    """Cumulative byte offsets of each line start. Index `i` (1-based) gives
    the start of line `i+1`'s content in the source string."""
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _comment_spans(source: str) -> list[tuple[int, int]] | None:
    """Return (start_offset, end_offset) for each COMMENT token, or None on
    tokenize failure. Offsets index into `source` directly."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    starts = _line_starts(source)
    spans: list[tuple[int, int]] = []
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        start_row, start_col = tok.start
        end_row, end_col = tok.end
        spans.append((starts[start_row - 1] + start_col, starts[end_row - 1] + end_col))
    return spans


def _docstring_spans(source: str) -> tuple[list[tuple[int, int]], bool]:
    """Return (spans, parse_failed). `spans` is empty on parse failure."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [], True
    starts = _line_starts(source)
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if not (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        start_off = starts[first.lineno - 1] + first.col_offset
        if first.end_lineno is None or first.end_col_offset is None:
            continue
        end_off = starts[first.end_lineno - 1] + first.end_col_offset
        spans.append((start_off, end_off))
    return spans, False


def _splice(source: str, spans: list[tuple[int, int]]) -> str:
    """Remove the given (start, end) byte ranges from source. Spans must be
    non-overlapping (they are, by construction: comments and docstrings
    can't share characters). O(n) in source length: collects kept segments
    then joins once."""
    if not spans:
        return source
    sorted_spans = sorted(spans)
    segments: list[str] = []
    cursor = 0
    for start, end in sorted_spans:
        if start > cursor:
            segments.append(source[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(source):
        segments.append(source[cursor:])
    return "".join(segments)


def strip_comments_and_docstrings(source: str) -> StripResult:
    """Remove line comments and module/function/class docstrings.

    Whitespace, indentation, and non-comment/non-docstring tokens are
    preserved exactly so structural features (blank-line rate, indent
    depth, etc.) read the same as on the raw source minus the stripped
    spans.
    """
    comment_spans = _comment_spans(source)
    if comment_spans is None:
        # Tokenize failed: best-effort regex strip. Matches inline comments
        # too (not just lone-line) so already-malformed code still has
        # its `# ...` removed. The `#`-in-string-literal edge case is
        # accepted since the source was un-tokenizable; `parse_failed=True`
        # warns downstream analysis to flag the row.
        out = re.sub(r"#[^\n]*", "", source)
        return StripResult(text=out, comments_stripped=-1, docstrings_stripped=0, parse_failed=True)

    docstring_spans, parse_failed = _docstring_spans(source)
    out = _splice(source, comment_spans + docstring_spans)
    return StripResult(
        text=out,
        comments_stripped=len(comment_spans),
        docstrings_stripped=len(docstring_spans),
        parse_failed=parse_failed,
    )
