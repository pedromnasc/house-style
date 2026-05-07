"""Tests for scoring.code_strip — comment + docstring removal."""
from __future__ import annotations

from scoring.code_strip import strip_comments_and_docstrings


def test_strips_line_comments():
    src = "x = 1  # the answer\ny = 2  # also relevant\n"
    result = strip_comments_and_docstrings(src)
    assert "# the answer" not in result.text
    assert "# also relevant" not in result.text
    assert "x = 1" in result.text
    assert "y = 2" in result.text
    assert result.comments_stripped == 2
    assert result.parse_failed is False


def test_does_not_strip_hash_inside_string_literal():
    """tokenize is string-aware; a `#` inside a literal must not be a comment."""
    src = 's = "not # a comment"\n'
    result = strip_comments_and_docstrings(src)
    assert '"not # a comment"' in result.text
    assert result.comments_stripped == 0


def test_strips_module_docstring():
    src = '"""module-level doc."""\nimport os\n'
    result = strip_comments_and_docstrings(src)
    assert "module-level doc" not in result.text
    assert "import os" in result.text
    assert result.docstrings_stripped == 1


def test_strips_function_docstring():
    src = (
        "def f(x):\n"
        '    """sum across input."""\n'
        "    return sum(x)\n"
    )
    result = strip_comments_and_docstrings(src)
    assert "sum across input" not in result.text
    assert "return sum(x)" in result.text
    assert result.docstrings_stripped == 1


def test_strips_class_docstring():
    src = (
        "class C:\n"
        '    """class doc."""\n'
        "    pass\n"
    )
    result = strip_comments_and_docstrings(src)
    assert "class doc" not in result.text
    assert "class C:" in result.text
    assert result.docstrings_stripped == 1


def test_strips_combined_comments_and_docstrings():
    src = (
        '"""module."""\n'
        "import os  # standard library\n"
        "def f():\n"
        '    """inner."""\n'
        "    return 1  # always one\n"
    )
    result = strip_comments_and_docstrings(src)
    assert "module." not in result.text
    assert "inner." not in result.text
    assert "# standard library" not in result.text
    assert "# always one" not in result.text
    assert "import os" in result.text
    assert "return 1" in result.text
    assert result.comments_stripped == 2
    assert result.docstrings_stripped == 2


def test_falls_back_on_unparseable_code():
    """Malformed code: tokenize may succeed but ast.parse fails — comments still
    strip, docstrings stay, parse_failed flag is set."""
    src = "def broken(:\n    x = 1  # comment\n"
    result = strip_comments_and_docstrings(src)
    # Either comment-strip via tokenize succeeded (parse_failed=True from ast),
    # or both fell back to regex (comments_stripped=-1, parse_failed=True).
    assert result.parse_failed is True
    assert "# comment" not in result.text


def test_preserves_indentation_and_blank_lines():
    """Whitespace stays exactly so structural features still read correctly."""
    src = (
        "def f():\n"
        "    if True:  # always\n"
        "        pass\n"
        "\n"
        "    return None\n"
    )
    result = strip_comments_and_docstrings(src)
    # Verify the structural lines remain in place — indentation preserved.
    assert "    if True:" in result.text
    assert "        pass" in result.text
    assert "    return None" in result.text
    # Blank line between `pass` and `return` preserved.
    assert "\n\n    return None" in result.text
