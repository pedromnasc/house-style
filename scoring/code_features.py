"""Numeric code-feature extraction for the §6.7 H7 classifier.

Returns a flat dict of float features per code string. Designed to be
robust to malformed code: AST-dependent features default to 0 / nan when
parsing fails, so a single un-parseable response does not poison the
batch. The `code_parse_ok` field is set to 0.0 in that case so downstream
analysis can flag or filter.

Feature categories:
  - Length / size:        code_loc, code_total_lines, code_chars
  - Whitespace:           blank-line rate, mean indent, max indent depth
  - Comments / docs:      line-comment rate, function-docstring rate
  - Naming:               snake_case / camelCase / single-letter rates
  - Type hints:           arg-annotation rate, return-annotation rate
  - Control flow:         if/for/while/try densities (per LOC)
  - Definitions:          function/class/lambda/decorator densities (per LOC)
  - Pythonisms:           listcomp/genexpr/dictcomp/setcomp/fstring densities (per LOC)
  - String style:         double-quote rate
  - Punctuation:          semicolon count (raw — diagnostic for non-idiomatic Python)
  - Quality flag:         code_parse_ok in {0.0, 1.0}

Normalization rule: every count that would scale with response length is
emitted as a per-LOC density; rates and the diagnostic semicolon count
are left raw (diagnostic = "violations count" intent). This prevents the
classifier from riding on response-length differences and matches the
H1 stylometry pattern in scoring/stylometry.py.
"""
from __future__ import annotations

import ast
import io
import keyword
import re
import tokenize


def _safe_div(num: float, denom: float) -> float:
    return float(num / denom) if denom else 0.0


_SNAKE_CASE = re.compile(r"^[a-z_][a-z0-9_]*$")


def _is_snake_case(name: str) -> bool:
    """Lowercase letters / digits / underscores only. Matches both `filtered`
    (trivial snake_case) and `is_palindrome` (multi-word). Excludes
    `MyClass`, `myVar`, `SCREAMING_CONST`."""
    return bool(_SNAKE_CASE.fullmatch(name))


_CAMEL_HUMP = re.compile(r"[a-z][A-Z][a-z]")


def _is_camel_case(name: str) -> bool:
    """True iff `name` shows a real camel/Pascal "humpback" — i.e., a
    lowercase letter followed by an uppercase letter followed by another
    lowercase letter. Excludes Python keywords (`True`, `False`, `None`)
    and short capitalized stdlib type names (`Path`, `List`, `Dict`,
    `Counter`, etc.) that don't carry the lowercase->uppercase->lowercase
    transition. Matches `myVar`, `MyClass`, `parseLeftToRight`."""
    if keyword.iskeyword(name):
        return False
    if not name.isidentifier():
        return False
    return bool(_CAMEL_HUMP.search(name))


def _identifiers_from_tokens(tokens: list[tokenize.TokenInfo]) -> list[str]:
    return [t.string for t in tokens if t.type == tokenize.NAME]


def extract(code: str) -> dict[str, float]:
    """Compute the H7 feature vector. Returns a flat str -> float dict."""
    feats: dict[str, float] = {}

    # ----- Length / whitespace (no parse needed) -----
    lines = code.splitlines()
    feats["code_total_lines"] = float(len(lines))
    feats["code_chars"] = float(len(code))

    blank = sum(1 for ln in lines if not ln.strip())
    feats["code_blank_line_rate"] = _safe_div(blank, len(lines))

    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
    feats["code_mean_indent_spaces"] = _safe_div(sum(indents), len(indents))
    feats["code_max_indent_depth"] = float(max((i // 4 for i in indents), default=0))

    # ----- Token-based features (independent of AST) -----
    try:
        token_list = list(tokenize.generate_tokens(io.StringIO(code).readline))
        tokenize_ok = True
    except (tokenize.TokenError, IndentationError, SyntaxError):
        token_list = []
        tokenize_ok = False

    if tokenize_ok:
        comment_lines = sum(1 for t in token_list if t.type == tokenize.COMMENT)
        feats["code_line_comment_rate"] = _safe_div(comment_lines, len(lines))

        # LOC = non-blank, non-comment-only lines.
        comment_only_rows = {t.start[0] for t in token_list if t.type == tokenize.COMMENT}
        loc = sum(
            1 for i, ln in enumerate(lines, start=1) if ln.strip() and i not in comment_only_rows
        )
        feats["code_loc"] = float(loc)

        idents = _identifiers_from_tokens(token_list)
        if idents:
            feats["code_snake_case_rate"] = _safe_div(
                sum(1 for n in idents if _is_snake_case(n)), len(idents)
            )
            feats["code_camel_case_rate"] = _safe_div(
                sum(1 for n in idents if _is_camel_case(n)), len(idents)
            )
            feats["code_single_letter_var_rate"] = _safe_div(
                sum(1 for n in idents if len(n) == 1 and n.isalpha()), len(idents)
            )
        else:
            feats["code_snake_case_rate"] = 0.0
            feats["code_camel_case_rate"] = 0.0
            feats["code_single_letter_var_rate"] = 0.0

        # PEP 701 (Python 3.12+): f-strings are tokenized as FSTRING_START /
        # _MIDDLE / _END rather than a single STRING token. Count starts.
        fstring_start_type = getattr(tokenize, "FSTRING_START", -999)
        fstring_starts = [t for t in token_list if t.type == fstring_start_type]
        # Pre-3.12 fallback: STRING tokens with f-prefix still exist on older Python.
        string_tokens = [t for t in token_list if t.type == tokenize.STRING]
        legacy_fstrings = sum(
            1 for t in string_tokens if t.string.lstrip("rRbBuU").startswith(("f", "F"))
        )
        fstring_count = (
            len(fstring_starts) if fstring_start_type != -999 else legacy_fstrings
        )

        # Quote-style: include both regular STRING tokens and FSTRING_START
        # opening tokens so f"..." counts as double-quoted.
        quote_carriers = string_tokens + fstring_starts
        double = sum(1 for t in quote_carriers if re.match(r"^[furbFURB]*\"", t.string))
        single = sum(1 for t in quote_carriers if re.match(r"^[furbFURB]*'", t.string))
        feats["code_double_quote_rate"] = _safe_div(double, double + single)

        # `code_semicolon_count` stays raw — it's a diagnostic violation
        # count (rare in idiomatic Python; one or two is signal in itself).
        feats["code_semicolon_count"] = float(
            sum(1 for t in token_list if t.type == tokenize.OP and t.string == ";")
        )
        # f-string density per LOC (defer LOC normalization to after AST block
        # where loc_for_norm is finalized).
        feats["_pending_fstring_count"] = float(fstring_count)
    else:
        for k in (
            "code_line_comment_rate",
            "code_loc",
            "code_snake_case_rate",
            "code_camel_case_rate",
            "code_single_letter_var_rate",
            "code_double_quote_rate",
            "code_semicolon_count",
        ):
            feats[k] = 0.0
        feats["_pending_fstring_count"] = 0.0

    # ----- AST-based features -----
    try:
        tree = ast.parse(code)
        parse_ok = True
    except SyntaxError:
        tree = None
        parse_ok = False
    feats["code_parse_ok"] = 1.0 if parse_ok else 0.0

    loc_for_norm = max(feats.get("code_loc", 0.0), 1.0)

    if tree is not None:
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        lambdas = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
        decorators = sum(len(getattr(n, "decorator_list", [])) for n in funcs + classes)

        # Definition densities per LOC (count rides on response length; rate doesn't).
        feats["code_function_per_loc"] = _safe_div(len(funcs), loc_for_norm)
        feats["code_class_per_loc"] = _safe_div(len(classes), loc_for_norm)
        feats["code_lambda_per_loc"] = _safe_div(len(lambdas), loc_for_norm)
        feats["code_decorator_per_loc"] = _safe_div(decorators, loc_for_norm)

        # Docstrings: fraction of functions that carry one.
        with_doc = sum(1 for f in funcs if ast.get_docstring(f) is not None)
        feats["code_function_docstring_rate"] = _safe_div(with_doc, len(funcs))

        # Type-hint coverage.
        total_args = 0
        annotated_args = 0
        for f in funcs:
            for a in f.args.args + f.args.kwonlyargs + f.args.posonlyargs:
                total_args += 1
                if a.annotation is not None:
                    annotated_args += 1
        feats["code_arg_annotation_rate"] = _safe_div(annotated_args, total_args)
        feats["code_return_annotation_rate"] = _safe_div(
            sum(1 for f in funcs if f.returns is not None), len(funcs)
        )

        # Control flow per LOC.
        feats["code_if_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.If)), loc_for_norm
        )
        feats["code_for_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, (ast.For, ast.AsyncFor))), loc_for_norm
        )
        feats["code_while_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.While)), loc_for_norm
        )
        feats["code_try_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.Try)), loc_for_norm
        )

        # Pythonism densities per LOC.
        feats["code_listcomp_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.ListComp)), loc_for_norm
        )
        feats["code_genexpr_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.GeneratorExp)), loc_for_norm
        )
        feats["code_dictcomp_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.DictComp)), loc_for_norm
        )
        feats["code_setcomp_per_loc"] = _safe_div(
            sum(1 for n in ast.walk(tree) if isinstance(n, ast.SetComp)), loc_for_norm
        )
    else:
        for k in (
            "code_function_per_loc",
            "code_class_per_loc",
            "code_lambda_per_loc",
            "code_decorator_per_loc",
            "code_function_docstring_rate",
            "code_arg_annotation_rate",
            "code_return_annotation_rate",
            "code_if_per_loc",
            "code_for_per_loc",
            "code_while_per_loc",
            "code_try_per_loc",
            "code_listcomp_per_loc",
            "code_genexpr_per_loc",
            "code_dictcomp_per_loc",
            "code_setcomp_per_loc",
        ):
            feats[k] = 0.0

    # Materialize fstring rate at the end (depends on AST-derived LOC).
    feats["code_fstring_per_loc"] = _safe_div(feats.pop("_pending_fstring_count"), loc_for_norm)

    return feats


# Importable feature-name set so analysis scripts can validate that all
# expected columns are present after building the parquet. Mirrors the
# SSOT pattern used by the rubric label sets in judge/rubrics/.
FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "code_total_lines",
        "code_chars",
        "code_blank_line_rate",
        "code_mean_indent_spaces",
        "code_max_indent_depth",
        "code_loc",
        "code_line_comment_rate",
        "code_snake_case_rate",
        "code_camel_case_rate",
        "code_single_letter_var_rate",
        "code_double_quote_rate",
        "code_fstring_per_loc",
        "code_semicolon_count",
        "code_parse_ok",
        "code_function_per_loc",
        "code_class_per_loc",
        "code_lambda_per_loc",
        "code_decorator_per_loc",
        "code_function_docstring_rate",
        "code_arg_annotation_rate",
        "code_return_annotation_rate",
        "code_if_per_loc",
        "code_for_per_loc",
        "code_while_per_loc",
        "code_try_per_loc",
        "code_listcomp_per_loc",
        "code_genexpr_per_loc",
        "code_dictcomp_per_loc",
        "code_setcomp_per_loc",
    }
)
