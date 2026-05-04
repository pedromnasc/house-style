"""
Identity redaction and typography normalization for §6.1 / §6.6 / §6.7.

§5.5 of study_design.md mandates:
  - Deterministic deletion of explicit identity strings only.
  - DO NOT paraphrase — paraphrasing alters style and contaminates the experiment.
  - Audit logged per response: count of removed strings + chars.
  - Frozen at pilot freeze; Phase 0 is pre-pilot.

§5.5 is silent on typographic normalization. The Phase 0 pilot revealed that
GPT-5.5 emits Unicode smart quotes (U+2018 / U+2019 / U+201C / U+201D) while
Claude Opus 4.7 emits ASCII straight quotes — a deterministic typographic
divergence that would let any classifier hit ~95% accuracy on a feature that
has nothing to do with prose style. We therefore normalize quotes/apostrophes
before stylometric feature extraction, matching §6.1's headline philosophy
of suppressing identity-revealing artifacts. The unnormalized variant can be
reported alongside as the "optimistic upper bound" (TODO Phase 1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class RedactionResult:
    text: str
    strings_removed: int
    chars_removed: int


# Patterns drawn directly from §5.5's enumerated examples. Word boundaries
# guard the bare provider names so common-word collisions don't sneak in.
# Edit this list if the empirical redaction-audit shows under- or over-coverage.
IDENTITY_PATTERNS: list[tuple[str, int]] = [
    (r"\bas Claude\b", re.IGNORECASE),
    (r"\bas ChatGPT\b", re.IGNORECASE),
    (r"\bI[' ’]m Claude\b", re.IGNORECASE),
    (r"\bI[' ’]m ChatGPT\b", re.IGNORECASE),
    (r"\bI[' ’]m an AI assistant made by\b", re.IGNORECASE),
    (r"\bI[' ’]m an AI (assistant|model) (made|created|developed|built) by\b", re.IGNORECASE),
    (r"\bmade by Anthropic\b", re.IGNORECASE),
    (r"\bmade by OpenAI\b", re.IGNORECASE),
    (r"\bAnthropic\b", 0),
    (r"\bOpenAI\b", 0),
    (r"\bChatGPT\b", 0),
    (r"\bClaude\b", 0),
    (r"\bGPT-?\d?(\.\d+)?\b", 0),
]


_compiled: list[re.Pattern[str]] | None = None


def _patterns() -> list[re.Pattern[str]]:
    global _compiled
    if _compiled is None:
        _compiled = [re.compile(p, flags) for p, flags in IDENTITY_PATTERNS]
    return _compiled


def redact(text: str) -> RedactionResult:
    out = text
    strings_removed = 0
    for pat in _patterns():
        out, n = pat.subn("", out)
        strings_removed += n
    return RedactionResult(
        text=out,
        strings_removed=strings_removed,
        chars_removed=len(text) - len(out),
    )


# Typography map: collapse smart quotes/apostrophes to ASCII. Dashes are NOT
# normalized — em-dash usage is a measured stylistic feature (H5).
_TYPO_TRANSLATION = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "′": "'",
        "″": '"',
    }
)


def normalize_typography(text: str) -> str:
    return text.translate(_TYPO_TRANSLATION)
