"""
Identity redaction and typography normalization for §6.1 / §6.6 / §6.7.

§5.5 of study_design.md mandates:
  - Deterministic deletion of explicit identity strings only.
  - DO NOT paraphrase — paraphrasing alters style and contaminates the experiment.
  - Audit logged per response: count of removed strings + chars.
  - Frozen at pilot freeze; Phase 0 is pre-pilot.

§5.5 is silent on typographic normalization. The Phase 0 pilot flagged — and
the full run confirmed — a one-directional typographic split in prose: Claude
Opus 4.7/4.8 never emit Unicode smart quotes in the local raw rows (0 of 685
responses; U+2018 / U+2019 / U+201C / U+201D), while GPT-5.5 uses them heavily
in prose (97.2% of quote/apostrophe characters in the 30 creative-writing
responses are curly; code-heavy categories lower the all-row pooled character
rate). The split has nothing to do with prose style, so it lets a classifier
cheat: on the broad prose set, skipping this normalization inflates
cross-provider balanced accuracy from 0.70 to 0.87 while leaving the
within-provider (Claude-vs-Claude) classifier unchanged. We therefore normalize
quotes/apostrophes before stylometric feature extraction, matching §6.1's
headline philosophy of suppressing identity-revealing artifacts. The
unnormalized variant can be reported alongside as the "optimistic upper bound"
(TODO Phase 1).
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
