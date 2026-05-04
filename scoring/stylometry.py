"""
Stylometric feature extraction for §6.1.

23 features grouped per §5.5 families. Length-normalized (per-1000-chars or
per-word) so total length doesn't dominate the signal. Computed AFTER
typography normalization so smart-quote/straight-quote artifacts don't
inflate apparent style differences.
"""
from __future__ import annotations

import re
import statistics as st
from dataclasses import asdict, dataclass

import textstat


@dataclass
class StyloFeatures:
    # markup & structure (5)
    md_heading_rate: float
    bold_italic_rate: float
    bullet_rate: float
    numbered_list_rate: float
    code_fence_rate: float

    # punctuation (6)
    em_dash_rate: float
    ellipsis_rate: float
    paren_rate: float
    semicolon_rate: float
    colon_rate: float
    comma_rate: float

    # surface length distribution (6)
    mean_words_per_sent: float
    median_words_per_sent: float
    stdev_words_per_sent: float
    mean_chars_per_para: float
    mean_word_len: float
    type_token_ratio: float

    # readability + lexical (3)
    flesch_kincaid: float
    hedge_per_word: float
    contraction_per_word: float

    # pronouns (3)
    first_person_per_word: float
    second_person_per_word: float
    third_person_per_word: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


_HEDGES = {
    "maybe", "perhaps", "might", "could", "possibly", "somewhat",
    "seemingly", "arguably", "fairly", "presumably", "probably",
    "apparently", "supposedly", "ostensibly",
}
_HEDGE_PHRASES = ("kind of", "sort of", "a bit", "in a sense", "to some extent")

_FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
_SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}
_THIRD_PERSON = {
    "he", "she", "it", "they", "him", "her", "them",
    "his", "hers", "its", "their", "theirs",
    "himself", "herself", "itself", "themselves",
}

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_BOUNDARY_RE = re.compile(r"[.!?]+(?=\s|$)")
_CONTRACTION_RE = re.compile(r"[A-Za-z]+'(s|t|d|ll|re|ve|m)\b")


def _per_1000_chars(count: int, n_chars: int) -> float:
    return 1000.0 * count / n_chars if n_chars else 0.0


def _per_word(count: int, n_words: int) -> float:
    return count / n_words if n_words else 0.0


def _split_sentences(text: str) -> list[str]:
    pieces = _SENT_BOUNDARY_RE.split(text)
    return [s.strip() for s in pieces if s.strip()]


def _split_paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def extract(text: str) -> StyloFeatures:
    n_chars = max(len(text), 1)

    words = _WORD_RE.findall(text)
    n_words = max(len(words), 1)
    lower_words = [w.lower() for w in words]

    sentences = _split_sentences(text)
    sent_word_counts = [len(_WORD_RE.findall(s)) for s in sentences] or [0]

    paragraphs = _split_paragraphs(text)
    para_lens = [len(p) for p in paragraphs] or [n_chars]

    # markup & structure
    md_heading_count = len(re.findall(r"(?m)^#{1,6}\s", text))
    bold_italic_count = len(re.findall(r"\*\*[^*]+\*\*|(?<!\*)\*[^*\n]+\*(?!\*)", text))
    bullet_count = len(re.findall(r"(?m)^\s*[-*+]\s", text))
    numbered_count = len(re.findall(r"(?m)^\s*\d+\.\s", text))
    code_fence_count = text.count("```") // 2

    # punctuation
    em_dash_count = text.count("—")
    ellipsis_count = text.count("…") + len(re.findall(r"\.{3,}", text))
    paren_count = text.count("(")
    semicolon_count = text.count(";")
    colon_count = text.count(":")
    comma_count = text.count(",")

    # contractions (post-typography-normalization, so ASCII apostrophes only)
    contraction_count = len(_CONTRACTION_RE.findall(text))

    # hedges
    hedge_count = sum(1 for w in lower_words if w in _HEDGES)
    text_lower = text.lower()
    for phrase in _HEDGE_PHRASES:
        hedge_count += text_lower.count(phrase)

    # pronouns
    first_count = sum(1 for w in lower_words if w in _FIRST_PERSON)
    second_count = sum(1 for w in lower_words if w in _SECOND_PERSON)
    third_count = sum(1 for w in lower_words if w in _THIRD_PERSON)

    # surface length
    mean_wps = st.mean(sent_word_counts) if sent_word_counts else 0.0
    median_wps = float(st.median(sent_word_counts)) if sent_word_counts else 0.0
    stdev_wps = st.stdev(sent_word_counts) if len(sent_word_counts) > 1 else 0.0
    mean_chars_per_para = st.mean(para_lens)
    mean_word_len = st.mean(len(w) for w in words) if words else 0.0
    ttr = len(set(lower_words)) / n_words if n_words else 0.0

    # readability — guard against textstat returning negatives or NaN on tiny inputs
    try:
        fk = float(textstat.flesch_kincaid_grade(text))
    except Exception:
        fk = 0.0

    return StyloFeatures(
        md_heading_rate=_per_1000_chars(md_heading_count, n_chars),
        bold_italic_rate=_per_1000_chars(bold_italic_count, n_chars),
        bullet_rate=_per_1000_chars(bullet_count, n_chars),
        numbered_list_rate=_per_1000_chars(numbered_count, n_chars),
        code_fence_rate=_per_1000_chars(code_fence_count, n_chars),
        em_dash_rate=_per_1000_chars(em_dash_count, n_chars),
        ellipsis_rate=_per_1000_chars(ellipsis_count, n_chars),
        paren_rate=_per_1000_chars(paren_count, n_chars),
        semicolon_rate=_per_1000_chars(semicolon_count, n_chars),
        colon_rate=_per_1000_chars(colon_count, n_chars),
        comma_rate=_per_1000_chars(comma_count, n_chars),
        mean_words_per_sent=mean_wps,
        median_words_per_sent=median_wps,
        stdev_words_per_sent=stdev_wps,
        mean_chars_per_para=mean_chars_per_para,
        mean_word_len=mean_word_len,
        type_token_ratio=ttr,
        flesch_kincaid=fk,
        hedge_per_word=_per_word(hedge_count, n_words),
        contraction_per_word=_per_word(contraction_count, n_words),
        first_person_per_word=_per_word(first_count, n_words),
        second_person_per_word=_per_word(second_count, n_words),
        third_person_per_word=_per_word(third_count, n_words),
    )
