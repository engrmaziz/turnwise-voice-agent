"""Deterministic urgent-phrase matcher. A hit is sufficient to escalate."""

from __future__ import annotations

import re
from typing import Literal

from nlp.fold import fold_spoken
from nlp.phonetic import jaro_winkler, metaphone
from server.config import Settings

# "It's not an emergency" is the one negation callers use to correct us.
_NOT_ONE = re.compile(r"\b(?:not (?:an |a )?|no |isn't an |non[- ])(?:medical )?emergency\b")

Urgency = Literal["medical", "crisis", ""]

DEFAULT_KEYWORDS = tuple(
    item.strip() for item in str(Settings.model_fields["urgent_keywords"].default).split(",")
)
CRISIS_KEYWORDS = tuple(
    item.strip() for item in str(Settings.model_fields["crisis_keywords"].default).split(",")
)


def keyword_list(settings: Settings | None = None) -> tuple[str, ...]:
    """Every urgent phrase, medical and crisis. Also used to bias the recognizer."""
    if settings is None:
        return (*DEFAULT_KEYWORDS, *CRISIS_KEYWORDS)
    parts = tuple(
        item.strip()
        for item in f"{settings.urgent_keywords},{settings.crisis_keywords}".split(",")
        if item.strip()
    )
    return parts if parts else (*DEFAULT_KEYWORDS, *CRISIS_KEYWORDS)


def urgency(text: str, settings: Settings | None = None) -> Urgency:
    """Which script to read: 911 for a medical emergency, 988 for a crisis."""
    crisis = settings.crisis_keywords.split(",") if settings is not None else CRISIS_KEYWORDS
    if spoken_has_urgent(text, tuple(crisis)):
        return "crisis"
    return "medical" if spoken_has_urgent(text, keyword_list(settings)) else ""


def spoken_has_urgent(text: str, keywords: tuple[str, ...] | None = None) -> bool:
    """Phrase match that forgives one misheard word in a multi-word phrase.

    The recognizer writes "chest pane" and "chest paint" for "chest pain". Negation
    and past tense are not stripped: asking once too often is the cheap mistake.
    ``chest`` alone does not match, and single-word phrases must match exactly.
    """
    words = _NOT_ONE.sub(" ", fold_spoken(text)).split()
    for keyword in keywords if keywords is not None else keyword_list(None):
        needle = fold_spoken(keyword).split()
        if needle and _contains(words, needle):
            return True
    return False


def _contains(words: list[str], needle: list[str]) -> bool:
    for start in range(len(words) - len(needle) + 1):
        window = words[start : start + len(needle)]
        if window == needle:
            return True
        if len(needle) > 1 and all(map(_sounds_like, window, needle)):
            misheard = sum(a != b for a, b in zip(window, needle, strict=True))
            if misheard == 1:
                return True
    return False


def _sounds_like(heard: str, wanted: str) -> bool:
    if heard == wanted:
        return True
    if len(wanted) < 4 or heard[:1] != wanted[:1]:
        return False
    similar = jaro_winkler(heard, wanted)
    return similar >= 0.93 or (similar >= 0.8 and metaphone(heard) == metaphone(wanted))


def says_not_urgent(text: str) -> bool:
    return _NOT_ONE.search(fold_spoken(text)) is not None
