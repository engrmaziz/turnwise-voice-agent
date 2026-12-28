"""Deterministic urgent-phrase matcher. A hit is sufficient to escalate."""

from __future__ import annotations

import re
from typing import Literal

from nlp.fold import fold_spoken
from nlp.phonetic import jaro_winkler, metaphone
from server.config import Settings

# "It's not an emergency" is the one negation callers use to correct us.
_NOT_ONE = re.compile(r"\b(?:not (?:an |a )?|no |isn't an |non[- ])(?:medical )?emergency\b")

# What the recognizer writes for an urgent phrase when it loses the first sound.
# Each pair came from synthetic callers saying the phrase aloud; see
# evals/spoken/urgent.py. A wrong hit costs one question, a miss costs far more.
_HEARD_AS = tuple(
    (re.compile(rf"\b(?:{heard})\b"), meant)
    for heard, meant in (
        (
            r"(?:chess|chests|test|tests|cast|just|jest|first) (?:is |as )?pain(?:s|ed|ted)?",
            "chest pain",
        ),
        (r"chest paint\w*", "chest pain"),
        (r"(?:chess|test|just|jest|this|his) (?:tightness|pressure)", "chest tightness"),
        (r"(?:my|which|chess|test) (?:just|test|jest) hurt\w*", "chest hurts"),
        (r"^(?:just|test) hurt\w*", "chest hurts"),
        (r"(?:chess|test|just|cast) (?:is|as) (?:hurting|tight)", "chest is tight"),
        (r"(?:oppression|depression|for sure) in my chest", "pressure in my chest"),
        (r"(?:she|he|they|we|it)(?:'ll| will) wake up|^(?:won't|will) wake up", "won't wake up"),
        (r"(?:leading|reading|bleed|pleading) (?:heavily|badly)", "bleeding heavily"),
        (
            r"(?:won't|what|wolf|one|not) stop (?:leading|reading|bleeding|pleading)",
            "won't stop bleeding",
        ),
        (r"(?:had|have|can) stop(?:ped)? the bleeding", "can't stop the bleeding"),
        (
            r"(?:cough|copp|hopp|vomit|bomb|throw|hurry)ing (?:up |of |at |off )?blood",
            "coughing up blood",
        ),
        (
            r"severe (?:a |an |or |the )?"
            r"(?:[ao]?\s?le\w*gic|elegic|logic|olegic|allerg\w*)(?: reaction)?",
            "severe allergic reaction",
        ),
        (
            r"severe \w+ (?:reaction|degree action)|severe or degree action",
            "severe allergic reaction",
        ),
        (
            r"(?:throat|fruit|wrote|root|vrote|protus|brother|for it) (?:is |was |his |a |the )?"
            r"(?:closing|swelling)",
            "throat is closing",
        ),
        (
            r"(?:anna?|and a|and|in a|an)? ?\w*(?:phylaxis|phalaxis|philaxis|fellaxus)",
            "anaphylaxis",
        ),
        (r"(?:this|these|faces|face) (?:is )?drooping", "face is drooping"),
        (
            r"(?:slurring|throwing|serving|slurried) (?:his|her|my|their) words",
            "slurring his words",
        ),
        (r"too many pills", "took too many pills"),
        (r"(?:been|was|is|i'm|got) poison(?:ed)?|^poison", "poisoned"),
        (
            r"(?:to|wanna|want|gonna|going) (?:in|and|and in) my life|^(?:in|and) my life$",
            "end my life",
        ),
        (r"(?:to|wanna) (?:till|kiel|kills?) myself|^till myself", "kill myself"),
        (r"(?:to|a|he) recital", "suicidal"),
        (r"(?:can|camp|kept|hint) (?:breathe\w*|brief)", "can't breathe"),
        (r"(?:shore|short|sure|eager|furn)\w* of breath", "shortness of breath"),
    )
)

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
    said = _NOT_ONE.sub(" ", fold_spoken(text)).strip()
    for heard, meant in _HEARD_AS:
        said = heard.sub(meant, said)
    words = said.split()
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
