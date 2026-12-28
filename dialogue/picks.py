"""Which of the choices just read out did the caller mean?"""

from __future__ import annotations

import re

from nlp.fold import fold_spoken
from nlp.yes_no import read_answer
from tools.calendar import Opening

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_ORDINAL = re.compile(
    r"\b(?P<word>first|second|third|last|earliest|latest)\b"
    r"(?!\s+(?:available|name))(?:\s+(?:one|option|choice|time|slot|visit|appointment))?\b"
)
_ORDINALS = {"first": 0, "earliest": 0, "second": 1, "third": 2, "last": -1, "latest": -1}


def pick_index(spoken: str, count: int) -> int:
    """Position of the choice named by an ordinal, or -1."""
    text = fold_spoken(spoken)
    for match in _ORDINAL.finditer(text):
        # "march second" and "the second of march" are dates.
        before, after = text[: match.start()].split()[-2:], text[match.end() :].lstrip()
        if re.search(rf"\b(?:{_MONTHS})\b", " ".join(before)) or re.match(
            rf"(?:of )?(?:{_MONTHS})\b", after
        ):
            continue
        index = _ORDINALS[match.group("word")]
        index = count - 1 if index < 0 else index
        if index < count:
            return index
    return -1


def pick_opening(spoken: str, slots: dict[str, str], openings: tuple[Opening, ...]) -> int:
    """Index of the one opening that fits, or -1. Two that fit are not a choice."""
    if not openings:
        return -1
    index = pick_index(spoken, len(openings))
    if index >= 0:
        return index
    named: dict[str, str] = {key: slots[key] for key in ("date", "time") if key in slots}
    if named:
        fits = [i for i, item in enumerate(openings) if _fits(item, named)]
        return fits[0] if len(fits) == 1 else -1
    if len(openings) == 1 and read_answer(spoken) == "yes":
        return 0
    return -1


def _fits(opening: Opening, named: dict[str, str]) -> bool:
    day, clock = opening.start_iso[:10], opening.start_iso[11:16]
    return named.get("date", day) == day and named.get("time", clock) == clock


_DETAILS = (
    ("time", re.compile(r"\b(?:time|hour)\b")),
    ("date", re.compile(r"\b(?:date|day)\b")),
    ("doctor", re.compile(r"\bdoctor\b")),
    ("phone", re.compile(r"\b(?:phone|number|digits?)\b")),
    ("patient_name", re.compile(r"\b(?:name|spelling)\b")),
)


def named_detail(spoken: str) -> str:
    """The slot a caller says is wrong, as in "the time" or "you got my name wrong"."""
    text = fold_spoken(spoken)
    for slot, pattern in _DETAILS:
        if pattern.search(text):
            return slot
    return ""
