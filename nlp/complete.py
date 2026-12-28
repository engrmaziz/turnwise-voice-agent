"""Has the caller finished answering? Judged from the question that was asked.

A pause after "my number is" means more is coming. A pause after the tenth digit
does not. Knowing which question is open says more than the words alone.
"""

from __future__ import annotations

import re

from nlp.fold import fold_spoken
from nlp.grounding import split_phone
from nlp.phone_number import read_number
from nlp.yes_no import read_answer

# Ends like this and the sentence is not over, however long the pause.
_DANGLING = re.compile(
    r"\b(?:a|an|the|my|and|or|but|to|for|with|at|on|in|of|is|it's|i|i'd|i'm|want|like|need|"
    r"doctor|um|uh|er|so|because|if|name is|number is|between|from|about|around)$"
)
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_DATE = re.compile(
    rf"\b(?:{_WEEKDAY}|today|tomorrow|(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december) \S+)$"
)
_TIME = re.compile(r"\b(?:am|pm|o'clock|noon|morning|afternoon|thirty|fifteen|forty five)$")

SURE = 1.0
LIKELY = 0.6
UNKNOWN = 0.3
NOT_YET = 0.0


def answer_complete(text: str, expected_slot: str, *, digits: int = 10) -> float:
    """1.0 when nothing can follow, 0.6 when it reads as an answer, 0.0 mid-sentence.

    ``digits`` is how many were asked for: three for an area code.
    """
    folded = fold_spoken(text)
    if not folded or _DANGLING.search(folded):
        return NOT_YET
    if expected_slot == "phone":
        heard, _ = split_phone(folded, asked=True)
        if read_answer(folded) and len(folded.split()) <= 3:
            return SURE  # "Was that 6 6 3?"
        whole = len(heard) in {digits, 10} or read_number(folded, digits)
        return SURE if whole else NOT_YET
    if expected_slot == "confirm":
        # A bare "yes" or "no" is an answer. "No" with more words may go on.
        words = len(folded.split())
        return SURE if read_answer(folded) and words <= 3 else UNKNOWN
    if expected_slot in {"date", "time"}:
        # "Tuesday" may be followed by "at ten", so it waits a little longer.
        return LIKELY if _TIME.search(folded) or _DATE.search(folded) else UNKNOWN
    if expected_slot in {"doctor", "patient_name"}:
        return LIKELY if len(folded.split()) >= 2 else UNKNOWN
    return UNKNOWN
