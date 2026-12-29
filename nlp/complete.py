"""Has the caller finished answering? Judged from the question that was asked.

A pause after "my number is" means more is coming. A pause after the tenth digit
does not. Knowing which question is open says more than the words alone.
"""

from __future__ import annotations

import re
from functools import lru_cache

from nlp.fold import fold_spoken
from nlp.grounding import split_phone
from nlp.intent_rules import rule_intent
from nlp.phone_number import read_number
from nlp.urgent import urgency
from nlp.yes_no import read_answer

# Ends like this and the sentence is not over, however long the pause.
_DANGLING = re.compile(
    r"\b(?:a|an|the|my|and|or|but|to|for|with|at|on|in|of|is|it's|i|i'd|i'm|want|like|need|"
    r"(?<!a )doctor|um|uh|er|so|because|if|name is|number is|between|from|about|around)$"
)
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_DATE = re.compile(
    rf"\b(?:{_WEEKDAY}|today|tomorrow|(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december) \S+)$"
)
_TIME = re.compile(r"\b(?:am|pm|o'clock|noon|morning|afternoon|thirty|fifteen|forty five)$")
# "No, that's all. Thank you."
_FAREWELL = re.compile(
    r"\b(?:that's all|that is all|that'll be all|that's everything|nothing else|goodbye|bye)"
    r"(?: (?:thank you|thanks|for now|bye|goodbye))*$"
)
_POLITE_END = re.compile(r"\b(?:please|thank you|thanks)$")
# "My number is", "you can reach me at": what comes before the digits.
_BEFORE_NUMBER = re.compile(r"^.*\b(?:is|it's|at|on)\b")

SURE = 1.0
CLEAR = 0.9
LIKELY = 0.6
UNKNOWN = 0.3
NOT_YET = 0.0


@lru_cache(maxsize=256)
def answer_complete(text: str, expected_slot: str, *, digits: int = 10) -> float:
    """From 1.0, nothing can follow, to 0.0, stopped in the middle of a sentence.

    0.9 is enough said, 0.6 reads as an answer, and 0.3 is anything else.
    ``digits`` is how many were asked for: three for an area code. The same text is
    judged on every frame of a pause, so the last few answers are kept.
    """
    folded = fold_spoken(text)
    if not folded:
        return NOT_YET
    if urgency(folded):
        return CLEAR  # "I can't breathe" does not wait for the rest.
    if _DANGLING.search(folded):
        return NOT_YET
    if expected_slot == "phone":
        heard, _ = split_phone(folded, asked=True)
        if read_answer(folded) and len(folded.split()) <= 3:
            return SURE  # "Was that 6 6 3?"
        if len(heard) in {digits, 10} or read_number(folded, digits):
            return SURE
        return LIKELY if _number_ended(folded, len(heard), digits) else NOT_YET
    if expected_slot == "confirm":
        # A bare "yes" or "no" is an answer. "No" with more words may go on.
        words = len(folded.split())
        return SURE if read_answer(folded) and words <= 3 else UNKNOWN
    if expected_slot in {"date", "time"}:
        # "Tuesday" may be followed by "at ten", so it waits a little longer.
        return LIKELY if _TIME.search(folded) or _DATE.search(folded) else UNKNOWN
    if expected_slot in {"doctor", "patient_name"}:
        return LIKELY if len(folded.split()) >= 2 else UNKNOWN
    if _FAREWELL.search(folded):
        return CLEAR
    if read_answer(folded) and len(folded.split()) <= 3:
        return LIKELY
    asks = rule_intent(folded)
    if asks == "book" and not _TIME.search(folded):
        return UNKNOWN  # Often followed by a doctor or a day, so there is no hurry.
    if asks or _TIME.search(folded) or _POLITE_END.search(folded):
        return LIKELY  # A whole request. A detail may still follow after a breath.
    return UNKNOWN


def _number_ended(text: str, heard: int, wanted: int) -> bool:
    """As many words as digits asked for, give or take one, or no number at all.

    A misheard digit still takes one word, so nine or ten words were the whole
    number even when only seven of them can be read. Waiting longer brings nothing.
    """
    if heard == 0:
        return bool(rule_intent(text)) or len(text.split()) >= 4
    return heard >= wanted - 1 or len(_BEFORE_NUMBER.sub("", text).split()) >= wanted - 1
