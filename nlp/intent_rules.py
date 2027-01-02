"""High-precision request phrases. They run before the small model and need no weights."""

from __future__ import annotations

import re

from nlp.fold import fold_spoken

_VISIT = r"(?:appointments?|visits?|booking|slot|checkup|check up)"
_MY = r"(?:my|the|an|that|this|our)"

# First match wins. "cancel" outranks "book" so "cancel the visit I booked" cancels.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "speak_to_human",
        re.compile(
            r"\b(?:speak|talk|talked|get|connect|transfer|put)\b.{0,20}"
            r"\b(?:person|human|some ?one|somebody|receptionist|operator|representative|agent|"
            r"front desk|staff|nurse|manager)\b"
            r"|\b(?:real|actual|live) (?:person|human)\b|\bto a person\b"
            r"|^(?:operator|front desk|receptionist)$"
        ),
    ),
    (
        "cancel",
        re.compile(
            # How the ASR model writes "cancel".
            rf"\b(?:cancel|cancil|cancelled|canceled|canceling|cancelling)\b"
            # The same word over a phone line, which has no "s" sound.
            rf"|\b(?:can|can't|cant|care|camp) for my {_VISIT}\b"
            r"|\b(?:counsel|council|hansel|handsel|castle|pencil|candle|cansl|cantle)\b "
            rf"{_MY} {_VISIT}"
            r"|\bcall off\b|\bcan't make (?:it|my)\b|\bwon't be able to (?:make|come)\b"
        ),
    ),
    (
        "reschedule",
        re.compile(
            rf"\b(?:\w{{0,3}}s(?:ch?|k)edule|(?:risked|resched|escade) (?:you|all)) my {_VISIT}\b"
            r"|\breschedul\w*\b|\bpostpone\b|\bpush back\b"
            rf"|\b(?:move|change|switch|shift)\b.{{0,24}}\b(?:{_VISIT}|time|day|it)\b"
            r"|\b(?:different|another|new|later|earlier) (?:time|day|date)\b.{0,12}\bfor my\b"
        ),
    ),
    (
        "check_appointment",
        re.compile(
            r"\b(?:when|what time|what day)\b.{0,12}\b(?:is|are|was)\b"
            rf".{{0,8}}\bmy\b.{{0,12}}{_VISIT}"
            # "What time is my appointment", without its first sounds.
            rf"|\b(?:time (?:is|of)|what is|what's|where is|where's) my {_VISIT}\b"
            rf"|^(?:is|was) my {_VISIT}$"
            # "When is my appointment" over a phone line.
            rf"|^one of my {_VISIT}$"
            rf"|\b(?:do|did) i have\b.{{0,16}}{_VISIT}"
            rf"|\b(?:check|look up|find|verify)\b.{{0,14}}\b(?:my|on)\b.{{0,14}}{_VISIT}"
            rf"|\bconfirm {_MY} {_VISIT}\b"
        ),
    ),
    (
        "book",
        re.compile(
            rf"\b(?:book|schedule|make|set up|arrange)\b.{{0,24}}\b{_VISIT}\b"
            # "I need to escape on my appointment" is about a visit that exists. A verb
            # that was not understood must not turn into a new booking.
            rf"|\b(?:get|need|want|like)\b(?!.{{0,24}}\bmy {_VISIT}\b).{{0,24}}\b{_VISIT}\b"
            rf"|\b(?:sched|sked|scared) you a {_VISIT}\b"
            r"|\b(?:book|see|schedule)\b.{0,16}\bdoctor\b|\bbook me\b"
            r"|\bto (?:come in|be seen|see (?:a|the) doctor)\b"
            r"|^(?:book|booking|schedule|appointment)$"
        ),
    ),
    (
        "faq",
        re.compile(
            r"\b(?:your|clinic|office|opening) hours\b|\bhours (?:are|do) you\b"
            r"|\b(?:are|when are) you (?:open|closed)\b|\bwhat time do you (?:open|close)\b"
            r"|\b(?:where are you|whe?re you located|your address|the address|directions|parking)\b"
            r"|\b(?:where is|where's) (?:the|your) (?:clinic|office)\b"
            r"|\b(?:insurance|medicare|medicaid|referral|walk[- ]ins?|copay|how much)\b"
        ),
    ),
)


# "Reschedule my appointment" often loses its first sound.
_SCHEDULE_MY = re.compile(rf"\bschedule my {_VISIT}\b")


def may_be_new(spoken: str) -> bool:
    """A move, unless this caller turns out to have no visit to move.

    Taken for a new booking, a misheard "reschedule" left the caller with two visits.
    """
    return _SCHEDULE_MY.search(fold_spoken(spoken)) is not None


def rule_intent(spoken: str) -> str:
    """Closed-set intent, or an empty string when no phrase is certain."""
    text = fold_spoken(spoken)
    for intent, pattern in _RULES:
        if pattern.search(text):
            return intent
    return ""
