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
            r"\b(?:speak|talk|get|connect|transfer|put)\b.{0,20}"
            r"\b(?:person|human|someone|somebody|receptionist|operator|representative|agent|"
            r"front desk|staff|nurse|manager)\b"
            r"|\b(?:real|actual|live) (?:person|human)\b|^(?:operator|front desk|receptionist)$"
        ),
    ),
    (
        "cancel",
        re.compile(
            # "counsel", "hansel", and "pencil" are how the ASR model writes "cancel".
            rf"\b(?:cancel|cancil|cancelled|canceled|canceling|cancelling)\b"
            rf"|\b(?:counsel|council|hansel|handsel|castle|pencil)\b {_MY} {_VISIT}"
            r"|\bcall off\b|\bcan't make (?:it|my)\b|\bwon't be able to (?:make|come)\b"
        ),
    ),
    (
        "reschedule",
        re.compile(
            r"\breschedul\w*\b|\bpostpone\b|\bpush back\b"
            rf"|\b(?:move|change|switch|shift)\b.{{0,24}}\b(?:{_VISIT}|time|day|it)\b"
            r"|\b(?:different|another|new|later|earlier) (?:time|day|date)\b.{0,12}\bfor my\b"
        ),
    ),
    (
        "check_appointment",
        re.compile(
            r"\b(?:when|what time|what day)\b.{0,12}\b(?:is|are|was)\b"
            rf".{{0,8}}\bmy\b.{{0,12}}{_VISIT}"
            rf"|\b(?:do|did) i have\b.{{0,16}}{_VISIT}"
            rf"|\b(?:check|look up|find|verify)\b.{{0,14}}\b(?:my|on)\b.{{0,14}}{_VISIT}"
            rf"|\bconfirm {_MY} {_VISIT}\b"
        ),
    ),
    (
        "book",
        re.compile(
            r"\b(?:book|schedule|make|set up|get|need|want|arrange|like)\b.{0,24}"
            rf"\b{_VISIT}\b"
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
            r"|\b(?:where are you|your address|the address|directions|parking)\b"
            r"|\b(?:where is|where's) (?:the|your) (?:clinic|office)\b"
            r"|\b(?:insurance|medicare|medicaid|referral|walk[- ]ins?|copay|how much)\b"
        ),
    ),
)


def rule_intent(spoken: str) -> str:
    """Closed-set intent, or an empty string when no phrase is certain."""
    text = fold_spoken(spoken)
    for intent, pattern in _RULES:
        if pattern.search(text):
            return intent
    return ""
