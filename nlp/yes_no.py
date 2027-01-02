"""Read an answer to a yes-or-no question. Unclear means unclear, never yes."""

from __future__ import annotations

import re
from typing import Literal

from nlp.fold import fold_spoken

Answer = Literal["yes", "no", ""]

_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|yah|ya|sure|correct|absolutely|definitely|perfect|please do|"
    r"go ahead|sounds good|sounds great|that works|works for me|that's right|that is right|"
    r"that's it|that's fine|that's good|exactly|uh-huh|uh huh|mm-hmm|mhm|okay|ok|right|"
    r"book it|do it|confirm|confirmed)\b"
)
_NO = re.compile(
    r"\b(?:no|nope|nah|not|don't|do not|didn't|wrong|incorrect|isn't|never mind|nevermind|"
    r"change|instead|wait|stop)\b"
)
# "Yes, please" and "No, that's all", the way the recognizer writes them.
_YES_PLEASE = re.compile(r"^(?:is|his|east|as|this|just) please$")
# A short "yes" from a real voice. "Now" for "no" stays unread: after "are you having an
# emergency right now?" it could as well be a yes.
_YES_ALONE = re.compile(r"^yet$")
_NO_FIRST = re.compile(r"^know\b")
_NO_PROBLEM = re.compile(r"\bno (?:problem|worries)\b")
_DONE = re.compile(
    r"\b(?:goodbye|good bye|bye|that's all|that is all|that's everything|nothing else|"
    r"thank you|thanks|i'm good|all set|all good|that'll be all|i'm done)\b"
)
_BYE = re.compile(r"\b(?:goodbye|good bye|bye|bye bye|hang up)\b")
# "Four six bye five" is a phone number. Taken for a farewell, it ended the call.
_DIGIT = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_FIVE_AS_BYE = re.compile(rf"\b{_DIGIT} (?:good )?bye\b|\b(?:good )?bye {_DIGIT}\b")
_ABANDON = re.compile(
    r"\b(?:never mind|nevermind|forget it|forget about it|start over|don't bother|"
    r"leave it|cancel that|stop that)\b"
)


def read_answer(spoken: str) -> Answer:
    """``yes`` needs a yes word and nothing that takes it back."""
    text = _NO_PROBLEM.sub("yes", _NO_FIRST.sub("no", fold_spoken(spoken)))
    if _YES_PLEASE.search(text) or _YES_ALONE.search(text):
        return "yes"
    if _NO.search(text):
        return "no"
    return "yes" if _YES.search(text) else ""


def is_done(spoken: str) -> bool:
    """An answer to "anything else?" that ends the call. Not used while a request is open."""
    return _DONE.search(fold_spoken(spoken)) is not None


def is_goodbye(spoken: str) -> bool:
    """Ends the call at any point. "I'm good" does so only when nothing is under way."""
    return _BYE.search(_FIVE_AS_BYE.sub(" ", fold_spoken(spoken))) is not None


def is_abandon(spoken: str) -> bool:
    return _ABANDON.search(fold_spoken(spoken)) is not None


_REPEAT = re.compile(
    r"\b(?:repeat that|say that again|say it again|come again|one more time|pardon|"
    r"what did you say|what was that|(?:can|could) you repeat|didn't (?:hear|catch) (?:you|that))\b"
    r"|^(?:what|huh|sorry|excuse me|again|repeat)$"
)


def is_repeat(spoken: str) -> bool:
    return _REPEAT.search(fold_spoken(spoken)) is not None
