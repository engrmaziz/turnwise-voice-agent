"""State-dependent hotword lists. Doctor strings come only from the roster file."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

_WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_DIGIT_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)

_REQUESTS = (
    "book an appointment",
    "cancel my appointment",
    "reschedule my appointment",
    "move my appointment",
    "check my appointment",
    "speak to a person",
    "opening hours",
)


_HOURS = (
    "nine",
    "ten",
    "eleven",
    "twelve",
    "one o'clock",
    "two o'clock",
    "three o'clock",
    "four o'clock",
    "four thirty",
)


def load_roster(path: Path) -> tuple[str, ...]:
    """Read invented doctor names. Empty lines are ignored."""
    if not path.is_file():
        raise FileNotFoundError(str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    names = tuple(line.strip() for line in lines if line.strip())
    if not names:
        raise ValueError(f"doctor roster is empty: {path}")
    return names


def hotwords_for(
    vocab_id: str,
    *,
    clinic_name: str,
    doctors: Sequence[str],
    always: Sequence[str] = (),
) -> list[str]:
    """Build the biasing list for the expected-slot id.

    ``phone`` must not include the roster: a digit string pulled toward a name
    is worse than no bias. ``always`` is for phrases that matter in every state,
    such as urgent symptoms. Unknown ids fall back to the greeting list.
    """
    if vocab_id == "doctor":
        words = list(doctors)
    elif vocab_id == "date":
        words = [*_WEEKDAYS, *_MONTHS, "tomorrow", "next week"]
    elif vocab_id == "time":
        words = [*_HOURS, "thirty", "fifteen", "in the morning", "in the afternoon", "noon"]
    elif vocab_id == "phone":
        words = list(_DIGIT_WORDS)
    elif vocab_id == "confirm":
        words = ["yes", "no", "yes please", "that's right", "that's wrong"]
    elif vocab_id == "patient_name":
        words = ["my name is"]
    else:
        words = [clinic_name, *_REQUESTS, *doctors]
    return list(dict.fromkeys([*words, *always]))
