"""One lowercase spelling for what a recognizer can write several ways."""

from __future__ import annotations

import re

_REWRITES = (
    (r"[,.?!;]+(?=\s|$)", " "),
    (r"\b([ap])\s*\.?\s*m\b\.?", r"\1m"),
    (r"\bto\s+(day|night|morrow)\b", r"to\1"),
    (r"\bo\s*['\u2019]?\s*clock\b", "o'clock"),
    (r"\bre\s+schedule\b", "reschedule"),
    (r"\bweek\s+end\b", "weekend"),
    # The last sound of "fifth" and "twelfth" is quiet and often lost.
    (r"\btwel(?:f|ft|ve th|v)\b", "twelfth"),
    (
        r"\b(january|february|march|april|may|june|july|august|september|october|november|"
        r"december|the|twenty) (?:fif|fi|fift)\b",
        r"\1 fifth",
    ),
    (r"\bdr\b\.?", "doctor"),
    (r"\bcan\s?not\b", "can't"),
    (r"\u2019", "'"),
    (r"\s+", " "),
)


def fold_spoken(text: str) -> str:
    """Lowercase and join the splits this ASR model makes, such as ``TO MORROW``."""
    out = text.lower()
    for pattern, replacement in _REWRITES:
        out = re.sub(pattern, replacement, out)
    return out.strip()
