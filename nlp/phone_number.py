"""Read a number the caller was asked for, through the recognizer's mistakes.

In a noisy room "four six three" comes back as "or six three", and "zero" as
"hero" or "you are". Any one word is a guess, but the count is known: ten digits,
or three, or four. So every word gets its possible digits with a cost, and the
cheapest reading of the right length wins. If two readings are close, neither
does, and the caller is asked again. A number is always read back before use.
"""

from __future__ import annotations

import re

from nlp.fold import fold_spoken
from nlp.phonetic import jaro_winkler

_DIGITS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_PAIRS = {
    f"{tens}{f' {word}' if word else ''}": f"{digit}{_DIGITS.get(word, '0')}"
    for tens, digit in {
        "twenty": 2,
        "thirty": 3,
        "forty": 4,
        "fifty": 5,
        "sixty": 6,
        "seventy": 7,
        "eighty": 8,
        "ninety": 9,
    }.items()
    for word in ("", *(item for item in _DIGITS if item not in {"zero", "oh"}))
}

# What this recognizer writes for each digit when it is unsure. The first words came from
# synthetic voices, the later ones from recordings of people; see evals/spoken/recorded.py.
_SOUNDS_LIKE = {
    "0": "hero year years era earl ear here sera cyra cyril cyrus shiro sirrah sierra throw sous "
    "yo sea sear seer o you're theo thir dire dear dearer giro fero tyra tierra turrey "
    "zo several",
    "1": "won want once juan",
    "2": "to too tooth do through tool tov",
    "3": "tree free sweep pre pray fra",
    "4": "for fore poor or full door floor",
    "5": "by bye buy my thy fie fi fife find why fire life faith ply pipe tie",
    "6": "sixth sick sicks seek sex take takes thick tick",
    "7": "seventh several",
    "8": "eighth ate a at it beat late h",
    "9": "nan ninth nigh mine mines known nay",
}
_GUESSES: dict[str, list[str]] = {}
for _digit, _words in _SOUNDS_LIKE.items():
    for _word in _words.split():
        _GUESSES.setdefault(_word, []).append(_digit)

# Two words that are one "zero", and the "s" of "one zero" heard as "one's era".
_ZERO_PHRASE = re.compile(
    r"\b(?:s )?(?:you are|here are|there are|sea or|sea o|see o|c o|sir o|year of|year or|year o|"
    r"zer or|zer o)\b"
)
# "siro", "cyra", "serow", "shira", "succero": zero, most of the time.
_ZERO_LIKE = re.compile(r"\w*(?:z|s|c|sh)[iey]+(?:r+|v)(?:[aeiouy]\w?|[aeiouy]{2})?")
# "zido", "deero", "piero", "vedo", "tyro", "cyron": the same from real voices.
_ZERO_LIKE_TOO = re.compile(r"(?:z|s|c|d|t|p|v)[aeiy]+[rdn]+[ou]n?")
# An "I" straight after a digit is a "five" that lost both ends. Elsewhere it is just "I".
_FIVE_AS_I = re.compile(rf"\b({'|'.join(_DIGITS)}) i\b")
_TRAILING_S = re.compile(rf"\b({'|'.join(_DIGITS)})(?:'s|es|s)\b")

_SKIP = frozenset(
    "uh um er and dash area code hyphen then space so okay it's its is my number phone the yes "
    "sure s that's".split()
)
_GUESS = 0.4
_FUZZY = 0.6
_REPEAT = 1.5
_DROP_WEAK = 0.5
_DROP = 1.5
# How much guessing a number may hold, for each digit in it.
_BUDGET = 0.32
# The next different reading must cost this much more, or it is a coin toss.
_MARGIN = 0.35

Reading = tuple[float, str]


def sounds_like(word: str) -> str:
    """The digit this recognizer means by a word, or nothing when it could be two."""
    digits = _GUESSES.get(word, [])
    return digits[0] if len(digits) == 1 else ""


def has_number(text: str) -> bool:
    """Four digits or more, whatever was asked: "no, my number is two five eight, five"."""
    words = fold_spoken(text).split()
    return sum(word in _DIGITS or word.isdigit() for word in words) >= 4


def read_number(text: str, wanted: int) -> str:
    """Exactly ``wanted`` digits, or an empty string when no reading stands out."""
    words = _TRAILING_S.sub(r"\1 s", fold_spoken(text).replace("-", " "))
    tokens = _ZERO_PHRASE.sub("hero", _FIVE_AS_I.sub(r"\1 fie", words)).split()
    # Cheapest cost for each digit string so far. Few strings survive the length cap.
    budget = _BUDGET * wanted
    paths: dict[int, dict[str, float]] = {0: {"": 0.0}}
    for index in range(len(tokens)):
        for so_far, cost in paths.get(index, {}).items():
            for extra, digits, used in _readings(tokens, index):
                joined, total = so_far + digits, cost + extra
                if len(joined) > wanted or total > budget + _MARGIN:
                    continue
                ends = paths.setdefault(index + used, {})
                if total < ends.get(joined, total + 1):
                    ends[joined] = total
    whole = sorted(
        (cost, digits)
        for digits, cost in paths.get(len(tokens), {}).items()
        if len(digits) == wanted
    )
    if not any(token.isdigit() or token in _DIGITS or token in _PAIRS for token in tokens):
        return ""
    if not whole or whole[0][0] > budget:
        return ""
    if len(whole) > 1 and whole[1][0] - whole[0][0] < _MARGIN:
        return ""
    return whole[0][1]


def _readings(tokens: list[str], index: int) -> list[tuple[float, str, int]]:
    """Cost, digits, and words used, for every way to read what starts here."""
    word = tokens[index]
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    if word.isdigit():
        return [(0.0, word, 1)]
    if word in _SKIP:
        return [(0.0, "", 1)]
    if word in {"double", "triple"} and following in _DIGITS:
        return [(0.0, _DIGITS[following] * (2 if word == "double" else 3), 2)]
    if word in _DIGITS:
        # A streaming recognizer merges repeats, so "five" may have been two.
        return [(0.0, _DIGITS[word], 1), (_REPEAT, _DIGITS[word] * 2, 1)]
    options: list[tuple[float, str, int]] = []
    if f"{word} {following}" in _PAIRS:
        options.append((0.0, _PAIRS[f"{word} {following}"], 2))
    if word in _PAIRS:
        options.append((0.0, _PAIRS[word], 1))
    if options:
        return options
    zero = _ZERO_LIKE.fullmatch(word) or _ZERO_LIKE_TOO.fullmatch(word)
    guesses = ["0"] if zero else _GUESSES.get(word, [])
    options = [(_GUESS, digit, 1) for digit in guesses]
    if not guesses:
        near, digit = max((jaro_winkler(word, name), value) for name, value in _DIGITS.items())
        if near >= 0.8:
            options.append((_FUZZY, digit, 1))
    options.append((_DROP_WEAK if len(word) <= 3 else _DROP, "", 1))
    return options
