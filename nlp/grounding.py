"""Turn a caller's words into typed slot values.

The tagger says where a slot might be. This module owns what the value is: ten
digits, an ISO date, a 24-hour time, a roster name. A value that does not parse
is left out, so the dialogue asks again instead of storing what the ASR wrote.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from nlp.fold import fold_spoken
from nlp.phone_number import read_number, sounds_like
from nlp.phonetic import jaro_winkler, resolve_entity
from nlp.temporal import resolve
from server.config import Settings

ANY_DOCTOR = "any"

_UNITS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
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
# Same sound, wrong word. Read as digits only inside a run of digits.
_HOMOPHONES = {"to": "2", "too": "2", "tree": "3", "for": "4", "fore": "4", "ate": "8"}
_HOMOPHONES |= {"won": "1", "sierra": "0", "nan": "9"}
# The recognizer often mishears the first digit, before it has any context. These
# count only when a phone number was asked for and more digits follow.
_FIRST_DIGIT = {
    "a": "8",
    "by": "5",
    "bye": "5",
    "thy": "5",
    "my": "5",
    "fi": "5",
    "fie": "5",
    "fri": "3",
    "free": "3",
    "poor": "4",
    "sir": "0",
}
_TEENS = {
    word: str(number)
    for number, word in enumerate(
        ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split(),
        start=10,
    )
}
_TENS = {
    word: str(number)
    for number, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2
    )
}
_ZERO_LIKE = re.compile(r"(?:z|s|c)[iey]+(?:r+|v)[aeiouy]*[lrs]?|ziero|z[ei]+ro+")
_REPEATS = {"double": 2, "triple": 3}
_PHONE_FILLERS = frozenset(
    "uh um er and dash area code hyphen then space so okay it's its is my number phone".split()
)

_HOURS = {
    word: number
    for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}
_MINUTES = {
    "five": 5,
    "oh five": 5,
    "o five": 5,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "twenty five": 25,
    "thirty": 30,
    "thirty five": 35,
    "forty": 40,
    "forty five": 45,
    "fifty": 50,
    "fifty five": 55,
}
_HOUR_RE = "|".join(sorted(_HOURS, key=len, reverse=True)) + r"|1[0-2]|[1-9]"
_MINUTE_RE = "|".join(sorted(_MINUTES, key=len, reverse=True)) + r"|[0-5]\d"
_CLOCK = re.compile(
    rf"\b(?P<lead>at|around|about|for|by|to)?\s*\b(?P<hour>{_HOUR_RE})"
    rf"(?:[\s:]+(?P<minute>{_MINUTE_RE}))?"
    r"(?:\s*(?P<oclock>o'clock))?"
    r"(?:\s*(?P<half>am|pm)\b|\s+(?:in\s+the\s+)?(?P<part>morning|afternoon|evening))?\b"
)
_HOUR_24 = re.compile(r"\b(1[3-9]|2[0-3]|0?\d):([0-5]\d)\b")
_RELATIVE_CLOCK = re.compile(
    r"\b(?P<rel>half past|quarter past|quarter after|quarter to|quarter of)"
    rf"\s+(?P<hour>{_HOUR_RE})\b"
    r"(?:\s*(?P<half>am|pm)\b)?"
)

_MY_NUMBER = re.compile(r"\b(?:phone|number|digits) (?:is|was|should be)\b")
# "poor thirty in the afternoon", "free in the afternoon": an hour, misheard. Read
# only when a time was asked for, and always read back.
_HOUR_HOMOPHONES = {
    word: hour
    for hour, words in {
        "one": "when won want",
        "two": "to too",
        "three": "free freeze breeze breathe read tree",
        "four": "for fore poor pour or door",
        "eight": "ate",
        "nine": "mine man men magne nigh",
        "ten": "pen tend then can",
    }.items()
    for word in words.split()
}
# "I'm free in the afternoon" is not three o'clock, so most count only as the first
# word. These are never anything else before "thirty" or "p.m.".
_PLAIN_HOURS = r"poor|pour|fore|for|to|too"
_HOUR_HOMOPHONE = re.compile(
    rf"(^(?:(?:um|uh|at|around|about|maybe)\s+)*|\b(?=(?:{_PLAIN_HOURS})\b))"
    rf"({'|'.join(_HOUR_HOMOPHONES)})(?:\s+(?:it|is))?"
    r"(?=\s+(?:thirty|fifteen|o'clock|am|pm|in the (?:morning|afternoon)))"
)

_MARKERS = re.compile(
    r"\b(?:no wait|no|sorry|i mean|i meant|actually|rather|wait|make that|make it|scratch that)\b"
)
_MOVE = re.compile(r"\b(?:move|moved|moving|reschedule|change|switch|push|shift)\b")

_NAME_LEADS = re.compile(
    r"\b(?:my full name is|my name is|my name's|my name|the name is|name is|this is|"
    r"i am|i'm|(?:for )?my (?:son|daughter|wife|husband|partner|mother|father|mom|dad|child)|"
    r"it's for|it is for|it's|it is|under|the patient is|patient is|first name|for)\b"
)
_NAME_NOISE = frozenset("uh um er yes yeah hi hello hey so well okay ok sure please thanks".split())
_NAME_STOPS = (
    frozenset(
        (
            "and my phone number is the a an at on to with doctor appointment visit calling "
            "call want need like would i i'd i'm we it that this for of in from please book "
            "cancel move check reschedule change today tomorrow next week morning afternoon "
            "evening o'clock am pm monday tuesday wednesday thursday friday saturday sunday "
            "january february march april may june july august september october november "
            "december what when where who how do does can could you your are not no yes "
            "speak talk person human someone here sorry just looking trying wondering good "
            "fine new patient "
            # "My son needs", "I'm having", "my mother broke her": a sentence, not a name.
            "his her their our having has had have was were been being running feeling "
            "getting going coming taking needs wants says said just very really so about "
            "suddenly broke fell hurt hurts drank swallowed took fainted collapsed stopped "
            "passed lost hit cut can't won't isn't didn't doesn't don't couldn't wasn't "
            "bleeding choking breathing throwing losing late sick pregnant allergic afraid"
        ).split()
    )
    | set(_UNITS)
    | set(_TEENS)
    | set(_TENS)
)
_DOCTOR_STOPS = _NAME_STOPS - {"a", "o", "new", "oh", "in", "may", "june"} | {"available", "if"}
# Small words the recognizer hears inside a name.
_NAME_GLUE = frozenset({"in", "the", "a", "my", "at", "on", "of", "and"})
# Real given names that are also month names or common words.
_NAME_ALLOW = frozenset({"april", "may", "june", "august"})

_ANY_DOCTOR = re.compile(
    r"\b(?:any (?:doctor|one|body|of them)|anyone|anybody|whoever|first available|"
    r"no preference|doesn't matter|don't mind|don't care|either)\b"
)


@dataclass(frozen=True, slots=True)
class Grounded:
    """Typed values, plus what to ask when one was heard but not settled."""

    values: dict[str, str] = field(default_factory=dict)
    doctor_candidates: tuple[str, ...] = ()
    date_choices: tuple[str, ...] = ()
    # Fewer than ten digits, heard while asking for a number. People pause inside one.
    phone_partial: str = ""


def ground(
    spoken: str,
    *,
    tagged: dict[str, str],
    expected_slot: str,
    now: datetime,
    zone: ZoneInfo,
    roster: tuple[str, ...],
    settings: Settings,
    heard_as: Mapping[str, tuple[str, ...]] | None = None,
) -> Grounded:
    """Parse every typed slot the caller may have said in this turn."""
    text = fold_spoken(spoken)
    if not text:
        return Grounded()
    values: dict[str, str] = {}

    named = _MY_NUMBER.search(text) if expected_slot != "phone" else None
    asked = expected_slot == "phone" or named is not None
    digits, rest = split_phone(text, asked=asked)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) != 10 and expected_slot == "phone":
        guessed = read_number(text, 10)
        digits, rest = (guessed, "") if guessed else (digits, rest)
    elif named and 3 <= len(digits) != 10:
        # "No, my number is seven four five, five five five, fear or one nine eight."
        # Not whole, so it is asked for again. Its "one" is still not one o'clock.
        text = rest = _without_digit_runs(text)
    if len(digits) == 10:
        values["phone"] = digits

    # A long digit run is a phone number. Its "five five" is not five past five.
    scheduling = _target_side(rest if len(digits) >= 7 else text)
    dates = parse_dates(scheduling, now, zone)
    if len(dates) == 1:
        values["date"] = dates[0]
    if expected_slot == "time":
        scheduling = _HOUR_HOMOPHONE.sub(_hour_word, scheduling)
    # "Change it to eleven" names a time even when none was asked for.
    moved_to = _MOVE.search(text) is not None and bool(scheduling)
    clock = parse_time(
        scheduling,
        expected=expected_slot in {"date", "time"} or moved_to,
        opens=settings.clinic_open_hour,
    )
    if clock and expected_slot != "phone":
        values["time"] = clock

    doctor, candidates = parse_doctor(
        text,
        tagged=tagged.get("doctor", ""),
        expected=expected_slot == "doctor",
        roster=roster,
        settings=settings,
        heard_as=heard_as,
    )
    if doctor:
        values["doctor"] = doctor

    name = parse_name(
        text,
        tagged=tagged.get("patient_name", ""),
        expected=expected_slot == "patient_name",
        doctor=doctor,
    )
    if name:
        values["patient_name"] = name

    return Grounded(
        values=values,
        doctor_candidates=candidates,
        date_choices=dates if len(dates) > 1 else (),
        phone_partial=digits if expected_slot == "phone" and "phone" not in values else "",
    )


def split_phone(text: str, *, asked: bool = False) -> tuple[str, str]:
    """Longest run of spoken digits, and the sentence without it."""
    tokens = [tok.strip("-()") for tok in re.split(r"[\s\-]+", text) if tok.strip("-()")]
    best = ("", 0, 0)
    run = ""
    begin = index = 0
    while index < len(tokens):
        # When we asked for a number, "for seven three" starts with a four.
        opening = asked and not run and _starts_digits(tokens, index)
        piece, used = _digit_piece(tokens, index, inside=bool(run) or opening)
        if not used and opening:
            piece, used = _FIRST_DIGIT.get(tokens[index], ""), 1
            used = used if piece else 0
        if used:
            if not run:
                begin = index
            run += piece
            index += used
            if len(run) > len(best[0]):
                best = (run, begin, index)
            continue
        if tokens[index] not in _PHONE_FILLERS:
            run = ""
        index += 1
    digits, first, last = best
    return digits, " ".join([*tokens[:first], *tokens[last:]])


def _without_digit_runs(text: str) -> str:
    """The sentence without any three words in a row that are digits."""
    while True:
        _, rest = split_phone(text, asked=True)
        if len(text.split()) - len(rest.split()) < 3:
            return text
        text = rest


def _starts_digits(tokens: list[str], index: int) -> bool:
    """Do two sure digits follow this word?"""
    following = tokens[index + 1 : index + 3]
    sure = {*_UNITS, "won", "tree", "ate"}
    return len(following) == 2 and all(word in sure or word.isdigit() for word in following)


def _digit_piece(tokens: list[str], index: int, *, inside: bool) -> tuple[str, int]:
    token = tokens[index]
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    if token.isdigit():
        return token, 1
    if token in _REPEATS and following:
        unit = _unit(following, inside=True)
        return (unit * _REPEATS[token], 2) if unit else ("", 0)
    if token in _TENS:
        unit = _UNITS.get(following, "")
        if unit and unit != "0":
            return _TENS[token] + unit, 2
        return _TENS[token] + "0", 1
    if token in _TEENS:
        return _TEENS[token], 1
    unit = _unit(token, inside=inside)
    if not unit:
        return "", 0
    if following == "hundred":
        rest, used = "", 0
        after = index + 2
        if after < len(tokens) and tokens[after] == "and":
            after += 1
        if after < len(tokens) and (tokens[after] in _TENS or tokens[after] in _TEENS):
            rest, used = _digit_piece(tokens, after, inside=True)
        return unit + (rest or "00"), after - index + used if rest else 2
    return unit, 1


def _unit(token: str, *, inside: bool) -> str:
    if token in _UNITS:
        return _UNITS[token]
    if not inside:
        return ""
    if token in _HOMOPHONES:
        return _HOMOPHONES[token]
    return _misheard_digit(token)


def _misheard_digit(token: str) -> str:
    """ "siro", "cyru", "thra": this ASR model's versions of a digit inside a number."""
    if len(token) < 4 or token in _PHONE_FILLERS or token in _NAME_STOPS:
        return ""
    if token == "several":
        # Written for "zero" too. The caller is asked again.
        return ""
    if _ZERO_LIKE.fullmatch(token):
        return "0"
    score, digit = max((jaro_winkler(token, word), value) for word, value in _UNITS.items())
    # "theo" is spelled like "three" and is a "zero".
    return (sounds_like(token) or digit) if score >= 0.82 else ""


def parse_dates(text: str, now: datetime, zone: ZoneInfo) -> tuple[str, ...]:
    """ISO dates in the last part of the sentence that has one."""
    if not text:
        return ()
    for segment in _segments(text):
        found = resolve(segment, now, zone)
        if found.instants:
            return tuple(instant[:10] for instant in found.instants)
    return ()


def parse_time(text: str, *, expected: bool, opens: int = 9) -> str:
    """``HH:MM``. An hour with no a.m. or p.m. lands inside clinic hours."""
    for segment in _segments(text):
        value = _clock_in(segment, expected=expected, opens=opens)
        if value:
            return value
    return ""


def _clock_in(text: str, *, expected: bool, opens: int) -> str:
    if re.search(r"\bnoon\b|\bmidday\b", text) and not re.search(r"\bafter ?noon\b", text):
        return "12:00"
    written = _HOUR_24.search(text)
    if written is not None and int(written.group(1)) >= 13:
        return f"{int(written.group(1)):02d}:{written.group(2)}"
    relative = _RELATIVE_CLOCK.search(text)
    if relative is not None:
        hour = _hour_number(relative.group("hour"))
        kind = relative.group("rel")
        if kind in {"quarter to", "quarter of"}:
            hour, minute = (hour - 1) or 12, 45
        else:
            minute = 30 if kind == "half past" else 15
        return _to_24h(hour, minute, relative.group("half") or "", opens)
    best = ""
    best_strength = 0
    for match in _CLOCK.finditer(text):
        half = match.group("half") or _half_of(match.group("part"))
        strength = (
            3 * bool(half or match.group("oclock"))
            + 2 * bool(match.group("minute"))
            + bool(match.group("lead") in {"at", "around", "about", "by", "for"})
        )
        # A lone number is a time only after "at", or when we just asked for one.
        if strength == 0 and not expected:
            continue
        if _is_date_number(text, match):
            continue
        minute_raw = match.group("minute") or ""
        minute = int(minute_raw) if minute_raw.isdigit() else _MINUTES.get(minute_raw, 0)
        if minute % 5:
            continue
        if strength >= best_strength:
            best = _to_24h(_hour_number(match.group("hour")), minute, half, opens)
            best_strength = strength
    return best


def _hour_word(match: re.Match[str]) -> str:
    return match.group(1) + _HOUR_HOMOPHONES[match.group(2)]


def _is_date_number(text: str, match: re.Match[str]) -> bool:
    before = text[: match.start("hour")].rstrip()
    after = text[match.end() :].lstrip()
    if re.search(
        r"(january|february|march|april|may|june|july|august|september|october|november|december)"
        r"(\s+the)?$",
        before,
    ):
        return True
    return (
        re.match(r"(?:st|nd|rd|th)\b|(?:days?|weeks?|months?|people|visits?)\b", after) is not None
    )


def _hour_number(raw: str) -> int:
    return int(raw) if raw.isdigit() else _HOURS[raw]


def _half_of(part: str | None) -> str:
    if part == "morning":
        return "am"
    return "pm" if part in {"afternoon", "evening"} else ""


def _to_24h(hour: int, minute: int, half: str, opens: int) -> str:
    if half == "am":
        hour = hour % 12
    elif half == "pm":
        hour = hour % 12 + 12
    elif hour < min(opens, 8):
        hour += 12
    return f"{hour:02d}:{minute:02d}"


def parse_doctor(
    text: str,
    *,
    tagged: str,
    expected: bool,
    roster: tuple[str, ...],
    settings: Settings,
    heard_as: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Roster id, or the near misses worth offering back to the caller."""
    heard: list[str] = []
    for match in re.finditer(r"\bdoctor\s+((?:[a-z']+\s*){1,3})", text):
        heard.extend(_name_windows(match.group(1).split()))
    if not heard and tagged:
        heard.append(fold_spoken(tagged))
    if not heard and expected:
        if _ANY_DOCTOR.search(text):
            return ANY_DOCTOR, ()
        words = [word for word in text.split() if word not in _NAME_NOISE]
        for start in range(len(words)):
            heard.extend(_name_windows(words[start : start + 3]))
    if not heard:
        return (
            (ANY_DOCTOR, ()) if re.search(r"\bany doctor\b|\bfirst available\b", text) else ("", ())
        )
    results = [resolve_entity(item, list(roster), settings, heard_as) for item in heard]
    best = max(results, key=lambda item: (item.entity_id is not None, item.top_score))
    if best.entity_id is not None:
        return best.entity_id, ()
    if best.top_score >= settings.phonetic_offer_score:
        return "", best.candidates[:2]
    return "", ()


def _name_windows(words: list[str]) -> list[str]:
    """``o conquo please`` -> each prefix, spaced and joined."""
    kept: list[str] = []
    for word in words:
        if word in _DOCTOR_STOPS:
            break
        kept.append(word)
    windows: list[str] = []
    for size in range(1, min(3, len(kept)) + 1):
        spaced = " ".join(kept[:size])
        windows.append(spaced)
        if size > 1:
            windows.append("".join(kept[:size]))
    return windows


def parse_name(text: str, *, tagged: str, expected: bool, doctor: str) -> str:
    """A person's name in title case, or nothing."""
    for segment in _segments(text) if expected else (text,):
        for match in _NAME_LEADS.finditer(segment):
            found = _leading_name(
                segment[match.end() :], strict=match.group(0) not in _STRONG_LEADS
            )
            if found:
                return found
    if expected:
        for segment in _segments(text):
            found = _leading_name(_NAME_LEADS.sub(" ", segment), strict=False)
            if found:
                return found
    folded = fold_spoken(tagged)
    if folded and folded not in doctor.lower():
        words = folded.split()
        if 2 <= len(words) <= 4 and not any(word in _NAME_STOPS for word in words):
            return _title(words)
    return ""


# "for" and "it's" introduce many things; after them only a two-word name counts.
_STRONG_LEADS = frozenset(
    {"my full name is", "my name is", "my name's", "the name is", "name is", "first name"}
)


def _leading_name(text: str, *, strict: bool) -> str:
    text = re.sub(r"\b(?:and )?(?:my )?(?:last|first|sur) ?name(?: is)?\b", " ", text)
    words: list[str] = []
    spoken = _join_spelled(text.split())
    glue = 0
    for at, word in enumerate(spoken):
        if word in _NAME_NOISE and not words:
            continue
        if glue:
            glue -= 1
            continue
        glue = _glue_length(spoken[at:]) if len(words) == 1 else 0
        if glue:
            glue -= 1
            continue
        if word in _NAME_STOPS and not (word in _NAME_ALLOW and not words):
            break
        if re.fullmatch(r"[a-z][a-z'\-]*", word) is None:
            break
        words.append(word)
        if len(words) == 4:
            break
    while words and words[-1] in _NAME_NOISE:
        words.pop()
    if not words or (strict and len(words) < 2):
        return ""
    return _title(words)


def _glue_length(rest: list[str]) -> int:
    """ "Fatima Hassan" came back as "fed in the hassan". Count the words to skip."""
    for size in (1, 2):
        after = rest[size] if len(rest) > size else ""
        if all(word in _NAME_GLUE for word in rest[:size]) and after and after not in _NAME_STOPS:
            return size
    return 0


def _join_spelled(words: list[str]) -> list[str]:
    """``l o v e l a c e`` -> ``lovelace``."""
    out: list[str] = []
    letters = ""
    for word in [*words, ""]:
        if len(word) == 1 and word.isalpha():
            letters += word
            continue
        if letters:
            out.extend([letters] if len(letters) >= 3 else list(letters))
            letters = ""
        if word:
            out.append(word)
    return out


def _title(words: list[str]) -> str:
    return " ".join("-".join(part.capitalize() for part in word.split("-")) for word in words)


def _segments(text: str) -> tuple[str, ...]:
    """Latest correction first: ``tuesday no wednesday`` -> wednesday, tuesday."""
    parts = [part.strip() for part in _MARKERS.split(text) if part.strip()]
    return tuple(reversed(parts)) if parts else (text,)


def _target_side(text: str) -> str:
    """In "move my Tuesday visit to Friday" only the part after "to" is new."""
    move = _MOVE.search(text)
    if move is None:
        return text
    rest = text[move.end() :]
    parts = re.split(r"\bto\b", rest)
    # Without a "to", any day named is the visit's old one.
    return parts[-1].strip() if len(parts) > 1 else ""
