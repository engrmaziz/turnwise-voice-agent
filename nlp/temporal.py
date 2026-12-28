"""Deterministic relative-date resolution against the session clock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from nlp.fold import fold_spoken

_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "twenty-first": 21,
    "twenty first": 21,
    "twenty-second": 22,
    "twenty second": 22,
    "twenty-third": 23,
    "twenty third": 23,
    "twenty-fourth": 24,
    "twenty fourth": 24,
    "twenty-fifth": 25,
    "twenty fifth": 25,
    "twenty-sixth": 26,
    "twenty sixth": 26,
    "twenty-seventh": 27,
    "twenty seventh": 27,
    "twenty-eighth": 28,
    "twenty eighth": 28,
    "twenty-ninth": 29,
    "twenty ninth": 29,
    "thirtieth": 30,
    "thirty-first": 31,
    "thirty first": 31,
}

# "march ten" is as common as "march tenth" in ASR output.
_CARDINAL_DAYS = {
    word: number
    for number, word in enumerate(
        (
            "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen twenty"
        ).split(),
        start=1,
    )
} | {
    f"twenty {word}": 20 + i
    for i, word in enumerate("one two three four five six seven eight nine".split(), 1)
}
_CARDINAL_DAYS |= {"thirty": 30, "thirty one": 31}
_COUNTS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

_WEEKDAY_RE = "|".join(_WEEKDAYS)
_DAY_RE = r"\d{1,2}(?:st|nd|rd|th)?|" + "|".join(
    re.escape(name) for name in sorted([*_ORDINALS, *_CARDINAL_DAYS], key=len, reverse=True)
)
_MONTH_RE = "|".join(_MONTHS)


@dataclass(frozen=True, slots=True)
class TemporalResult:
    text: str
    instants: tuple[str, ...]
    ambiguous: bool
    needs_confirm: bool
    unresolved: bool


def resolve_relatives(text: str, now: datetime, zone: ZoneInfo) -> tuple[str, list[str]]:
    """Return ``(text, iso_instants)``. See ``resolve`` for flags."""
    result = resolve(text, now, zone)
    return result.text, list(result.instants)


def resolve(text: str, now: datetime, zone: ZoneInfo) -> TemporalResult:
    """Ground relative phrases in ``zone``. Relative phrases stay in ``text``.

    ``next WEEKDAY`` is that weekday in the following Monday-to-Sunday week, so
    on a Monday "next Tuesday" is eight days away, not tomorrow. Bare weekday is
    the next occurrence and may be today. A date is always read back before it
    is used, because callers do not agree on "next". Calendar arithmetic uses
    local midnights, not UTC hours.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    local = now.astimezone(zone)
    lowered = fold_spoken(text)
    or_match = re.search(rf"\b({_WEEKDAY_RE})\s+or\s+({_WEEKDAY_RE})\b", lowered)
    if or_match is not None:
        first = _midnight(_next_or_today(local, _WEEKDAYS[or_match.group(1)]), zone)
        second = _midnight(_next_or_today(local, _WEEKDAYS[or_match.group(2)]), zone)
        instants = tuple(dict.fromkeys((first.isoformat(), second.isoformat())))
        return TemporalResult(
            text=text,
            instants=instants,
            ambiguous=len(instants) > 1,
            needs_confirm=False,
            unresolved=False,
        )
    next_match = re.search(rf"\bnext\s+({_WEEKDAY_RE})\b", lowered)
    if next_match is not None:
        target = _next_week(local, _WEEKDAYS[next_match.group(1)])
        return _single(text, _midnight(target, zone))
    this_match = re.search(rf"\bthis\s+({_WEEKDAY_RE})\b", lowered)
    if this_match is not None:
        target = _this_week(local, _WEEKDAYS[this_match.group(1)])
        return _single(text, _midnight(target, zone))
    offset = _offset_days(lowered)
    if offset is not None:
        when = local.date() + timedelta(days=offset)
        return _single(text, datetime.combine(when, time.min, tzinfo=zone))
    month_day = _month_day(lowered, local, zone)
    if month_day is not None:
        instant, needs_confirm = month_day
        return TemporalResult(
            text=text,
            instants=(instant.isoformat(),),
            ambiguous=False,
            needs_confirm=needs_confirm,
            unresolved=False,
        )
    if re.search(r"\bday after tomorrow\b", lowered):
        when = local.date() + timedelta(days=2)
        return _single(text, datetime.combine(when, time.min, tzinfo=zone))
    if re.search(r"\btomorrow\b", lowered):
        when = local.date() + timedelta(days=1)
        return _single(text, datetime.combine(when, time.min, tzinfo=zone))
    if re.search(r"\byesterday\b", lowered):
        # Past on purpose: the caller hears why it cannot be used.
        return _single(
            text, datetime.combine(local.date() - timedelta(days=1), time.min, tzinfo=zone)
        )
    if re.search(r"\btoday\b", lowered):
        return _single(text, datetime.combine(local.date(), time.min, tzinfo=zone))
    bare = re.search(rf"\b({_WEEKDAY_RE})\b", lowered)
    if bare is not None:
        target = _next_or_today(local, _WEEKDAYS[bare.group(1)])
        return _single(text, _midnight(target, zone))
    day_only = _day_of_month(lowered, local, zone)
    if day_only is not None:
        return _single(text, day_only)
    return TemporalResult(
        text=text,
        instants=(),
        ambiguous=False,
        needs_confirm=False,
        unresolved=True,
    )


def _single(text: str, instant: datetime) -> TemporalResult:
    return TemporalResult(
        text=text,
        instants=(instant.isoformat(),),
        ambiguous=False,
        needs_confirm=False,
        unresolved=False,
    )


def _midnight(when: datetime, zone: ZoneInfo) -> datetime:
    return datetime.combine(when.astimezone(zone).date(), time.min, tzinfo=zone)


def _next_week(local: datetime, weekday: int) -> datetime:
    monday = local - timedelta(days=local.weekday())
    return monday + timedelta(days=7 + weekday)


def _offset_days(lowered: str) -> int | None:
    """ "in two weeks", "in 10 days", "a week from today"."""
    match = re.search(r"\bin\s+(\w+)\s+(day|week)s?\b", lowered)
    if match is not None:
        count = _COUNTS.get(match.group(1))
        if count is None and match.group(1).isdigit():
            count = int(match.group(1))
        if count is not None and count <= 60:
            return count * (7 if match.group(2) == "week" else 1)
    if re.search(r"\ba week from today\b", lowered):
        return 7
    if re.search(r"\ba week from tomorrow\b", lowered):
        return 8
    return None


def _day_of_month(lowered: str, local: datetime, zone: ZoneInfo) -> datetime | None:
    """ "on the tenth": the next month in which that day has not passed."""
    match = re.search(
        rf"\b(?:on\s+)?the\s+({_DAY_RE})\b(?!\s+(?:one|slot|time|option|available|appointment))",
        lowered,
    )
    if match is None:
        return None
    day = _parse_day(match.group(1))
    for ahead in range(3):
        month_index = local.month - 1 + ahead
        try:
            candidate = datetime(
                local.year + month_index // 12, month_index % 12 + 1, day, tzinfo=zone
            )
        except ValueError:
            continue
        if candidate.date() >= local.date():
            return candidate
    return None


def _this_week(local: datetime, weekday: int) -> datetime:
    delta = (weekday - local.weekday()) % 7
    return local + timedelta(days=delta)


def _next_or_today(local: datetime, weekday: int) -> datetime:
    delta = (weekday - local.weekday()) % 7
    return local + timedelta(days=delta)


def _month_day(lowered: str, local: datetime, zone: ZoneInfo) -> tuple[datetime, bool] | None:
    match = re.search(rf"\b(?P<month>{_MONTH_RE})\s+(?:the\s+)?(?P<day>{_DAY_RE})\b", lowered)
    if match is None:
        match = re.search(rf"\b(?P<day>{_DAY_RE})\s+(?:of\s+)?(?P<month>{_MONTH_RE})\b", lowered)
    if match is None:
        return None
    month = _MONTHS[match.group("month")]
    day = _parse_day(match.group("day"))
    year = local.year
    try:
        candidate = datetime(year, month, day, tzinfo=zone)
    except ValueError:
        return None
    if candidate.date() < local.date():
        try:
            candidate = datetime(year + 1, month, day, tzinfo=zone)
        except ValueError:
            return None
    needs_confirm = (candidate.date() - local.date()).days > 180
    return datetime.combine(candidate.date(), time.min, tzinfo=zone), needs_confirm


def _parse_day(raw: str) -> int:
    digits = re.match(r"\d{1,2}", raw)
    if digits is not None:
        return int(digits.group(0))
    return _ORDINALS.get(raw.replace(" ", "-")) or _ORDINALS.get(raw) or _CARDINAL_DAYS[raw]
