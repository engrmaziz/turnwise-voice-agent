"""Stored slot values as short text a person can read or hear."""

from __future__ import annotations

from datetime import date, datetime

from nlp.grounding import ANY_DOCTOR

_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def say_date(iso: str, today: date) -> str:
    """``2026-03-10`` -> ``Tuesday, March 10``. The weekday lets a caller catch a wrong date."""
    try:
        day = date.fromisoformat(iso[:10])
    except ValueError:
        return iso
    text = f"{_DAYS[day.weekday()]}, {_MONTHS[day.month - 1]} {day.day}"
    return text if day.year == today.year or (day - today).days < 180 else f"{text}, {day.year}"


def say_time(value: str) -> str:
    """``15:00`` -> ``3 PM``, ``09:30`` -> ``9:30 AM``."""
    hour_text, _, minute_text = value.partition(":")
    if not (hour_text.isdigit() and minute_text[:2].isdigit()):
        return value
    hour, minute = int(hour_text), int(minute_text[:2])
    half = "AM" if hour < 12 else "PM"
    clock = str(hour % 12 or 12)
    return f"{clock} {half}" if minute == 0 else f"{clock}:{minute:02d} {half}"


def say_when(start_iso: str, today: date) -> str:
    """Local wall time of an ISO start, such as ``Tuesday, March 10 at 3 PM``."""
    start = datetime.fromisoformat(start_iso)
    return f"{say_date(start_iso, today)} at {say_time(start.strftime('%H:%M'))}"


def say_phone(digits: str) -> str:
    if len(digits) != 10 or not digits.isdigit():
        return digits
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"


def say_doctor(value: str) -> str:
    return "the first available doctor" if value == ANY_DOCTOR else value


def say_list(items: list[str], last: str = "or") -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} {last} {items[1]}"
    return ", ".join(items[:-1]) + f", {last} {items[-1]}"
