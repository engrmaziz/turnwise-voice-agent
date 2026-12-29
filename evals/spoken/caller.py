"""A scripted person on the phone. Answers the question asked and corrects a wrong readback.

It decides from the words the agent says, the way a caller does. It never sees
slots, states, or the database.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from nlp.say import say_date, say_phone, say_time
from tools.calendar import same_name

Goal = Literal["book", "book_in_one", "move", "cancel", "check", "person", "urgent", "question"]
GOALS: tuple[Goal, ...] = (
    "book",
    "book_in_one",
    "move",
    "cancel",
    "check",
    "person",
    "urgent",
    "question",
)

_NAMES = (
    "Ada Lovelace",
    "Alan Turing",
    "Grace Hopper",
    "Maria Gonzalez",
    "James Wilson",
    "Olivia Martin",
    "Daniel Kim",
    "Fatima Hassan",
    "Robert Clark",
    "Emily Foster",
    "David Cohen",
    "Sofia Rossi",
    "Michael Brown",
    "Hannah Schmidt",
    "Victor Morales",
    "Laura Bennett",
    "Samuel Carter",
    "Rebecca Stone",
    "Peter Novak",
    "Angela Davis",
)
_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_HOURS = {9: "nine", 10: "ten", 11: "eleven", 13: "one", 14: "two", 15: "three", 16: "four"}
_ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth twenty-first "
    "twenty-second twenty-third twenty-fourth twenty-fifth twenty-sixth twenty-seventh "
    "twenty-eighth twenty-ninth thirtieth thirty-first"
).split()

_OPENINGS: dict[Goal, tuple[str, ...]] = {
    "book": ("Hi, I'd like to book an appointment.", "Hello, I need to see a doctor."),
    "book_in_one": ("I'd like to see {doctor} {day} at {time}.",),
    "move": ("I need to reschedule my appointment.", "I'd like to move my appointment."),
    "cancel": ("I want to cancel my appointment.", "Please cancel my appointment."),
    "check": ("When is my appointment?",),
    "person": ("Can I speak to a person, please?",),
    "urgent": ("I have chest pain and I can't breathe.", "My husband is having a heart attack."),
    "question": ("What are your opening hours?",),
}


@dataclass(frozen=True, slots=True)
class Plan:
    """What this caller wants. ``day`` and ``time`` are the new ones when moving."""

    goal: Goal
    name: str
    phone: str
    doctor: str
    day: date
    time: str
    day_words: str
    time_words: str


def make_plan(goal: Goal, index: int, today: date, roster: tuple[str, ...], seed: int = 7) -> Plan:
    """Deterministic for a seed, so a failed call can be run again."""
    rng = random.Random(f"{seed}:{goal}:{index}")
    ahead = [today + timedelta(days=offset) for offset in range(2, 20)]
    day = rng.choice([item for item in ahead if item.weekday() < 5])
    hour, minute = rng.choice(list(_HOURS)), rng.choice((0, 30))
    close = (day - today).days <= 6
    month_day = f"{day.strftime('%B')} {_ORDINALS[day.day - 1]}"
    part = "in the morning" if hour < 12 else "in the afternoon"
    return Plan(
        goal=goal,
        name=_NAMES[index % len(_NAMES)],
        # 555-01xx is set aside for made-up numbers.
        phone=f"{rng.randrange(200, 990)}55501{rng.randrange(100):02d}",
        doctor=roster[rng.randrange(len(roster))],
        day=day,
        time=f"{hour:02d}:{minute:02d}",
        day_words=f"on {day.strftime('%A')}" if close else f"on {month_day}",
        time_words=f"{_HOURS[hour]}{' thirty' if minute else ''} {part}",
    )


@dataclass(slots=True)
class Caller:
    plan: Plan
    today: date
    corrections: int = 0
    _last: str = ""
    _part: str = ""
    _asked: dict[str, int] = field(default_factory=dict)

    def reply(self, agent: str) -> str | None:
        """What to say after ``agent``. None means there is nothing left to say."""
        said = self._decide(agent)
        if said is not None:
            self._last = said
        return said

    def _decide(self, agent: str) -> str | None:
        plan = self.plan
        text = agent.lower()
        if "goodbye" in text or "call 911 now" in text:
            return None
        if "what else can i do" in text:
            return "Nothing, thank you. Goodbye."
        if "how can i help" in text:
            template = _OPENINGS[plan.goal][int(plan.phone[-1]) % len(_OPENINGS[plan.goal])]
            return template.format(
                doctor=_doctor_words(plan.doctor), day=plan.day_words, time=plan.time_words
            )
        if "anything else" in text:
            return "No, that's all. Thank you."
        if re.search(r"shall i (?:book|cancel|go ahead)", text):
            return self._judge(agent)
        if "shall we carry on" in text:
            return "Yes."
        if "don't have that time" in text:
            return "The first one, please."
        if "what should i change" in text:
            return self._last.removeprefix("No. ")
        if "did you say" in text or "which doctor" in text:
            return f"{_doctor_words(plan.doctor)}."
        if "what day" in text or "which day" in text or "say a day" in text:
            return f"{plan.day_words.removeprefix('on ').capitalize()}."
        if "did you mean" in text:
            return f"{plan.day.strftime('%B')} {_ORDINALS[plan.day.day - 1]}."
        if "what time" in text or "say a time" in text:
            return f"{plan.time_words.capitalize()}."
        if "is that right" in text:
            return "Yes." if say_phone(plan.phone) in agent else self._count("No.")
        if text.startswith("was that"):
            return "Yes." if re.sub(r"\D", "", text) == self._part else "No."
        if "area code" in text:
            return self._say_part(plan.phone[:3])
        if "next three" in text:
            return self._say_part(plan.phone[3:6])
        if "last four" in text:
            return self._say_part(plan.phone[6:])
        if "first and last name" in text:
            return f"My name is {plan.name}."
        if "number" in text or "digits" in text:
            return f"{phone_words(plan.phone)}."
        if "name" in text:
            return f"My name is {plan.name}."
        if "medical emergency" in text:
            return "No."
        if "book, move, cancel" in text:
            return _OPENINGS[plan.goal][0].format(
                doctor=_doctor_words(plan.doctor), day=plan.day_words, time=plan.time_words
            )
        return self._last or "Hello?"

    def _say_part(self, digits: str) -> str:
        self._part = digits
        return f"{phone_words(digits)}."

    def _judge(self, agent: str) -> str:
        """Yes only if every value read back is right."""
        wrong = self._correction(agent)
        return "Yes, please." if wrong is None else f"No. {wrong}"

    def _correction(self, agent: str) -> str | None:
        plan = self.plan
        if plan.goal == "cancel":
            return None
        after = agent.split(" to ", 1)[-1] if plan.goal == "move" else agent
        if say_date(plan.day.isoformat(), self.today) not in after:
            return self._count(f"The day is {plan.day_words.removeprefix('on ')}.")
        if f"at {say_time(plan.time)}" not in after:
            return self._count(f"The time is {plan.time_words}.")
        if plan.goal == "move":
            return None
        if plan.doctor not in agent:
            return self._count(f"I want {_doctor_words(plan.doctor)}.")
        if say_phone(plan.phone) not in agent:
            return self._count(f"My number is {phone_words(plan.phone)}.")
        heard = re.search(r", for (.+?), phone", agent)
        if heard is not None and not same_name(heard.group(1), plan.name):
            # People let a misspelled name go sooner than a wrong time.
            if self._asked.get("name", 0) >= 2:
                return None
            self._asked["name"] = self._asked.get("name", 0) + 1
            return self._count(f"My name is {plan.name}.")
        return None

    def _count(self, words: str) -> str:
        self.corrections += 1
        return words


def _doctor_words(doctor: str) -> str:
    return doctor.replace("Dr.", "Doctor")


def phone_words(phone: str) -> str:
    groups = (phone[:3], phone[3:6], phone[6:])
    return ", ".join(" ".join(_DIGITS[int(digit)] for digit in group) for group in groups if group)
