"""Inputs to one FSM step. Guards read this; they do not write the database."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from server.config import Settings
from tools.calendar import Opening, Visit


@dataclass(slots=True)
class StepContext:
    event: str
    spoken: str = ""
    intent: str = ""
    # "rules" may change a request that is under way. A model guess may only start one.
    intent_source: str = ""
    nlu_slots: dict[str, str] = field(default_factory=dict)
    nlu_conf: dict[str, float] = field(default_factory=dict)
    settings: Settings = field(default_factory=Settings)
    roster: tuple[str, ...] = ()
    now: datetime | None = None
    timezone: ZoneInfo = field(default_factory=lambda: ZoneInfo("America/New_York"))
    faq_chunk_id: str = ""
    faq_reply: str = ""
    appointment_id: str = ""
    visits: tuple[Visit, ...] = ()
    visit: Visit | None = None
    openings: tuple[Opening, ...] = ()
    doctor_candidates: tuple[str, ...] = ()
    date_choices: tuple[str, ...] = ()
    # Digits kept so far, digits heard in this turn, and whether this turn added some.
    phone_digits: int = 0
    phone_heard: int = 0
    phone_progress: bool = False
    # One digit short. The likeliest number, to put to the caller as a question.
    phone_guess: str = ""
    change_slot: str = ""
    urgency: str = ""
    # False once the caller has said that it is not an emergency.
    ask_urgent: bool = True
    offer_latched: bool = False
    source: str = "nlu"
