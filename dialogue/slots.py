"""Slot schema per intent. Status is pending until a yes binds played text."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tools.calendar import Opening, Visit

SlotStatus = Literal["pending", "confirmed"]
SlotSource = Literal["nlu", "proposal", "tool"]

CRITICAL_SLOTS = frozenset(
    {
        "patient_name",
        "dob",
        "phone",
        "date",
        "time",
        "doctor",
        "appointment_id",
    }
)

# The order a receptionist asks in. ``missing_required`` keeps it.
ASK_ORDER = ("patient_name", "phone", "doctor", "date", "time")
BOOK_REQUIRED = frozenset(ASK_ORDER)
IDENTITY_PHONE = frozenset({"patient_name", "phone"})
IDENTITY_DOB = frozenset({"patient_name", "dob"})
REQUEST_SLOTS = frozenset({"doctor", "date", "time", "reason", "faq_query"})
# Requests about a visit that already exists need a lookup before anything else.
VISIT_INTENTS = frozenset({"reschedule", "cancel", "check_appointment"})
BOOKING_INTENTS = VISIT_INTENTS | {"book"}


class SlotValue(BaseModel):
    """One slot the FSM believes. Raw ASR doctor strings are never stored."""

    model_config = ConfigDict(frozen=True)

    value: str
    confidence: float = 1.0
    status: SlotStatus = "pending"
    source: SlotSource = "nlu"


class DialogueState(BaseModel):
    """Dialogue belief. The FSM is the only writer."""

    model_config = ConfigDict(frozen=True)

    state_id: str = "GREET"
    intent: str | None = None
    slots: dict[str, SlotValue] = Field(default_factory=dict)
    attempts: dict[str, int] = Field(default_factory=dict)
    # What the last readback said. A yes binds these values and no others.
    played_text: str = ""
    played_slots: dict[str, str] = Field(default_factory=dict)
    last_action: str = ""
    last_template: str = ""
    last_guard: str = ""
    faq_chunk_id: str = ""
    faq_reply: str = ""
    appointment_id: str = ""
    # The visit a cancel, move, or check is about, and the choices when several match.
    visit: Visit | None = None
    visits: tuple[Visit, ...] = ()
    # What the last finished request was about, for the closing sentence only.
    last_visits: tuple[Visit, ...] = ()
    openings: tuple[Opening, ...] = ()
    offered_slot_id: str = ""
    offered_version: int = 0
    tool_tries: int = 0
    # Requests finished in this call. Part of the idempotency key.
    request_no: int = 0
    # One sentence to say before the next question, such as a rejected value.
    notice: str = ""
    urgency: str = ""


def filled_names(slots: dict[str, SlotValue]) -> set[str]:
    return {key for key, item in slots.items() if item.value.strip()}


def required_for_intent(intent: str | None) -> frozenset[str]:
    """Slots the caller must give. A visit's id comes from a lookup, never from them."""
    if intent == "book":
        return BOOK_REQUIRED
    if intent == "reschedule":
        return frozenset({"patient_name", "phone", "date", "time"})
    if intent in VISIT_INTENTS:
        return IDENTITY_PHONE
    return frozenset()


def missing_required(intent: str | None, slots: dict[str, SlotValue]) -> list[str]:
    required = required_for_intent(intent)
    have = filled_names(slots)
    return [key for key in ASK_ORDER if key in required and key not in have]


def has_identity(slots: dict[str, SlotValue]) -> bool:
    have = filled_names(slots)
    return have >= IDENTITY_PHONE or have >= IDENTITY_DOB


def next_ask_slot(intent: str | None, slots: dict[str, SlotValue]) -> str:
    missing = missing_required(intent, slots)
    if missing:
        return missing[0]
    if has_identity(slots):
        return ""
    return "patient_name" if "patient_name" not in filled_names(slots) else "phone"


def merge_slots(
    current: dict[str, SlotValue],
    incoming: dict[str, str],
    *,
    confidence: dict[str, float] | None = None,
    source: SlotSource = "nlu",
) -> dict[str, SlotValue]:
    """Overlay incoming values as pending. Confirmed slots are not overwritten."""
    out = dict(current)
    conf = confidence or {}
    for key, value in incoming.items():
        stripped = value.strip()
        if not stripped:
            continue
        existing = out.get(key)
        if existing is not None and existing.status == "confirmed":
            continue
        out[key] = SlotValue(
            value=stripped,
            confidence=conf.get(key, 1.0),
            status="pending",
            source=source,
        )
    return out


def reopen(slots: dict[str, SlotValue], *, drop: frozenset[str]) -> dict[str, SlotValue]:
    """Forget ``drop`` and make the rest editable again."""
    return {
        key: item.model_copy(update={"status": "pending"})
        for key, item in slots.items()
        if key not in drop
    }


def confirmed_only(slots: dict[str, SlotValue]) -> dict[str, str]:
    return {key: item.value for key, item in slots.items() if item.status == "confirmed"}


def pending_values(slots: dict[str, SlotValue]) -> dict[str, str]:
    return {key: item.value for key, item in slots.items() if item.status == "pending"}
