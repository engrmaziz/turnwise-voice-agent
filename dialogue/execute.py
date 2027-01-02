"""Calendar calls for a request the FSM has settled. Proposals never reach this module."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dialogue.slots import DialogueState, confirmed_only
from nlp.grounding import ANY_DOCTOR
from tools.calendar import (
    CalendarError,
    CalendarResult,
    Visit,
    cancel_visit,
    execute_book,
    find_visits,
    move_visit,
    offer_slot,
)


def idempotency_key(call_id: str, state: DialogueState) -> str:
    """One key per finished request, so a retry of the same write is harmless.

    ``call_id`` is made by the server for each call. A client picks its own
    session id, so two callers could otherwise share a key.
    """
    return f"{call_id}:{state.request_no}:{state.intent}"


def start_iso_for(state: DialogueState, timezone: ZoneInfo) -> str:
    date = state.slots["date"].value
    time_s = state.slots["time"].value.zfill(5)
    naive = datetime.fromisoformat(f"{date}T{time_s}:00")
    return naive.replace(tzinfo=timezone).isoformat()


def wanted_doctor(state: DialogueState) -> str:
    """The doctor asked for. A moved visit keeps its doctor. Empty means any."""
    named = state.slots.get("doctor")
    if named is not None:
        return "" if named.value == ANY_DOCTOR else named.value
    return state.visit.doctor_id if state.visit is not None else ""


def offer(path: Path, state: DialogueState, timezone: ZoneInfo, now: datetime) -> CalendarResult:
    """Is the time free? Read before the readback, so the agent never offers a taken slot."""
    return offer_slot(
        path,
        doctor_id=wanted_doctor(state),
        start_iso=start_iso_for(state, timezone),
        not_before=now.astimezone(timezone).isoformat(),
    )


def look_up(path: Path, state: DialogueState, timezone: ZoneInfo, now: datetime) -> CalendarResult:
    return find_visits(
        path,
        patient_name=state.slots["patient_name"].value,
        phone=state.slots["phone"].value,
        not_before=now.astimezone(timezone).isoformat(),
    )


def final_visit(state: DialogueState, appointment_id: str, timezone: ZoneInfo) -> Visit:
    """The visit as it stands after the write, for the closing sentence."""
    if state.intent == "cancel" and state.visit is not None:
        return state.visit
    return Visit(
        id=appointment_id,
        doctor_id=wanted_doctor(state),
        start_iso=start_iso_for(state, timezone),
    )


def write_request(
    path: Path, state: DialogueState, *, call_id: str, timezone: ZoneInfo
) -> CalendarResult:
    """Do the confirmed request. Only values bound by a yes are used."""
    slots = confirmed_only(state.slots)
    key = idempotency_key(call_id, state)
    if state.intent == "cancel" and state.visit is not None:
        return cancel_visit(path, key=key, appointment_id=state.visit.id)
    if state.intent == "reschedule" and state.visit is not None:
        return move_visit(
            path,
            key=key,
            appointment_id=state.visit.id,
            doctor_id=wanted_doctor(state),
            start_iso=start_iso_for(state, timezone),
            offered_slot_id=state.offered_slot_id,
            offered_version=state.offered_version,
        )
    if state.intent != "book" or not {"patient_name", "phone", "doctor"} <= slots.keys():
        raise CalendarError("request is not confirmed")
    return execute_book(
        path,
        key=key,
        patient_name=slots["patient_name"],
        phone=slots["phone"],
        doctor_id=slots["doctor"],
        start_iso=start_iso_for(state, timezone),
        offered_slot_id=state.offered_slot_id,
        offered_version=state.offered_version,
        slots_json=slots,
    )
