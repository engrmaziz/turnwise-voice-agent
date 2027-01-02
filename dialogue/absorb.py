"""What one caller turn adds to the belief. Guards and actions share this view."""

from __future__ import annotations

from datetime import datetime

from dialogue.context import StepContext
from dialogue.slots import BOOKING_INTENTS, VISIT_INTENTS, DialogueState, merge_slots
from dialogue.validators import validate_slot
from tools.calendar import Visit


def absorb(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Merge intent, valid slots, and a chosen visit. Changes neither text nor state id."""
    slots = merge_slots(state.slots, valid_slots(ctx), confidence=ctx.nlu_conf, source="nlu")
    visit = ctx.visit or state.visit
    visits = ctx.visits or state.visits
    if visit is None and len(visits) == 1:
        visit = visits[0]
    intent = request_intent(state, ctx)
    if intent != state.intent and state.intent in VISIT_INTENTS and intent not in VISIT_INTENTS:
        visit, visits = None, ()
    attempts = {
        key: count for key, count in state.attempts.items() if not _settled(key, state, ctx)
    }
    return state.model_copy(
        update={
            "slots": slots,
            "intent": intent,
            "visit": visit,
            "visits": () if visit is not None else visits,
            "attempts": attempts,
            "notice": "",
        }
    )


def request_intent(state: DialogueState, ctx: StepContext) -> str | None:
    """The request under way. Only a certain phrase replaces one that has started."""
    if ctx.intent not in BOOKING_INTENTS:
        return state.intent
    if state.intent in BOOKING_INTENTS and ctx.intent_source not in {"rules", ""}:
        return state.intent
    return ctx.intent


def slot_errors(ctx: StepContext) -> dict[str, str]:
    """Values said in this turn that the clinic cannot use, with the reason."""
    now = ctx.now if ctx.now is not None else datetime.now(ctx.timezone)
    errors: dict[str, str] = {}
    for key, value in ctx.nlu_slots.items():
        problem = validate_slot(key, value, roster=ctx.roster, now=now, timezone=ctx.timezone)
        if problem is not None and value.strip():
            errors[key] = problem
    return errors


def valid_slots(ctx: StepContext) -> dict[str, str]:
    bad = slot_errors(ctx)
    return {key: value for key, value in ctx.nlu_slots.items() if key not in bad}


def choose_visit(visits: tuple[Visit, ...], *, index: int, date: str, doctor: str) -> Visit | None:
    """Pick by position, or by a day or doctor that fits exactly one."""
    if 0 <= index < len(visits):
        return visits[index]
    matches = [
        item
        for item in visits
        if (not date or item.start_iso.startswith(date))
        and (not doctor or item.doctor_id == doctor)
    ]
    return matches[0] if len(matches) == 1 and (date or doctor) else None


def _settled(key: str, state: DialogueState, ctx: StepContext) -> bool:
    """A question that got its answer stops counting toward a handoff."""
    if key == "intent":
        return ctx.intent in BOOKING_INTENTS
    if key == "visit":
        return ctx.visit is not None
    del state
    return key in valid_slots(ctx)
