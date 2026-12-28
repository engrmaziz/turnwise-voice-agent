"""Named guards. Unknown names fail at table load, not via eval."""

from __future__ import annotations

from collections.abc import Callable

from dialogue.absorb import absorb, slot_errors
from dialogue.context import StepContext
from dialogue.repair import template_for_attempts
from dialogue.slots import (
    BOOKING_INTENTS,
    VISIT_INTENTS,
    DialogueState,
    has_identity,
    missing_required,
    next_ask_slot,
)
from nlp.nlu_vocab import INTENTS
from nlp.urgent import keyword_list, says_not_urgent, spoken_has_urgent
from server.config import Settings

GuardFn = Callable[[DialogueState, StepContext], bool]


def guard_none(_state: DialogueState, _ctx: StepContext) -> bool:
    return True


def guard_kw(_state: DialogueState, ctx: StepContext) -> bool:
    return spoken_has_urgent(ctx.spoken, keyword_list(ctx.settings))


def guard_not_urgent(_state: DialogueState, ctx: StepContext) -> bool:
    return says_not_urgent(ctx.spoken) and not guard_kw(_state, ctx)


def guard_valid_identity(state: DialogueState, ctx: StepContext) -> bool:
    return has_identity(absorb(state, ctx).slots)


def guard_identified_request(state: DialogueState, ctx: StepContext) -> bool:
    after = absorb(state, ctx)
    return has_identity(after.slots) and after.intent in BOOKING_INTENTS


def guard_repair_handoff(state: DialogueState, ctx: StepContext) -> bool:
    """True when the question now open has already been asked too often."""
    after = absorb(state, ctx)
    counts = [after.attempts.get(open_question(after), 0), after.attempts.get("confirm", 0)]
    if after.intent not in BOOKING_INTENTS:
        counts.append(after.attempts.get("intent", 0))
    if ctx.phone_progress and open_question(after) == "phone":
        return False
    return max(counts) >= ctx.settings.repair_handoff_after


def guard_no_request(state: DialogueState, ctx: StepContext) -> bool:
    """Nothing usable: no request known and no detail given."""
    after = absorb(state, ctx)
    return after.intent not in BOOKING_INTENTS and after.slots == state.slots and not ctx.nlu_slots


def guard_known_intent(state: DialogueState, ctx: StepContext) -> bool:
    return absorb(state, ctx).intent in BOOKING_INTENTS


def guard_faq_intent(_state: DialogueState, ctx: StepContext) -> bool:
    return ctx.intent == "faq"


def guard_ready_to_confirm(state: DialogueState, ctx: StepContext) -> bool:
    after = absorb(state, ctx)
    if after.intent not in BOOKING_INTENTS or after.intent == "check_appointment":
        return False
    if missing_required(after.intent, after.slots):
        return False
    return after.intent not in VISIT_INTENTS or after.visit is not None


def guard_needs_lookup(state: DialogueState, ctx: StepContext) -> bool:
    after = absorb(state, ctx)
    return (
        after.intent in VISIT_INTENTS
        and has_identity(after.slots)
        and after.visit is None
        and not after.visits
    )


def guard_check_request(state: DialogueState, _ctx: StepContext) -> bool:
    return state.intent == "check_appointment"


def guard_one_visit(state: DialogueState, ctx: StepContext) -> bool:
    return absorb(state, ctx).visit is not None


def guard_slot_invalid(_state: DialogueState, ctx: StepContext) -> bool:
    return bool(slot_errors(ctx))


def guard_names_detail(_state: DialogueState, ctx: StepContext) -> bool:
    return bool(ctx.change_slot)


def guard_names_change(state: DialogueState, ctx: StepContext) -> bool:
    return state.last_action == "ask_change" and bool(ctx.change_slot) and not ctx.nlu_slots


def guard_bind_played(state: DialogueState, ctx: StepContext) -> bool:
    del ctx
    if not state.played_text.strip():
        return False
    return bool(state.played_slots)


def guard_faq_hit(_state: DialogueState, ctx: StepContext) -> bool:
    return bool(ctx.faq_chunk_id)


def guard_faq_hit_mid_request(state: DialogueState, ctx: StepContext) -> bool:
    return bool(ctx.faq_chunk_id) and state.intent in BOOKING_INTENTS


def guard_mid_request(state: DialogueState, _ctx: StepContext) -> bool:
    return state.intent in BOOKING_INTENTS


def guard_offer_latched(_state: DialogueState, ctx: StepContext) -> bool:
    return ctx.offer_latched


def guard_retry_exhausted(state: DialogueState, ctx: StepContext) -> bool:
    return state.tool_tries >= ctx.settings.tool_retry_limit


def guard_lookup_exhausted(state: DialogueState, _ctx: StepContext) -> bool:
    return state.attempts.get("lookup", 0) >= 1


def guard_has_phone(state: DialogueState, ctx: StepContext) -> bool:
    return "phone" in absorb(state, ctx).slots


def guard_asked_twice(state: DialogueState, ctx: StepContext) -> bool:
    return state.attempts.get("callback", 0) >= 3 and not ctx.phone_progress


def guard_number_settled(state: DialogueState, ctx: StepContext) -> bool:
    """Asked often enough. A number nobody confirmed still beats no number."""
    fresh = "phone" in ctx.nlu_slots
    return "phone" in state.slots and not fresh and guard_asked_twice(state, ctx)


def open_question(state: DialogueState) -> str:
    """The one thing the agent needs next. Attempts are counted under this name."""
    if state.intent not in BOOKING_INTENTS and has_identity(state.slots):
        return "intent"
    if state.visits:
        return "visit"
    return next_ask_slot(state.intent, state.slots) or "intent"


def known_intent_name(name: str) -> bool:
    return name in INTENTS


def repair_template(state: DialogueState, slot: str, settings: Settings) -> str:
    return template_for_attempts(state.attempts.get(slot, 0), settings)


GUARDS: dict[str, GuardFn] = {
    "none": guard_none,
    "kw": guard_kw,
    "not_urgent": guard_not_urgent,
    "valid_identity": guard_valid_identity,
    "identified_request": guard_identified_request,
    "repair_handoff": guard_repair_handoff,
    "no_request": guard_no_request,
    "known_intent": guard_known_intent,
    "faq_intent": guard_faq_intent,
    "ready_to_confirm": guard_ready_to_confirm,
    "needs_lookup": guard_needs_lookup,
    "check_request": guard_check_request,
    "one_visit": guard_one_visit,
    "slot_invalid": guard_slot_invalid,
    "names_change": guard_names_change,
    "names_detail": guard_names_detail,
    "bind_played": guard_bind_played,
    "faq_hit": guard_faq_hit,
    "faq_hit_mid_request": guard_faq_hit_mid_request,
    "mid_request": guard_mid_request,
    "offer_latched": guard_offer_latched,
    "retry_exhausted": guard_retry_exhausted,
    "lookup_exhausted": guard_lookup_exhausted,
    "has_phone": guard_has_phone,
    "number_settled": guard_number_settled,
    "asked_twice": guard_asked_twice,
}
