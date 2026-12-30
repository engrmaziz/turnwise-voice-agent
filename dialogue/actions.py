"""Named actions. Each returns new state. None of them speaks, reads, or writes a database."""

from __future__ import annotations

from collections.abc import Callable

from dialogue.absorb import absorb, slot_errors
from dialogue.confirm import apply_no, apply_yes
from dialogue.context import StepContext
from dialogue.guards import open_question
from dialogue.repair import bump_attempt, handoff_summary, template_for_attempts
from dialogue.slots import REQUEST_SLOTS, DialogueState, pending_values, reopen
from nlp.say import say_phone
from tools.calendar import Visit

_DONE_TEMPLATES = {"book": "booked", "reschedule": "moved", "cancel": "cancelled"}

ActionFn = Callable[[DialogueState, StepContext], DialogueState]


def _named(state: DialogueState, action: str, template: str, **changes: object) -> DialogueState:
    return state.model_copy(update={"last_action": action, "last_template": template, **changes})


def say_greeting(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "say_greeting", "greet")


def ask_slot(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Ask the next open question, worded for how often it has been asked."""
    merged = absorb(state, ctx)
    slot = open_question(merged)
    if slot == "phone" and ctx.phone_progress:
        # A part that was heard is an answer, not a failed try.
        return _named(merged, "ask_slot", "ask_slot", notice=_heard_partly(slot, ctx))
    bumped = bump_attempt(merged, slot)
    template = template_for_attempts(bumped.attempts[slot], ctx.settings)
    return _named(bumped, "ask_slot", template, notice=_heard_partly(slot, ctx))


def set_patient(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _named(absorb(state, ctx), "set_patient", "ask_intent")


def set_intent(state: DialogueState, ctx: StepContext) -> DialogueState:
    return ask_slot(state, ctx).model_copy(update={"last_action": "set_intent"})


def ask_intent(state: DialogueState, ctx: StepContext) -> DialogueState:
    bumped = bump_attempt(absorb(state, ctx), "intent")
    return _named(bumped, "ask_intent", "ask_intent")


def ask_which(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _named(bump_attempt(absorb(state, ctx), "visit"), "ask_which", "ask_which")


def lookup(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _named(absorb(state, ctx), "lookup", "one_moment")


def not_found(state: DialogueState, _ctx: StepContext) -> DialogueState:
    """Ask for both again. Saying which one was wrong would confirm the other."""
    kept = {key: item for key, item in state.slots.items() if key not in {"patient_name", "phone"}}
    # Both are read out, so the caller hears which one was misheard.
    tried = f"{_value(state, 'patient_name')} with the number {say_phone(_value(state, 'phone'))}"
    return _named(
        bump_attempt(state, "lookup"), "not_found", "not_found", slots=kept, notice=f"name:{tried}"
    )


def book_instead(state: DialogueState, _ctx: StepContext) -> DialogueState:
    """ "Schedule my appointment", and there is none yet: a new visit after all."""
    return _named(state, "book_instead", "one_moment").model_copy(update={"intent": "book"})


def say_visits(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _finish_request(state, "say_visits", ctx.visits)


def confirm(state: DialogueState, ctx: StepContext) -> DialogueState:
    merged = absorb(state, ctx)
    values = pending_values(merged.slots)
    unchanged = state.state_id == "CONFIRM" and values == state.played_slots
    if unchanged:
        merged = bump_attempt(merged, "confirm")
    readback = " ".join(f"{key} {value}" for key, value in sorted(values.items()))
    return _named(
        merged,
        "confirm",
        "confirm_readback",
        played_text=readback,
        played_slots=values,
        offered_slot_id="",
        offered_version=0,
        openings=(),
    )


def execute(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Mark EXECUTE. The stage calls the calendar tool; this function does not."""
    confirmed = apply_yes(state, state.played_text)
    tries = state.tool_tries + (1 if ctx.event == "tool_error" else 0)
    return _named(confirmed, "execute", "one_moment", tool_tries=tries)


def say_done(state: DialogueState, ctx: StepContext) -> DialogueState:
    named = state.model_copy(update={"appointment_id": ctx.appointment_id})
    done = _finish_request(named, "say_done", (ctx.visit,) if ctx.visit is not None else ())
    return done.model_copy(update={"last_template": _DONE_TEMPLATES[state.intent or "book"]})


def reoffer(state: DialogueState, ctx: StepContext) -> DialogueState:
    """The time is not free. Forget it, offer what is, and let every detail change."""
    days = {item.start_iso[:10] for item in ctx.openings}
    same_day = _value(state, "date") in days and len(days) == 1
    dropped = frozenset({"time"} if same_day else {"date", "time"})
    return _named(
        state,
        "reoffer",
        "reoffer",
        slots=reopen(state.slots, drop=dropped),
        openings=ctx.openings,
        played_text="",
        played_slots={},
        offered_version=0,
        offered_slot_id="",
        tool_tries=0,
    )


def handoff(state: DialogueState, ctx: StepContext) -> DialogueState:
    """A person takes over. Get a number to call back, and read it to the caller.

    A callback to a misheard number reaches a stranger, and nobody finds out.
    """
    merged = absorb(state, ctx)
    if state.state_id == "HANDOFF" and ctx.event == "no":
        kept = {key: item for key, item in merged.slots.items() if key != "phone"}
        merged = merged.model_copy(update={"slots": kept})
    known = "phone" in merged.slots
    # Tries count the answers that were no use, not the numbers that were given.
    useful = ctx.phone_progress or "phone" in ctx.nlu_slots
    bumped = merged if useful else bump_attempt(merged, "callback")
    return _named(
        bumped,
        "handoff",
        "handoff_check_phone" if known else "handoff_ask_phone",
        played_text=handoff_summary(merged),
        notice=_why_handoff(state, ctx) or ("" if known else _heard_partly("phone", ctx)),
    )


def handoff_done(state: DialogueState, ctx: StepContext) -> DialogueState:
    merged = absorb(state, ctx)
    return _named(
        merged,
        "handoff_done",
        "handoff_summary",
        played_text=handoff_summary(merged),
        notice="",
    )


def handoff_unsure(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Nobody said yes to the number. The caller is told so, and the note says so."""
    merged = absorb(state, ctx)
    return _named(
        merged,
        "handoff_unsure",
        "handoff_unsure",
        played_text=handoff_summary(merged),
        notice="",
    )


def _why_handoff(state: DialogueState, ctx: StepContext) -> str:
    """Say why the plan changed, unless the caller asked for it."""
    if state.state_id == "HANDOFF":
        return ""
    return {
        "tool_error": "why_tool_error",
        "visits_none": "why_visits_none",
        "nlu": "why_repair",
        "no": "why_repair",
    }.get(ctx.event, "")


def handoff_asr(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _named(handoff(state, ctx), "handoff_asr", "handoff_asr")


def handoff_no_phone(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "handoff_no_phone", "handoff_no_phone")


def urgent_message(state: DialogueState, ctx: StepContext) -> DialogueState:
    kind = ctx.urgency or state.urgency or "medical"
    template = "crisis_line" if kind == "crisis" else "seek_emergency"
    return _named(state, "urgent_message", template, urgency=kind)


def ask_emergency(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "ask_emergency", "ask_emergency")


def resume(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Back to the open question, without counting it as another failed answer."""
    del ctx
    return _named(state, "resume", "resume", notice="", urgency="")


def say_again(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "say_again", "say_again")


def still_there(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "still_there", "still_there")


def hang_up_quiet(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "hang_up_quiet", "hang_up_quiet")


def faq_enter(state: DialogueState, ctx: StepContext) -> DialogueState:
    # Details given in the same breath as a question still count.
    return _named(absorb(state, ctx), "faq_enter", "faq_search")


def say_faq(state: DialogueState, ctx: StepContext) -> DialogueState:
    return _named(
        state,
        "say_faq",
        f"faq:{ctx.faq_chunk_id}",
        faq_chunk_id=ctx.faq_chunk_id,
        faq_reply=ctx.faq_reply,
    )


def say_faq_refuse(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "say_faq_refuse", "faq_refuse", faq_chunk_id="", faq_reply="")


def ask_more(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "ask_more", "ask_more")


def abandon(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _finish_request(state, "abandon", ())


def say_goodbye(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(state, "say_goodbye", "goodbye")


def repair(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Say what was wrong with a value and ask for that one again."""
    errors = slot_errors(ctx)
    merged = absorb(state, ctx)
    slot = next(iter(errors))
    kept = {key: item for key, item in merged.slots.items() if key != slot}
    bumped = bump_attempt(merged.model_copy(update={"slots": kept}), slot)
    template = template_for_attempts(bumped.attempts[slot], ctx.settings)
    return _named(bumped, "repair", template, notice=errors[slot])


def ask_change(state: DialogueState, _ctx: StepContext) -> DialogueState:
    return _named(apply_no(state), "ask_change", "ask_change")


def drop_slot(state: DialogueState, ctx: StepContext) -> DialogueState:
    """Ask for the one detail that is wrong. Several rounds of this end with a person."""
    kept = reopen(state.slots, drop=frozenset({ctx.change_slot}))
    bumped = bump_attempt(state, "confirm") if state.state_id == "CONFIRM" else state
    return _named(
        bumped, "drop_slot", "ask_slot", slots=kept, notice="", played_text="", played_slots={}
    )


def offer_human(state: DialogueState, _ctx: StepContext) -> DialogueState:
    """Ask whether to get a person. Does not change state_id and is not HANDOFF."""
    return _named(state, "offer_human", "offer_human")


def _finish_request(state: DialogueState, action: str, visits: tuple[Visit, ...]) -> DialogueState:
    """Clear the request but keep who is calling, so a second one starts clean."""
    return _named(
        state,
        action,
        action,
        intent=None,
        slots=reopen(state.slots, drop=REQUEST_SLOTS),
        attempts={},
        visit=None,
        visits=(),
        last_visits=visits,
        openings=(),
        played_text="",
        played_slots={},
        offered_slot_id="",
        offered_version=0,
        tool_tries=0,
        request_no=state.request_no + 1,
        notice="",
    )


def _heard_partly(slot: str, ctx: StepContext) -> str:
    """Tell the caller what was heard, so they know which part to repeat."""
    if slot == "phone" and ctx.phone_guess:
        return f"phone_guess:{ctx.phone_guess}"
    if slot == "phone" and (ctx.phone_digits or ctx.phone_heard):
        return f"phone_digits:{ctx.phone_digits}"
    if slot == "doctor" and len(ctx.doctor_candidates) == 2:
        return "doctor_candidates:" + "|".join(ctx.doctor_candidates)
    if slot == "date" and len(ctx.date_choices) == 2:
        return "date_choices:" + "|".join(ctx.date_choices)
    return ""


def _value(state: DialogueState, key: str) -> str:
    item = state.slots.get(key)
    return item.value if item is not None else ""


ACTIONS: dict[str, ActionFn] = {
    "say_greeting": say_greeting,
    "ask_slot": ask_slot,
    "set_patient": set_patient,
    "set_intent": set_intent,
    "ask_intent": ask_intent,
    "ask_which": ask_which,
    "lookup": lookup,
    "not_found": not_found,
    "say_visits": say_visits,
    "confirm": confirm,
    "execute": execute,
    "say_done": say_done,
    "reoffer": reoffer,
    "handoff": handoff,
    "handoff_asr": handoff_asr,
    "handoff_no_phone": handoff_no_phone,
    "handoff_done": handoff_done,
    "handoff_unsure": handoff_unsure,
    "urgent_message": urgent_message,
    "ask_emergency": ask_emergency,
    "book_instead": book_instead,
    "resume": resume,
    "say_again": say_again,
    "still_there": still_there,
    "hang_up_quiet": hang_up_quiet,
    "faq_enter": faq_enter,
    "say_faq": say_faq,
    "say_faq_refuse": say_faq_refuse,
    "ask_more": ask_more,
    "abandon": abandon,
    "say_goodbye": say_goodbye,
    "repair": repair,
    "ask_change": ask_change,
    "drop_slot": drop_slot,
    "offer_human": offer_human,
}
