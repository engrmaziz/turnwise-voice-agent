"""Dialogue stage. The FSM is the only writer of dialogue state and the calendar."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog
from opentelemetry.trace import get_current_span

from dialogue.absorb import choose_visit
from dialogue.actions import offer_human
from dialogue.confirm import needs_explicit_confirm
from dialogue.context import StepContext
from dialogue.execute import final_visit, look_up, offer, write_request
from dialogue.filler import filler_event
from dialogue.guards import open_question
from dialogue.machine import DialogueMachine
from dialogue.picks import named_detail, pick_index, pick_opening
from dialogue.planner import (
    PARAPHRASABLE,
    compose,
    ends_call,
    expected_answer,
    readback_heard,
    request_summary,
    speak,
)
from dialogue.proposal import propose_intent
from dialogue.slots import BOOKING_INTENTS, DialogueState, SlotValue
from dialogue.table import classify_event
from models.llm_client import LlmClient
from nlp.hotwords import load_roster
from nlp.intent_rules import may_be_new
from nlp.phone_number import read_number
from nlp.urgent import urgency
from nlp.yes_no import is_repeat, read_answer
from pipeline.event import Event, EventKind, JsonValue
from pipeline.metrics import StageMetrics
from pipeline.session import Session
from server.config import Settings
from tools.calendar import CalendarError, CalendarResult, migrate, record_handoff
from tools.faq import FaqHit, load_chunks, retrieve
from tools.handoff import HandoffError, post_handoff
from tools.timeouts import run_with_filler

_LOG = structlog.get_logger("pipeline.stages.dialogue")

Forward = Callable[[Event], Awaitable[None]]
Notify = Callable[[Mapping[str, str]], Awaitable[None]]

# A step may lead straight to another (lookup, then readback, then offer). The
# table has no cycle, and this bound keeps a bad edit from hanging a call.
_MAX_CHAINED_STEPS = 8
_PHONE_DIGITS = 10
_PHONE_PARTS = frozenset({3, 6})

# Sentences that may be swapped for "would you like a person?".
_INTERRUPTIBLE = frozenset({"ask_slot", "set_intent", "ask_intent", "repair", "say_again"})

_UNCHECKED = ", number not confirmed"
_HANDOFF_REASONS = {
    "speak_to_human": "asked for a person",
    "offer_human_yes": "asked for a person",
    "asr_collapse": "could not hear the caller",
    "tool_error": "booking system error",
    "visits_none": "visit not found",
}


class DialogueHandler:
    """One instance per call. Starts in GREET and emits SAY events."""

    __slots__ = (
        "_call_id",
        "_chunks",
        "_db",
        "_forward",
        "_handoff_posted",
        "_handoff_reason",
        "_handoff_waiting",
        "_llm",
        "_machine",
        "_maybe_new",
        "_metrics",
        "_migrated",
        "_not_urgent",
        "_notify",
        "_phone_asked",
        "_phone_digits",
        "_phone_guesses",
        "_phone_rejected",
        "_question",
        "_said",
        "_session",
        "_settings",
        "_started",
        "_tasks",
        "emitted",
    )

    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        metrics: StageMetrics,
        llm: LlmClient,
        forward: Forward | None = None,
        db_path: Path | None = None,
        roster: tuple[str, ...] | None = None,
        now: datetime | None = None,
        notify: Notify | None = None,
    ) -> None:
        roster_names = (
            roster if roster is not None else load_roster(Path(settings.doctor_roster_path))
        )
        self._session = session
        self._settings = settings
        self._metrics = metrics
        self._llm = llm
        self._forward = forward
        self._notify = notify
        self._machine = DialogueMachine(
            settings=settings,
            roster=roster_names,
            timezone=ZoneInfo(settings.clinic_timezone),
            now=now if now is not None else session.now,
            on_reject=lambda guard: metrics.fsm_rejects.labels(guard=str(guard)).inc(),
            on_transition=lambda src, dst: _on_transition(metrics, str(src), str(dst)),
        )
        self._db = db_path if db_path is not None else Path(settings.calendar_db_path)
        self._chunks = load_chunks(Path(settings.faq_path))
        self._call_id = secrets.token_hex(8)
        self._started = False
        self._migrated = False
        self._phone_digits = ""
        self._phone_guesses: tuple[str, ...] = ()
        self._phone_asked: set[str] = set()
        self._phone_rejected: set[str] = set()
        self._question = ""
        self._said: dict[str, JsonValue] = {}
        self._handoff_reason = ""
        self._handoff_posted = False
        self._not_urgent = False
        self._maybe_new = False
        self._handoff_waiting: dict[str, str | bool] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self.emitted = 0

    def set_forward(self, forward: Forward) -> None:
        self._forward = forward

    @property
    def machine(self) -> DialogueMachine:
        return self._machine

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._machine.start()
        await self._say(self._machine.state)

    async def __call__(self, event: Event) -> None:
        if event.kind is EventKind.BARGE_IN:
            self._on_barge_in(event)
        elif event.kind is EventKind.NO_INPUT:
            await self._on_silence(event)
        elif event.kind is EventKind.NLU:
            await self._on_turn(event)

    def _on_barge_in(self, event: Event) -> None:
        """A readback that was cut off has not been agreed to, whatever comes next."""
        state = self._machine.state
        if state.last_action != "confirm" or not state.played_slots:
            return
        played = str(event.payload.get("played_text") or "")
        if not readback_heard(str(self._said.get("text") or ""), played):
            self._machine.state = state.model_copy(update={"played_slots": {}, "played_text": ""})

    async def _on_silence(self, event: Event) -> None:
        streak = _as_int(event.payload.get("streak"))
        last = streak >= self._settings.no_input_max
        state = self._machine.step(StepContext(event="no_input_end" if last else "no_input"))
        await self._say(state, end_call=last)

    async def _on_turn(self, event: Event) -> None:
        if not self._started:
            await self.start()
        started = time.perf_counter()
        span = get_current_span()
        span.set_attribute("model", "fsm")
        if self._session.tracer is not None:
            self._session.turn_span.mark(self._session.tracer, "dm")
        spoken = str(event.payload.get("spoken") or "")
        if spoken:
            await self._tell({"kind": "caption", "who": "caller", "text": spoken})

        before = self._machine.state
        ctx = await self._context(event, spoken)
        # Repeating a question changes nothing, so it is not a step. A readback is
        # different: it must be heard whole, so it is made again below.
        if self._asks_to_repeat(ctx, before) and self._said:
            await self._emit_say(self._said)
            return
        self._not_urgent = self._not_urgent or ctx.event == "emergency_no"
        state = await self._advance(self._machine.step(ctx), ctx.event)
        self._session.repeated_no = self._session.repeated_no + 1 if ctx.event == "no" else 0
        self._session.repair_count = max(state.attempts.values(), default=0)
        state = self._maybe_offer_human(state)
        self._count_policy(state)
        if state.state_id in {"HANDOFF", "URGENT"} or ctx.event == "asr_collapse":
            await self._record_handoff(state, ctx.event)
        span.set_attribute("latency_ms", (time.perf_counter() - started) * 1000.0)
        await self._say(state)

    async def _context(self, event: Event, spoken: str) -> StepContext:
        """Everything one caller turn says, resolved against what was just asked."""
        self._question = spoken
        state = self._machine.state
        payload = event.payload
        slots = _json_object(payload.get("slots"))
        intent = str(payload.get("intent") or "")
        source = str(payload.get("intent_source") or "")
        ctx = StepContext(
            event="",
            spoken=spoken,
            intent=intent,
            intent_source=source,
            nlu_slots=slots,
            settings=self._settings,
            doctor_candidates=_json_strings(payload.get("doctor_candidates")),
            date_choices=_json_strings(payload.get("date_choices")),
            change_slot=named_detail(spoken),
            urgency=urgency(spoken, self._settings),
            ask_urgent=not self._not_urgent,
            offer_latched=self._session.offer_human,
        )
        conf = payload.get("asr_conf")
        if isinstance(conf, int | float) and not isinstance(conf, bool):
            ctx.nlu_conf = dict.fromkeys(slots, float(conf))
        heard = bool(spoken) and _as_int(payload.get("asr_ok"), default=1) == 1
        if self._collapsed(heard, conf):
            return replace(ctx, event="asr_collapse")
        if not heard:
            return replace(ctx, event="not_heard")
        if (
            state.last_action == "handoff"
            and "phone" in state.slots
            and read_answer(spoken) == "no"
        ):
            self._phone_rejected.add(state.slots["phone"].value)
        if intent == "reschedule":
            self._maybe_new = may_be_new(spoken)
        self._join_phone(ctx, str(payload.get("phone_partial") or ""))
        self._resolve_choice(ctx, state)
        if state.intent == "book" and intent == "reschedule" and _is_editing(state, spoken):
            ctx.intent = ""
        if self._wants_proposal(ctx, state) and self._faq_hit(spoken):
            ctx.intent, ctx.intent_source = "faq", "rules"
        elif self._wants_proposal(ctx, state):
            proposed = await propose_intent(
                self._llm, spoken, on_reject=self._metrics.proposal_rejects.inc
            )
            if proposed:
                self._metrics.intent_source.labels(source="llm").inc()
                ctx.intent, ctx.intent_source = proposed, "llm"
        ctx.event = classify_event(state, ctx, self._settings)
        return ctx

    def _collapsed(self, heard: bool, conf: object) -> bool:
        """Several turns in a row that were not heard. No score is not a bad score."""
        poor = isinstance(conf, int | float) and conf < self._settings.asr_collapse_conf
        streak = self._session.asr_collapse_streak + 1 if poor or not heard else 0
        self._session.asr_collapse_streak = streak
        if streak < self._settings.asr_collapse_turns:
            return False
        self._session.asr_collapse_streak = 0
        self._metrics.degraded.labels(rung="asr").inc()
        return True

    def _join_phone(self, ctx: StepContext, partial: str) -> None:
        """Take a number in parts: area code, three digits, four digits.

        A recognizer that drops a repeated digit gives nine, and nobody can tell
        which one is missing. Three digits are heard whole far more often, so a
        number that did not work in one piece is asked for in parts. A part that
        comes back one short gets a yes-or-no question: "Was that 6 6 3?"
        """
        guesses, self._phone_guesses = self._phone_guesses, ()
        wanted = self._session.expected_digits
        if "phone" in ctx.nlu_slots:
            self._phone_digits = ""
        elif partial or guesses or wanted < _PHONE_DIGITS:
            answer = read_answer(ctx.spoken) if guesses and not partial else ""
            if answer == "yes":
                partial = guesses[0]
            elif answer == "no":
                self._phone_guesses = guesses[1:]
            else:
                partial = _part_of_number(ctx.spoken, partial, wanted)
                if len(partial) < wanted < _PHONE_DIGITS:
                    options = _one_digit_short(ctx.spoken, wanted)
                    # Asked once each, so a caller who keeps repeating gets a person.
                    self._phone_guesses = tuple(
                        item for item in options if item not in self._phone_asked
                    )
            if self._phone_guesses:
                ctx.phone_guess = self._phone_guesses[0]
                self._phone_asked.add(ctx.phone_guess)
                ctx.phone_progress = True
                partial = ""
            joined = self._phone_digits + partial
            if len(joined) == _PHONE_DIGITS:
                ctx.nlu_slots["phone"] = joined
                self._phone_digits = ""
            elif partial and len(joined) in _PHONE_PARTS:
                self._phone_digits = joined
                ctx.phone_progress = True
            elif len(joined) > _PHONE_DIGITS and len(partial) in _PHONE_PARTS:
                # Too many digits: the caller started again.
                self._phone_digits = partial
                ctx.phone_progress = True
        if ctx.nlu_slots.get("phone") in self._phone_rejected:
            # Heard the same wrong number again. Shorter pieces may come through.
            del ctx.nlu_slots["phone"]
            partial, self._phone_digits = "?", ""
        ctx.phone_digits = len(self._phone_digits)
        ctx.phone_heard = len(partial)

    def _resolve_choice(self, ctx: StepContext, state: DialogueState) -> None:
        """Turn "the second one" or "the Tuesday one" into the choice it names."""
        slots = ctx.nlu_slots
        if state.openings:
            index = pick_opening(ctx.spoken, slots, state.openings)
            if index >= 0:
                chosen = state.openings[index]
                slots["date"], slots["time"] = chosen.start_iso[:10], chosen.start_iso[11:16]
                slots["doctor"] = chosen.doctor_id
        elif state.visits and state.visit is None:
            named = {key: slots.pop(key, "") for key in ("date", "time", "doctor")}
            ctx.visit = choose_visit(
                state.visits,
                index=pick_index(ctx.spoken, len(state.visits)),
                date=named["date"],
                doctor=named["doctor"],
            )

    def _wants_proposal(self, ctx: StepContext, state: DialogueState) -> bool:
        unsure = ctx.intent_source in {"none", "low_confidence"} and not ctx.nlu_slots
        asked = open_question(state) == "intent" or state.last_action == "say_greeting"
        return unsure and asked and state.intent not in BOOKING_INTENTS and not ctx.urgency

    def _asks_to_repeat(self, ctx: StepContext, state: DialogueState) -> bool:
        if ctx.event != "nlu" or ctx.nlu_slots or not is_repeat(ctx.spoken):
            return False
        return state.state_id not in {"CONFIRM", "URGENT"}

    def _maybe_offer_human(self, state: DialogueState) -> DialogueState:
        """Offer a person in place of a plain question, never in place of an answer."""
        if state.state_id in {"URGENT", "HANDOFF"}:
            self._session.take_offer_say()
            return state
        if state.last_action not in _INTERRUPTIBLE or not self._session.take_offer_say():
            return state
        self._machine.state = offer_human(
            state, StepContext(event="offer_human", settings=self._settings)
        )
        return self._machine.state

    async def _advance(self, state: DialogueState, event: str) -> DialogueState:
        """Run the tool a state calls for, feed back the result, until there is something to say."""
        for _ in range(_MAX_CHAINED_STEPS):
            action = state.last_action
            if action == "lookup":
                state = await self._look_up(state)
            elif action == "book_instead":
                state = self._machine.step(StepContext(event="nlu"))
            elif action == "confirm" and state.intent != "cancel" and not state.offered_slot_id:
                state = await self._offer(state)
            elif action == "execute":
                state = await self._execute(state)
            elif action == "faq_enter":
                state = self._answer(state)
            else:
                return state
            if state.state_id == "HANDOFF" and not self._handoff_reason:
                failed = "visits_none" if action == "lookup" else "tool_error"
                self._handoff_reason = _HANDOFF_REASONS[failed]
        _LOG.error("dialogue_loop", state=state.state_id, action=state.last_action, trigger=event)
        return self._machine.step(StepContext(event="speak_to_human"))

    async def _look_up(self, state: DialogueState) -> DialogueState:
        result = await self._calendar(look_up, state, self._machine.timezone, self._machine.now)
        if result is None:
            return self._machine.step(StepContext(event="tool_error"))
        if not result.visits and self._maybe_new:
            return self._machine.step(StepContext(event="visits_none_new"))
        if not result.visits:
            return self._machine.step(StepContext(event="visits_none"))
        day = state.slots.get("date")
        doctor = state.slots.get("doctor")
        chosen = None
        if state.intent == "cancel":
            # "Cancel my Tuesday visit" already said which one.
            chosen = choose_visit(
                result.visits,
                index=-1,
                date=day.value if day is not None else "",
                doctor=doctor.value if doctor is not None else "",
            )
        return self._machine.step(
            StepContext(event="visits_found", visits=result.visits, visit=chosen)
        )

    async def _offer(self, state: DialogueState) -> DialogueState:
        """Check the time is free before reading it back."""
        result = await self._calendar(offer, state, self._machine.timezone, self._machine.now)
        if result is None:
            return self._machine.step(StepContext(event="tool_error"))
        if not result.ok:
            self._metrics.calendar_conflicts.inc()
            return self._machine.step(StepContext(event="slot_taken", openings=result.openings))
        update: dict[str, object] = {
            "offered_slot_id": result.slot_id,
            "offered_version": result.version,
        }
        doctor = state.slots.get("doctor")
        if doctor is not None and doctor.value != result.doctor_id:
            # "Any doctor" becomes the one who is free, so the caller hears a name.
            update["slots"] = state.slots | {"doctor": SlotValue(value=result.doctor_id)}
            update["played_slots"] = state.played_slots | {"doctor": result.doctor_id}
        self._machine.state = state.model_copy(update=update)
        return self._machine.state

    async def _execute(self, state: DialogueState) -> DialogueState:
        write = partial(write_request, call_id=self._call_id, timezone=self._machine.timezone)
        result = await self._calendar(write, state)
        if result is not None and result.conflict:
            self._metrics.calendar_conflicts.inc()
            return self._machine.step(StepContext(event="tool_conflict", openings=result.openings))
        if result is None or not result.ok:
            self._metrics.tool_retries.inc()
            return self._machine.step(StepContext(event="tool_error"))
        visit = final_visit(state, result.appointment_id, self._machine.timezone)
        return self._machine.step(
            StepContext(event="tool_ok", appointment_id=result.appointment_id, visit=visit)
        )

    def _faq_hit(self, question: str) -> FaqHit | None:
        return retrieve(question, self._chunks, min_score=self._settings.faq_min_score)

    def _answer(self, state: DialogueState) -> DialogueState:
        hit = self._faq_hit(self._question)
        self._metrics.faq_total.labels(outcome="refused" if hit is None else "answered").inc()
        if hit is None:
            return self._machine.step(StepContext(event="faq_miss"))
        return self._machine.step(
            StepContext(event="faq_hit", faq_chunk_id=hit.chunk_id, faq_reply=hit.reply)
        )

    async def _calendar(
        self, fn: Callable[..., CalendarResult], *args: object
    ) -> CalendarResult | None:
        """One calendar call off the event loop. None means it failed or took too long."""

        async def on_filler() -> None:
            self._metrics.tool_filler.inc()
            if self._forward is not None:
                await self._forward(filler_event(self._session))

        def work() -> CalendarResult:
            if not self._migrated:
                migrate(self._db, self._machine.roster)
                self._migrated = True
            return fn(self._db, *args)

        started = time.perf_counter()
        try:
            outcome = await run_with_filler(
                asyncio.to_thread(work),
                filler_s=self._settings.tool_filler_after_ms / 1000.0,
                hard_s=self._settings.tool_hard_timeout_ms / 1000.0,
                on_filler=on_filler,
            )
        except CalendarError as exc:
            self._metrics.calendar_errors.inc()
            _LOG.warning("calendar_failed", error=str(exc))
            return None
        finally:
            self._metrics.calendar_seconds.observe(time.perf_counter() - started)
        if outcome.timed_out:
            self._metrics.calendar_errors.inc()
            _LOG.warning("calendar_timeout")
        return outcome.value

    async def _record_handoff(self, state: DialogueState, event: str) -> None:
        """Leave a note a person can act on. Saying "we'll call you" without one is a lie."""
        urgent = state.state_id == "URGENT"
        if not self._handoff_reason or urgent:
            kind = "caller in crisis" if state.urgency == "crisis" else "possible emergency"
            self._handoff_reason = (
                kind if urgent else _HANDOFF_REASONS.get(event, "could not finish the request")
            )
        phone = state.slots["phone"].value if "phone" in state.slots else ""
        confirmed = state.last_action == "handoff_done"
        checked = confirmed or urgent or not phone
        name = state.slots["patient_name"].value if "patient_name" in state.slots else ""
        created = datetime.now(self._machine.timezone).isoformat(timespec="seconds")
        fields = {
            "call_id": self._call_id,
            "created_iso": created,
            "reason": self._handoff_reason + ("" if checked else _UNCHECKED),
            "patient_name": name,
            "phone": phone,
            "request": request_summary(state),
        }

        def write(path: Path) -> CalendarResult:
            record_handoff(path, urgent=urgent, **fields)
            return CalendarResult(ok=True)

        if await self._calendar(write) is None:
            _LOG.error("handoff_not_saved", session_id=self._session.session_id)
        if self._handoff_posted or not (phone or urgent) or not self._settings.handoff_webhook_url:
            return
        self._handoff_waiting = {**fields, "urgent": urgent, "phone_confirmed": confirmed}
        if checked or state.last_action in {"handoff_asr", "handoff_unsure"}:
            await self.aclose()

    async def aclose(self) -> None:
        """Send the callback request, once. Also runs when the caller hangs up.

        Somebody who leaves before "is that right" still gets called back.
        """
        body, self._handoff_waiting = self._handoff_waiting, None
        if body is None or self._handoff_posted:
            return
        self._handoff_posted = True
        task = asyncio.create_task(self._post_handoff(body))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _post_handoff(self, body: dict[str, str | bool]) -> None:
        """Tell the front desk now. The row stays if this fails."""
        try:
            await asyncio.to_thread(
                post_handoff,
                self._settings.handoff_webhook_url,
                body,
                timeout_s=self._settings.handoff_webhook_timeout_ms / 1000.0,
            )
        except HandoffError as exc:
            self._metrics.handoff_webhook_errors.inc()
            _LOG.error("handoff_webhook_failed", error=str(exc))

    async def _tell(self, info: Mapping[str, str]) -> None:
        """Send a caption to the caller's own screen. Audio does not depend on it."""
        if self._notify is not None:
            await self._notify(info)

    def _count_policy(self, state: DialogueState) -> None:
        if state.last_action == "confirm" and any(
            needs_explicit_confirm(key, item.confidence, self._settings)
            for key, item in state.slots.items()
        ):
            self._metrics.confirm_explicit.inc()
        if state.last_action == "repair":
            self._metrics.repair_total.labels(slot=open_question(state)).inc()

    async def _say(self, state: DialogueState, *, end_call: bool = False) -> None:
        template_id, text = compose(
            state, self._settings, self._machine.now, short=self._session.offer_human
        )
        text = await speak(
            template_id,
            fallback=text,
            settings=self._settings,
            llm=self._llm,
            paraphrase=self._settings.paraphrase_enabled and state.last_action in PARAPHRASABLE,
            slots=state.slots,
            metrics=self._metrics,
            session=self._session,
        )
        self._session.expected_slot, self._session.expected_vocab_id = expected_answer(state)
        self._session.expected_digits = _digits_wanted(state)
        payload: dict[str, JsonValue] = {
            "template_id": template_id,
            "text": text,
            "filler": 0,
            "state": state.state_id,
            "confirm": 1 if state.last_action == "confirm" else 0,
            # Read values back at the slower speed.
            "digit_mode": 1 if state.last_action == "confirm" else 0,
            "end_call": 1 if end_call or ends_call(state) else 0,
        }
        if state.last_action == "say_faq":
            payload["chunk_id"] = state.faq_chunk_id
        self._said = payload
        await self._emit_say(payload)

    async def _emit_say(self, payload: dict[str, JsonValue]) -> None:
        event = self._session.create_event(EventKind.SAY, payload)
        self.emitted += 1
        await self._tell({"kind": "caption", "who": "agent", "text": str(payload["text"])})
        await self._tell({"kind": "state", "state": str(payload["state"])})
        _LOG.info(
            "say",
            session_id=self._session.session_id,
            template_id=payload["template_id"],
            state=payload["state"],
        )
        if self._forward is not None:
            await self._forward(event)


def _digits_wanted(state: DialogueState) -> int:
    """A number is asked for whole first, then as area code, three, and four."""
    kind, _, kept = state.notice.partition(":")
    if kind == "phone_guess":
        return len(kept)
    if kind != "phone_digits":
        return 3 if state.attempts.get("phone", 0) >= 2 else _PHONE_DIGITS
    return 4 if kept == "6" else 3


def _part_of_number(spoken: str, heard: str, wanted: int) -> str:
    """The digits of one part, allowing for what the recognizer does to them."""
    if wanted == _PHONE_DIGITS:
        # Asked for all of it. Keep a beginning only when every word is accounted
        # for, because nobody can tell which digits are missing from "550175".
        return heard if read_number(spoken, len(heard)) == heard else ""
    if len(heard) in {wanted, _PHONE_DIGITS}:
        return heard
    if len(heard) == wanted + 1 and len(set(heard)) == 1:
        # Real voices saying "five five five" came back as four of them.
        return heard[:wanted]
    whole = read_number(spoken, wanted)
    if whole:
        return whole
    short = _one_digit_short(spoken, wanted)
    # All the same digit: there is only one number it can be.
    return short[0] if len(short) == 1 else heard


def _one_digit_short(spoken: str, wanted: int) -> tuple[str, ...]:
    """What "six three" can be when three digits were said.

    A streaming recognizer merges repeats, so the missing digit is a double.
    """
    short = read_number(spoken, wanted - 1)
    return tuple(dict.fromkeys(short[: at + 1] + short[at:] for at in range(len(short))))


def _on_transition(metrics: StageMetrics, src: str, dst: str) -> None:
    metrics.fsm_transitions.labels(state=src, next=dst).inc()
    if dst == "URGENT" and src != "URGENT":
        metrics.urgent_keyword.inc()
    if dst == "HANDOFF" and src != "HANDOFF":
        metrics.handoff_total.labels(reason="fsm").inc()
    if dst in {"CLOSE", "URGENT", "HANDOFF"} and src != dst:
        metrics.task_outcome.labels(state=dst).inc()


def _is_editing(state: DialogueState, spoken: str) -> bool:
    """ "Change the time" while booking edits this booking, not an older visit."""
    if "my " in spoken.lower():
        return False
    return state.state_id == "CONFIRM" or state.last_action in {"ask_change", "reoffer"}


def _as_int(raw: JsonValue | None, *, default: int = 0) -> int:
    return int(raw) if isinstance(raw, int | float) else default


def _json_object(raw: object) -> dict[str, str]:
    loaded = json.loads(raw) if isinstance(raw, str) and raw else raw
    if not isinstance(loaded, dict):
        return {}
    return {str(key): str(value) for key, value in loaded.items()}


def _json_strings(raw: object) -> tuple[str, ...]:
    loaded = json.loads(raw) if isinstance(raw, str) and raw else raw
    return tuple(str(item) for item in loaded) if isinstance(loaded, list | tuple) else ()
