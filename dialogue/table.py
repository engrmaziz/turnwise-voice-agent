"""Load the transition table and apply one event. Illegal events stay put."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from dialogue.actions import ACTIONS
from dialogue.context import StepContext
from dialogue.guards import GUARDS
from dialogue.slots import BOOKING_INTENTS, DialogueState
from nlp.urgent import keyword_list, may_be_urgent, spoken_has_urgent
from nlp.yes_no import is_abandon, is_done, is_goodbye, read_answer
from server.config import Settings

RejectFn = Callable[[str], object]
TransitionFn = Callable[[str, str], object]

TABLE_PATH = Path(__file__).resolve().parent / "transitions.toml"

# In a row, "*" as next_state means the call stays where it is.
STAY = "*"


class Transition(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: str
    event: str
    guard: str
    action: str
    next_state: str
    except_states: tuple[str, ...] = ()
    # Came from a "*" row.
    shared: bool = False


@dataclass(slots=True)
class Table:
    states: tuple[str, ...]
    rows: tuple[Transition, ...]
    # The rows as written, before "*" is expanded. For documentation.
    source: tuple[Transition, ...] = ()


def load_table(path: Path | None = None) -> Table:
    target = path if path is not None else TABLE_PATH
    payload = tomllib.loads(target.read_text(encoding="utf-8"))
    states = tuple(str(item) for item in payload["states"])
    state_set = set(states)
    rows: list[Transition] = []
    source: list[Transition] = []
    for raw in payload["row"]:
        if not isinstance(raw, dict):
            raise ValueError("transition row must be a table")
        row = _parse_row(raw)
        if row.guard not in GUARDS:
            raise ValueError(f"unknown guard: {row.guard}")
        if row.action not in ACTIONS:
            raise ValueError(f"unknown action: {row.action}")
        source.append(row)
        except_set = set(row.except_states)
        if row.state == "*":
            for state in states:
                if state in except_set:
                    continue
                expanded = Transition(
                    state=state,
                    event=row.event,
                    guard=row.guard,
                    action=row.action,
                    next_state=state if row.next_state == STAY else row.next_state,
                    shared=True,
                )
                _check_next(expanded, state_set)
                rows.append(expanded)
            continue
        if row.state not in state_set:
            raise ValueError(f"unknown state: {row.state}")
        _check_next(row, state_set)
        rows.append(row)
    return Table(states=states, rows=tuple(rows), source=tuple(source))


def apply_event(
    table: Table,
    state: DialogueState,
    ctx: StepContext,
    *,
    on_reject: RejectFn | None = None,
    on_transition: TransitionFn | None = None,
) -> DialogueState:
    """Return a new state, or the same object when no row matches."""
    incoming = ctx.event
    exact = [row for row in table.rows if row.state == state.state_id and row.event == incoming]
    wildcard = [row for row in table.rows if row.state == state.state_id and row.event == "any"]
    for row in exact + wildcard:
        guard = GUARDS[row.guard]
        if not guard(state, ctx):
            continue
        action = ACTIONS[row.action]
        updated = action(state, ctx)
        if on_transition is not None:
            on_transition(state.state_id, row.next_state)
        return updated.model_copy(
            update={"state_id": row.next_state, "last_guard": row.guard, "last_action": row.action}
        )
    if on_reject is not None:
        on_reject("no_row")
    return state


def classify_event(state: DialogueState, ctx: StepContext, settings: Settings) -> str:
    """Name the table event for one caller turn. Urgent words win over everything."""
    spoken = ctx.spoken
    if spoken_has_urgent(spoken, keyword_list(settings)):
        return "urgent_keyword"
    if state.state_id == "HANDOFF" and state.last_action == "handoff" and "phone" in state.slots:
        # "Is that right?" A new number in the answer is a better answer than the no.
        return (read_answer(spoken) if "phone" not in ctx.nlu_slots else "") or "nlu"
    if state.state_id in {"URGENT", "HANDOFF"}:
        return "nlu"
    if ctx.intent == "speak_to_human":
        return "speak_to_human"
    answer = read_answer(spoken)
    if state.last_action == "ask_emergency" and answer:
        return f"emergency_{answer}"
    if state.last_action == "offer_human" and answer:
        return f"offer_human_{answer}"
    # "I'm having trouble breathing" can look like a name.
    unread = not ctx.nlu_slots.keys() - {"patient_name"} and ctx.intent_source != "rules"
    bare = bool(answer) and len(spoken.split()) <= 4
    flagged = unread and not bare and ctx.ask_urgent and may_be_urgent(spoken)
    if ctx.intent == "urgent_symptom" or flagged:
        return "urgent_intent"
    if is_goodbye(spoken):
        return "goodbye"
    # An answered question ends with "is there anything else?", as a finished request does.
    asked_more = state.last_action in {"say_faq", "say_faq_refuse"}
    if state.state_id == "CLOSE" or (asked_more and state.intent not in BOOKING_INTENTS):
        return _classify_closing(ctx, answer)
    new_request = ctx.intent in BOOKING_INTENTS and ctx.intent != state.intent
    if state.state_id == "CONFIRM":
        # "Cancel that" gives up a booking, but may well approve a cancellation.
        gives_up = is_abandon(spoken) and not (state.intent == "cancel" and "cancel" in spoken)
        if gives_up and answer != "yes" and not ctx.nlu_slots:
            return "abandon"
        if answer and not ctx.nlu_slots and not (new_request and answer != "yes"):
            return answer
        return "nlu"
    if is_abandon(spoken) and not ctx.nlu_slots and state.intent in BOOKING_INTENTS:
        return "abandon"
    return "nlu"


def _classify_closing(ctx: StepContext, answer: str) -> str:
    """After "is there anything else", a bare no means goodbye."""
    if ctx.intent in BOOKING_INTENTS or ctx.intent == "faq":
        return "nlu"
    if is_done(ctx.spoken) or answer == "no":
        return "goodbye"
    return "nlu"


def _parse_row(raw: dict[str, Any]) -> Transition:
    except_raw = raw.get("except", [])
    except_states = tuple(str(item) for item in except_raw) if isinstance(except_raw, list) else ()
    return Transition(
        state=str(raw["state"]),
        event=str(raw["event"]),
        guard=str(raw.get("guard", "none")),
        action=str(raw["action"]),
        next_state=str(raw["next_state"]),
        except_states=except_states,
    )


def _check_next(row: Transition, states: set[str]) -> None:
    if row.next_state not in states:
        raise ValueError(f"next_state {row.next_state} is not in the state list")
