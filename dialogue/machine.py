"""Session-scoped FSM wrapper. Records visited states for tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

from dialogue.context import StepContext
from dialogue.slots import DialogueState
from dialogue.table import RejectFn, Table, TransitionFn, apply_event, classify_event, load_table
from server.config import Settings


class DialogueMachine:
    """One call. ``apply`` is the only way dialogue state moves."""

    def __init__(
        self,
        *,
        settings: Settings,
        roster: tuple[str, ...],
        timezone: ZoneInfo,
        now: datetime,
        table: Table | None = None,
        on_reject: RejectFn | None = None,
        on_transition: TransitionFn | None = None,
    ) -> None:
        self.settings = settings
        self.roster = roster
        self.timezone = timezone
        self.now = now
        self.table = table if table is not None else load_table()
        self.state = DialogueState()
        self.history: list[str] = [self.state.state_id]
        self._on_reject = on_reject
        self._on_transition = on_transition

    def start(self) -> DialogueState:
        return self.step(StepContext(event="session_start", settings=self.settings))

    def step(self, ctx: StepContext) -> DialogueState:
        filled = replace(
            ctx,
            settings=self.settings,
            roster=ctx.roster or self.roster,
            now=ctx.now if ctx.now is not None else self.now,
            timezone=self.timezone,
        )
        previous = self.state
        nxt = apply_event(
            self.table,
            previous,
            filled,
            on_reject=self._on_reject,
            on_transition=self._on_transition,
        )
        self.state = nxt
        if nxt is not previous and (
            nxt.state_id != previous.state_id or nxt.state_id not in self.history
        ):
            self.history.append(nxt.state_id)
        return nxt

    def nlu(
        self,
        *,
        spoken: str,
        intent: str,
        slots: dict[str, str],
        conf: dict[str, float] | None = None,
        source: str = "nlu",
        offer_latched: bool = False,
    ) -> DialogueState:
        """One caller turn with nothing but words, an intent, and typed slots."""
        return self.turn(
            StepContext(
                event="",
                spoken=spoken,
                intent=intent,
                nlu_slots=slots,
                nlu_conf=conf or {},
                offer_latched=offer_latched,
                source=source,
            )
        )

    def turn(self, ctx: StepContext) -> DialogueState:
        """Name the event for a caller turn, then apply it."""
        return self.step(replace(ctx, event=classify_event(self.state, ctx, self.settings)))
