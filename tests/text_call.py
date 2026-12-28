"""A whole call in text: caller words go through NLU, the FSM, and SQLite."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prometheus_client import CollectorRegistry

from models.llm_client import LlmClient
from models.nlu_pool import NluScorer
from pipeline.event import Event, EventKind
from pipeline.metrics import build_stage_metrics
from pipeline.session import Session
from pipeline.stages.dialogue import DialogueHandler
from pipeline.stages.nlu import NluHandler
from server.config import Settings
from tools.calendar import list_appointments, migrate, seed_schedule

ZONE = ZoneInfo("America/New_York")
# A Friday. "Tuesday" is March 10.
NOW = datetime(2026, 3, 6, 10, 0, tzinfo=ZONE)
ROSTER = ("Dr. Okonkwo", "Dr. Patel", "Dr. Chen")


class TextCall:
    """``await call.say("...")`` returns the agent's answer."""

    def __init__(
        self,
        db: Path,
        *,
        session_id: str = "s1",
        settings: Settings | None = None,
        llm: LlmClient | None = None,
        now: datetime = NOW,
        seed: bool = True,
    ) -> None:
        self.db = db
        self.settings = settings if settings is not None else Settings()
        self.metrics = build_stage_metrics(CollectorRegistry())
        self.session = Session(session_id, now=now, timezone=ZONE)
        self.said: list[Event] = []
        self.dialogue = DialogueHandler(
            session=self.session,
            settings=self.settings,
            metrics=self.metrics,
            llm=llm if llm is not None else LlmClient.unavailable(timeout_ms=100),
            db_path=db,
            roster=ROSTER,
            now=now,
        )
        self.dialogue.set_forward(self._hear)
        self.nlu = NluHandler(
            session=self.session,
            settings=self.settings,
            metrics=self.metrics,
            scorer=NluScorer.unavailable(timeout_ms=100),
            roster=ROSTER,
        )
        self.nlu.set_forward(self.dialogue)
        if seed:
            migrate(db, ROSTER)
            seed_schedule(
                db,
                ROSTER,
                today=now.date(),
                zone=ZONE,
                days=30,
                open_hour=9,
                close_hour=17,
                slot_minutes=30,
            )

    async def _hear(self, event: Event) -> None:
        self.said.append(event)

    @property
    def last(self) -> str:
        return str(self.said[-1].payload["text"])

    @property
    def state(self) -> str:
        return self.dialogue.machine.state.state_id

    @property
    def ended(self) -> bool:
        return self.said[-1].payload["end_call"] == 1

    async def start(self) -> str:
        await self.dialogue.start()
        return self.last

    async def say(self, spoken: str, *, asr_ok: int = 1, asr_conf: float | None = None) -> str:
        """One caller turn in the recognizer's own form: upper case, no punctuation."""
        self.session.next_turn()
        await self.nlu(
            self.session.create_event(
                EventKind.FINAL,
                {"spoken": spoken.upper(), "asr_ok": asr_ok, "asr_conf": asr_conf},
            )
        )
        return self.last

    async def run(self, *lines: str) -> str:
        await self.start()
        for line in lines:
            await self.say(line)
        return self.last

    async def interrupt(self, heard: str) -> None:
        await self.dialogue(self.session.create_event(EventKind.BARGE_IN, {"played_text": heard}))

    async def silence(self, streak: int) -> str:
        await self.dialogue(self.session.create_event(EventKind.NO_INPUT, {"streak": streak}))
        return self.last

    def booked(self) -> list[tuple[str, str, str]]:
        return [
            (row["doctor_id"], row["start_iso"][:16], row["status"])
            for row in list_appointments(self.db)
        ]
