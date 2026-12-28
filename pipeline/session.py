"""Per-call dialogue clock: turn, generation, and speaking-task cancellation."""

import asyncio
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

from opentelemetry.trace import Tracer

from nlp.fusion import EmotionProbs
from pipeline.errors import SessionNotFoundError
from pipeline.event import Event, EventKind, JsonValue
from pipeline.trace_turn import TurnSpan


class AudioQuality(StrEnum):
    OK = "ok"
    CLIPPED = "clipped"
    DEAD = "dead"


# 20 s of 20 ms frames: longer than the longest utterance VAD allows.
_PCM_FRAMES_KEPT = 1000
_QUALITY_RANK = {AudioQuality.OK: 0, AudioQuality.CLIPPED: 1, AudioQuality.DEAD: 2}


class Session:
    """One phone call. Generation is the cancellation epoch for this call.

    ``barge_in`` increments generation and turn together, then cancels speaking
    tasks. There is no await between the increment and the cancels, so a task
    that resumes afterwards observes the new generation. The turn increment
    keeps the interrupted agent utterance and the caller's new speech in
    different traces. ``request_barge_in`` is the barge-in stage hook, not VAD.

    ``session_id`` must be an opaque id. Names, dates of birth, and phone
    numbers do not belong in it; logs and spans record it in the clear.
    """

    __slots__ = (
        "_audio_quality",
        "_barge_in_enabled",
        "_barged_this_turn",
        "_expected_digits",
        "_expected_slot",
        "_expected_vocab_id",
        "_fusion_score",
        "_generation",
        "_last_emotion",
        "_now",
        "_offer_human",
        "_offer_say_pending",
        "_on_barge_in",
        "_pcm",
        "_played_text",
        "_repair_count",
        "_repeated_no",
        "_session_id",
        "_speaking",
        "_stable_prefix",
        "_timezone",
        "_tracer",
        "_tts_dead",
        "_turn_end_ts",
        "_turn_id",
        "_turn_span",
        "_utterance_start",
        "_wire_pcm",
        "asr_collapse_streak",
    )

    def __init__(
        self,
        session_id: str,
        *,
        on_barge_in: Callable[[], None] | None = None,
        now: datetime | None = None,
        timezone: ZoneInfo | None = None,
    ) -> None:
        if not session_id:
            raise ValueError("session_id must be non-empty")
        self._session_id = session_id
        self._turn_id = 0
        self._generation = 0
        self._speaking: set[asyncio.Task[None]] = set()
        self._on_barge_in = on_barge_in if on_barge_in is not None else _noop
        self._barge_in_enabled = True
        self._audio_quality = AudioQuality.OK
        self._pcm: dict[int, bytes] = {}
        self._wire_pcm: dict[int, bytes] = {}
        self._utterance_start = 0
        self._timezone = timezone if timezone is not None else ZoneInfo("America/New_York")
        if now is None:
            self._now = datetime.now(self._timezone)
        elif now.tzinfo is None:
            raise ValueError("session.now must be timezone-aware")
        else:
            self._now = now
        self._expected_vocab_id = "greet"
        self._expected_slot = "none"
        self._expected_digits = 10
        self._played_text = ""
        self._stable_prefix = ""
        self._turn_end_ts: float | None = None
        self._barged_this_turn = False
        self._last_emotion: EmotionProbs | None = None
        self._fusion_score = 0.0
        self._offer_human = False
        self._offer_say_pending = False
        self._repair_count = 0
        self._repeated_no = 0
        self._tts_dead = False
        self._turn_span = TurnSpan()
        self._tracer: Tracer | None = None
        self.asr_collapse_streak = 0

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def speaking_task_count(self) -> int:
        return len(self._speaking)

    def is_stale(self, event: Event) -> bool:
        """True when the event is from another call or a superseded generation."""
        return event.session_id != self._session_id or event.generation != self._generation

    def next_turn(self) -> int:
        """Open a new turn without cancelling in-flight speech."""
        self._turn_id += 1
        return self._turn_id

    @property
    def barge_in_enabled(self) -> bool:
        return self._barge_in_enabled

    @barge_in_enabled.setter
    def barge_in_enabled(self, value: bool) -> None:
        self._barge_in_enabled = value

    @property
    def audio_quality(self) -> AudioQuality:
        return self._audio_quality

    def note_audio_quality(self, quality: AudioQuality) -> AudioQuality:
        """Keep the worst flag seen. ``dead`` outranks ``clipped`` outranks ``ok``."""
        if _QUALITY_RANK[quality] > _QUALITY_RANK[self._audio_quality]:
            self._audio_quality = quality
        return self._audio_quality

    def note_sound(self) -> None:
        """The microphone works after all. A dead flag is a guess, not a verdict."""
        if self._audio_quality is AudioQuality.DEAD:
            self._audio_quality = AudioQuality.OK

    @property
    def timezone(self) -> ZoneInfo:
        return self._timezone

    @property
    def now(self) -> datetime:
        return self._now

    @now.setter
    def now(self, value: datetime) -> None:
        if value.tzinfo is None:
            raise ValueError("session.now must be timezone-aware")
        self._now = value

    @property
    def expected_vocab_id(self) -> str:
        return self._expected_vocab_id

    @expected_vocab_id.setter
    def expected_vocab_id(self, value: str) -> None:
        if not value.strip():
            raise ValueError("expected_vocab_id must be non-empty")
        self._expected_vocab_id = value.strip()

    @property
    def expected_slot(self) -> str:
        return self._expected_slot

    @expected_slot.setter
    def expected_slot(self, value: str) -> None:
        if not value.strip():
            raise ValueError("expected_slot must be non-empty")
        self._expected_slot = value.strip()

    @property
    def expected_digits(self) -> int:
        """How many digits the open question asks for: a whole number, or one part."""
        return self._expected_digits

    @expected_digits.setter
    def expected_digits(self, value: int) -> None:
        if value < 1:
            raise ValueError("expected_digits must be >= 1")
        self._expected_digits = value

    @property
    def played_text(self) -> str:
        return self._played_text

    @played_text.setter
    def played_text(self, value: str) -> None:
        self._played_text = value

    @property
    def stable_prefix(self) -> str:
        return self._stable_prefix

    @stable_prefix.setter
    def stable_prefix(self, value: str) -> None:
        self._stable_prefix = value

    @property
    def turn_end_ts(self) -> float | None:
        return self._turn_end_ts

    @turn_end_ts.setter
    def turn_end_ts(self, value: float | None) -> None:
        self._turn_end_ts = value

    def snapshot_pcm(self) -> dict[int, bytes]:
        return dict(self._pcm)

    def begin_utterance(self, frame_index: int) -> None:
        """Mark where the caller's current utterance starts in the frame store."""
        self._utterance_start = frame_index

    def utterance_pcm(self, before: int | None = None) -> bytes:
        """PCM since the last speech start, pre-roll included, up to frame ``before``."""
        return b"".join(
            self._pcm[index]
            for index in sorted(self._pcm)
            if index >= self._utterance_start and (before is None or index < before)
        )

    def restore_pcm(self, frames: dict[int, bytes]) -> None:
        self._pcm.update(frames)

    def request_barge_in(self) -> bool:
        """Run ``barge_in`` only when the client reported AEC on."""
        if not self._barge_in_enabled:
            return False
        self.barge_in()
        return True

    def barge_in(self) -> int:
        """Supersede the current generation and cancel registered speaking tasks."""
        self._turn_span.close(reason="barge_in")
        self._generation += 1
        self._turn_id += 1
        self._barged_this_turn = True
        self._pcm.clear()
        self._wire_pcm.clear()
        tasks = tuple(self._speaking)
        self._speaking.clear()
        for task in tasks:
            task.cancel()
        self._on_barge_in()
        return self._generation

    def stage_wire_pcm(self, frame_index: int, pcm: bytes) -> None:
        self._wire_pcm[frame_index] = pcm

    def take_wire_pcm(self, frame_index: int) -> bytes | None:
        return self._wire_pcm.pop(frame_index, None)

    def put_pcm(self, frame_index: int, pcm: bytes) -> None:
        """Store one bus frame. Old frames fall out, so a long call stays flat in memory."""
        self._pcm[frame_index] = pcm
        while len(self._pcm) > _PCM_FRAMES_KEPT:
            del self._pcm[next(iter(self._pcm))]

    def get_pcm(self, frame_index: int) -> bytes | None:
        return self._pcm.get(frame_index)

    def track_speaking(self, task: asyncio.Task[None]) -> None:
        """Register a task that ``barge_in`` must cancel.

        Already-finished tasks are ignored so a late register cannot resurrect
        a done task into the speaking set.
        """
        if task.done():
            return
        self._speaking.add(task)
        task.add_done_callback(self._discard_speaking)

    def create_event(
        self,
        kind: EventKind,
        payload: Mapping[str, JsonValue] | None = None,
        *,
        frame_index: int | None = None,
    ) -> Event:
        """Stamp an event with this session's current turn and generation."""
        body: Mapping[str, JsonValue] = {} if payload is None else payload
        return Event(
            kind=kind,
            session_id=self._session_id,
            turn_id=self._turn_id,
            generation=self._generation,
            frame_index=frame_index,
            payload=body,
            ts_monotonic=time.monotonic(),
        )

    def take_barged(self) -> bool:
        """Return and clear the barge-in flag so fusion counts it once per turn."""
        flagged = self._barged_this_turn
        self._barged_this_turn = False
        return flagged

    @property
    def last_emotion(self) -> EmotionProbs | None:
        return self._last_emotion

    @last_emotion.setter
    def last_emotion(self, value: EmotionProbs | None) -> None:
        self._last_emotion = value

    @property
    def fusion_score(self) -> float:
        return self._fusion_score

    @fusion_score.setter
    def fusion_score(self, value: float) -> None:
        self._fusion_score = value

    @property
    def offer_human(self) -> bool:
        return self._offer_human

    @offer_human.setter
    def offer_human(self, value: bool) -> None:
        self._offer_human = value

    def note_offer_say(self) -> None:
        self._offer_say_pending = True

    def take_offer_say(self) -> bool:
        pending = self._offer_say_pending
        self._offer_say_pending = False
        return pending

    @property
    def repair_count(self) -> int:
        return self._repair_count

    @repair_count.setter
    def repair_count(self, value: int) -> None:
        if value < 0:
            raise ValueError("repair_count must be >= 0")
        self._repair_count = value

    @property
    def repeated_no(self) -> int:
        return self._repeated_no

    @repeated_no.setter
    def repeated_no(self, value: int) -> None:
        if value < 0:
            raise ValueError("repeated_no must be >= 0")
        self._repeated_no = value

    def bind_tracer(self, tracer: Tracer) -> None:
        self._tracer = tracer

    @property
    def tracer(self) -> Tracer | None:
        return self._tracer

    @property
    def turn_span(self) -> TurnSpan:
        return self._turn_span

    @property
    def tts_dead(self) -> bool:
        return self._tts_dead

    def note_tts_dead(self) -> None:
        self._tts_dead = True

    def _discard_speaking(self, task: asyncio.Task[None]) -> None:
        self._speaking.discard(task)


class SessionStore:
    """Sessions owned by one process. Constructed by the app and passed in."""

    __slots__ = ("_on_barge_in", "_sessions", "_timezone")

    def __init__(
        self,
        *,
        on_barge_in: Callable[[], None] | None = None,
        timezone: ZoneInfo | None = None,
    ) -> None:
        self._sessions: dict[str, Session] = {}
        self._on_barge_in = on_barge_in
        self._timezone = timezone

    def open(self, session_id: str) -> Session:
        if session_id in self._sessions:
            raise ValueError(f"session already open: {session_id}")
        session = Session(session_id, on_barge_in=self._on_barge_in, timezone=self._timezone)
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise SessionNotFoundError(session_id) from exc

    def close(self, session_id: str) -> None:
        """Drop the session. Close its stages first; late events are then misrouted."""
        self._sessions.pop(session_id, None)

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return isinstance(session_id, str) and session_id in self._sessions


def _noop() -> None:
    return
