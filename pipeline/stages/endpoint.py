"""Hybrid endpointer. Digit patience runs before completeness probability."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

import structlog
from opentelemetry.trace import get_current_span

from models.onnx_pool import TurnScorer, TurnUnavailableError
from nlp.complete import NOT_YET, SURE, answer_complete
from pipeline.audio.quality import rms_full_scale
from pipeline.event import Event, EventKind
from pipeline.metrics import StageMetrics
from pipeline.session import Session
from server.config import Settings

_LOG = structlog.get_logger("pipeline.stages.endpoint")

Forward = Callable[[Event], Awaitable[None]]
# Speech this soon after a turn ended belongs to that turn.
_CUTOFF_MS = 1000
_DIGIT_SLOTS = frozenset({"phone", "dob"})


def should_end_turn(
    silence_ms: float,
    text: str,
    p_complete: float,
    expected_slot: str,
    settings: Settings,
) -> bool:
    """Return whether the caller has finished this utterance.

    Order is locked by ``tests/test_endpoint_policy.py``. Digit patience runs
    before a model's ``p_complete`` so a high score cannot cut a phone number
    early. A complete number, which is a count and not a guess, ends at once.
    Digit slots also skip the 1200 ms hard ceiling and the 800 ms default;
    they use ``endpoint_digit_hard_ms`` instead.
    """
    if not text.strip():
        return False
    digit = expected_slot in _DIGIT_SLOTS
    if p_complete >= 1.0 and silence_ms >= settings.endpoint_high_silence_ms:
        # Only the ten-digit rule and a bare yes or no are this sure.
        return True
    if digit and silence_ms < settings.endpoint_digit_patience_ms:
        return False
    if digit and silence_ms >= settings.endpoint_digit_hard_ms:
        return True
    if not digit and silence_ms >= settings.endpoint_hard_silence_ms:
        return True
    if p_complete >= settings.endpoint_high_p and silence_ms >= settings.endpoint_high_silence_ms:
        return True
    if p_complete >= settings.endpoint_mid_p and silence_ms >= settings.endpoint_mid_silence_ms:
        return True
    if digit or p_complete <= 0.0:
        # "My name is" and a pause: wait for the ceiling, not the default.
        return False
    return silence_ms >= settings.endpoint_default_silence_ms


class EndpointHandler:
    """Latch: one ``TURN_END`` until the next speech start."""

    __slots__ = (
        "_closed",
        "_ended_frame",
        "_forward",
        "_last_speech_frame",
        "_metrics",
        "_scored",
        "_scorer",
        "_session",
        "_settings",
        "_text",
        "turn_ends",
    )

    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        metrics: StageMetrics,
        scorer: TurnScorer,
        forward: Forward | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._metrics = metrics
        self._scorer = scorer
        self._forward = forward
        self._closed = False
        self._ended_frame = 0
        self._text = ""
        self._last_speech_frame: int | None = None
        self._scored: tuple[str, str, float] | None = None
        self.turn_ends = 0

    def set_forward(self, forward: Forward) -> None:
        self._forward = forward

    async def __call__(self, event: Event) -> None:
        if event.kind is EventKind.PARTIAL:
            spoken = event.payload.get("spoken")
            if isinstance(spoken, str):
                self._text = spoken
                self._session.stable_prefix = spoken
            return
        if event.kind is EventKind.FINAL:
            return
        if event.kind is EventKind.TURN_END or event.kind is EventKind.SESSION_END:
            return
        if event.kind is not EventKind.AUDIO or event.frame_index is None:
            return
        if self._is_speech(event):
            self._note_cutoff(event.frame_index)
            self._last_speech_frame = event.frame_index
            self.note_speech()
            return
        if self._last_speech_frame is None:
            return
        # Count audio, not wall time: a slow stage must not look like a pause.
        silent_frames = event.frame_index - self._last_speech_frame
        await self.evaluate_silence(
            float(silent_frames * self._settings.ws_frame_ms), frame_index=event.frame_index
        )

    def _is_speech(self, event: Event) -> bool:
        flag = event.payload.get("speech")
        if flag is not None:
            return bool(flag)
        pcm = self._session.get_pcm(event.frame_index if event.frame_index is not None else -1)
        return pcm is not None and rms_full_scale(pcm) > self._settings.audio_silence_rms

    def note_text(self, text: str) -> None:
        self._text = text
        self._session.stable_prefix = text

    def _note_cutoff(self, frame_index: int) -> None:
        """More words right after we took the turn: the caller was not finished."""
        since_ms = (frame_index - self._ended_frame) * self._settings.ws_frame_ms
        if self._closed and since_ms <= _CUTOFF_MS and not self._session.speaking_task_count:
            self._metrics.early_cutoff.inc()

    def note_speech(self) -> None:
        if self._closed:
            self._closed = False
            self._text = ""

    async def evaluate_silence(
        self,
        silence_ms: float,
        *,
        frame_index: int | None = None,
    ) -> Event | None:
        """Apply the policy once. Latched until ``note_speech`` after a ``TURN_END``."""
        if self._closed:
            return None
        if not self._text.strip():
            return await self._release_without_text(silence_ms, frame_index)
        p_complete = await self._p_complete()
        end = should_end_turn(
            silence_ms,
            self._text,
            p_complete,
            self._session.expected_slot,
            self._settings,
        )
        self._metrics.endpoint_silence.observe(silence_ms)
        result = "end" if end else "hold"
        self._metrics.endpoint_decisions.labels(result=result).inc()
        span = get_current_span()
        span.set_attribute("model", self._scorer.model_name)
        if not end:
            return None
        self._closed = True
        self._ended_frame = frame_index or 0
        self.turn_ends += 1
        self._session.next_turn()
        turn_end = self._session.create_event(
            EventKind.TURN_END,
            {"reason": "endpoint", "silence_ms": int(silence_ms)},
            frame_index=frame_index,
        )
        self._session.turn_end_ts = time.monotonic()
        tracer = self._session.tracer
        if tracer is not None:
            self._session.turn_span.open(
                tracer,
                session_id=self._session.session_id,
                turn_id=turn_end.turn_id,
                generation=turn_end.generation,
            )
            self._session.turn_span.mark(tracer, "vad")
        _LOG.info("turn_end", session_id=self._session.session_id, silence_ms=int(silence_ms))
        if self._forward is not None:
            await self._forward(turn_end)
        return turn_end

    async def _release_without_text(
        self, silence_ms: float, frame_index: int | None
    ) -> Event | None:
        """VAD heard something but no words arrived. Close the utterance.

        A streaming decoder can hold a short "yes" until it is flushed, so the
        ASR stage still gets a TURN_END. It drops the turn if nothing comes out.
        """
        if silence_ms < self._settings.endpoint_hard_silence_ms:
            return None
        self._closed = True
        self._session.turn_end_ts = time.monotonic()
        released = self._session.create_event(
            EventKind.TURN_END, {"reason": "no_text"}, frame_index=frame_index
        )
        if self._forward is not None:
            await self._forward(released)
        return released

    async def _p_complete(self) -> float:
        slot = self._session.expected_slot
        ruled = answer_complete(self._text, slot, digits=self._session.expected_digits)
        if ruled in {SURE, NOT_YET} or not self._settings.turn_model_enabled:
            return ruled
        return max(ruled, min(await self._model_score(slot), 0.99))

    async def _model_score(self, slot: str) -> float:
        if self._scored is not None and self._scored[:2] == (self._text, slot):
            return self._scored[2]
        started = time.perf_counter()
        try:
            score = await self._scorer.p_complete(self._text, slot)
        except TimeoutError:
            self._metrics.turn_model_timeouts.inc()
            return 0.0
        except TurnUnavailableError:
            return 0.0
        self._metrics.turn_model_seconds.observe(time.perf_counter() - started)
        self._scored = (self._text, slot, score)
        return score
