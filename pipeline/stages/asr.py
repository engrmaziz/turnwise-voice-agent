"""Streaming ASR stage. Partials stay spoken; ITN and temporal run on finals only."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog
from opentelemetry.trace import get_current_span

from models.asr_pool import AsrPool, AsrStream
from models.asr_types import AsrHypothesis, WordConf
from nlp.backchannel import is_backchannel
from nlp.hotwords import hotwords_for, load_roster
from nlp.itn import inverse_normalize
from nlp.phone_number import has_number
from nlp.slot_confidence import slot_confidence
from nlp.temporal import resolve
from nlp.urgent import keyword_list, urgency
from pipeline.audio.retain import retain_pcm
from pipeline.event import Event, EventKind, JsonValue
from pipeline.metrics import StageMetrics
from pipeline.session import Session
from server.config import Settings

_LOG = structlog.get_logger("pipeline.stages.asr")

Forward = Callable[[Event], Awaitable[None]]


class AsrHandler:
    """One instance per call. A barge-in generation change drops the stream."""

    __slots__ = (
        "_engine",
        "_expected_vocab_id",
        "_forward",
        "_hotwords",
        "_last_partial",
        "_metrics",
        "_roster",
        "_session",
        "_settings",
        "_settled",
        "_silent_ms",
        "_stream",
        "_zone",
        "finals",
        "partials",
    )

    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        engine: AsrPool,
        metrics: StageMetrics,
        forward: Forward | None = None,
        roster: tuple[str, ...] | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._engine = engine
        self._metrics = metrics
        self._forward = forward
        self._zone = ZoneInfo(settings.clinic_timezone)
        if roster is not None:
            self._roster = roster
        else:
            self._roster = load_roster(Path(settings.doctor_roster_path))
        self._hotwords = self._hotwords_for(session.expected_vocab_id)
        self._expected_vocab_id = session.expected_vocab_id
        self._stream: AsrStream | None = None
        self._last_partial = ""
        self._silent_ms = 0
        # The whole text of an utterance that has paused, until the caller goes on.
        self._settled: AsrHypothesis | None = None
        self.partials = 0
        self.finals = 0

    def set_forward(self, forward: Forward) -> None:
        self._forward = forward

    @property
    def hotwords(self) -> tuple[str, ...]:
        return tuple(self._hotwords)

    @property
    def applied_hotwords(self) -> tuple[str, ...]:
        stream = self._stream
        if stream is None:
            return ()
        return stream.hotwords

    def _hotwords_for(self, vocab_id: str) -> list[str]:
        return hotwords_for(
            vocab_id,
            clinic_name=self._settings.clinic_name,
            doctors=self._roster,
            always=keyword_list(self._settings),
        )

    async def __call__(self, event: Event) -> None:
        if event.kind is EventKind.SESSION_END or event.kind is EventKind.TURN_END:
            await self._finish(event)
            return
        if event.kind is not EventKind.AUDIO or event.frame_index is None:
            return
        pcm = self._session.get_pcm(event.frame_index)
        if pcm is None:
            return
        if len(pcm) % 2 != 0:
            raise ValueError("asr pcm length must be even")
        if event.payload.get("speech_start"):
            # VAD only starts from idle, so an open stream holds leftover silence.
            self._stream = None
            self._last_partial = ""
            self._settled = None
            self._silent_ms = 0
        quiet = event.payload.get("speech") == 0
        if self._settled is not None and self._settled.generation == self._session.generation:
            if quiet:
                return
            # The caller goes on. The decoder was told the sentence is over, and a
            # word after that is misheard more often, so it hears the original again.
            self._stream = None
            pcm = self._session.utterance_pcm(before=event.frame_index) + pcm
        self._settled = None
        self._silent_ms = self._silent_ms + self._settings.ws_frame_ms if quiet else 0
        self._sync_hotwords()
        stream = self._ensure_stream()
        try:
            hypothesis = await stream.push(pcm)
            if quiet and self._silent_ms >= self._settings.asr_settle_ms:
                hypothesis = await self._second_listen(stream.settle(self._silent_ms / 1000.0))
                self._settled = hypothesis
        except TimeoutError:
            # The frame is still queued for the decoder; only its partial is late.
            self._metrics.asr_timeouts.labels(call="push").inc()
            return
        if hypothesis is None:
            return
        if hypothesis.stable_prefix:
            lag = max(0.0, time.perf_counter() - event.ts_monotonic)
            self._metrics.asr_stable_lag.observe(lag)
        await self._emit_partial(event, hypothesis)

    async def _second_listen(self, whole: Awaitable[AsrHypothesis | None]) -> AsrHypothesis | None:
        """The whole text, with a phone number in the words of the model that reads them best.

        Both listen at once, since the caller waits for the slower one.
        """
        numbers = self._engine.numbers
        if not numbers.available or self._session.expected_vocab_id != "phone":
            hypothesis = await whole
            if hypothesis is None or not numbers.available or not has_number(hypothesis.text):
                return hypothesis
            spoken = await numbers.read(self._session.utterance_pcm())
        else:
            hypothesis, spoken = await asyncio.gather(
                whole, numbers.read(self._session.utterance_pcm())
            )
        if hypothesis is None:
            return None
        text = settle_number(hypothesis.text, spoken, self._settings)
        if text == hypothesis.text:
            return hypothesis
        self._metrics.numbers_reread.inc()
        return _from_partial(text, hypothesis.generation)

    def _ensure_stream(self) -> AsrStream:
        current = self._stream
        if current is not None and current.generation == self._session.generation:
            return current
        stream = self._engine.start_stream(
            self._session.session_id,
            self._session.generation,
            live=lambda: self._session.generation,
            speaking=lambda: self._session.speaking_task_count > 0,
        )
        if stream.supports_hotwords:
            stream.set_hotwords(self._hotwords, self._settings.hotword_score)
        self._stream = stream
        return stream

    def _sync_hotwords(self) -> None:
        vocab = self._session.expected_vocab_id
        if vocab == self._expected_vocab_id:
            return
        self._expected_vocab_id = vocab
        self._hotwords = self._hotwords_for(vocab)
        self._metrics.hotword_updates.inc()
        stream = self._stream
        if stream is not None and stream.supports_hotwords:
            stream.set_hotwords(self._hotwords, self._settings.hotword_score)

    async def _emit_partial(self, event: Event, hypothesis: AsrHypothesis) -> None:
        self.partials += 1
        self._last_partial = hypothesis.text
        span = get_current_span()
        span.set_attribute("model", self._engine.backend)
        payload: dict[str, JsonValue] = {"spoken": hypothesis.text}
        partial = self._session.create_event(
            EventKind.PARTIAL,
            payload,
            frame_index=event.frame_index,
        )
        if self._forward is not None:
            await self._forward(partial)

    async def _finish(self, event: Event) -> None:
        stream = self._stream
        self._stream = None
        partial, self._last_partial = self._last_partial, ""
        hypothesis, self._settled = self._settled, None
        self._silent_ms = 0
        if stream is None:
            return
        started = time.perf_counter()
        try:
            if hypothesis is None or hypothesis.generation != self._session.generation:
                hypothesis = await self._second_listen(stream.finish())
        except TimeoutError:
            # Late is not lost. The words decoded so far beat asking again.
            self._metrics.asr_timeouts.labels(call="finish").inc()
            salvaged = _from_partial(partial, self._session.generation)
            await self._emit_final(event, salvaged, asr_ok=bool(partial))
            return
        self._metrics.asr_finalize.observe(time.perf_counter() - started)
        if hypothesis is None:
            return
        if not hypothesis.text.strip():
            _LOG.info("asr_empty_turn", session_id=self._session.session_id)
            return
        if self._is_backchannel(hypothesis.text):
            self._metrics.backchannel_ignored.inc()
            return
        await self._emit_final(event, hypothesis, asr_ok=True)

    def _is_backchannel(self, text: str) -> bool:
        """ "mm-hmm" while the agent talks is listening, not a turn."""
        if self._session.speaking_task_count <= 0:
            return False
        return is_backchannel(
            text,
            expected_slot=self._session.expected_slot,
            duration_ms=0.0,
            phrases=self._settings.backchannel_list,
            max_ms=self._settings.backchannel_max_ms,
        )

    async def _emit_final(self, event: Event, hypothesis: AsrHypothesis, *, asr_ok: bool) -> None:
        self.finals += 1
        spoken = hypothesis.text
        itn_started = time.perf_counter()
        itn = await inverse_normalize(spoken, timeout_s=self._settings.itn_timeout_s)
        self._metrics.itn_seconds.observe(time.perf_counter() - itn_started)
        if not itn.ok:
            self._metrics.itn_errors.inc()
        temporal_started = time.perf_counter()
        grounded = resolve(itn.normalized if itn.ok else spoken, self._session.now, self._zone)
        self._metrics.temporal_seconds.observe(time.perf_counter() - temporal_started)
        if grounded.unresolved:
            self._metrics.temporal_unresolved.inc()
        conf = slot_confidence(hypothesis.words, 0, len(spoken)) if spoken else 0.0
        span = get_current_span()
        span.set_attribute("model", self._engine.backend)
        payload: dict[str, JsonValue] = {
            "spoken": spoken,
            "normalized": itn.normalized,
            "normalized_ok": 1 if itn.ok else 0,
            "asr_ok": 1 if asr_ok else 0,
            "instants": json.dumps(list(grounded.instants)),
            "slot_conf": json.dumps(conf),
            "asr_conf": _mean_confidence(hypothesis),
            "ambiguous": 1 if grounded.ambiguous else 0,
            "needs_confirm": 1 if grounded.needs_confirm else 0,
        }
        tracer = self._session.tracer
        if tracer is not None:
            self._session.turn_span.mark(tracer, "asr_final")
        if self._settings.audio_retain:
            pcm = self._session.utterance_pcm()
            if pcm:
                await asyncio.to_thread(retain_pcm, pcm, settings=self._settings)
        final = self._session.create_event(EventKind.FINAL, payload, frame_index=event.frame_index)
        _LOG.info(
            "asr_final",
            session_id=self._session.session_id,
            asr_ok=asr_ok,
            normalized_ok=itn.ok,
        )
        if self._forward is not None:
            await self._forward(final)


def settle_number(first: str, number: str, settings: Settings) -> str:
    """The number reader's words if it heard a number. An emergency stays what it was."""
    return number if number and not urgency(first, settings) else first


def _from_partial(text: str, generation: int) -> AsrHypothesis:
    return AsrHypothesis(
        text=text,
        words=tuple(
            WordConf(text=token, start_ms=0, end_ms=0, confidence=None) for token in text.split()
        ),
        stable_prefix=text,
        generation=generation,
        is_final=True,
    )


def _mean_confidence(hypothesis: AsrHypothesis) -> float | None:
    """None when the backend has no scores. Unknown is not the same as bad."""
    scores = [word.confidence for word in hypothesis.words]
    known = [score for score in scores if score is not None]
    if not known or len(known) < len(scores):
        return None
    return sum(known) / len(known)
