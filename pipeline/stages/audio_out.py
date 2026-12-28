"""Pack TTS PCM into play-stream frames, pace them, and observe TTFA on play-ack."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import structlog
from opentelemetry.trace import get_current_span

from models.tts_cache import TtsCache, cached_synthesize
from models.tts_pool import TtsError, TtsJob, TtsPool, TtsTimeoutError
from pipeline.event import Event, EventKind
from pipeline.metrics import StageMetrics, observe_ttfa
from pipeline.session import Session
from server.config import Settings
from server.playback import PlaybackCursor
from server.transport import CLOSE_INTERNAL, CLOSE_NORMAL, encode_flush, encode_pcm

_LOG = structlog.get_logger("pipeline.stages.audio_out")

SendFn = Callable[[bytes], Awaitable[None]]
HangupFn = Callable[[int], Awaitable[None]]
ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]

# How long to keep counting the agent as speaking when the client stops acking.
_ACK_GRACE_S = 0.5
_CANNOT_SPEAK = "I am having trouble speaking. Please hold."


def pack_frames(pcm: bytes, frame_bytes: int) -> list[bytes]:
    if frame_bytes < 2 or frame_bytes % 2 != 0:
        raise ValueError("frame_bytes must be a positive even PCM size")
    if not pcm:
        raise TtsError("empty pcm")
    frames: list[bytes] = []
    for offset in range(0, len(pcm), frame_bytes):
        chunk = pcm[offset : offset + frame_bytes]
        if len(chunk) < frame_bytes:
            chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
        frames.append(chunk)
    return frames


@dataclass(frozen=True, slots=True)
class _FrameTag:
    """What an ack for one frame means: filler or content, and for which turn."""

    filler: int
    turn_end: float | None


class AudioOutHandler:
    """One instance per call. Frame numbers only grow, also across a barge-in.

    Synthesis runs ahead; sending does not. A playout task feeds the socket at
    real-time speed with ``tts_lead_ms`` of lead, and it is the task that
    ``session.barge_in`` cancels. While it is alive the agent counts as
    speaking. Sending a whole reply at once would leave nothing to cancel.
    """

    __slots__ = (
        "_cache",
        "_clock",
        "_hangup",
        "_hangup_after_play",
        "_metrics",
        "_outbox",
        "_play_index",
        "_play_until",
        "_playback",
        "_playout",
        "_pool",
        "_pool_errors",
        "_saw_content",
        "_saw_ttfa",
        "_send",
        "_session",
        "_settings",
        "_sleep",
        "_tags",
        "_ttfa_turn_end",
        "closed",
        "emitted",
    )

    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        metrics: StageMetrics,
        pool: TtsPool,
        cache: TtsCache,
        playback: PlaybackCursor,
        send: SendFn | None = None,
        hangup: HangupFn | None = None,
        clock: ClockFn = time.monotonic,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._session = session
        self._settings = settings
        self._metrics = metrics
        self._pool = pool
        self._cache = cache
        self._playback = playback
        self._send = send
        self._hangup = hangup
        self._clock = clock
        self._sleep = sleep
        self._play_index = 0
        self._play_until = 0.0
        self._outbox: deque[tuple[int, bytes]] = deque()
        self._playout: asyncio.Task[None] | None = None
        self._hangup_after_play = False
        self._tags: dict[int, _FrameTag] = {}
        self._saw_ttfa = False
        self._saw_content = False
        self._ttfa_turn_end: float | None = None
        self._pool_errors = 0
        self.closed = False
        self.emitted = 0

    def set_send(self, send: SendFn) -> None:
        self._send = send

    def note_play_ack(self, frame_index: int) -> None:
        """Called from the WebSocket reader when a play-stream ack arrives."""
        tag = self._tags.pop(frame_index, None)
        turn_end = self._session.turn_end_ts
        # A frame queued before this turn ended is still the previous reply.
        if tag is None or turn_end is None or tag.turn_end != turn_end:
            return
        if self._ttfa_turn_end != turn_end:
            self._ttfa_turn_end = turn_end
            self._saw_ttfa = False
            self._saw_content = False
        was_content = self._saw_content
        self._saw_ttfa, self._saw_content = observe_ttfa(
            self._metrics,
            turn_end,
            time.monotonic(),
            filler=tag.filler,
            saw_any=self._saw_ttfa,
            saw_content=self._saw_content,
        )
        if tag.filler == 0 and self._saw_content and not was_content:
            tracer = self._session.tracer
            if tracer is not None:
                self._session.turn_span.mark(tracer, "first_audio_out")
                self._session.turn_span.close(tracer, reason="first_audio_out")

    async def __call__(self, event: Event) -> None:
        if self.closed or self._session.tts_dead:
            return
        if event.kind is EventKind.BARGE_IN:
            self._discard_queued()
            return
        if event.kind is not EventKind.TTS_CHUNK:
            return
        span = get_current_span()
        started = time.perf_counter()
        job = TtsJob(
            session_id=event.session_id,
            generation=event.generation,
            text=str(event.payload.get("text") or ""),
            voice=str(event.payload.get("voice") or self._settings.tts_voice),
            speed=float(event.payload.get("speed") or self._settings.tts_speed),
            cache_key=str(event.payload.get("cache_key") or "") or None,
            filler=int(event.payload.get("filler") or 0),
            first_chunk=int(event.payload.get("first_chunk") or 0) == 1,
        )
        template_id = str(event.payload.get("template_id") or "")
        if job.first_chunk:
            self._playback.begin_utterance()
        try:
            result = await cached_synthesize(
                self._cache,
                self._pool,
                job,
                live=lambda: self._session.generation,
                metrics=self._metrics,
                warmup_id=template_id,
            )
        except TtsTimeoutError:
            await self._on_pool_error(event.generation)
            return
        except TtsError:
            await self._on_pool_error(event.generation)
            return
        self._pool_errors = 0
        if result is None:
            return
        tracer = self._session.tracer
        if tracer is not None and job.first_chunk:
            self._session.turn_span.mark(tracer, "tts_first_chunk")
        span.set_attribute("model", "tts")
        span.set_attribute("cache", "hit" if result.cache_hit else "miss")
        span.set_attribute("generation", event.generation)
        if result.cache_hit and result.latency_ms < 5:
            span.set_attribute("cache_fast", 1)
        if int(event.payload.get("end_call") or 0) == 1:
            self._hangup_after_play = True
        frames = await self._play(result.pcm, text=job.text, filler=job.filler)
        span.set_attribute("latency_ms", (time.perf_counter() - started) * 1000.0)
        _LOG.info(
            "play_frames",
            session_id=self._session.session_id,
            frames=frames,
            cache="hit" if result.cache_hit else "miss",
        )

    async def _play(self, pcm: bytes, *, text: str, filler: int) -> int:
        """Number the frames, map them to text, and hand them to the playout task."""
        frames = pack_frames(pcm, self._settings.tts_pcm_bytes)
        start = self._play_index
        tag = _FrameTag(filler=filler, turn_end=self._session.turn_end_ts)
        # Map before sending. An ack can arrive while a later frame is still queued.
        self._playback.note_chunk(start, start + len(frames) - 1, text)
        for frame in frames:
            self._tags[self._play_index] = tag
            self._outbox.append((self._play_index, frame))
            self._play_index += 1
        self.emitted += len(frames)
        if self._send is None:
            self._outbox.clear()
            return len(frames)
        if self._playout is None or self._playout.done():
            if not await self._send_due():
                return len(frames)
            self._playout = asyncio.create_task(self._run_playout(), name="playout")
            self._session.track_speaking(self._playout)
        return len(frames)

    async def _send_due(self) -> bool:
        """Send queued frames that fit in the lead window. False when the socket is gone."""
        lead_s = self._settings.tts_lead_ms / 1000.0
        frame_s = self._settings.tts_frame_ms / 1000.0
        while self._outbox:
            now = self._clock()
            if self._play_until - now >= lead_s:
                return True
            index, frame = self._outbox.popleft()
            self._play_until = max(self._play_until, now) + frame_s
            if not await self._send_message(encode_pcm(index, frame)):
                self._outbox.clear()
                return False
        return True

    async def _run_playout(self) -> None:
        frame_s = self._settings.tts_frame_ms / 1000.0
        try:
            while self._outbox or not self._played_out():
                if not await self._send_due():
                    return
                await self._sleep(frame_s)
        except asyncio.CancelledError:
            # session.barge_in cancelled us. The client still holds up to
            # tts_lead_ms of audio, so tell it to stop before anything else.
            self._discard_queued()
            if not self.closed:
                await self._send_message(encode_flush(self._play_index))
            raise
        if self._hangup_after_play and self._hangup is not None:
            self._hangup_after_play = False
            await self._hangup(CLOSE_NORMAL)

    def _played_out(self) -> bool:
        now = self._clock()
        if now < self._play_until:
            return False
        if self._playback.acked_frame >= self._play_index - 1:
            return True
        return now >= self._play_until + _ACK_GRACE_S

    async def _send_message(self, message: bytes) -> bool:
        if self._send is None:
            return False
        try:
            await self._send(message)
        except Exception as exc:
            if not is_disconnect(exc):
                raise
            return False
        return True

    def _discard_queued(self) -> None:
        self._outbox.clear()
        self._tags.clear()
        self._playback.discard(self._play_index)
        self._play_until = 0.0
        self._hangup_after_play = False

    async def _on_pool_error(self, generation: int) -> None:
        self._pool_errors += 1
        if self._pool_errors >= 2:
            self._metrics.degraded.labels(rung="tts").inc()
        await self._fallback_cannot_speak(generation)

    async def _fallback_cannot_speak(self, generation: int) -> None:
        phrase = self._cache.lookup(
            _CANNOT_SPEAK, self._settings.tts_voice, self._settings.tts_speed
        ) or self._cache.lookup("Goodbye.", self._settings.tts_voice, self._settings.tts_speed)
        if phrase is None:
            # A silent open line is worse than a dropped one: the caller can redial.
            _LOG.warning("tts_unavailable", session_id=self._session.session_id)
            self.closed = True
            self._session.note_tts_dead()
            self._metrics.degraded.labels(rung="tts").inc()
            if self._hangup is not None:
                await self._hangup(CLOSE_INTERNAL)
            return
        if self._session.generation != generation:
            return
        await self._play(phrase, text="cannot_speak", filler=0)

    async def aclose(self) -> None:
        """Stop pacing without a flush. The socket is already closing."""
        self.closed = True
        task = self._playout
        self._playout = None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def reset_play(self) -> None:
        """Restart the play clock at 0. Eval drivers use this at each synthetic TURN_END."""
        self._play_index = 0
        self._tags.clear()
        self._playback.reset()
        self._saw_ttfa = False
        self._saw_content = False
        self._ttfa_turn_end = None


def is_disconnect(exc: Exception) -> bool:
    """Starlette and uvicorn raise different types once a close is in flight."""
    if type(exc).__name__ in {"WebSocketDisconnect", "WebSocketDisconnected", "ClientDisconnected"}:
        return True
    return isinstance(exc, RuntimeError) and "close message" in str(exc)
