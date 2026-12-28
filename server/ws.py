"""WebSocket audio endpoint. One LiveCall per socket, torn down on close."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import structlog
from fastapi import WebSocket
from opentelemetry.trace import Tracer, get_tracer
from starlette.websockets import WebSocketDisconnect, WebSocketState

from models.asr_pool import AsrPool
from models.emotion_pool import EmotionScorer
from models.llm_client import LlmClient
from models.nlu_pool import NluScorer
from models.onnx_pool import TurnScorer
from models.tts_cache import TtsCache
from models.tts_pool import TtsPool
from models.vad_pool import VadEngine
from pipeline.audio.clock import ClockError, FrameClock
from pipeline.errors import StageBackpressureError
from pipeline.event import Event, EventKind
from pipeline.fanout import fan_out
from pipeline.metrics import StageMetrics
from pipeline.session import Session, SessionStore
from pipeline.stage import CleanupHook, Stage, StageConfig, StageHandler
from pipeline.stages.asr import AsrHandler
from pipeline.stages.audio_in import AudioInHandler
from pipeline.stages.audio_out import AudioOutHandler, is_disconnect
from pipeline.stages.barge import BargeHandler
from pipeline.stages.chunker import ChunkerHandler
from pipeline.stages.dialogue import DialogueHandler
from pipeline.stages.emotion import EmotionHandler
from pipeline.stages.endpoint import EndpointHandler
from pipeline.stages.fusion import FusionHandler
from pipeline.stages.nlu import NluHandler
from pipeline.stages.tts_norm import TtsNormHandler
from pipeline.stages.vad import VadHandler
from server.access import origin_allowed, token_matches
from server.config import Settings
from server.playback import ClosedCallSnapshot, PlaybackCursor
from server.telemetry import Tracing
from server.transport import (
    CLOSE_INTERNAL,
    CLOSE_NORMAL,
    CLOSE_POLICY,
    CLOSE_TRY_AGAIN,
    AckMessage,
    AudioHello,
    CloseMessage,
    HelloMessage,
    PcmMessage,
    ProtocolError,
    encode_info,
    parse_message,
)

_LOG = structlog.get_logger("server.ws")
# The loop keeps only weak references to tasks; this set keeps a close alive.
_CLOSING: set[asyncio.Task[None]] = set()


class WsContainer(Protocol):
    settings: Settings
    metrics: StageMetrics
    sessions: SessionStore
    tracing: Tracing | None
    closed_snapshots: deque[ClosedCallSnapshot] | None
    vad_engine: VadEngine
    asr_pool: AsrPool | None
    turn_scorer: TurnScorer | None
    nlu_scorer: NluScorer | None
    llm_client: LlmClient | None
    tts_pool: TtsPool | None
    tts_cache: TtsCache | None
    emotion_scorer: EmotionScorer | None

    @property
    def make_audio_handler(self) -> Callable[[], AudioInHandler]: ...


@dataclass(slots=True)
class LiveCall:
    """One caller. ``stages`` is in data-flow order, which is also drain order."""

    session: Session
    stages: tuple[Stage, ...]
    audio_stage: Stage
    handler: AudioInHandler
    dialogue_handler: DialogueHandler
    audio_out_handler: AudioOutHandler
    playback: PlaybackCursor
    clock: FrameClock
    pcm_bytes: int


async def handle_audio_socket(websocket: WebSocket, container: WsContainer) -> None:
    """Accept PCM16 frames after a hello. Always tears the session down on exit."""
    settings = container.settings
    if not origin_allowed(
        websocket.headers.get("origin"), websocket.headers.get("host"), settings.allowed_origin_set
    ):
        container.metrics.ws_rejects.labels(reason="origin").inc()
        await websocket.close(CLOSE_POLICY)
        return
    await websocket.accept()
    call: LiveCall | None = None
    opened = time.monotonic()
    try:
        while True:
            limit_s = settings.ws_hello_timeout_s if call is None else settings.ws_idle_timeout_s
            if time.monotonic() - opened > settings.ws_max_call_s:
                raise ProtocolError("max_call_length", CLOSE_NORMAL)
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=limit_s)
            except TimeoutError as exc:
                raise ProtocolError("idle_timeout", CLOSE_POLICY) from exc
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if not isinstance(data, bytes):
                raise ProtocolError("not_binary")
            pcm_bytes = call.pcm_bytes if call is not None else settings.ws_pcm_bytes
            parsed = parse_message(
                data,
                expected_pcm_bytes=pcm_bytes,
                allowed_sample_rates=settings.allowed_sample_rates,
                frame_ms=settings.ws_frame_ms,
            )
            if isinstance(parsed, HelloMessage):
                call = await _on_hello(websocket, container, call, parsed)
            elif isinstance(parsed, PcmMessage):
                await _on_pcm(container, call, parsed)
            elif isinstance(parsed, AckMessage):
                _on_ack(container, call, parsed)
            elif isinstance(parsed, CloseMessage):
                await _close(websocket, CLOSE_NORMAL)
                return
    except ProtocolError as exc:
        container.metrics.ws_rejects.labels(reason=exc.reason).inc()
        _LOG.warning("ws_protocol_error", reason=exc.reason)
        await _close(websocket, exc.close_code)
    except StageBackpressureError:
        container.metrics.ws_rejects.labels(reason="backpressure").inc()
        await _close(websocket, CLOSE_INTERNAL)
    except WebSocketDisconnect:
        pass
    finally:
        await _teardown(container, call)


async def _on_hello(
    websocket: WebSocket,
    container: WsContainer,
    existing: LiveCall | None,
    parsed: HelloMessage,
) -> LiveCall:
    if existing is not None:
        raise ProtocolError("second_hello")
    settings = container.settings
    if not token_matches(settings.access_token, parsed.hello.token):
        raise ProtocolError("token", CLOSE_POLICY)
    if len(container.sessions) >= settings.ws_max_sessions:
        raise ProtocolError("max_sessions", CLOSE_TRY_AGAIN)
    session_id = parsed.hello.session_id.strip() or str(uuid.uuid4())
    if session_id in container.sessions:
        raise ProtocolError("session_in_use")
    session = container.sessions.open(session_id)
    session.barge_in_enabled = parsed.hello.aec
    call: LiveCall | None = None
    try:
        call = _build_call(websocket, container, session, parsed.hello)
        if not parsed.hello.aec:
            container.metrics.aec_disabled.inc()
        # Consumers first, so no stage emits into one that is not running yet.
        for stage in reversed(call.stages):
            stage.start().add_done_callback(partial(_on_stage_done, websocket, session_id))
        await call.dialogue_handler.start()
    except BaseException:
        # The caller of this function has no LiveCall to tear down yet.
        if call is not None:
            await _teardown(container, call)
        else:
            container.sessions.close(session_id)
        raise
    container.metrics.ws_frames.labels(direction="in").inc()
    _LOG.info(
        "ws_session_open",
        session_id=session.session_id,
        aec=parsed.hello.aec,
        sample_rate_hz=parsed.hello.sample_rate_hz,
        barge_in_enabled=session.barge_in_enabled,
    )
    return call


def _on_stage_done(websocket: WebSocket, session_id: str, task: asyncio.Task[None]) -> None:
    """Hang up when a stage dies. Otherwise the caller talks to a half-dead pipeline."""
    if task.cancelled() or task.exception() is None:
        return
    _LOG.error("ws_stage_crashed", session_id=session_id, stage=task.get_name())
    closing = asyncio.get_running_loop().create_task(_close(websocket, CLOSE_INTERNAL))
    _CLOSING.add(closing)
    closing.add_done_callback(_CLOSING.discard)


def _build_call(
    websocket: WebSocket,
    container: WsContainer,
    session: Session,
    hello: AudioHello,
) -> LiveCall:
    """Construct every handler and stage for one call. Starts nothing."""
    settings = container.settings
    metrics = container.metrics
    config = StageConfig(
        queue_maxsize=settings.stage_queue_maxsize,
        put_timeout_s=settings.stage_put_timeout_s,
    )
    tracer = _tracer(container)
    session.bind_tracer(tracer)

    def stage(name: str, handler: StageHandler, *, on_cleanup: CleanupHook | None = None) -> Stage:
        return Stage(
            name=name,
            session_id=session.session_id,
            sessions=container.sessions,
            handler=handler,
            config=config,
            tracer=tracer,
            metrics=metrics,
            on_cleanup=on_cleanup,
        )

    async def hangup(code: int) -> None:
        await _close(websocket, code)

    async def notify(info: Mapping[str, str]) -> None:
        if not settings.ws_captions_enabled:
            return
        try:
            await websocket.send_bytes(encode_info(info))
        except Exception as exc:
            if not is_disconnect(exc):
                raise

    playback = PlaybackCursor()
    audio_out = AudioOutHandler(
        session=session,
        settings=settings,
        metrics=metrics,
        pool=container.tts_pool
        or TtsPool.stub(timeout_ms=settings.tts_timeout_ms, frame_bytes=settings.tts_pcm_bytes),
        cache=container.tts_cache or TtsCache(),
        playback=playback,
        send=websocket.send_bytes,
        hangup=hangup,
    )
    audio_out_stage = stage("audio_out", audio_out, on_cleanup=audio_out.aclose)
    tts_norm_stage = stage(
        "tts_norm",
        TtsNormHandler(
            session=session, settings=settings, metrics=metrics, forward=audio_out_stage.emit
        ),
    )
    chunker = ChunkerHandler(
        session=session, settings=settings, metrics=metrics, forward=tts_norm_stage.emit
    )
    chunker_stage = stage("chunker", chunker, on_cleanup=chunker.drain)
    dialogue = DialogueHandler(
        session=session,
        settings=settings,
        metrics=metrics,
        llm=container.llm_client or LlmClient.unavailable(timeout_ms=settings.llm_timeout_ms),
        forward=chunker_stage.emit,
        notify=notify,
    )
    dialogue_stage = stage("dialogue", dialogue, on_cleanup=dialogue.aclose)
    fusion_stage = stage(
        "fusion",
        FusionHandler(
            session=session, settings=settings, metrics=metrics, forward=dialogue_stage.emit
        ),
    )
    nlu_stage = stage(
        "nlu",
        NluHandler(
            session=session,
            settings=settings,
            scorer=container.nlu_scorer
            or NluScorer.unavailable(timeout_ms=settings.nlu_timeout_ms),
            metrics=metrics,
            forward=fusion_stage.emit,
        ),
    )
    emotion_stage = stage(
        "emotion",
        EmotionHandler(
            session=session,
            settings=settings,
            scorer=container.emotion_scorer
            or EmotionScorer.stub(timeout_ms=settings.emotion_timeout_ms),
            metrics=metrics,
        ),
    )
    barge_stage = stage(
        "barge",
        BargeHandler(
            session=session,
            settings=settings,
            metrics=metrics,
            playback=playback,
            forward=fan_out(chunker_stage.emit, audio_out_stage.emit, dialogue_stage.emit),
        ),
    )
    asr = AsrHandler(
        session=session,
        settings=settings,
        engine=container.asr_pool or AsrPool.stub(settings, metrics),
        metrics=metrics,
    )
    asr_stage = stage("asr", asr)
    endpoint = EndpointHandler(
        session=session,
        settings=settings,
        metrics=metrics,
        scorer=container.turn_scorer or TurnScorer.unavailable(timeout_ms=settings.turn_timeout_ms),
    )
    endpoint_stage = stage("endpoint", endpoint)
    heard = fan_out(asr_stage.emit, endpoint_stage.emit, barge_stage.emit, emotion_stage.emit)

    async def from_vad(event: Event) -> None:
        if event.kind is EventKind.NO_INPUT:
            await dialogue_stage.emit(event)
        else:
            await heard(event)

    vad_stage = stage(
        "vad",
        VadHandler(
            session=session,
            settings=settings,
            engine=container.vad_engine,
            metrics=metrics,
            forward=from_vad,
        ),
    )
    asr.set_forward(fan_out(endpoint_stage.emit, barge_stage.emit, nlu_stage.emit))
    endpoint.set_forward(
        fan_out(asr_stage.emit, barge_stage.emit, emotion_stage.emit, vad_stage.emit)
    )
    handler = container.make_audio_handler()
    if type(handler) is AudioInHandler:
        handler = AudioInHandler(
            session=session,
            src_hz=hello.sample_rate_hz,
            dst_hz=settings.ws_sample_rate_hz,
            metrics=metrics,
            forward=vad_stage.emit,
        )
    audio_stage = stage("audio_in", handler)
    return LiveCall(
        session=session,
        stages=(
            audio_stage,
            vad_stage,
            asr_stage,
            endpoint_stage,
            barge_stage,
            nlu_stage,
            emotion_stage,
            fusion_stage,
            dialogue_stage,
            chunker_stage,
            tts_norm_stage,
            audio_out_stage,
        ),
        audio_stage=audio_stage,
        handler=handler,
        dialogue_handler=dialogue,
        audio_out_handler=audio_out,
        playback=playback,
        clock=FrameClock(),
        pcm_bytes=hello.frame_samples * 2,
    )


async def _on_pcm(container: WsContainer, call: LiveCall | None, parsed: PcmMessage) -> None:
    if call is None:
        raise ProtocolError("pcm_before_hello")
    try:
        gaps_before = call.clock.gaps
        call.clock.accept(parsed.frame_index)
        if call.clock.gaps > gaps_before:
            container.metrics.clock_gaps.inc()
    except ClockError as exc:
        raise ProtocolError(exc.reason) from exc
    call.session.stage_wire_pcm(parsed.frame_index, parsed.pcm16)
    event = call.session.create_event(
        EventKind.AUDIO,
        {"samples": container.settings.ws_frame_samples},
        frame_index=parsed.frame_index,
    )
    await call.audio_stage.emit(event)
    container.metrics.ws_frames.labels(direction="in").inc()


def _on_ack(container: WsContainer, call: LiveCall | None, parsed: AckMessage) -> None:
    if call is None:
        raise ProtocolError("ack_before_hello")
    if parsed.stream != "play":
        container.metrics.play_ack_wrong_stream.inc()
        container.metrics.ws_frames.labels(direction="in").inc()
        return
    if not call.playback.ack(parsed.frame_index):
        container.metrics.playback_ack_ahead.inc()
        container.metrics.ws_frames.labels(direction="in").inc()
        return
    call.audio_out_handler.note_play_ack(parsed.frame_index)
    prefix = call.playback.prefix_for_ack(parsed.frame_index)
    if prefix:
        call.session.played_text = prefix
    container.metrics.ws_frames.labels(direction="in").inc()


async def _teardown(container: WsContainer, call: LiveCall | None) -> None:
    """Release everything a call holds, whatever state its stages are in.

    A stage that crashed re-raises its error from ``aclose``. That error must
    not stop the loop, or the session keeps its slot until the process restarts.
    """
    if call is None:
        return
    session_id = call.session.session_id
    pending: asyncio.CancelledError | None = None
    try:
        for stage in call.stages:
            if stage.running:
                await asyncio.wait_for(stage.inbox.join(), timeout=2.0)
    except TimeoutError:
        _LOG.warning("ws_teardown_join_timeout", session_id=session_id)
    except asyncio.CancelledError as exc:
        pending = exc
        _LOG.warning("ws_teardown_join_cancelled", session_id=session_id)
    snapshots = container.closed_snapshots
    if snapshots is not None:
        snapshots.append(
            ClosedCallSnapshot(
                session_id=session_id,
                frames_accepted=call.handler.frames_accepted,
                acked_frame=call.playback.acked_frame,
            )
        )
    for stage in call.stages:
        try:
            await stage.aclose()
        except asyncio.CancelledError as exc:
            pending = exc
            _LOG.warning("ws_teardown_aclose_cancelled", stage=stage.name)
        except Exception as exc:
            _LOG.error("ws_teardown_stage_failed", stage=stage.name, error=type(exc).__name__)
    call.session.turn_span.close(reason="session_end")
    container.sessions.close(session_id)
    _LOG.info("ws_session_close", session_id=session_id)
    if pending is not None:
        raise pending


async def _close(websocket: WebSocket, code: int) -> None:
    if websocket.client_state is WebSocketState.CONNECTED:
        try:
            await websocket.close(code=code)
        except Exception as exc:
            # A close frame can already be in flight from the other side.
            if not is_disconnect(exc):
                raise


def _tracer(container: WsContainer) -> Tracer:
    tracing = container.tracing
    if tracing is None:
        return get_tracer("turnwise")
    return tracing.tracer
